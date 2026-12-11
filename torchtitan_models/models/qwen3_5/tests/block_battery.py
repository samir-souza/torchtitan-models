"""Qwen3.5 per-block battery: CPU fp32 vs Neuron eager / compiled, fp32 / bf16; forward + backward, timed.

The minified model (4 text layers: 3 GDN + 1 full attention; 4 vision blocks; real ``-Base`` weights) runs once
on CPU fp32 on one row of ``--seq-len`` tokens (+ one 448 px image unless ``--no-image``) and records every
block's inputs. Each block is then rerun per configuration with the same inputs and the same upstream gradient:

    layer.gdn     layers.0           GDN attention + MoE (a full decoder layer)
    layer.attn    layers.3           gated full attention + MoE
    gdn           layers.0.attention     GDN alone (projections, short conv, chunked delta rule, gated norm)
    attn          layers.3.attention     full attention alone
    moe           layers.0.feed_forward  router + static-capacity experts + shared expert
    vision        vision_encoder.layers.0

Reported per block and configuration: relative error of the output, input gradients and parameter gradients vs
CPU fp32, and the median forward + backward time (``--iters``).

    PYTHONPATH=<repo> python -m torchtitan_models.models.qwen3_5.tests.block_battery --seq-len 4096 [--configs ...]
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import statistics
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch  # noqa: E402

BLOCKS = {"layer.gdn": "layers.0", "layer.attn": "layers.3", "gdn": "layers.0.attention",
          "attn": "layers.3.attention", "moe": "layers.0.feed_forward", "vision": "vision_encoder.layers.0"}
CONFIGS = {"cpu-fp32": ("cpu", torch.float32, False), "neuron-eager-bf16": ("neuron", torch.bfloat16, False),
           "neuron-compiled-bf16": ("neuron", torch.bfloat16, True),
           "neuron-compiled-fp32": ("neuron", torch.float32, True)}


def build(seq_len: int, ckpt: str, capacity_factor: float | None = None, uniform_routing: bool = False):
    from torchtitan_models.models.qwen3_5.model import build_model_config
    from torchtitan_models.models.qwen3_5.model.weights import load_pretrained

    cfg = build_model_config("35B-A3B", seq_len=seq_len, layers=4, vision_layers=4, capacity_factor=capacity_factor,
                             router_aux_loss=False, uniform_routing=uniform_routing)
    with torch.device("meta"):
        m = cfg.build()
    m.to_empty(device="cpu")
    m.init_states()
    load_pretrained(m, ckpt)
    return m.train()


def capture(m, seq_len: int, image: bool, fixtures: str) -> dict:
    """Block inputs (args, kwargs) from one CPU fp32 forward."""
    torch.manual_seed(0)
    caps, hooks = {}, []
    mods = dict(m.named_modules())
    for name, fqn in BLOCKS.items():
        def pre(mod, args, kwargs, name=name):
            caps.setdefault(name, (tuple(a.detach().clone() if torch.is_tensor(a) else a for a in args),
                                   {k: v.detach().clone() if torch.is_tensor(v) else v for k, v in kwargs.items()}))
        hooks.append(mods[fqn].register_forward_pre_hook(pre, with_kwargs=True))
    kw = {}
    tok = torch.randint(0, 200000, (seq_len,))
    pos = torch.arange(seq_len)
    if image:
        mm = torch.load(os.path.join(fixtures, "mm_in.pt"))
        n = mm["input_ids"].shape[1]
        tok[:n] = mm["input_ids"][0]
        pos = torch.cat([mm["position_ids"][:, 0].T, (torch.arange(n, seq_len) + int(mm["position_ids"].max()) + 1
                                                       - n)[:, None].expand(-1, 3)], 0)
        kw = {"pixel_values": mm["pixel_values"], "grid_thw": mm["image_grid_thw"],
              "special_tokens": {"image_id": mm["image_token_id"]}}
    with torch.no_grad():
        m(tok, positions=pos, **kw)
    for h in hooks:
        h.remove()
    return caps


def apply_remat(block, name: str, save: tuple[str, ...] = ()) -> None:
    """Activation recompute as torchtitan's ``ActivationRematConfig(save_regions=save).apply`` (default: full)."""
    import torch_remat as remat

    block.configure_remat_regions(list(save), [])
    block.forward = remat.checkpoint(region_name=name, determinism_check="default",
                                     preserve_rng_state=False, saved_tensors_hooks=None)(block.forward)


def run(block, args, kwargs, dev, dtype, upstream, iters: int, compiled: bool = False, remat: str = "",
        remat_save: tuple[str, ...] = ()) -> dict:
    block = copy.deepcopy(block).to(device=dev, dtype=dtype)
    if remat:  # full activation recompute as in training: torch_remat inside the compiled region
        apply_remat(block, remat, remat_save)
    if compiled:  # after the device copy: deepcopy drops a compiled wrapper
        torch._dynamo.config.skip_fwd_side_effects_in_bwd_under_checkpoint = True  # as Qwen35TrnModel.parallelize
        block.compile(backend="neuron", dynamic=False)
    to = lambda x: x.to(device=dev, dtype=dtype if x.is_floating_point() else x.dtype) if torch.is_tensor(x) else x  # noqa: E731
    times, res = [], {}
    for it in range(iters + 1):
        block.zero_grad(set_to_none=True)
        a = [to(x).detach().requires_grad_(x.is_floating_point()) if torch.is_tensor(x) else x for x in args]
        k = {n: to(v) for n, v in kwargs.items()}
        t0 = time.time()
        out = block(*a, **k)
        out = out[0] if isinstance(out, tuple) else out
        out.backward(upstream.to(device=dev, dtype=out.dtype))
        if dev == "neuron":
            torch.neuron.synchronize()
        if it:  # the first iteration compiles / warms up
            times.append(time.time() - t0)
        if it == iters:
            res = {"out": out.detach().float().cpu(),
                   "in_grads": [x.grad.float().cpu() for x in a if torch.is_tensor(x) and x.grad is not None],
                   "param_grads": {n: p.grad.float().cpu() for n, p in block.named_parameters() if p.grad is not None}}
    res["ms"] = 1000 * statistics.median(times)
    del block, out, a
    release()
    return res


def release() -> None:
    """Free the previous configuration's device copy: compiled graphs hold module references."""
    import gc

    torch._dynamo.reset()
    gc.collect()
    if hasattr(torch, "neuron"):
        torch.neuron.empty_cache()


def rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a - b).norm() / b.norm().clamp_min(1e-30))


def main() -> None:
    from torchtitan_models.paths import ASSETS, OUTPUTS

    p = argparse.ArgumentParser()
    p.add_argument("--seq-len", type=int, default=4096)
    p.add_argument("--configs", default=",".join(CONFIGS))
    p.add_argument("--blocks", default=",".join(BLOCKS))
    p.add_argument("--iters", type=int, default=3)
    p.add_argument("--no-image", action="store_true")
    p.add_argument("--remat", action="store_true", help="wrap the block in full activation recompute (torch_remat, as training)")
    p.add_argument("--uniform", action="store_true", help="forced uniform routing (round-robin router)")
    p.add_argument("--remat-save", default="", help="comma-separated remat regions to save (block-relative globs)")
    p.add_argument("--capacity", type=float, default=0.0, help="expert capacity factor (0 = dropless, for numerics)")
    p.add_argument("--ckpt", default=os.path.join(ASSETS, "hf", "Qwen3.5-35B-A3B-Base"))
    p.add_argument("--out", default=os.path.join(OUTPUTS, "qwen35_battery"))
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    m = build(a.seq_len, a.ckpt, a.capacity or None, a.uniform)
    caps = capture(m, a.seq_len, not a.no_image, os.path.join(OUTPUTS, "fixtures", "qwen3_5"))
    mods = dict(m.named_modules())
    report = {}
    for name in a.blocks.split(","):
        args, kwargs = caps[name]
        torch.manual_seed(1)
        ref = None
        for cfg in ["cpu-fp32"] + [c for c in a.configs.split(",") if c != "cpu-fp32"]:
            dev, dtype, compiled = CONFIGS[cfg]
            block = mods[BLOCKS[name]]
            try:
                upstream = ref["upstream"] if ref else None
                if upstream is None:
                    with torch.no_grad():
                        o = block(*args, **kwargs)
                    o = o[0] if isinstance(o, tuple) else o
                    upstream = torch.randn(o.shape, generator=torch.Generator().manual_seed(2))
                r = run(block, args, kwargs, dev, dtype, upstream, a.iters if dev == "neuron" else 1, compiled,
                        BLOCKS[name] if a.remat else "", tuple(filter(None, a.remat_save.split(","))))
            except Exception as e:  # noqa: BLE001
                release()
                report.setdefault(name, {})[cfg] = {"error": f"{type(e).__name__}: {str(e)[:300]}"}
                print(f"[{name}] {cfg}: ERROR {type(e).__name__}: {str(e)[:200]}", flush=True)
                continue
            if cfg == "cpu-fp32":
                ref = {**r, "upstream": upstream}
                report.setdefault(name, {})[cfg] = {"ms": r["ms"]}
            else:
                pg = [rel(r["param_grads"][n], ref["param_grads"][n]) for n in ref["param_grads"]]
                entry = {"out": rel(r["out"], ref["out"]),
                         "in_grad": max([rel(x, y) for x, y in zip(r["in_grads"], ref["in_grads"])] or [0.0]),
                         "param_grad": max(pg or [0.0]), "ms": r["ms"]}
                report.setdefault(name, {})[cfg] = entry
            print(f"[{name}] {cfg}: {json.dumps(report[name][cfg])}", flush=True)
    with open(os.path.join(a.out, f"report_s{a.seq_len}{'_remat' if a.remat else ''}.json"), "w") as f:
        json.dump(report, f, indent=1)


if __name__ == "__main__":
    main()
