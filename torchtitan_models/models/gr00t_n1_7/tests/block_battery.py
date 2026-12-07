"""Per-block numerics battery: CPU vs Neuron eager vs Neuron compiled, forward + backward.

Every block is the model's own module (imported, never re-implemented) carrying the pretrained
GR00T N1.7 weights, and it is fed the exact inputs it receives in a real forward pass:

1. ``capture``: load the pretrained model on CPU (fp32) and run one real LIBERO-10 batch at the
   training shapes (fixed 152-token prompt, aligned head, as in ``recipes.gr00t_n1_7_libero10``).
   Forward pre-hooks record each listed block's ``(args, kwargs)``. A second capture with the model
   in bf16 records which inputs the bf16 model passes in bf16, so the bf16 configs reproduce the
   training dtypes (e.g. RoPE tables stay fp32).
2. ``run``: for every block, a deep copy of the pretrained submodule (eval mode, so dropout is off)
   runs forward + backward with a fixed upstream gradient under 6 configurations:
   ``cpu-fp32`` (reference), ``cpu-bf16`` (bf16 noise floor), ``neuron-eager-{fp32,bf16}`` and
   ``neuron-compiled-{fp32,bf16}`` (``torch.compile(backend="neuron", dynamic=False)``). Outputs,
   input gradients and parameter gradients are compared with ``cpu-fp32`` (relative L2).
   A separate ``dropout`` check runs ``nn.Dropout`` in train mode (eager + compiled): drop rate,
   1/(1-p) scaling, gradient masking, and a fresh mask on every call.
3. ``report``: consolidate ``results/*.json`` into ``report.md`` / ``summary.json``.

    PYTHONPATH=<repo> python -m torchtitan_models.models.gr00t_n1_7.tests.block_battery all [--workers 8] [--out outputs/block_battery]

Verdicts: fp32 configs PASS if every relative error <= 2e-3 (WARN <= 2e-2); bf16 configs PASS if
the error is <= 3x the CPU-bf16 error (floor 1e-3), WARN <= 10x; anything non-finite FAILs.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import subprocess
import sys
import time
import traceback

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from torchtitan_models._compat import ensure_torchtitan_importable  # noqa: E402

ensure_torchtitan_importable()

import torch  # noqa: E402
from torch.utils._pytree import tree_flatten, tree_map, tree_unflatten  # noqa: E402

# (name, module path in Gr00tN1d7Model, description). One instance per block type, plus first /
# last instances of the repeated stacks and the composite modules up to the whole model.
BLOCKS: list[tuple[str, str, str]] = [
    ("vit.patch_embed", "backbone.visual.patch_embed", "VisionPatchEmbed"),
    ("vit.block0.attn", "backbone.visual.blocks.0.attn", "VisionAttention (2D RoPE, SDPA over 256 patches)"),
    ("vit.block0.mlp", "backbone.visual.blocks.0.mlp", "VisionMLP"),
    ("vit.block0", "backbone.visual.blocks.0", "VisionBlock (first)"),
    ("vit.block23", "backbone.visual.blocks.23", "VisionBlock (last)"),
    ("vit.merger", "backbone.visual.merger", "VisionPatchMerger (final)"),
    ("vit.deepstack_merger0", "backbone.visual.deepstack_merger_list.0", "VisionPatchMerger (DeepStack, post-shuffle norm)"),
    ("vit", "backbone.visual", "Qwen3VLVisionModel (24 blocks + mergers)"),
    ("llm.layer0.attn", "backbone.language_model.layers.0.self_attn", "TextAttention (GQA, q/k norm, M-RoPE, causal+pad mask)"),
    ("llm.layer0.mlp", "backbone.language_model.layers.0.mlp", "TextMLP (SwiGLU)"),
    ("llm.layer0", "backbone.language_model.layers.0", "TextDecoderLayer (first)"),
    ("llm.layer15", "backbone.language_model.layers.15", "TextDecoderLayer (last)"),
    ("llm", "backbone.language_model", "Qwen3VLTextModel (16 layers + DeepStack)"),
    ("backbone", "backbone", "Qwen3VLBackbone (ViT + LLM)"),
    ("head.vlln", "action_head.vlln", "VL LayerNorm"),
    ("head.vlsa.block0", "action_head.vl_self_attention.transformer_blocks.0", "VL self-attention block (256 aligned, masked)"),
    ("head.vlsa", "action_head.vl_self_attention", "SelfAttentionTransformer (4 blocks)"),
    ("head.state_encoder", "action_head.state_encoder", "CategorySpecificMLP (state)"),
    ("head.state_encoder.layer1", "action_head.state_encoder.layer1", "CategorySpecificLinear"),
    ("head.action_encoder", "action_head.action_encoder", "MultiEmbodimentActionEncoder"),
    ("head.timestep_encoder", "action_head.model.timestep_encoder", "TimestepEncoder"),
    ("dit.block0.norm1", "action_head.model.transformer_blocks.0.norm1", "AdaLayerNorm"),
    ("dit.block0.attn1", "action_head.model.transformer_blocks.0.attn1", "Attention (cross, text keys, masked)"),
    ("dit.block1.attn1", "action_head.model.transformer_blocks.1.attn1", "Attention (self, 48 aligned, masked)"),
    ("dit.block2.attn1", "action_head.model.transformer_blocks.2.attn1", "Attention (cross, 128 image keys)"),
    ("dit.block0.ff", "action_head.model.transformer_blocks.0.ff", "FeedForward (GELU-tanh)"),
    ("dit.block0", "action_head.model.transformer_blocks.0", "BasicTransformerBlock (cross, text)"),
    ("dit.block1", "action_head.model.transformer_blocks.1", "BasicTransformerBlock (self)"),
    ("dit.block2", "action_head.model.transformer_blocks.2", "BasicTransformerBlock (cross, image)"),
    ("dit.block31", "action_head.model.transformer_blocks.31", "BasicTransformerBlock (last, self)"),
    ("dit", "action_head.model", "DiT (32 blocks + output proj)"),
    ("head.action_decoder", "action_head.action_decoder", "CategorySpecificMLP (action decoder)"),
    ("head", "action_head", "Gr00tActionHead (whole head)"),
    ("model", "", "Gr00tN1d7Model.forward (velocity)"),
]
BLOCK_PATHS = {n: p for n, p, _ in BLOCKS}
CONFIGS = [  # (name, device, dtype, compiled)
    ("cpu-fp32", "cpu", torch.float32, False),
    ("cpu-bf16", "cpu", torch.bfloat16, False),
    ("neuron-eager-fp32", "neuron", torch.float32, False),
    ("neuron-eager-bf16", "neuron", torch.bfloat16, False),
    ("neuron-compiled-fp32", "neuron", torch.float32, True),
    ("neuron-compiled-bf16", "neuron", torch.bfloat16, True),
]
FP32_PASS, FP32_WARN = 2e-3, 2e-2
BF16_PASS_X, BF16_WARN_X, BF16_FLOOR = 3.0, 10.0, 1e-3


def _assets():
    from torchtitan_models.models.gr00t_n1_7.recipes import asset_paths

    return asset_paths()


def load_model(dtype=torch.float32):
    from torchtitan_models.models.gr00t_n1_7.model import build_model_config, load_pretrained

    m = build_model_config("gr00t-n1.7-3b").build().float()
    load_pretrained(m, _assets()["ckpt"])
    return m.to(dtype).eval()


def real_batch(batch_size: int, seed: int = 0) -> dict:
    """A real LIBERO-10 batch exactly as the training collator builds it (eval transforms)."""
    import numpy as np

    from torchtitan_models.models.gr00t_n1_7.data.collator import collate_samples
    from torchtitan_models.datasets.lerobot.embodiment import libero_embodiment
    from torchtitan_models.datasets.lerobot.dataset import LeRobotDataset
    from torchtitan_models.models.gr00t_n1_7.data.processor import Gr00tSampleProcessor, ProcessorConfig
    from torchtitan_models.models.gr00t_n1_7.recipes import prompt_seq_len

    p = _assets()
    emb = libero_embodiment()
    ds = LeRobotDataset(p["data"], emb, max_episodes=None)
    stats = Gr00tSampleProcessor.load_statistics(os.path.join(p["data"], "meta", "gr00t_statistics.json"))
    proc = Gr00tSampleProcessor(ProcessorConfig(), emb, stats, p["tokenizer"])
    proc.training = False
    rng = np.random.default_rng(seed)
    idx = rng.choice(ds.num_steps, size=batch_size, replace=False)
    rows = [proc(**{k: ds[int(i)][k] for k in ("frames", "state", "action", "language")}, rng=None) for i in idx]
    b = collate_samples(rows, seq_len=prompt_seq_len(p["data"], p["tokenizer"]), pad_token_id=proc.pad_id,
                        image_token_id=151655)
    for k in ("input_ids", "position_ids", "image_token_index", "embodiment_id"):
        b[k] = b[k].to(torch.int32)  # Gr00tCollator.index_dtype
    return b


def _model_inputs(batch: dict, dtype, seed: int = 0):
    from torchtitan_models.models.gr00t_n1_7.model.model import MODEL_INPUT_KEYS

    g = torch.Generator().manual_seed(seed)
    act = batch["action"].float()
    noise = torch.randn(act.shape, generator=g)
    t = (1 - torch.distributions.Beta(1.5, 1.0).sample((act.shape[0],))) * 0.999
    noisy = ((1 - t[:, None, None]) * noise + t[:, None, None] * act).to(dtype)
    kw = {k: batch[k] for k in MODEL_INPUT_KEYS}
    kw["pixel_values"] = kw["pixel_values"].to(dtype)
    kw["state"] = kw["state"].to(dtype)
    return noisy, {"t_discretized": (t * 1000).long().to(torch.int32), "state_dropout": None, **kw}


def _record(model, batch: dict, dtype) -> dict:
    caps: dict[str, tuple] = {}
    hooks = []
    for name, path in BLOCK_PATHS.items():
        mod = model.get_submodule(path) if path else model

        def hook(mod_, args, kwargs, name=name):
            if name not in caps:
                caps[name] = tree_map(lambda x: x.detach().clone() if isinstance(x, torch.Tensor) else x, (args, kwargs))

        hooks.append(mod.register_forward_pre_hook(hook, with_kwargs=True))
    noisy, kw = _model_inputs(batch, dtype)
    with torch.no_grad():
        model(noisy, **kw)
    for h in hooks:
        h.remove()
    missing = set(BLOCK_PATHS) - set(caps)
    if missing:
        raise RuntimeError(f"blocks never called: {sorted(missing)}")
    return caps


def capture(out: str, batch_size: int) -> None:
    os.makedirs(out, exist_ok=True)
    torch.manual_seed(0)
    batch = real_batch(batch_size)
    model = load_model(torch.float32)
    caps32 = _record(model, batch, torch.float32)
    caps16 = _record(model.to(torch.bfloat16), batch, torch.bfloat16)
    bf16_mask = {n: tree_map(lambda x: isinstance(x, torch.Tensor) and x.dtype == torch.bfloat16, caps16[n]) for n in caps32}
    torch.save({"inputs": caps32, "bf16_mask": bf16_mask, "batch_size": batch_size,
                "seq_len": int(batch["input_ids"].shape[1])}, os.path.join(out, "captures.pt"))
    print(f"captured {len(caps32)} blocks (batch {batch_size}, seq_len {batch['input_ids'].shape[1]}) -> {out}/captures.pt")


# ---------------------------------------------------------------------------------- running
def _upstream_grads(outs: list[torch.Tensor], seed: int) -> list[torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    return [torch.randn(o.shape, generator=g, dtype=torch.float32) for o in outs]


def run_config(module, inputs, bf16_mask, device: str, dtype, compiled: bool) -> dict:
    m = copy.deepcopy(module).to(device=device, dtype=dtype).eval()
    for p in m.parameters():
        p.requires_grad_(True)
    leaves, spec = tree_flatten(inputs)
    mask_leaves, _ = tree_flatten(bf16_mask)
    dev_leaves, grad_leaves = [], []
    for x, is16 in zip(leaves, mask_leaves):
        if isinstance(x, torch.Tensor):
            x = x.detach().clone()  # a fresh leaf per config (never mutate the captured inputs)
            if x.is_floating_point():
                x = x.to(dtype if (dtype == torch.float32 or is16) else torch.float32).to(device).requires_grad_(True)
                grad_leaves.append(x)
            else:
                x = x.to(device)
        dev_leaves.append(x)
    args, kwargs = tree_unflatten(dev_leaves, spec)
    fn = torch.compile(m, backend="neuron", dynamic=False) if compiled else m
    t0 = time.time()
    out = fn(*args, **kwargs)
    outs = [o for o in tree_flatten(out)[0] if isinstance(o, torch.Tensor) and o.is_floating_point()]
    gouts = [g.to(device=device, dtype=o.dtype) for g, o in zip(_upstream_grads(outs, 1234), outs)]
    torch.autograd.backward(outs, gouts)
    if device == "neuron":
        torch.neuron.synchronize()
    res = {
        "outputs": [o.detach().float().cpu() for o in outs],
        "input_grads": [x.grad.detach().float().cpu() if x.grad is not None else None for x in grad_leaves],
        "param_grads": {n: p.grad.detach().float().cpu() for n, p in m.named_parameters() if p.grad is not None},
        "seconds": time.time() - t0,
    }
    del m, fn
    return res


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    if not torch.isfinite(a).all():
        return float("inf")
    d = (a.double() - b.double()).norm()
    n = b.double().norm()
    return float(d / n) if n > 0 else float(d)


def compare(r: dict, ref: dict) -> dict:
    out = max((_rel(a, b) for a, b in zip(r["outputs"], ref["outputs"])), default=0.0)
    ig = [_rel(a, b) for a, b in zip(r["input_grads"], ref["input_grads"]) if a is not None and b is not None]
    # Parameters whose exact gradient is ~0 (e.g. the key bias under softmax) would make a plain relative
    # error meaningless: measure every parameter against max(|ref|, 1e-3 * largest param-grad norm).
    rp = ref["param_grads"]
    scale = max((g.double().norm().item() for g in rp.values()), default=0.0)
    pg = {}
    for n, g in r["param_grads"].items():
        if n not in rp:
            continue
        if not torch.isfinite(g).all():
            pg[n] = float("inf")
            continue
        den = max(rp[n].double().norm().item(), 1e-3 * scale, 1e-30)
        pg[n] = float((g.double() - rp[n].double()).norm().item() / den)
    worst = max(pg, key=pg.get) if pg else None
    common = [n for n in r["param_grads"] if n in rp]
    glob = _rel(torch.cat([r["param_grads"][n].flatten() for n in common]), torch.cat([rp[n].flatten() for n in common])) if common else 0.0
    return {"output": out, "input_grad": max(ig, default=0.0), "param_grad": max(pg.values(), default=0.0),
            "param_grad_global": glob, "worst_param": worst, "n_input_grads": len(ig), "n_param_grads": len(pg), "seconds": round(r["seconds"], 2)}


def verdict(cfg: str, m: dict, cpu16: dict | None) -> str:
    errs = [m["output"], m["input_grad"], m["param_grad"]]
    if any(not math.isfinite(e) for e in errs):
        return "FAIL"
    if cfg.endswith("fp32"):
        e = max(errs)
        return "PASS" if e <= FP32_PASS else "WARN" if e <= FP32_WARN else "FAIL"
    ratios = [e / max(f, BF16_FLOOR) for e, f in zip(errs, [cpu16["output"], cpu16["input_grad"], cpu16["param_grad"]])]
    r = max(ratios)
    return "PASS" if r <= BF16_PASS_X else "WARN" if r <= BF16_WARN_X else "FAIL"


def run_block(name: str, model, caps: dict, configs=CONFIGS) -> dict:
    path = BLOCK_PATHS[name]
    module = model.get_submodule(path) if path else model
    inputs, mask = caps["inputs"][name], caps["bf16_mask"][name]
    results: dict[str, dict] = {}
    ref = None
    for cfg, dev, dt, comp in configs:
        try:
            r = run_config(module, inputs, mask, dev, dt, comp)
            if cfg == "cpu-fp32":
                ref = r
                results[cfg] = {"seconds": round(r["seconds"], 2), "n_param_grads": len(r["param_grads"]),
                                "output_shapes": [list(o.shape) for o in r["outputs"]]}
                continue
            results[cfg] = compare(r, ref)
        except Exception as e:  # keep the battery going; a crash is a FAIL
            results[cfg] = {"error": f"{type(e).__name__}: {str(e)[:400]}", "trace": traceback.format_exc()[-1500:]}
    for cfg in results:
        if cfg == "cpu-fp32":
            results[cfg]["verdict"] = "REF"
        elif "error" in results[cfg]:
            results[cfg]["verdict"] = "FAIL"
        else:
            results[cfg]["verdict"] = verdict(cfg, results[cfg], results.get("cpu-bf16"))
    return results


def dropout_check(device: str, compiled: bool, p: float = 0.2, n: int = 1 << 20) -> dict:
    """nn.Dropout(p) in train mode: drop rate, scaling, gradient masking, fresh mask per call."""
    drop = torch.nn.Dropout(p).train()
    fn = torch.compile(drop, backend="neuron", dynamic=False) if compiled else drop
    x = torch.full((n,), 2.0, device=device, requires_grad=True)
    y1 = fn(x)
    y1.backward(torch.ones_like(y1))
    y2 = fn(x.detach())
    y1c, y2c, gc = y1.detach().cpu(), y2.detach().cpu(), x.grad.cpu()
    kept = y1c != 0
    rate = 1 - kept.float().mean().item()
    scale_err = (y1c[kept] - 2.0 / (1 - p)).abs().max().item() if kept.any() else float("inf")
    grad_ok = bool(((gc != 0) == kept).all())
    same_mask = ((y1c != 0) == (y2c != 0)).float().mean().item()
    tol = 4 * math.sqrt(p * (1 - p) / n)
    ok = abs(rate - p) < tol and scale_err < 1e-3 and grad_ok and same_mask < 0.9
    return {"drop_rate": round(rate, 5), "expected": p, "scale_max_err": scale_err, "grad_matches_mask": grad_ok,
            "mask_agreement_between_calls": round(same_mask, 4), "verdict": "PASS" if ok else "FAIL"}


def run_worker(out: str, names: list[str]) -> None:
    os.makedirs(os.path.join(out, "results"), exist_ok=True)
    caps = torch.load(os.path.join(out, "captures.pt"), weights_only=False)
    model = load_model(torch.float32)
    for name in names:
        t0 = time.time()
        if name == "dropout":
            res = {}
            for dev, comp, cfg in (("cpu", False, "cpu"), ("neuron", False, "neuron-eager"), ("neuron", True, "neuron-compiled")):
                try:
                    res[cfg] = dropout_check(dev, comp)
                except Exception as e:
                    res[cfg] = {"error": f"{type(e).__name__}: {str(e)[:300]}", "verdict": "FAIL"}
        else:
            res = run_block(name, model, caps)
        with open(os.path.join(out, "results", f"{name}.json"), "w") as f:
            json.dump(res, f, indent=1, default=str)
        print(f"[{os.environ.get('NEURON_RT_VISIBLE_CORES', '?')}] {name}: "
              + " ".join(f"{c}={v.get('verdict')}" for c, v in res.items()) + f" ({time.time() - t0:.0f}s)", flush=True)


# ---------------------------------------------------------------------------------- report
def report(out: str) -> dict:
    summary = {}
    names = [n for n, _, _ in BLOCKS] + ["dropout"]
    desc = {n: d for n, _, d in BLOCKS} | {"dropout": "nn.Dropout(0.2), train mode"}
    for n in names:
        f = os.path.join(out, "results", f"{n}.json")
        if os.path.exists(f):
            summary[n] = json.load(open(f))
    cfgs = [c for c, *_ in CONFIGS if c != "cpu-fp32"]
    lines = ["# Per-block numerics battery (vs CPU fp32)", "",
             "Each cell is `max(rel. L2 of outputs, input grads, param grads)` and the verdict. "
             f"fp32: PASS <= {FP32_PASS:g}, WARN <= {FP32_WARN:g}. bf16: PASS <= {BF16_PASS_X:g}x the CPU-bf16 error "
             f"(floor {BF16_FLOOR:g}), WARN <= {BF16_WARN_X:g}x.", "",
             "| block | module | " + " | ".join(cfgs) + " |", "|---|---|" + "---:|" * len(cfgs)]
    counts: dict[str, int] = {}
    for n in names:
        r = summary.get(n)
        if r is None:
            continue
        if n == "dropout":
            cells = [f"{r[c]['verdict']} (rate {r[c].get('drop_rate')}, same-mask {r[c].get('mask_agreement_between_calls')})"
                     if c in r else "" for c in ("cpu", "neuron-eager", "neuron-compiled")]
            lines.append(f"| dropout | {desc[n]} | cpu: {cells[0]} | | eager: {cells[1]} | | compiled: {cells[2]} |")
            for c in ("neuron-eager", "neuron-compiled"):
                counts[r.get(c, {}).get("verdict", "MISSING")] = counts.get(r.get(c, {}).get("verdict", "MISSING"), 0) + 1
            continue
        cells = []
        for c in cfgs:
            v = r.get(c, {})
            if "error" in v:
                cells.append(f"**FAIL** (error: {v['error'][:60]})")
            elif v:
                e = max(v["output"], v["input_grad"], v["param_grad"])
                mark = {"PASS": "PASS", "WARN": "WARN", "FAIL": "**FAIL**"}[v["verdict"]]
                cells.append(f"{e:.1e} {mark}")
            else:
                cells.append("—")
            if c.startswith("neuron"):
                counts[v.get("verdict", "MISSING")] = counts.get(v.get("verdict", "MISSING"), 0) + 1
        lines.append(f"| {n} | {desc[n]} | " + " | ".join(cells) + " |")
    lines += ["", "## Detail (output / input-grad / param-grad rel. error; worst parameter)", ""]
    for n in names:
        r = summary.get(n)
        if r is None or n == "dropout":
            continue
        lines.append(f"- **{n}** ({desc[n]})")
        for c in cfgs:
            v = r.get(c, {})
            if "error" in v:
                lines.append(f"  - {c}: ERROR {v['error']}")
            elif v:
                lines.append(f"  - {c}: out {v['output']:.2e}, d_in {v['input_grad']:.2e}, d_param {v['param_grad']:.2e} "
                             f"(worst `{v['worst_param']}`), {v['seconds']}s → {v['verdict']}")
    lines += ["", f"Neuron verdict counts: {counts}"]
    open(os.path.join(out, "report.md"), "w").write("\n".join(lines) + "\n")
    json.dump({"counts": counts, "results": summary}, open(os.path.join(out, "summary.json"), "w"), indent=1, default=str)
    print("\n".join(lines[:len(names) + 8]))
    return counts


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["capture", "run", "report", "all"])
    p.add_argument("--out", default=os.path.join(ROOT, "outputs", "block_battery"))
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--blocks", default="", help="comma-separated block names (run)")
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    if a.cmd == "capture":
        capture(a.out, a.batch)
    elif a.cmd == "run":
        run_worker(a.out, [b for b in a.blocks.split(",") if b])
    elif a.cmd == "report":
        report(a.out)
    else:
        capture(a.out, a.batch)
        names = [n for n, _, _ in BLOCKS] + ["dropout"]
        # heavy composite blocks first, spread round-robin over the workers (one NeuronCore each)
        heavy = ["model", "backbone", "head", "llm", "vit", "dit", "head.vlsa"]
        order = heavy + [n for n in names if n not in heavy]
        groups = [order[i:: a.workers] for i in range(a.workers)]
        env = {**os.environ, "PYTHONPATH": ROOT, "TORCH_DEVICE_BACKEND_AUTOLOAD": "1"}
        procs = []
        for i, g in enumerate(groups):
            log = open(os.path.join(a.out, f"worker{i}.log"), "w")
            procs.append(subprocess.Popen([sys.executable, "-m", "torchtitan_models.models.gr00t_n1_7.tests.block_battery", "run", "--out", a.out,
                                           "--blocks", ",".join(g)], env={**env, "NEURON_RT_VISIBLE_CORES": str(i)},
                                          stdout=log, stderr=subprocess.STDOUT))
        for pr in procs:
            pr.wait()
        report(a.out)


if __name__ == "__main__":
    main()
