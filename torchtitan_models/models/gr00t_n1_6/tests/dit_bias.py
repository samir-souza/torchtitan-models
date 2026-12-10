"""Does the Neuron-compiled DiT bias GR00T N1.6's actions or gradients? (CPU vs Neuron eager vs compiled)

Isolates the action head: backbone features of one real LIBERO-10 batch (one sample per task) are computed
once on CPU in fp32 and fed to every configuration, so only the head differs. Per configuration (one
process each, one NeuronCore each), the trained checkpoint's head runs:

* ``sample``: the 4-step Euler sampler (``sample_actions``, aligned lengths as in training / eval) from
  ``--draws`` shared noise draws -> actions;
* ``velocity``: one head forward at ``--draws`` shared (t, x_t) per sample -> velocities;
* ``grad``: the flow-matching loss of one fixed (noise, t) draw, backward -> head parameter gradients.

Configurations: ``cpu-fp32`` (reference), ``cpu-bf16`` (bf16 floor), ``neuron-{eager,compiled}-{bf16,fp32}``; compiled = every DiT
transformer block ``torch.compile(backend="neuron")``, as ``compile_mode=head_blocks`` in training.

``analyze`` reports, vs ``cpu-fp32``, on the valid action region (16 steps x 7 dims): the paired bias
(mean over draws of the signed difference, its z-score; a bias is systematic if many cells exceed |z| > 3),
relative shifts of the per-cell action mean and std, gripper sign flips, and gradient cosine /
relative error / scale bias (projection of the error on the reference gradient).

    PYTHONPATH=. python -m torchtitan_models.models.gr00t_n1_6.tests.dit_bias all --ckpt <hf ckpt> [--cores 8]
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import subprocess
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from torchtitan_models._compat import ensure_torchtitan_importable  # noqa: E402

ensure_torchtitan_importable()

import torch  # noqa: E402

CONFIGS = {  # name: (device, dtype, compiled)
    "cpu-fp32": ("cpu", torch.float32, False),
    "cpu-bf16": ("cpu", torch.bfloat16, False),  # the bf16 noise floor
    "neuron-eager-bf16": ("neuron", torch.bfloat16, False),
    "neuron-compiled-bf16": ("neuron", torch.bfloat16, True),
    "neuron-eager-fp32": ("neuron", torch.float32, False),
    "neuron-compiled-fp32": ("neuron", torch.float32, True),
}
H, D = 16, 7  # valid action region (LIBERO: 16-step chunk, 7 dims)


def load_model(ckpt: str):
    from torchtitan_models.models.gr00t_n1_6.model import build_model_config, load_pretrained

    m = build_model_config("gr00t-n1.6-3b", compile_mode="none", backbone_dtype="float32").build().float()
    missing = load_pretrained(m, ckpt)
    assert not missing, missing
    return m.eval()


def prepare(out: str, ckpt: str, draws: int, batch: int) -> None:
    """Real batch, CPU fp32 backbone features, shared noise / t draws."""
    from torchtitan_models.models.gr00t_n1_6.tests.block_battery import real_batch

    torch.manual_seed(0)
    b = real_batch(batch)
    m = load_model(ckpt)
    with torch.no_grad():
        feats = m.backbone_features(b)
    g = torch.Generator().manual_seed(7)
    a = b["action"].float()
    inputs = {
        "feats": feats, "attention_mask": b["attention_mask"], "input_ids": b["input_ids"],
        "pixel_values_shape": tuple(b["pixel_values"].shape), "state": b["state"], "embodiment_id": b["embodiment_id"],
        "action": a, "action_mask": b["action_mask"], "languages": b["languages"],
        "sample_noise": torch.randn(draws, *a.shape, generator=g),
        "vel_noise": torch.randn(draws, *a.shape, generator=g),
        "vel_t": torch.rand(draws, a.shape[0], generator=g) * 0.999,
        "grad_noise": torch.randn(a.shape, generator=g), "grad_t": torch.rand(a.shape[0], generator=g) * 0.999,
    }
    torch.save(inputs, os.path.join(out, "inputs.pt"))
    print(f"prepared {batch} samples ({b['languages']}), {draws} draws", flush=True)


def run(out: str, ckpt: str, cfg: str) -> None:
    from torchtitan_models.models.gr00t_n1_7.model.action_head import vl_kv_index

    dev, dtype, compiled = CONFIGS[cfg]
    inp = torch.load(os.path.join(out, "inputs.pt"), weights_only=False)
    m = load_model(ckpt)
    ah = copy.deepcopy(m.action_head).to(device=dev, dtype=dtype).eval()
    del m
    ah.cfg.align_seq_lengths = True
    if compiled:
        for blk in ah.model.transformer_blocks:
            blk.compile(backend="neuron", dynamic=False)
    to = lambda x: x.to(dev)  # noqa: E731
    attn = to(inp["attention_mask"].bool())
    image = to(inp["input_ids"] == 151669)
    b = attn.shape[0]
    n_img = inp["pixel_values_shape"][0] // 4 // b
    vl_index = vl_kv_index(image, attn, n_img)
    feats = to(inp["feats"].to(dtype))
    emb = to(inp["embodiment_id"].long())
    state = to(inp["state"].to(dtype))
    t0 = time.time()
    res: dict = {}
    with torch.no_grad():
        vl = ah.encode_vl(feats, attn)
        sf = ah.encode_state(state, emb)
        acts, vels = [], []
        for k in range(inp["sample_noise"].shape[0]):
            acts.append(ah.sample_actions(vl, attn, image, sf, emb, to(inp["sample_noise"][k]), vl_index).float().cpu())
        for k in range(inp["vel_noise"].shape[0]):
            t = inp["vel_t"][k]
            x = (1 - t[:, None, None]) * inp["vel_noise"][k] + t[:, None, None] * inp["action"]
            td = to((t * 1000).long())
            vels.append(ah.velocity(vl, attn, image, sf, to(x.to(dtype)), td, emb, vl_index).float().cpu())
    res["actions"] = torch.stack(acts)
    res["velocities"] = torch.stack(vels)
    # one training-mode gradient (dropout off): flow-matching loss on a fixed draw
    for p in ah.parameters():
        p.requires_grad_(True)
    ah.zero_grad(set_to_none=True)
    t = inp["grad_t"]
    x = (1 - t[:, None, None]) * inp["grad_noise"] + t[:, None, None] * inp["action"]
    target = to(inp["action"] - inp["grad_noise"])
    v = ah(feats, attn, image, state, emb, to(x.to(dtype)), to((t * 1000).long()), None, vl_index)
    mask = to(inp["action_mask"])
    loss = (((v.float() - target) ** 2) * mask).sum() / mask.sum()
    loss.backward()
    if dev == "neuron":
        torch.neuron.synchronize()
    res["loss"] = float(loss)
    res["grads"] = {n: p.grad.detach().float().cpu() for n, p in ah.named_parameters() if p.grad is not None}
    res["seconds"] = time.time() - t0
    torch.save(res, os.path.join(out, f"{cfg}.pt"))
    print(f"{cfg}: done in {res['seconds']:.0f}s, loss {res['loss']:.6f}", flush=True)


def _bias_stats(x: torch.Tensor, ref: torch.Tensor) -> dict:
    """x, ref: [draws, B, H, D] paired draws -> bias statistics on the valid region."""
    d = (x - ref)[..., :H, :D].double()
    k = d.shape[0]
    bias = d.mean(0)
    se = d.std(0) / k**0.5
    z = bias / se.clamp_min(1e-12)
    scale = ref[..., :H, :D].double().std(0).mean()  # typical action spread across draws
    rx, rr = x[..., :H, :D].double(), ref[..., :H, :D].double()
    return {
        "rel_l2": float(d.norm() / ref[..., :H, :D].double().norm()),
        "bias_rel_to_spread": float(bias.abs().mean() / scale),
        "frac_cells_abs_z_gt3": float((z.abs() > 3).double().mean()),
        "mean_shift_rel_to_spread": float((rx.mean(0) - rr.mean(0)).abs().mean() / scale),
        "std_ratio": float((rx.std(0).mean() / rr.std(0).mean())),
        "per_dim_bias_rel": [float(bias[..., j].mean() / scale) for j in range(D)],
    }


def analyze(out: str) -> dict:
    ref = torch.load(os.path.join(out, "cpu-fp32.pt"), weights_only=False)
    report: dict = {}
    lines = ["| config | action rel L2 | action bias / spread | cells |z|>3 | mean shift / spread | std ratio | gripper flips | "
             "velocity rel L2 | velocity bias / spread | velocity cells |z|>3 | grad cos | grad rel err | grad scale bias | loss |",
             "|---|" + "---:|" * 14]
    for cfg in CONFIGS:
        f = os.path.join(out, f"{cfg}.pt")
        if cfg == "cpu-fp32" or not os.path.exists(f):
            continue
        r = torch.load(f, weights_only=False)
        a, v = _bias_stats(r["actions"], ref["actions"]), _bias_stats(r["velocities"], ref["velocities"])
        flips = float(((r["actions"][..., :H, 6] > 0) != (ref["actions"][..., :H, 6] > 0)).double().mean())
        g = torch.cat([r["grads"][n].flatten() for n in ref["grads"]]).double()
        gr = torch.cat([ref["grads"][n].flatten() for n in ref["grads"]]).double()
        cos = float(g @ gr / (g.norm() * gr.norm()))
        rel = float((g - gr).norm() / gr.norm())
        scale_bias = float((g - gr) @ gr / (gr @ gr))  # >0: gradients systematically larger along the reference
        report[cfg] = {"actions": a, "velocity": v, "gripper_flips": flips, "grad_cos": cos, "grad_rel_err": rel,
                       "grad_scale_bias": scale_bias, "loss": r["loss"], "loss_ref": ref["loss"]}
        lines.append(f"| {cfg} | {a['rel_l2']:.2e} | {a['bias_rel_to_spread']:.2e} | {a['frac_cells_abs_z_gt3']:.3f} | "
                     f"{a['mean_shift_rel_to_spread']:.2e} | {a['std_ratio']:.4f} | {flips:.4f} | {v['rel_l2']:.2e} | "
                     f"{v['bias_rel_to_spread']:.2e} | {v['frac_cells_abs_z_gt3']:.3f} | {cos:.6f} | {rel:.2e} | "
                     f"{scale_bias:+.2e} | {r['loss']:.6f} (ref {ref['loss']:.6f}) |")
    text = "\n".join(lines)
    open(os.path.join(out, "report.md"), "w").write(text + "\n")
    json.dump(report, open(os.path.join(out, "report.json"), "w"), indent=1)
    print(text)
    return report


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["prepare", "run", "analyze", "all"])
    p.add_argument("--ckpt", required=True)
    p.add_argument("--out", default=os.path.join(ROOT, "outputs", "dit_bias_n16"))
    p.add_argument("--config", default="")
    p.add_argument("--draws", type=int, default=32)
    p.add_argument("--batch", type=int, default=10)
    p.add_argument("--cores", type=int, default=8, help="first NeuronCore for the Neuron configurations")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.cmd == "prepare":
        prepare(a.out, a.ckpt, a.draws, a.batch)
    elif a.cmd == "run":
        run(a.out, a.ckpt, a.config)
    elif a.cmd == "analyze":
        analyze(a.out)
    else:
        prepare(a.out, a.ckpt, a.draws, a.batch)
        procs = []
        for i, cfg in enumerate(CONFIGS):
            env = {**os.environ, "PYTHONPATH": ROOT, "NEURON_RT_VISIBLE_CORES": str(a.cores + i),
                   "TORCH_DEVICE_BACKEND_AUTOLOAD": "0" if cfg.startswith("cpu") else "1", "OMP_NUM_THREADS": "16"}
            log = open(os.path.join(a.out, f"{cfg}.log"), "w")
            procs.append(subprocess.Popen([sys.executable, "-m", "torchtitan_models.models.gr00t_n1_6.tests.dit_bias", "run",
                                           "--ckpt", a.ckpt, "--out", a.out, "--config", cfg], env=env, stdout=log,
                                          stderr=subprocess.STDOUT))
        for pr in procs:
            pr.wait()
        analyze(a.out)


if __name__ == "__main__":
    main()
