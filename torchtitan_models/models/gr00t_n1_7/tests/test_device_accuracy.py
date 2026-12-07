"""Numerical accuracy of the GR00T forward/backward on an accelerator vs. CPU fp32.

    PYTHONPATH=<repo> python -m torchtitan_models.models.gr00t_n1_7.tests.test_device_accuracy [--batch 2] [--layers N]

Same pretrained weights, same LIBERO batch (eval transforms), same noise / flow time.
Configurations (each compared with CPU fp32):
  cpu-bf16              precision-only baseline (what bf16 alone costs)
  neuron-fp32-eager     device / kernel error at full precision
  neuron-bf16-eager     training precision
  neuron-bf16-compiled  training precision with the default ``backbone`` compile region
Dropout is disabled (eval mode) so runs are deterministic; gradients are taken for a few
action-head parameters (the backbone is frozen, as in the fine-tune recipe).

``--layers N`` builds a reduced model (N vision blocks, N LLM layers, N DiT and
VL-self-attention blocks) with the corresponding pretrained weights, for hosts where the
full model is too slow on CPU.
"""

from __future__ import annotations

import argparse
import copy
import json
import os

from torchtitan_models.paths import REPO_ROOT
import sys
import time

import numpy as np
import pytest
import torch

from torchtitan_models.models.gr00t_n1_7.data.collator import collate_samples
from torchtitan_models.datasets.lerobot.embodiment import libero_embodiment
from torchtitan_models.datasets.lerobot.dataset import LeRobotDataset
from torchtitan_models.models.gr00t_n1_7.data.processor import Gr00tSampleProcessor, ProcessorConfig
from torchtitan_models.models.gr00t_n1_7.model import build_model_config, load_pretrained

ROOT = REPO_ROOT
GRAD_PARAMS = (
    "action_head.state_encoder.layer1.W",
    "action_head.vl_self_attention.transformer_blocks.0.attn1.to_q.weight",
    "action_head.model.transformer_blocks.0.attn1.to_k.weight",
    "action_head.model.transformer_blocks.{last}.ff.net.2.weight",
    "action_head.action_decoder.layer2.W",
)


def build_batch(proc, ds, n: int) -> dict:
    rng = np.random.default_rng(0)
    idx = rng.choice(ds.num_steps, size=n, replace=False)
    rows = [proc(**{k: ds[int(i)][k] for k in ("frames", "state", "action", "language")}, rng=None) for i in idx]
    seq_len = max(len(r["input_ids"]) for r in rows)
    b = collate_samples(rows, seq_len=seq_len, pad_token_id=proc.pad_id, image_token_id=151655)
    for k in ("input_ids", "position_ids", "image_token_index", "embodiment_id"):
        b[k] = b[k].to(torch.int32)  # as in training (Gr00tCollator.index_dtype)
    return b


def run(model, batch, noise, t, device, dtype, compile_backbone=False) -> dict:
    m = copy.deepcopy(model).to(device=device, dtype=dtype).eval()
    for n_, p in m.named_parameters():
        p.requires_grad_(n_.startswith("action_head."))
    if compile_backbone:
        m.backbone.compile(backend="neuron", dynamic=False)
    b = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
    b["pixel_values"] = b["pixel_values"].to(dtype)
    b["state"] = b["state"].to(dtype)
    act, mask = b["action"].float(), b["action_mask"].float()
    nz, tt = noise.to(device), t.to(device)
    noisy = (1 - tt[:, None, None]) * nz + tt[:, None, None] * act
    target = act - nz
    t0 = time.time()
    feats = m.backbone_features(b)
    pred = m.action_head(feats, b["attention_mask"], m.image_mask(b), b["state"], b["embodiment_id"],
                         noisy.to(dtype), (tt * 1000).long().to(torch.int32), None)
    loss = (((pred.float() - target) ** 2) * mask).sum() / mask.sum()
    loss.backward()
    params = dict(m.named_parameters())
    last = len(m.action_head.model.transformer_blocks) - 1
    out = {
        "feats": feats.detach().float().cpu(),
        "vl": m.action_head.encode_vl(feats.detach().to(m.action_head.compute_dtype), b["attention_mask"]).detach().float().cpu(),
        "pred": pred.detach().float().cpu(),
        "loss": loss.detach().float().cpu(),
        "grads": {k: params[k.format(last=last)].grad.detach().float().cpu() for k in GRAD_PARAMS},
        "seconds": time.time() - t0,
    }
    del m
    return out


def rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.double() - b.double()).norm() / b.double().norm().clamp_min(1e-30))


def compare(name: str, r: dict, ref: dict, valid: torch.Tensor) -> dict:
    res = {
        "backbone_feats": rel_l2(r["feats"][valid], ref["feats"][valid]),
        "vl_embeds(after vlln+VL-SA)": rel_l2(r["vl"], ref["vl"]),
        "velocity_pred": rel_l2(r["pred"], ref["pred"]),
        "loss": abs(float(r["loss"]) - float(ref["loss"])) / abs(float(ref["loss"])),
    }
    for k in GRAD_PARAMS:
        short = k.replace("action_head.", "").replace("transformer_blocks.", "blk").replace("{last}", "last")
        res[f"grad:{short}"] = rel_l2(r["grads"][k], ref["grads"][k])
    return res


def measure(*, ckpt: str, tokenizer: str, data: str, batch_size: int = 2, layers: int = 0,
            device: str = "neuron", skip: tuple[str, ...] = (), verbose: bool = True) -> tuple[float, dict]:
    """Run every configuration and return (cpu-fp32 loss, {config: metrics})."""
    torch.manual_seed(0)
    emb = libero_embodiment()
    ds = LeRobotDataset(data, emb, max_episodes=40)
    stats = Gr00tSampleProcessor.load_statistics(os.path.join(data, "meta", "gr00t_statistics.json"))
    proc = Gr00tSampleProcessor(ProcessorConfig(), emb, stats, tokenizer)
    proc.training = False
    batch = build_batch(proc, ds, batch_size)
    model = build_model_config("gr00t-n1.7-3b", layers=layers or None).build().float()
    load_pretrained(model, ckpt)  # through Gr00tStateDictAdapter
    g = torch.Generator().manual_seed(1234)
    noise = torch.randn(batch["action"].shape, generator=g)
    t = (1 - torch.distributions.Beta(1.5, 1.0).sample((batch_size,))) * 0.999
    valid = batch["attention_mask"]
    configs = [
        ("cpu-bf16", "cpu", torch.bfloat16, False),
        ("neuron-fp32-eager", device, torch.float32, False),
        ("neuron-bf16-eager", device, torch.bfloat16, False),
        ("neuron-bf16-compiled", device, torch.bfloat16, True),
    ]
    log = print if verbose else (lambda *a, **k: None)
    log(f"model: {'full' if not layers else f'{layers}-layer'}, batch {batch_size}, seq_len {valid.shape[1]}", flush=True)
    ref = run(model, batch, noise, t, "cpu", torch.float32)
    log(f"cpu-fp32 reference: loss={float(ref['loss']):.6f} ({ref['seconds']:.1f}s)", flush=True)
    results = {}
    for name, dev, dt, comp in configs:
        if name in skip:
            continue
        r = run(model, batch, noise, t, dev, dt, comp)
        results[name] = compare(name, r, ref, valid)
        results[name]["loss_value"] = float(r["loss"])
        results[name]["seconds"] = round(r["seconds"], 1)
        log(f"{name}: loss={float(r['loss']):.6f} ({r['seconds']:.1f}s)", flush=True)
    return float(ref["loss"]), results


@pytest.mark.neuron
def test_neuron_matches_cpu_2layer(ckpt_dir, tokenizer_dir, data_dir):
    """Neuron fp32 ~= CPU fp32; Neuron bf16 (eager and compiled) within 3x of the CPU-bf16 error."""
    _, r = measure(ckpt=ckpt_dir, tokenizer=tokenizer_dir, data=data_dir, layers=2, verbose=False)
    for k in ("backbone_feats", "velocity_pred", "loss"):
        assert r["neuron-fp32-eager"][k] < 2e-3, (k, r["neuron-fp32-eager"][k])
        for name in ("neuron-bf16-eager", "neuron-bf16-compiled"):
            assert r[name][k] <= 3 * max(r["cpu-bf16"][k], 1e-4), (name, k, r[name][k], r["cpu-bf16"][k])


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default=os.path.join(ROOT, "assets/hf/GR00T-N1.7-3B"))
    p.add_argument("--tokenizer", default=os.path.join(ROOT, "assets/hf/Qwen3-VL-2B-Instruct"))
    p.add_argument("--data", default=os.path.join(ROOT, "assets/data/libero_10_no_noops_1.0.0_lerobot"))
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--layers", type=int, default=0, help="0 = full model")
    p.add_argument("--device", default="neuron")
    p.add_argument("--skip", nargs="*", default=[], help="config names to skip")
    a = p.parse_args()
    ref_loss, results = measure(ckpt=a.ckpt, tokenizer=a.tokenizer, data=a.data, batch_size=a.batch,
                                layers=a.layers, device=a.device, skip=tuple(a.skip))
    keys = [k for k in next(iter(results.values())) if k not in ("loss_value", "seconds")]
    print("\nrelative error vs cpu-fp32 (rel. L2 for tensors, rel. abs for loss)")
    print(f"{'metric':52s}" + "".join(f"{n:>22s}" for n in results))
    for k in keys:
        print(f"{k:52s}" + "".join(f"{results[n][k]:22.3e}" for n in results))
    out = os.path.join(ROOT, "outputs", f"device_accuracy_{'full' if not a.layers else f'L{a.layers}'}.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump({"reference_loss": ref_loss, "results": results}, open(out, "w"), indent=2)
    print(f"\nsaved {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
