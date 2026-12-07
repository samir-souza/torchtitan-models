"""Held-out flow-matching loss and action error of a GR00T checkpoint on LeRobot data (CPU/any device).

    PYTHONPATH=. TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m torchtitan_models.models.gr00t_n1_7.scripts.eval_loss \
        --ckpt assets/hf/GR00T-N1.7-3B --data assets/data/libero_10_no_noops_1.0.0_lerobot \
        --episodes 300-379 --samples 32

Uses fixed noise / flow times (same for every checkpoint) and the eval image transform.
Reports: masked flow-matching MSE, and MSE of the 4-step sampled action chunk vs. ground truth
(normalized space). Accepts GR00T HF folders or exported torchtitan checkpoints.
"""

from __future__ import annotations

import argparse
import json
import os

from torchtitan_models.paths import REPO_ROOT

import numpy as np
import torch

from torchtitan_models.models.gr00t_n1_7.data.collator import collate_samples
from torchtitan_models.datasets.lerobot.embodiment import libero_embodiment
from torchtitan_models.datasets.lerobot.dataset import LeRobotDataset
from torchtitan_models.models.gr00t_n1_7.data.processor import Gr00tSampleProcessor, ProcessorConfig
from torchtitan_models.models.gr00t_n1_7.model import build_model_config, load_pretrained

REPO = REPO_ROOT


def parse_range(s: str) -> list[int]:
    a, b = s.split("-")
    return list(range(int(a), int(b)))


@torch.no_grad()
def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", nargs="+", required=True)
    p.add_argument("--data", default=os.path.join(REPO, "assets/data/libero_10_no_noops_1.0.0_lerobot"))
    p.add_argument("--tokenizer", default=os.path.join(REPO, "assets/hf/Qwen3-VL-2B-Instruct"))
    p.add_argument("--stats", default=None, help="statistics json (default <data>/meta/gr00t_statistics.json)")
    p.add_argument("--episodes", default="300-379")
    p.add_argument("--samples", type=int, default=32)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--dtype", default="float32")
    a = p.parse_args()
    torch.set_num_threads(min(32, os.cpu_count() or 1))
    emb = libero_embodiment()
    ds = LeRobotDataset(a.data, emb, episodes=parse_range(a.episodes))
    stats = Gr00tSampleProcessor.load_statistics(a.stats or os.path.join(a.data, "meta", "gr00t_statistics.json"))
    rng = np.random.default_rng(0)
    idx = rng.choice(ds.num_steps, size=a.samples, replace=False)
    results = {}
    for ckpt in a.ckpt:
        proc = Gr00tSampleProcessor(ProcessorConfig(), emb, stats, a.tokenizer)
        proc.training = False
        rows = [proc(**{k: ds[int(i)][k] for k in ("frames", "state", "action", "language")}, rng=None) for i in idx]
        seq_len = max(len(r["input_ids"]) for r in rows)
        model = build_model_config("gr00t-n1.7-3b").build().to(getattr(torch, a.dtype)).eval()
        load_pretrained(model, ckpt)
        g = torch.Generator().manual_seed(1234)
        fm, act_err, n_valid = 0.0, 0.0, 0.0
        for s in range(0, len(rows), a.batch):
            b = collate_samples(rows[s : s + a.batch], seq_len=seq_len, pad_token_id=proc.pad_id,
                                image_token_id=151655)
            act, mask = b["action"], b["action_mask"]
            n = act.shape[0]
            noise = torch.randn(act.shape, generator=g)
            t = (1 - torch.distributions.Beta(1.5, 1.0).sample((n,))) * 0.999
            noisy = (1 - t[:, None, None]) * noise + t[:, None, None] * act
            pred = model.predict_velocity(b, noisy, (t * 1000).long())
            fm += float((((pred.float() - (act - noise)) ** 2) * mask).sum())
            init = torch.randn(act.shape, generator=g)
            sampled = model.get_action(b, noise=init)
            act_err += float((((sampled.float() - act) ** 2) * mask).sum())
            n_valid += float(mask.sum())
        results[ckpt] = {"flow_matching_mse": fm / n_valid, "sampled_action_mse": act_err / n_valid}
        print(json.dumps({os.path.basename(ckpt.rstrip('/')): results[ckpt]}), flush=True)
        del model


if __name__ == "__main__":
    main()
