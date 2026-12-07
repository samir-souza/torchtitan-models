"""π0.5 policy server for the shared LIBERO client (``torchtitan_models.models.gr00t_n1_7.eval``).

    PYTHONPATH=<repo> python -m torchtitan_models.models.pi05.eval.policy_server --ckpt <dir> --stats <norm_stats.json> \
        --gripper {unit_open,env} [--device neuron]

Request frames uint8 [N, 2, H, W, 3] (agent view, wrist), raw state, ``meta.langs``; response raw actions
[N, 10, 7] (quantile normalization undone, first 7 dims; openpi ``LiberoOutputs``). The gripper convention
of the training data is announced in the ping reply: ``unit_open`` for the GR00T LIBERO data (our
fine-tunes), ``env`` for openpi's LIBERO data (openpi's ``pi05_libero``). Run through
``torchtitan_models/models/pi05/scripts/eval_libero.sh``.
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import torch

from torchtitan_models.datasets.lerobot.embodiment import libero_embodiment
from torchtitan_models.models.gr00t_n1_7.eval.policy_server import serve
from torchtitan_models.models.pi05.data.collator import collate_samples
from torchtitan_models.models.pi05.data.processor import Pi05SampleProcessor, ProcessorConfig, load_norm_stats
from torchtitan_models.paths import ASSETS


class Pi05Policy:
    def __init__(self, ckpt: str, tokenizer: str, norm_stats: str, *, gripper: str, device: str = "neuron",
                 dtype: str = "bfloat16", batch: int = 20, seq_len: int | None = None, seed: int = 0,
                 num_steps: int = 10):
        from torchtitan_models.models.pi05.model import build_model_config, load_pretrained
        from torchtitan_models.models.pi05.recipes import asset_paths, prompt_seq_len

        self.emb = libero_embodiment()
        self.emb.action_horizon = 10
        self.proc = Pi05SampleProcessor(ProcessorConfig(), self.emb, load_norm_stats(norm_stats), tokenizer)
        self.proc.training = False
        self.seq_len = seq_len or prompt_seq_len(asset_paths()["data"], tokenizer)
        self.batch, self.num_steps = batch, num_steps
        self.ping_info = {"gripper": gripper, "model": "pi05"}
        self.device = torch.device(device)
        model = build_model_config("pi05", compile_mode="none", action_horizon=10).build()
        load_pretrained(model, ckpt)
        self.model = model.to(getattr(torch, dtype)).to(self.device).eval()
        torch.manual_seed(seed)

    @torch.no_grad()
    def act(self, frames: np.ndarray, state: np.ndarray, langs: list[str]) -> np.ndarray:
        n, out = len(langs), []
        dtype = self.model.action_in_proj.weight.dtype
        for s in range(0, n, self.batch):
            idx = list(range(s, min(n, s + self.batch)))
            rows = [self.proc(frames=frames[i], state=state[i], action=None, language=langs[i], rng=None) for i in idx]
            rows += [rows[-1]] * (self.batch - len(rows))
            b = collate_samples(rows, seq_len=self.seq_len)
            b["tokens"] = b["tokens"].to(torch.int32)
            b = {k: v.to(self.device, dtype=dtype if v.is_floating_point() else None) for k, v in b.items()}
            noise = torch.randn(self.batch, self.model.config.action_horizon, self.model.config.action_dim)
            a = self.model.sample_actions(b, noise=noise.to(self.device), num_steps=self.num_steps)
            out.append(self.proc.decode_action(a.float().cpu().numpy()[: len(idx)]))
        return np.concatenate(out).astype(np.float32)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True, help="π0.5 checkpoint dir (our HF export, or openpi / lerobot pi05_libero)")
    p.add_argument("--stats", required=True, help="openpi-format norm_stats.json of the model's training data")
    p.add_argument("--gripper", choices=("unit_open", "env"), required=True,
                   help="gripper convention of the training data (unit_open: GR00T LIBERO data; env: openpi's)")
    p.add_argument("--tokenizer", default=os.path.join(ASSETS, "hf", "paligemma_tokenizer", "paligemma_tokenizer.model"))
    p.add_argument("--device", default="neuron")
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--batch", type=int, default=20)
    p.add_argument("--port", type=int, default=5555)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    if a.device == "cpu":
        torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "32")))
    policy = Pi05Policy(a.ckpt, a.tokenizer, a.stats, gripper=a.gripper, device=a.device, dtype=a.dtype,
                        batch=a.batch, seed=a.seed)
    serve(policy, a.port)


if __name__ == "__main__":
    main()
