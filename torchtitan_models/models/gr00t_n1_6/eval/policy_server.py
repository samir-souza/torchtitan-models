"""GR00T N1.6 policy server: batched action inference for the LIBERO simulator clients.

    PYTHONPATH=<repo> python -m torchtitan_models.models.gr00t_n1_6.eval.policy_server --ckpt <hf_ckpt_dir> [--device neuron]

Same protocol and client as N1.7 (``torchtitan_models.models.gr00t_n1_7.eval``): request frames uint8
[N, V, H, W, 3], raw state [N, D], ``meta.langs``; response raw actions [N, 16, 7]. Uses the eval image
transform and ``Gr00tN1d6Model.get_action`` (4-step Euler flow over the 50-step horizon; the first
16 steps are decoded, as Isaac-GR00T's ``decode_action``). Run through
``torchtitan_models/models/gr00t_n1_6/scripts/eval_libero.sh``.
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import torch

from torchtitan_models.datasets.lerobot.embodiment import libero_embodiment
from torchtitan_models.models.gr00t_n1_6.data.collator import collate_samples
from torchtitan_models.models.gr00t_n1_6.data.processor import Gr00tN1d6SampleProcessor, ProcessorConfig
from torchtitan_models.models.gr00t_n1_7.eval.policy_server import serve
from torchtitan_models.paths import ASSETS


class Gr00tN1d6Policy:
    def __init__(self, ckpt: str, tokenizer: str, statistics: str, *, device: str = "neuron",
                 dtype: str = "bfloat16", batch: int = 20, seq_len: int | None = None, seed: int = 0,
                 drop_state: bool = False):
        from torchtitan_models.models.gr00t_n1_6.model import build_model_config, load_pretrained
        from torchtitan_models.models.gr00t_n1_6.recipes import asset_paths, prompt_seq_len

        self.emb = libero_embodiment("libero_panda")
        stats = Gr00tN1d6SampleProcessor.load_statistics(statistics)
        self.proc = Gr00tN1d6SampleProcessor(ProcessorConfig(), self.emb, stats, tokenizer)
        self.proc.training = False
        self.seq_len = seq_len or prompt_seq_len(asset_paths()["data"], tokenizer)
        self.batch = batch
        self.drop_state = drop_state
        self.device = torch.device(device)
        model = build_model_config("gr00t-n1.6-3b", compile_mode="none").build()
        if os.path.exists(os.path.join(ckpt, ".metadata")):  # intermediate DCP checkpoint (native keys)
            from torchtitan_models.models.gr00t_n1_7.scripts.export_hf import load_dcp_model

            sd = model.state_dict()
            loaded = {k: v.to(sd[k].dtype) for k, v in load_dcp_model(ckpt).items() if k in sd}
            model.load_state_dict(loaded, strict=False)
            missing = sorted(set(sd) - set(loaded))
        else:
            missing = load_pretrained(model, ckpt)
        if missing:
            print(f"policy server: not in checkpoint (kept initial values): {missing}", flush=True)
        self.model = model.to(getattr(torch, dtype)).to(self.device).eval()
        r = model.config.backbone.mlp1.downsample
        gh, gw = model.backbone.grid_hw
        self.tokens_per_image = (gh // r) * (gw // r)
        torch.manual_seed(seed)

    @torch.no_grad()
    def act(self, frames: np.ndarray, state: np.ndarray, langs: list[str]) -> np.ndarray:
        n, out = len(langs), []
        for s in range(0, n, self.batch):
            idx = list(range(s, min(n, s + self.batch)))
            rows = [self.proc(frames=frames[i], state=state[i], action=None, language=langs[i], rng=None) for i in idx]
            rows += [rows[-1]] * (self.batch - len(rows))  # static batch for the accelerator
            b = collate_samples(rows, seq_len=self.seq_len, pad_token_id=self.proc.pad_id,
                                image_token_id=self.proc.image_token_id, tokens_per_image=self.tokens_per_image)
            for k in ("input_ids", "image_token_index", "embodiment_id"):
                b[k] = b[k].to(torch.int32)
            dtype = next(self.model.action_head.parameters()).dtype
            b = {k: (v.to(self.device, dtype=dtype if v.is_floating_point() else None) if isinstance(v, torch.Tensor) else v)
                 for k, v in b.items()}
            normalized = self.model.get_action(b, drop_state=self.drop_state).float().cpu().numpy()[: len(idx)]
            out.append(self.proc.decode_action(normalized))
        return np.concatenate(out).astype(np.float32)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True, help="GR00T N1.6 HF checkpoint dir (ours or NVIDIA's)")
    p.add_argument("--tokenizer", default=os.path.join(ASSETS, "hf", "Eagle-Block2A-2B-v2"))
    p.add_argument("--stats", default=os.path.join(ASSETS, "data", "libero_10_no_noops_1.0.0_lerobot", "meta",
                                                   "gr00t_statistics.json"))
    p.add_argument("--device", default="neuron")
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--batch", type=int, default=20)
    p.add_argument("--port", type=int, default=5555)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--drop-state", action="store_true", help="feed mask_token instead of the state (diagnostics)")
    a = p.parse_args()
    if a.device == "cpu":
        torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "32")))
    policy = Gr00tN1d6Policy(a.ckpt, a.tokenizer, a.stats, device=a.device, dtype=a.dtype, batch=a.batch, seed=a.seed,
                            drop_state=a.drop_state)
    serve(policy, a.port)


if __name__ == "__main__":
    main()
