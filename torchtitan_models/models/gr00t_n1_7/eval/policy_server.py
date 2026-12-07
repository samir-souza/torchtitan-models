"""GR00T N1.7 policy server: batched action inference for simulator clients.

    PYTHONPATH=<repo> python -m torchtitan_models.models.gr00t_n1_7.eval.policy_server --ckpt <hf_ckpt_dir> [--device neuron] [--port 5555]

Request  (``cmd: act``): frames uint8 [N, V, H, W, 3], state float32 [N, D_state_raw], meta.langs [N]
Response:                actions float32 [N, action_horizon, action_dim] in the robot's raw action
                         space (normalization undone; GR00T ``decode_action``).

The batch is padded to ``--batch`` and the prompt to the training ``seq_len`` so device graphs compile
once. Uses the eval image transform and ``Gr00tN1d7Model.get_action`` (4-step Euler flow).
"""

from __future__ import annotations

import argparse
import os

from torchtitan_models.paths import REPO_ROOT
import socket
import threading
import time

import numpy as np
import torch

from torchtitan_models.models.gr00t_n1_7.data.collator import collate_samples
from torchtitan_models.datasets.lerobot.embodiment import libero_embodiment
from torchtitan_models.models.gr00t_n1_7.data.processor import Gr00tSampleProcessor, ProcessorConfig
from torchtitan_models.models.gr00t_n1_7.eval import protocol

REPO = REPO_ROOT


class Gr00tPolicy:
    def __init__(self, ckpt: str, tokenizer: str, statistics: str, *, device: str = "neuron",
                 dtype: str = "bfloat16", batch: int = 20, seq_len: int | None = None, seed: int = 0):
        from torchtitan_models.models.gr00t_n1_7.model import build_model_config, load_pretrained
        from torchtitan_models.models.gr00t_n1_7.recipes import asset_paths, prompt_seq_len

        self.emb = libero_embodiment()
        stats = Gr00tSampleProcessor.load_statistics(statistics)
        self.proc = Gr00tSampleProcessor(ProcessorConfig(), self.emb, stats, tokenizer)
        self.proc.training = False
        self.seq_len = seq_len or prompt_seq_len(asset_paths()["data"], tokenizer)
        self.batch = batch
        self.device = torch.device(device)
        model = build_model_config("gr00t-n1.7-3b").build()
        load_pretrained(model, ckpt)  # through Gr00tStateDictAdapter
        self.model = model.to(getattr(torch, dtype)).to(self.device).eval()
        torch.manual_seed(seed)

    @torch.no_grad()
    def act(self, frames: np.ndarray, state: np.ndarray, langs: list[str]) -> np.ndarray:
        n = len(langs)
        out = []
        for s in range(0, n, self.batch):
            idx = list(range(s, min(n, s + self.batch)))
            rows = [self.proc(frames=frames[i], state=state[i], action=None, language=langs[i], rng=None) for i in idx]
            rows += [rows[-1]] * (self.batch - len(rows))  # static batch for the accelerator
            b = collate_samples(rows, seq_len=self.seq_len, pad_token_id=self.proc.pad_id, image_token_id=151655)
            for k in ("input_ids", "position_ids", "image_token_index", "embodiment_id"):
                b[k] = b[k].to(torch.int32)
            dtype = next(self.model.action_head.parameters()).dtype
            b = {k: (v.to(self.device, dtype=dtype if v.is_floating_point() else None) if isinstance(v, torch.Tensor) else v)
                 for k, v in b.items()}
            normalized = self.model.get_action(b).float().cpu().numpy()[: len(idx)]
            out.append(self.proc.decode_action(normalized))
        return np.concatenate(out).astype(np.float32)


def serve(policy: Gr00tPolicy, port: int) -> None:
    lock = threading.Lock()

    def handle(conn: socket.socket, addr) -> None:
        with conn:
            while True:
                try:
                    meta, arrays = protocol.recv(conn)
                except ConnectionError:
                    return
                if meta.get("cmd") == "ping":
                    protocol.send(conn, {"ok": True, "action_horizon": policy.emb.action_horizon,
                                         **getattr(policy, "ping_info", {})})
                    continue
                t0 = time.time()
                with lock:
                    actions = policy.act(arrays["frames"], arrays["state"], meta["langs"])
                protocol.send(conn, {"latency_s": time.time() - t0}, actions=actions)

    srv = socket.create_server(("0.0.0.0", port), reuse_port=True)
    print(f"policy server listening on :{port}", flush=True)
    while True:
        conn, addr = srv.accept()
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        threading.Thread(target=handle, args=(conn, addr), daemon=True).start()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True, help="GR00T HF checkpoint dir (ours or NVIDIA's)")
    p.add_argument("--tokenizer", default=os.path.join(REPO, "assets/hf/Qwen3-VL-2B-Instruct"))
    p.add_argument("--stats", default=os.path.join(REPO, "assets/data/libero_10_no_noops_1.0.0_lerobot/meta/gr00t_statistics.json"))
    p.add_argument("--device", default="neuron")
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--batch", type=int, default=20)
    p.add_argument("--port", type=int, default=5555)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    if a.device == "cpu":
        torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "32")))
    policy = Gr00tPolicy(a.ckpt, a.tokenizer, a.stats, device=a.device, dtype=a.dtype, batch=a.batch, seed=a.seed)
    serve(policy, a.port)


if __name__ == "__main__":
    main()
