"""Check torchtitan's distributed HF checkpoint load against the single-process loader.

Every parameter of the minified model after the trainer's load (FSDP shards, EP expert shards gathered) is compared
with ``weights.load_pretrained`` (parity-validated against HF; ``test_hf_parity.py``). Runs inside a 1-step
training job at the first MoE call (eager) and prints the worst parameters on rank 0. Why: the CPU parity tests use
the single-process loader, so a sharding layout that the distributed load gets wrong (as the row-sharded fused
gate / up expert weight did) is invisible to them.

    PYTHONPATH=<repo> NEURON_RT_VISIBLE_CORES=0-7 QWEN35_EP=1 QWEN35_STEPS=1 QWEN35_COMPILE_MODE=none \
    QWEN35_SEQ_LEN=512 python -m torch.distributed.run --standalone --nproc_per_node=8 \
        torchtitan_models/models/qwen3_5/tests/check_distributed_load.py \
        --module torchtitan_models.models.qwen3_5.tests.recipes --config qwen35_minified_text --output-dir <dir>

(Weights of the layer whose forward is running are FSDP's bf16 copies: non-bf16 checkpoint values there show
bf16 rounding.)
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")))
from torchtitan_models._compat import ensure_torchtitan_importable
ensure_torchtitan_importable()
import torch, torch.distributed as dist
from torch.distributed.tensor import DTensor
from torchtitan_models.models.qwen3_5.model import moe as M

orig, done = M.StaticRoutedExperts.forward, []
from torchtitan_models.paths import ASSETS  # noqa: E402

CKPT = os.environ.get("QWEN35_CKPT", os.path.join(ASSETS, "hf", "Qwen3.5-35B-A3B-Base"))


def find_root(mod):
    import gc
    from torchtitan_models.models.qwen3_5.model.model import Qwen35TrnModel
    return next(o for o in gc.get_objects() if isinstance(o, Qwen35TrnModel))


def forward(self, x_TD, topk_scores_TK, topk_expert_ids_TK, num_local_tokens_per_expert_E, *, padding_mask_T=None):
    if not done:
        done.append(1)
        root = find_root(self)
        r = dist.get_rank()
        ep = self.ep_group
        ref = None
        if r == 0:
            from torchtitan_models.models.qwen3_5.model import build_model_config
            from torchtitan_models.models.qwen3_5.model.weights import load_pretrained
            cfg = build_model_config("35B-A3B", seq_len=512, layers=4, vision_layers=4)
            with torch.device("meta"):
                ref = cfg.build()
            ref.to_empty(device="cpu"); ref.init_states(); load_pretrained(ref, CKPT)
            ref = dict(ref.named_parameters())
        worst = []
        with torch.no_grad():
            for n, p in root.named_parameters():
                t = (p.full_tensor() if isinstance(p, DTensor) else p)
                if not (ep is not None and ".routed_experts." in n):
                    t = t.cpu()
                if ep is not None and ".routed_experts." in n:
                    parts = [torch.empty_like(t) for _ in range(dist.get_world_size(ep))]
                    dist.all_gather(parts, t.contiguous(), group=ep)
                    t = torch.cat([q.cpu() for q in parts]); del parts
                if r == 0:
                    key = n.replace("_orig_mod.", "").replace("_checkpoint_wrapped_module.", "")
                    rt = ref[key].float()
                    d = float((t.float().cpu() - rt).abs().max()) if tuple(t.shape) == tuple(rt.shape) else float("inf")
                    worst.append((d, key, tuple(t.shape)))
        if r == 0:
            worst.sort(reverse=True)
            print(f"LOADPROBE ep={'on' if ep is not None else 'off'} params={len(worst)} worst: " +
                  "; ".join(f"{k} {s} {d:.2e}" for d, k, s in worst[:6]), flush=True)
        dist.barrier()
    return orig(self, x_TD, topk_scores_TK, topk_expert_ids_TK, num_local_tokens_per_expert_E, padding_mask_T=padding_mask_T)


M.StaticRoutedExperts.forward = forward
from torchtitan.train import main
main()
