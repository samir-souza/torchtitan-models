"""Cross-entropy over the output head, chunked over tokens and over the vocabulary (``QWEN35_LOSS_VOCAB_CHUNKS``).

torchtitan's ``ChunkedLossWrapper`` chunks tokens only: under FSDP it gathers the whole ``[V, D]`` head (1 GB bf16
for Qwen3.5's 248k vocabulary), keeps it and the whole head gradient (another 1 GB) across all chunks, and reduces
the gradient at the last chunk. That spike lands at the end of the forward, when every layer's saved activations
are alive: at 4 rows per core it overflows a Trainium2 core's 24 GB and the runtime stalls ~2 s per micro-step
freeing and retrying allocations.

``VocabChunkedLoss`` keeps the head as one FSDP-sharded parameter (``Shard(0)``: each of the ``W`` ranks holds
``V / W`` rows) but never lets FSDP gather it. Vocabulary piece ``j`` of ``V_c`` all-gathers sub-block ``j`` of every
rank's shard (``W * V / (W * V_c)`` rows; row ``g`` is vocabulary id ``(g // q) * V / W + j * q + g % q`` with
``q = V / (W * V_c)``):

1. pass 1, per piece and token chunk: running max / sum-exp / target logit per token (fp32) -> log-sum-exp, loss;
2. pass 2, per piece (gathered again) and token chunk: ``dlogits = softmax - onehot`` scaled by the loss weights,
   ``dh += dlogits @ W_piece``, ``dW_piece += dlogits^T @ h``; the piece's fp32 weight gradient is reduce-scattered
   into the matching rows of the local shard right away.

Peak head memory: one piece and its fp32 gradient instead of the full weight and gradient. Cost: the head matmul
runs twice (once per pass) and the head is all-gathered twice. Same semantics as torchtitan's chunked
``CrossEntropyLoss`` (bf16 logits upcast to fp32, sum over labels != -100, divided by the global token count); the
head and hidden-state gradients are computed in the loss call and handed to the decoder backward through
``ChunkedLossWrapper._gradient_backprop``, as torchtitan does.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import spmd_types as spmd
import torch
import torch.distributed as dist
from torchtitan.components.loss import IGNORE_INDEX, ChunkedLossWrapper


def _piece_stats(h, w, m, s, tgt, idx, sel):
    """Online log-sum-exp update of tokens ``h`` [Tc, D] against vocabulary piece ``w`` [Vp, D]."""
    z = (h @ w.t()).float()
    m_new = torch.maximum(m, z.amax(-1))
    s = s * torch.exp(m - m_new) + torch.exp(z - m_new[:, None]).sum(-1)
    t = z.gather(1, idx[:, None]).squeeze(1)
    return m_new, s, tgt + torch.where(sel, t, 0.0)


def _piece_grad(h, w, lse, scale, idx, sel, dw):
    """``dlogits = (softmax - onehot) * scale`` for piece ``w``; returns ``dh`` [Tc, D] fp32 and ``dw + dlogits^T h``."""
    z = (h @ w.t()).float()
    p = torch.exp(z - lse[:, None]) * scale[:, None]
    cols = torch.arange(z.shape[1], device=z.device)
    p = p - (cols[None, :] == idx[:, None]).float() * torch.where(sel, scale, 0.0)[:, None]
    p = p.to(h.dtype)
    return (p @ w).float(), dw + (p.t() @ h).float()


class VocabChunkedLoss(ChunkedLossWrapper):
    @dataclass(kw_only=True, slots=True)
    class Config(ChunkedLossWrapper.Config):
        vocab_chunks: int = 8
        """Pieces of the vocabulary (per rank shard: its ``V / W`` rows must divide by this)."""

    def __init__(self, config: Config):
        super().__init__(config)
        self.vocab_chunks = config.vocab_chunks
        self._compiled: dict[str, Any] = {}

    def _fn(self, name: str, fn, device: torch.device):
        if device.type != "neuron":
            return fn
        if name not in self._compiled:
            self._compiled[name] = torch.compile(fn, backend="neuron", dynamic=False, fullgraph=True)
        return self._compiled[name]

    def __call__(self, pred, labels, global_loss_token_counts=None, **loss_inputs):
        del loss_inputs
        if not (isinstance(pred, torch.Tensor) and isinstance(labels, torch.Tensor)):
            raise ValueError("VocabChunkedLoss takes one prediction / labels tensor pair")
        head = self.lm_head
        assert head is not None, "Set lm_head before calling VocabChunkedLoss"
        if getattr(head, "bias", None) is not None:
            raise ValueError("VocabChunkedLoss: lm_head with a bias is not supported")
        weight = head.weight
        decoder_requires_grad = pred.requires_grad
        with spmd.local(), torch.no_grad():
            if isinstance(weight, torch.distributed.tensor.DTensor):
                if tuple(weight.placements) != (torch.distributed.tensor.Shard(0),):
                    raise ValueError(f"VocabChunkedLoss needs lm_head.weight as Shard(0), got {weight.placements}")
                local, group = weight.to_local(), weight.device_mesh.get_group()
                world = dist.get_world_size(group)
            else:
                local, group, world = weight, None, 1
            v_local, d = local.shape
            if v_local * world != head.out_features or v_local % self.vocab_chunks:
                raise ValueError(f"VocabChunkedLoss: vocabulary {head.out_features} must split into {world} ranks x "
                                 f"{self.vocab_chunks} pieces (local shard {v_local} rows)")
            q = v_local // self.vocab_chunks
            h_all = pred.detach()
            t = h_all.shape[0]
            if t % self.num_chunks:
                raise ValueError(f"VocabChunkedLoss: {t} tokens must divide into {self.num_chunks} chunks")
            tc, dt, dev = t // self.num_chunks, h_all.dtype, h_all.device
            valid = labels != IGNORE_INDEX
            lab = torch.where(valid, labels, 0)
            owner, within = lab // v_local, lab % v_local
            piece_of = within // q
            idx = (owner * q + within % q).to(torch.int64)          # row of the label within its gathered piece
            stats = self._fn("stats", _piece_stats, dev)
            grad = self._fn("grad", _piece_grad, dev)

            def gather(j):
                part = local[j * q:(j + 1) * q].to(dt).contiguous()
                if group is None:
                    return part
                out = part.new_empty(world * q, d)
                dist.all_gather_into_tensor(out, part, group=group)
                return out

            chunks = [slice(c * tc, (c + 1) * tc) for c in range(self.num_chunks)]
            m = torch.full((t,), float("-inf"), device=dev)
            s = torch.zeros(t, device=dev)
            tgt = torch.zeros(t, device=dev)
            for j in range(self.vocab_chunks):
                w = gather(j)
                for c in chunks:
                    m[c], s[c], tgt[c] = stats(h_all[c], w, m[c], s[c], tgt[c], idx[c], piece_of[c] == j)
                del w
            lse = m + torch.log(s)
            loss_sum = torch.where(valid, lse - tgt, 0.0).sum()
            scale = valid.float()
            if global_loss_token_counts is not None:
                loss_sum = loss_sum / global_loss_token_counts
                scale = scale / global_loss_token_counts
            total_loss = loss_sum.float()
            if spmd.is_type_checking():
                total_loss = spmd.mutate_type(total_loss, src=spmd.R, dst={"dp": spmd.P, "cp": spmd.P, "tp": spmd.I})
            run_backward = decoder_requires_grad or (torch.is_grad_enabled() and weight.requires_grad)
            if not run_backward:
                return total_loss, {}

            dh = torch.zeros(t, d, dtype=torch.float32, device=dev)
            g_local = torch.empty(v_local, d, dtype=torch.float32, device=dev)
            for j in range(self.vocab_chunks):
                w = gather(j)
                dw = torch.zeros(w.shape, dtype=torch.float32, device=dev)
                for c in chunks:
                    dh_c, dw = grad(h_all[c], w, lse[c], scale[c], idx[c], piece_of[c] == j, dw)
                    dh[c] += dh_c
                del w
                if group is None:
                    g_local[j * q:(j + 1) * q] = dw
                else:
                    dist.reduce_scatter_tensor(g_local[j * q:(j + 1) * q], dw, group=group)
                del dw
            if weight.requires_grad:
                g = g_local.to(local.dtype)
                if isinstance(weight, torch.distributed.tensor.DTensor):
                    g = torch.distributed.tensor.DTensor.from_local(g, weight.device_mesh, weight.placements,
                                                                    run_check=False)
                if weight.grad is None:
                    weight.grad = g
                else:
                    weight.grad += g
            del g_local
        if not decoder_requires_grad:
            return total_loss.requires_grad_(True), {}
        with spmd.no_typecheck():
            loss = self._gradient_backprop((pred,), (dh.to(pred.dtype),), total_loss)
        return loss, {}
