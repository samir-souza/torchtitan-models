"""Static-shape routed experts for Neuron (no ``_grouped_mm``, no data-dependent shapes).

torchtitan's ``RoutedExperts`` sorts tokens by expert and runs a grouped GEMM over variable group sizes. Here
each expert gets ``capacity`` slots: the ``T * top_k`` (token, expert) assignments are scattered into an
``[E, C, D]`` buffer in token order, both projections run as batched matmuls over experts, and the outputs are
weighted by the routing scores (in fp32, as torchtitan's ``combine``) and summed back per token.

``capacity_factor``: ``C = ceil(T * top_k / E * capacity_factor)``. Assignments past an expert's capacity are
dropped (their contribution is zero, counted in ``self.last_dropped``). ``capacity_factor=None`` sizes the
buffer for any routing (``C = T``: an expert takes each token at most once), which is exact but large; with
forced uniform routing ``capacity_factor=1.0`` is exact. The dropless blockwise NKI kernels (nkilib
``experimental/moe``) replace this in the performance phase.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch_remat as remat

from torchtitan.models.common.moe.moe import RoutedExperts


def blocked_cumsum(x: torch.Tensor, block: int = 128) -> torch.Tensor:
    """``x.cumsum(0)`` in two levels (within blocks of ``block`` rows, then over block totals).

    Same result; memory linear in the length. A single ``cumsum`` over the ``T * top_k`` assignments compiles to a
    ``(T * top_k)^2`` triangular product on Neuron (34.6 GB scratch for one 4096-token layer).
    """
    n = x.shape[0]
    pad = (-n) % block
    xb = torch.nn.functional.pad(x, (0, 0) * (x.dim() - 1) + (0, pad)).view(-1, block, *x.shape[1:])
    local = xb.cumsum(1)
    offsets = local[:, -1].cumsum(0) - local[:, -1]
    return (local + offsets[:, None]).reshape(-1, *x.shape[1:])[:n]


class StaticRoutedExperts(RoutedExperts):
    @dataclass(kw_only=True, slots=True)
    class Config(RoutedExperts.Config):
        capacity_factor: float | None = 2.0

    def __init__(self, config: Config):
        super().__init__(config)
        self.capacity_factor = config.capacity_factor
        self.num_experts = config.w13.group_size
        self.last_dropped = 0

    def capacity(self, num_tokens: int, top_k: int) -> int:
        if self.capacity_factor is None:
            return num_tokens
        return min(num_tokens, math.ceil(num_tokens * top_k / self.num_experts * self.capacity_factor))

    def _dispatch_slots(self, topk_expert_ids_TK: torch.Tensor, c: int) -> torch.Tensor:
        """Row of each (token, expert) assignment in the ``[E * C + 1]`` buffer; ``E * C`` = dropped."""
        e = self.num_experts
        expert_N = topk_expert_ids_TK.reshape(-1)
        onehot_NE = torch.nn.functional.one_hot(expert_N, e).to(torch.int32)
        slot_N = (blocked_cumsum(onehot_NE) * onehot_NE).sum(-1) - 1                # rank within its expert
        return torch.where(slot_N < c, expert_N * c + slot_N, e * c)

    def forward(self, x_TD: torch.Tensor, topk_scores_TK: torch.Tensor, topk_expert_ids_TK: torch.Tensor,
                num_local_tokens_per_expert_E: torch.Tensor, *, padding_mask_T: torch.Tensor | None = None) -> torch.Tensor:
        del num_local_tokens_per_expert_E, padding_mask_T
        t, d = x_TD.shape
        k = topk_expert_ids_TK.shape[1]
        e, c = self.num_experts, self.capacity(t, k)
        token_N = torch.arange(t, device=x_TD.device).repeat_interleave(k)       # N = T * K, token-major
        # Retained under activation remat, like torchtitan's routing decision it derives from: recomputing this
        # integer index math inside the compiled backward fails in neuronx-cc (NCC_IBCG902, 2048 tokens).
        dest_N = remat.region(self._dispatch_slots, self.remat_region_name("dispatch_slots"),
                              recompute=False)(topk_expert_ids_TK, c)
        remat.recompute_needs_tensor(dest_N)
        if not torch.compiler.is_compiling():
            self.last_dropped = int((dest_N == e * c).sum())
        w13 = self.w13.weight                                                       # [E, 2, F, D]
        x_ND = x_TD[token_N].to(w13.dtype)
        buf = x_TD.new_zeros(e * c + 1, d, dtype=w13.dtype).index_copy(0, dest_N, x_ND)
        x_ECD = buf[:-1].view(e, c, d)
        gate = torch.einsum("ecd,efd->ecf", x_ECD, w13[:, 0])
        up = torch.einsum("ecd,efd->ecf", x_ECD, w13[:, 1])
        h = self.activation_fn._activation_fn(gate, up)
        y_ECD = torch.einsum("ecf,edf->ecd", h, self.w2.weight)
        y_ND = torch.cat([y_ECD.reshape(e * c, d), y_ECD.new_zeros(1, d)])[dest_N]
        y_ND = (y_ND * topk_scores_TK.reshape(-1, 1).to(torch.float32)).to(x_TD.dtype)
        return torch.zeros_like(x_TD).index_add(0, token_N, y_ND)
