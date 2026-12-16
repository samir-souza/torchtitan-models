"""Static-shape routed experts for Neuron (no ``_grouped_mm``, no data-dependent shapes).

torchtitan's ``RoutedExperts`` sorts tokens by expert and runs a grouped GEMM over variable group sizes. Here
each expert gets ``capacity`` slots: the ``T * top_k`` (token, expert) assignments are scattered into an
``[E, C, D]`` buffer in token order, both projections run as batched matmuls over experts, and the outputs are
weighted by the routing scores (in fp32, as torchtitan's ``combine``) and summed back per token.

``capacity_factor``: ``C = ceil(T * top_k / E * capacity_factor)``. Assignments past an expert's capacity are
dropped (their contribution is zero, counted in ``self.last_dropped``). ``capacity_factor=None`` sizes the
buffer for any routing (``C = T``: an expert takes each token at most once), which is exact but large; with
forced uniform routing ``capacity_factor=1.0`` is exact.

Expert parallelism (``ep_group`` set): the capacity is per (source rank, expert), so every rank's buffer has the
same shape and the token exchange is an equal-split all-to-all (``_experts_ep``) instead of torchtitan's
variable-size one (which syncs split sizes to the host). The dropless blockwise NKI kernels (nkilib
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


def _local(w: torch.Tensor) -> torch.Tensor:
    """Local shard of an expert weight (a DTensor on the EP mesh when expert parallelism is on)."""
    from torch.distributed.tensor import DTensor

    return w.to_local() if isinstance(w, DTensor) else w


class StaticRoutedExperts(RoutedExperts):
    @dataclass(kw_only=True, slots=True)
    class Config(RoutedExperts.Config):
        capacity_factor: float | None = 2.0
        ep_ranks_per_token: float | None = None
        """Expert parallelism, one copy per destination: a token is sent once to each rank that owns one of its
        experts (not once per expert), with its local expert ids and routing scores as metadata; the owner returns
        one score-weighted vector per (token, rank). Value = expected distinct destination ranks per token, which
        sizes the per-rank-pair capacity ``ceil(T * value / P * capacity_factor)`` (overflow pairs are dropped).
        ``None``: one copy per (token, expert) (``_experts_ep``). Under contiguous routing (e.g. a round-robin gate
        over consecutive experts) this is ``K / experts-per-rank`` rounded up; under learned routing close to ``K``."""
        dispatch_kernel: str = "pytorch"
        """``pytorch``: indexed copy into the slot buffer and indexed add back (lowered onto GpSimd, the slowest part
        of the compiled MoE backward); ``nki``: the indirect-DMA dispatch / combine kernels (``nki_moe_dispatch``)
        on Neuron tensors, with gathers in both directions (PyTorch references elsewhere)."""
        expert_kernel: str = "pytorch"
        """``pytorch``: batched einsums; ``nki``: the NKI SwiGLU expert-MLP kernels (``nki_experts.expert_mlp_nki``,
        forward + backward) on Neuron tensors with a SwiGLU activation (einsums elsewhere)."""

    def __init__(self, config: Config):
        super().__init__(config)
        self.capacity_factor = config.capacity_factor
        self.num_experts = config.w13.group_size
        self.last_dropped = 0
        self.ep_group = None  # set by Qwen35TrnModel.parallelize when expert parallelism is on
        self.ep_ranks_per_token = config.ep_ranks_per_token
        if config.dispatch_kernel not in ("pytorch", "nki"):
            raise ValueError(f"dispatch_kernel must be pytorch or nki, got {config.dispatch_kernel!r}")
        self.dispatch_kernel = config.dispatch_kernel
        if config.expert_kernel not in ("pytorch", "nki"):
            raise ValueError(f"expert_kernel must be pytorch or nki, got {config.expert_kernel!r}")
        self.expert_kernel = config.expert_kernel

    def _experts(self, x_ECD: torch.Tensor, w13: torch.Tensor, w2: torch.Tensor) -> torch.Tensor:
        if self.expert_kernel == "nki" and x_ECD.device.type == "neuron":
            from torchtitan.models.common.activation import SwiGLU

            if isinstance(self.activation_fn, SwiGLU):
                from torchtitan_models.models.qwen3_5.kernels.nki_experts import expert_mlp_nki

                return expert_mlp_nki(x_ECD, w13, w2)
        gate = torch.einsum("ecd,efd->ecf", x_ECD, w13[:, 0])
        up = torch.einsum("ecd,efd->ecf", x_ECD, w13[:, 1])
        return torch.einsum("ecf,edf->ecd", self.activation_fn._activation_fn(gate, up), w2)

    def _experts_ep(self, x_ECD: torch.Tensor, w13: torch.Tensor, w2: torch.Tensor) -> torch.Tensor:
        """Expert parallelism with static shapes: equal-split all-to-all of the capacity buffer.

        EP shards the experts contiguously (``Shard(0)``: rank ``r`` owns experts ``r * E_l .. (r + 1) * E_l - 1``),
        so the rank-major ``[E, C, D]`` buffer splits evenly into ``P`` messages of ``[E_l, C, D]``. The owner runs
        its experts on ``[E_l, P * C, D]`` (every source rank's slots) and the reverse all-to-all returns them.
        """
        from torch.distributed._functional_collectives import all_to_all_single_autograd

        e, c, d = x_ECD.shape
        el = w13.shape[0]
        p = e // el
        recv = all_to_all_single_autograd(x_ECD.reshape(e * c, d), None, None, self.ep_group)
        x_local = recv.view(p, el, c, d).transpose(0, 1).reshape(el, p * c, d)
        y_local = self._experts(x_local, w13, w2)
        send = y_local.view(el, p, c, d).transpose(0, 1).reshape(e * c, d)
        return all_to_all_single_autograd(send, None, None, self.ep_group).view(e, c, d)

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

    def _slot_maps(self, topk_expert_ids_TK: torch.Tensor, c: int):
        """Both directions of the routing map: ``slot_TK`` (slot of each assignment, ``E * C`` = dropped) and
        ``slot_token`` (token of each slot, ``T`` = empty)."""
        t, k = topk_expert_ids_TK.shape
        dest_N = self._dispatch_slots(topk_expert_ids_TK, c)
        n_slots = self.num_experts * c
        slot_n = torch.full((n_slots + 1,), t * k, dtype=torch.int64, device=dest_N.device).scatter(
            0, dest_N, torch.arange(t * k, device=dest_N.device))[:-1]
        return dest_N.view(t, k).to(torch.int32), (slot_n // k).to(torch.int32)

    def _forward_nki_dispatch(self, x_TD, topk_scores_TK, topk_expert_ids_TK) -> torch.Tensor:
        from torchtitan_models.models.qwen3_5.kernels.nki_moe_dispatch import (
            moe_combine_autograd,
            moe_dispatch_autograd,
        )

        t, d = x_TD.shape
        k = topk_expert_ids_TK.shape[1]
        e, c = self.num_experts, self.capacity(t, k)
        slot_TK, slot_token = remat.region(self._slot_maps, self.remat_region_name("dispatch_slots"),
                                           recompute=False)(topk_expert_ids_TK, c)
        remat.recompute_needs_tensor(slot_TK, slot_token)
        if not torch.compiler.is_compiling():
            self.last_dropped = int((slot_TK == e * c).sum())
        w13, w2 = _local(self.w13.weight), _local(self.w2.weight)
        x_ECD = moe_dispatch_autograd(x_TD.to(w13.dtype).contiguous(), slot_token, slot_TK).view(e, c, d)
        y_ECD = self._experts(x_ECD, w13, w2) if self.ep_group is None else self._experts_ep(x_ECD, w13, w2)
        out = moe_combine_autograd(y_ECD.reshape(e * c, d).contiguous(), topk_scores_TK, slot_TK, slot_token)
        return out.to(x_TD.dtype)

    # ---------------------------------------------------------------- EP, one copy per (token, destination rank)
    def _pair_slots(self, ids_TK: torch.Tensor, el: int, p: int, cr: int, kl: int):
        """Sender side, for every (token, expert) assignment ``n`` (token-major):

        * ``dest_N``: the row of its (token, destination rank) pair in the ``[P * Cr + 1]`` send buffer if ``n`` is
          the first assignment of its token to that rank (it carries the token), else ``P * Cr`` (also for pairs
          past the capacity ``Cr``: dropped);
        * ``local_NL`` / ``src_NL``: the token's assignments on that rank, valid ones first, as local expert ids
          (``el`` = none) and as the positions ``0 .. K-1`` they come from (to gather their scores); ``kl`` columns.
        """
        t, k = ids_TK.shape
        rank_TK = ids_TK // el
        same = rank_TK[:, :, None] == rank_TK[:, None, :]                         # [T, K, K]: same destination
        first_TK = ~torch.tril(same, -1).any(-1)                                   # no earlier slot to that rank
        onehot = torch.nn.functional.one_hot(rank_TK.reshape(-1), p).to(torch.int32) * first_TK.reshape(-1, 1)
        slot_N = (blocked_cumsum(onehot) * onehot).sum(-1) - 1                     # rank of the pair within its rank
        keep = first_TK.reshape(-1) & (slot_N < cr)
        dest_N = torch.where(keep, rank_TK.reshape(-1) * cr + slot_N, p * cr)
        if not torch.compiler.is_compiling():
            self.last_dropped = int((first_TK.reshape(-1) & ~keep).sum())        # dropped (token, rank) pairs
        local_TKK = torch.where(same, (ids_TK % el)[:, None, :], el)               # row: the token's experts there
        local_sorted, src = local_TKK.sort(dim=-1, stable=True)                     # valid (< el) first
        return dest_N, local_sorted[..., :kl].reshape(t * k, kl), src[..., :kl].reshape(t * k, kl)

    def _recv_slots(self, local_ML: torch.Tensor, el: int, cap: int) -> torch.Tensor:
        """Receiver side: row of each (received pair, column) assignment in the ``[E_l * cap + 1]`` expert buffer."""
        e_N = local_ML.reshape(-1)
        onehot = torch.nn.functional.one_hot(e_N, el + 1)[:, :el].to(torch.int32)
        slot_N = (blocked_cumsum(onehot) * onehot).sum(-1) - 1
        return torch.where((e_N < el) & (slot_N < cap), e_N * cap + slot_N, el * cap)

    def _forward_ep_pairs(self, x_TD, scores_TK, ids_TK, w13, w2) -> torch.Tensor:
        """EP with one copy per (token, destination rank); see ``Config.ep_ranks_per_token``."""
        from torch.distributed._functional_collectives import all_to_all_single_autograd

        t, d = x_TD.shape
        k = ids_TK.shape[1]
        e, el = self.num_experts, w13.shape[0]
        p, kl = e // el, min(k, el)
        cr = self._pair_capacity(t, p)                                              # pairs per (source, dest) rank
        cap = p * self.capacity(t, k)                                               # slots per local expert
        dest_N, local_NL, src_NL = remat.region(lambda ids: self._pair_slots(ids, el, p, cr, kl),
                                                self.remat_region_name("pair_slots"), recompute=False)(ids_TK)
        remat.recompute_needs_tensor(dest_N, local_NL, src_NL)
        dt = w13.dtype
        # send the token once per destination rank, with its local expert ids and scores there (ids exact in fp32)
        x_NKD = x_TD.to(dt).unsqueeze(1).expand(t, k, d).reshape(t * k, d)
        send_x = x_TD.new_zeros(p * cr + 1, d, dtype=dt).index_copy(0, dest_N, x_NKD)[:-1]
        score_NL = scores_TK.to(torch.float32).repeat_interleave(k, 0).gather(1, src_NL)
        score_NL = torch.where(local_NL < el, score_NL, 0.0)
        meta_N = torch.cat([local_NL.to(torch.float32), score_NL], -1)             # [T*K, 2*kl]
        empty = torch.cat([meta_N.new_full((p * cr + 1, kl), float(el)), meta_N.new_zeros(p * cr + 1, kl)], -1)
        send_meta = empty.index_copy(0, dest_N, meta_N)[:-1]
        recv_x = all_to_all_single_autograd(send_x, None, None, self.ep_group)       # [P * Cr, D]
        recv_meta = all_to_all_single_autograd(send_meta, None, None, self.ep_group)
        m = p * cr
        local_ML = recv_meta[:, :kl].detach().round().to(torch.int64).clamp(0, el)
        rscore_ML = recv_meta[:, kl:]
        # receiver: pairs -> per-expert slots, local experts, score-weighted sum per received pair
        rdest = remat.region(lambda lm: self._recv_slots(lm, el, cap), self.remat_region_name("recv_slots"),
                             recompute=False)(local_ML)
        remat.recompute_needs_tensor(rdest)
        x_MLD = recv_x.unsqueeze(1).expand(m, kl, d).reshape(m * kl, d)
        x_local = recv_x.new_zeros(el * cap + 1, d).index_copy(0, rdest, x_MLD)[:-1].view(el, cap, d)
        y_local = self._experts(x_local, w13, w2)
        y_MLD = torch.cat([y_local.reshape(el * cap, d), y_local.new_zeros(1, d)])[rdest].view(m, kl, d)
        y_pair = (y_MLD * rscore_ML.unsqueeze(-1)).sum(1).to(dt)                   # [P * Cr, D]
        back = all_to_all_single_autograd(y_pair, None, None, self.ep_group)
        # sender: sum the returned vectors of each token (one per destination rank; zero rows for non-carriers)
        y_TKD = torch.cat([back, back.new_zeros(1, d)])[dest_N].view(t, k, d)
        return y_TKD.sum(1, dtype=torch.float32).to(x_TD.dtype)

    def _pair_capacity(self, t: int, p: int, multiple: int = 1) -> int:
        """Pairs per (source, destination) rank: ``ceil(T * ep_ranks_per_token / P * capacity_factor)``, at most ``T``,
        rounded up to ``multiple``."""
        cr = t if self.capacity_factor is None else min(
            t, math.ceil(t * self.ep_ranks_per_token / p * self.capacity_factor))
        return -(-cr // multiple) * multiple

    def _pair_maps(self, ids_TK: torch.Tensor, el: int, p: int, cr: int, kl: int):
        """``_pair_slots`` plus the inverse maps the gather kernels need: ``dest_TK`` [T, K] int32 (pair row per
        assignment, ``P * Cr`` = carries nothing), ``pair_token`` [P * Cr] int32 (token of each pair row, ``T`` =
        empty), ``pair_n`` [P * Cr] (carrying assignment, ``T * K`` = empty), ``local_NL``, ``src_NL``."""
        t, k = ids_TK.shape
        dest_N, local_NL, src_NL = self._pair_slots(ids_TK, el, p, cr, kl)
        pair_n = torch.full((p * cr + 1,), t * k, dtype=torch.int64, device=ids_TK.device).scatter(
            0, dest_N, torch.arange(t * k, device=ids_TK.device))[:-1]
        return dest_N.view(t, k).to(torch.int32), (pair_n // k).to(torch.int32), pair_n, local_NL, src_NL

    def _recv_maps(self, local_ML: torch.Tensor, el: int, cap: int):
        """``_recv_slots`` as ``rdest_ML`` [M, Kl] int32 (expert slot per received (pair, column), ``E_l * cap`` =
        none) plus its inverse ``slot_pair`` [E_l * cap] int32 (received pair of each slot, ``M`` = empty)."""
        m, kl = local_ML.shape
        rdest = self._recv_slots(local_ML, el, cap)
        slot_n = torch.full((el * cap + 1,), m * kl, dtype=torch.int64, device=local_ML.device).scatter(
            0, rdest, torch.arange(m * kl, device=local_ML.device))[:-1]
        return rdest.view(m, kl).to(torch.int32), (slot_n // kl).to(torch.int32)

    def _forward_nki_pairs(self, x_TD, scores_TK, ids_TK) -> torch.Tensor:
        """``_forward_ep_pairs`` with the NKI gather kernels: every indexed copy is a row gather through a slot map
        built once per micro-step (send = dispatch, receiver slots = dispatch, per-pair weighted sum = combine,
        per-token sum of the returned pairs = collect). The metadata moves with a gather of [T*K, 2*Kl] fp32."""
        from torch.distributed._functional_collectives import all_to_all_single_autograd

        from torchtitan_models.models.qwen3_5.kernels.nki_moe_dispatch import (
            moe_collect_autograd,
            moe_combine_autograd,
            moe_dispatch_autograd,
        )

        t, d = x_TD.shape
        k = ids_TK.shape[1]
        w13, w2 = _local(self.w13.weight), _local(self.w2.weight)
        e, el = self.num_experts, w13.shape[0]
        p, kl = e // el, min(k, el)
        cr = self._pair_capacity(t, p, 256 // math.gcd(256, p))   # P * Cr rows: a multiple of the kernels' 2 x 128
        cap = p * self.capacity(t, k)
        dest_TK, pair_token, pair_n, local_NL, src_NL = remat.region(
            lambda ids: self._pair_maps(ids, el, p, cr, kl), self.remat_region_name("pair_slots"),
            recompute=False)(ids_TK)
        remat.recompute_needs_tensor(dest_TK, pair_token, pair_n, local_NL, src_NL)
        dt = w13.dtype
        send_x = moe_dispatch_autograd(x_TD.to(dt).contiguous(), pair_token, dest_TK)          # [P * Cr, D]
        score_NL = scores_TK.to(torch.float32).repeat_interleave(k, 0).gather(1, src_NL)
        score_NL = torch.where(local_NL < el, score_NL, 0.0)
        meta_N = torch.cat([local_NL.to(torch.float32), score_NL], -1)                         # [T*K, 2*Kl]
        empty = torch.cat([meta_N.new_full((1, kl), float(el)), meta_N.new_zeros(1, kl)], -1)
        send_meta = torch.cat([meta_N, empty])[pair_n]
        recv_x = all_to_all_single_autograd(send_x, None, None, self.ep_group)
        recv_meta = all_to_all_single_autograd(send_meta, None, None, self.ep_group)
        local_ML = recv_meta[:, :kl].detach().round().to(torch.int64).clamp(0, el)
        rscore_ML = recv_meta[:, kl:].contiguous()
        rdest_ML, slot_pair = remat.region(lambda lm: self._recv_maps(lm, el, cap),
                                           self.remat_region_name("recv_slots"), recompute=False)(local_ML)
        remat.recompute_needs_tensor(rdest_ML, slot_pair)
        x_local = moe_dispatch_autograd(recv_x.contiguous(), slot_pair, rdest_ML).view(el, cap, d)
        y_local = self._experts(x_local, w13, w2)
        y_pair = moe_combine_autograd(y_local.reshape(el * cap, d).contiguous(), rscore_ML, rdest_ML, slot_pair)
        back = all_to_all_single_autograd(y_pair.to(dt), None, None, self.ep_group)            # [P * Cr, D]
        return moe_collect_autograd(back.contiguous(), dest_TK, pair_token).to(x_TD.dtype)

    def forward(self, x_TD: torch.Tensor, topk_scores_TK: torch.Tensor, topk_expert_ids_TK: torch.Tensor,
                num_local_tokens_per_expert_E: torch.Tensor, *, padding_mask_T: torch.Tensor | None = None) -> torch.Tensor:
        del num_local_tokens_per_expert_E, padding_mask_T
        if self.dispatch_kernel == "nki" and x_TD.device.type == "neuron":
            if self.ep_group is not None and self.ep_ranks_per_token is not None:
                return self._forward_nki_pairs(x_TD, topk_scores_TK, topk_expert_ids_TK)
            return self._forward_nki_dispatch(x_TD, topk_scores_TK, topk_expert_ids_TK)
        if self.ep_group is not None and self.ep_ranks_per_token is not None:
            return self._forward_ep_pairs(x_TD, topk_scores_TK, topk_expert_ids_TK, _local(self.w13.weight),
                                          _local(self.w2.weight))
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
        w13, w2 = _local(self.w13.weight), _local(self.w2.weight)                  # [E_local, 2, F, D], [E_local, D, F]
        x_ND = x_TD[token_N].to(w13.dtype)
        buf = x_TD.new_zeros(e * c + 1, d, dtype=w13.dtype).index_copy(0, dest_N, x_ND)
        x_ECD = buf[:-1].view(e, c, d)
        if self.ep_group is None:
            y_ECD = self._experts(x_ECD, w13, w2)
        else:
            y_ECD = self._experts_ep(x_ECD, w13, w2)
        y_ND = torch.cat([y_ECD.reshape(e * c, d), y_ECD.new_zeros(1, d)])[dest_N]
        y_ND = (y_ND * topk_scores_TK.reshape(-1, 1).to(torch.float32)).to(x_TD.dtype)
        return torch.zeros_like(x_TD).index_add(0, token_N, y_ND)
