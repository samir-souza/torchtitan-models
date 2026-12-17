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
    local = xb.cumsum(1, dtype=x.dtype)
    offsets = local[:, -1].cumsum(0, dtype=x.dtype) - local[:, -1]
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
        ep_chunks: int = 1
        """NKI one-copy-per-destination path: split the micro-batch's tokens into this many independent chunks
        (dispatch -> all-to-all -> experts -> all-to-all -> collect each), so the compiled graph can overlap one
        chunk's all-to-alls with another chunk's compute. The token count must divide by it."""
        dispatch_kernel: str = "pytorch"
        """``pytorch``: indexed copy into the slot buffer and indexed add back (lowered onto GpSimd, the slowest part
        of the compiled MoE backward); ``nki``: the indirect-DMA dispatch / combine kernels (``nki_moe_dispatch``)
        on Neuron tensors, with gathers in both directions (PyTorch references elsewhere). With expert parallelism
        and ``ep_ranks_per_token``, when every local expert can take every received pair (``E_l`` experts x
        ``P * capacity`` slots >= the ``P * Cr`` received pairs, e.g. capacity factor 1 under the fake balanced gate)
        the receiver needs no slot map: its experts run as one dense MLP over the received pairs
        (``_experts_pair_slots``)."""
        expert_kernel: str = "pytorch"
        """``pytorch``: batched einsums; ``nki``: the NKI SwiGLU expert-MLP kernels (``nki_experts.expert_mlp_nki``,
        forward + backward) on Neuron tensors with a SwiGLU activation (einsums elsewhere). Not used by the
        pair-slot receiver (``_experts_pair_slots``: dense matmuls, faster there)."""

    def __init__(self, config: Config):
        super().__init__(config)
        self.capacity_factor = config.capacity_factor
        self.num_experts = config.w13.group_size
        self.last_dropped = 0
        self.ep_group = None  # set by Qwen35TrnModel.parallelize when expert parallelism is on
        self.ep_ranks_per_token = config.ep_ranks_per_token
        if config.ep_chunks < 1:
            raise ValueError(f"ep_chunks must be >= 1, got {config.ep_chunks}")
        self.ep_chunks = config.ep_chunks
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
        return tuple(m.long() for m in self._pair_assign(ids_TK, el, p, cr, kl)[:3])

    def _pair_assign(self, ids_TK: torch.Tensor, el: int, p: int, cr: int, kl: int, with_local: bool = True):
        """``_pair_slots`` (int32 maps) plus ``count_P`` [P] int32: pairs kept per destination rank (its rows
        ``0 .. count - 1`` of the send buffer are used, the rest are empty), and ``offsets`` [ceil(T / 128), P] fp32:
        pairs per destination from the tokens before each 128-token block.

        Lowering for Neuron (the integer version ran ~2.4 ms, mostly on GpSimd): a token sends at most one pair to a
        rank, so a pair's slot is the number of earlier TOKENS sending to that rank: an exclusive cumsum over the T
        tokens of the [T, P] "sends to rank" mask (not over the T * K assignments), computed as small-integer
        matmuls (exact: 0/1 inputs, block sums <= 128 in bf16, block offsets in fp32) in a [token % 128, token //
        128] layout so that the matmul contracts over 128 tokens. Small integers are carried in float (exact) so the
        elementwise work runs on Vector / Scalar. No sort: a token's valid local experts on a rank are placed by
        rank among themselves (ascending local id, as a stable sort puts them); unused columns get ``local = el``,
        ``src = 0``. ``with_local=False``: ``local_NL`` / ``src_NL`` are not computed (None)."""
        t, k = ids_TK.shape
        dev = ids_TK.device
        f32 = torch.float32
        blk = 128
        nb = -(-t // blk)
        ids = ids_TK.to(torch.int32)
        rank_TK = torch.div(ids, el, rounding_mode="trunc")                       # ids >= 0
        lid_TK = ids - rank_TK * el
        same = rank_TK[:, :, None] == rank_TK[:, None, :]                         # [T, K, K]: same destination
        first_TK = ~torch.tril(same, -1).any(-1)                                   # no earlier slot to that rank
        # [token % 128, token // 128, K] layout (tokens padded to whole blocks with rank -1: no pairs)
        rank_f = torch.nn.functional.pad(rank_TK.to(f32), (0, 0, 0, nb * blk - t), value=-1.0)
        rank_IBK = rank_f.view(nb, blk, k).transpose(0, 1)
        onehot = rank_IBK[..., None] == torch.arange(p, dtype=f32, device=dev)         # [128, nb, K, P]
        sends = onehot.any(2).to(torch.bfloat16)                                   # [128, nb, P]: token -> rank
        tril = torch.ones(blk, blk, dtype=torch.bfloat16, device=dev).tril()
        incl = (tril @ sends.reshape(blk, nb * p)).view(blk, nb, p).to(f32)        # within-block inclusive cumsum
        totals = incl[-1]                                                          # [nb, P] pairs per block
        offsets = torch.ones(nb, nb, dtype=f32, device=dev).tril(-1) @ totals      # exclusive over blocks
        before = incl - sends.to(f32) + offsets                                    # earlier tokens -> rank
        slot_IBK = (onehot * before[:, :, None, :]).sum(-1)                        # [128, nb, K]
        slot_TK = slot_IBK.transpose(0, 1).reshape(nb * blk, k)[:t]
        count_P = (offsets[-1] + totals[-1]).clamp(max=cr).to(torch.int32)
        keep = first_TK & (slot_TK < cr)
        dest_N = torch.where(keep, rank_TK * cr + slot_TK.to(torch.int32), p * cr).reshape(-1)
        if not torch.compiler.is_compiling():
            self.last_dropped = int((first_TK & ~keep).sum())                    # dropped (token, rank) pairs
        if not with_local:
            return dest_N, None, None, count_P, offsets

        # column of assignment j: its rank by local id among the token's experts on the same destination
        lid_f = lid_TK.to(f32)
        pos_TK = (same & (lid_f[:, None, :] < lid_f[:, :, None])).sum(-1, dtype=f32)   # [T, j]
        cols = torch.arange(kl, dtype=f32, device=dev)
        sel = same[..., None] & (pos_TK[:, None, :, None] == cols)                  # [T, k, j, c]
        local_NL = (sel * lid_f[:, None, :, None]).sum(2) + (~sel.any(2)) * float(el)
        src_NL = (sel * torch.arange(k, dtype=f32, device=dev)[:, None]).sum(2)
        return (dest_N, local_NL.reshape(t * k, kl).to(torch.int32), src_NL.reshape(t * k, kl).to(torch.int32),
                count_P, offsets)

    def _recv_slots(self, local_ML: torch.Tensor, el: int, cap: int) -> torch.Tensor:
        """Receiver side: row of each (received pair, column) assignment in the ``[E_l * cap + 1]`` expert buffer."""
        return self._recv_assign(local_ML, el, cap)[0].long()

    def _recv_assign(self, local_ML: torch.Tensor, el: int, cap: int):
        """``_recv_slots`` (int32, flat) plus ``count_E`` [E_l] int32: slots used per local expert (rows
        ``0 .. count - 1`` of its block)."""
        e_N = local_ML.reshape(-1).to(torch.int32)
        onehot = (e_N[:, None] == torch.arange(el, dtype=torch.int32, device=e_N.device)).to(torch.int32)
        slot_N = (blocked_cumsum(onehot) * onehot).sum(-1, dtype=torch.int32) - 1
        rdest = torch.where((e_N < el) & (slot_N < cap), e_N * cap + slot_N, el * cap)
        return rdest, onehot.sum(0, dtype=torch.int32).clamp(max=cap)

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
        empty), ``pair_n`` [P * Cr] int32 (carrying assignment, ``T * K`` = empty), ``local_NL``, ``src_NL`` (int32).
        The inverse is an indirect-DMA scatter (``moe_scatter_index``; an XLA scatter of the T * K entries took
        ~19 ms on GpSimd) whose unwritten rows are masked by the per-destination pair counts."""
        from torchtitan_models.models.qwen3_5.kernels.nki_moe_dispatch import moe_scatter_index

        t, k = ids_TK.shape
        dest_N, local_NL, src_NL, count_P, _ = self._pair_assign(ids_TK, el, p, cr, kl)
        pair_n, pair_token = self._pair_inverse(dest_N, count_P, t, k, p, cr)
        return dest_N.view(t, k), pair_token, pair_n, local_NL, src_NL

    def _pair_dest(self, ids_TK: torch.Tensor, el: int, p: int, cr: int, kl: int):
        """``_forward_nki_pairs``' retained maps: ``dest_N`` [T*K] (``_pair_assign``) and ``pair_token`` [P * Cr]
        (``_pair_inverse``), int32."""
        t, k = ids_TK.shape
        dest_N, _, _, count_P, offsets = self._pair_assign(ids_TK, el, p, cr, kl, with_local=False)
        # the inverse scatter in 4 independent parts of T / 4 tokens; a row's part from the block offsets
        bounds = torch.stack([offsets[q * (t // 512)] for q in (1, 2, 3)]) if t % 512 == 0 else None
        return dest_N, self._pair_inverse(dest_N, count_P, t, k, p, cr, bounds)[1]

    @staticmethod
    def _pair_meta(route_MK: torch.Tensor, el: int, cr: int, kl: int) -> torch.Tensor:
        """Metadata of each pair row from its token's K expert ids, K scores and a 1 (``route_MK`` [P * Cr, 2K + 1]
        fp32, zero rows for empty pairs): per column ``E_l - local id`` (0 = none) of the token's experts on the
        row's destination rank (``row // Cr``), ascending local id (as ``_pair_slots``), then their scores.
        Elementwise in pair-row space."""
        m = route_MK.shape[0]
        k = (route_MK.shape[1] - 1) // 2
        dev = route_MK.device
        ids, scores, used = route_MK[:, :k].detach(), route_MK[:, k:2 * k], route_MK[:, 2 * k:].detach() > 0
        rank = torch.floor(ids / el)
        lid = ids - rank * el
        dest = torch.floor(torch.arange(m, dtype=torch.float32, device=dev) / cr)
        on = (rank == dest[:, None]) & used                                               # [M, K] experts there
        pos = (on[:, None, :] & (lid[:, None, :] < lid[:, :, None])).sum(-1, dtype=torch.float32)  # [M, K]
        sel = on[..., None] & (pos[..., None] == torch.arange(kl, dtype=torch.float32, device=dev))  # [M, K, Kl]
        enc = (sel * (el - lid)[..., None]).sum(1)
        return torch.cat([enc, (sel * scores[..., None]).sum(1)], -1)

    @staticmethod
    def _pair_inverse(dest_N: torch.Tensor, count_P: torch.Tensor, t: int, k: int, p: int, cr: int,
                      bounds: torch.Tensor | None = None):
        """Inverse of ``dest_N``: ``pair_n`` [P * Cr] int32 (``T * K`` = empty row) and ``pair_token`` (``T`` =
        empty), by an indirect-DMA scatter whose unwritten rows are masked by the per-destination counts.
        ``bounds`` [3, P]: pairs per destination from the tokens before T/4, T/2, 3T/4: the scatter runs in 4
        parts (``moe_scatter_index(n_parts=4)``) and row (j, s) is taken from the part its token is in."""
        from torchtitan_models.models.qwen3_5.kernels.nki_moe_dispatch import moe_scatter_index

        dev = dest_N.device
        values = torch.arange(t * k, dtype=torch.int32, device=dev)
        slots = torch.arange(cr, dtype=torch.int32, device=dev)
        if bounds is None:
            pair_n = moe_scatter_index(values, dest_N, p * cr)
        else:
            parts = moe_scatter_index(values, dest_N, p * cr, 4).view(4, p, cr)
            part = (slots.to(torch.float32) >= bounds[:, :, None]).sum(0)                  # [P, Cr] in 0..3
            pair_n = parts[0]
            for q in range(1, 4):
                pair_n = torch.where(part == q, parts[q], pair_n)
            pair_n = pair_n.reshape(-1)
        used = (slots < count_P[:, None]).reshape(-1)
        pair_n = torch.where(used, pair_n, t * k)
        return pair_n, torch.div(pair_n, k, rounding_mode="trunc")

    def _recv_maps(self, local_ML: torch.Tensor, el: int, cap: int):
        """``_recv_slots`` as ``rdest_ML`` [M, Kl] int32 (expert slot per received (pair, column), ``E_l * cap`` =
        none) plus its inverse ``slot_pair`` [E_l * cap] int32 (received pair of each slot, ``M`` = empty) and
        ``slot_n`` [E_l * cap] int32 (received (pair, column) of each slot, ``M * Kl`` = empty)."""
        from torchtitan_models.models.qwen3_5.kernels.nki_moe_dispatch import moe_scatter_index

        m, kl = local_ML.shape
        rdest, count_E = self._recv_assign(local_ML, el, cap)
        dev = local_ML.device
        slot_n = moe_scatter_index(torch.arange(m * kl, dtype=torch.int32, device=dev), rdest, el * cap)
        used = (torch.arange(cap, dtype=torch.int32, device=dev) < count_E[:, None]).reshape(-1)
        slot_n = torch.where(used, slot_n, m * kl)
        return rdest.view(m, kl), slot_n // kl, slot_n

    def _forward_nki_pairs(self, x_TD, scores_TK, ids_TK) -> torch.Tensor:
        """``_forward_ep_pairs`` with the NKI gather kernels: every indexed copy is a row gather through a slot map
        built once per micro-step (send = dispatch, receiver slots = dispatch, per-pair weighted sum = combine,
        per-token sum of the returned pairs = collect). Metadata per pair row: [P*Cr, 2*Kl] fp32, the local expert ids
        sent as ``E_l - id`` (an empty pair row, gathered as zeros, decodes to "none") and the scores, selected per
        column from the token's K scores gathered with the token rows (pair-row space: no [T*K]-row work per step)."""
        from torch.distributed._functional_collectives import all_to_all_single_autograd

        from torchtitan_models.models.qwen3_5.kernels.nki_moe_dispatch import (
            moe_collect_autograd,
            moe_combine_autograd,
            moe_dispatch,
            moe_dispatch_autograd,
            moe_dispatch_pair_autograd,
        )

        t, d = x_TD.shape
        k = ids_TK.shape[1]
        w13, w2 = _local(self.w13.weight), _local(self.w2.weight)
        e, el = self.num_experts, w13.shape[0]
        p, kl = e // el, min(k, el)
        cr = self._pair_capacity(t, p, 256 // math.gcd(256, p))   # P * Cr rows: a multiple of the kernels' 2 x 128
        cap = p * self.capacity(t, k)
        m = p * cr
        if cap >= m:   # pair-slot experts: weights in [contraction, out] layout, transposed first (off the path)
            f = w13.shape[2]
            w13_t = w13.reshape(el * 2 * f, d).t().contiguous()                               # [D, E_l * 2F]
            w2_t = w2.permute(0, 2, 1).reshape(el * f, d)                                     # [E_l * F, D]
        # retained (computed once per micro-step, kept for the backward): the pair maps
        dest_N, pair_token = remat.region(lambda ids: self._pair_dest(ids, el, p, cr, kl),
                                          self.remat_region_name("pair_slots"), recompute=False)(ids_TK)
        remat.recompute_needs_tensor(dest_N, pair_token)
        dest_TK = dest_N.view(t, k)
        dt = w13.dtype
        # one kernel: the token rows [P * Cr, D] and the token's K expert ids, K scores and a 1 (row used) per pair row
        f32 = torch.float32
        route_TK = torch.cat([ids_TK.to(f32), scores_TK.to(f32), x_TD.new_ones(t, 1, dtype=f32)], -1)  # ids exact
        send_x, route_MK = moe_dispatch_pair_autograd(x_TD.to(dt).contiguous(), pair_token, dest_TK,
                                                      route_TK.contiguous())
        send_meta = self._pair_meta(route_MK, el, cr, kl)                                       # [P * Cr, 2*Kl]
        recv_x = all_to_all_single_autograd(send_x, None, None, self.ep_group)
        recv_meta = all_to_all_single_autograd(send_meta, None, None, self.ep_group)
        if cap >= m:
            y_pair = self._experts_pair_slots(recv_x, recv_meta, w13_t, w2_t, el)
        else:
            local_ML = (el - recv_meta[:, :kl].detach()).round().clamp(0, el).to(torch.int32)
            rscore_ML = recv_meta[:, kl:].contiguous()
            rdest_ML, slot_pair, slot_n = remat.region(lambda lm: self._recv_maps(lm, el, cap),
                                                       self.remat_region_name("recv_slots"), recompute=False)(local_ML)
            remat.recompute_needs_tensor(rdest_ML, slot_pair, slot_n)
            x_local = moe_dispatch_autograd(recv_x.contiguous(), slot_pair, rdest_ML).view(el, cap, d)
            y_local = self._experts(x_local, w13, w2)
            # slot-major scores for the combine backward: a row gather (an XLA scatter of the M * Kl scores is slow)
            s_slot = moe_dispatch(rscore_ML.detach().reshape(-1, 1), slot_n).view(-1)
            y_pair = moe_combine_autograd(y_local.reshape(el * cap, d).contiguous(), rscore_ML, rdest_ML, slot_pair,
                                          s_slot)
        back = all_to_all_single_autograd(y_pair.to(dt), None, None, self.ep_group)            # [P * Cr, D]
        return moe_collect_autograd(back.contiguous(), dest_TK, pair_token).to(x_TD.dtype)

    def _experts_pair_slots(self, recv_x: torch.Tensor, recv_meta: torch.Tensor, w13_t: torch.Tensor,
                            w2_t: torch.Tensor, el: int) -> torch.Tensor:
        """Receiver side when every local expert can take every received pair (``cap >= M``: neither layout drops
        anything): the score-weighted sum over the local experts of each received pair, without slot maps or
        gathers. With ``S[m, e]`` the pair's score for local expert e (0 if not routed there),

            y_pair[m] = sum_e S[m, e] * expert_e(x[m]) = [S * h_1 | ... | S * h_El](x[m]) @ [w2_1 | ... | w2_El]^T

        so the experts are one dense MLP over the received pairs: gate / up of all local experts in one matmul
        (contraction D, E_l * 2F outputs), the score applied to the hidden state, and down projection + combine in
        one matmul (contraction E_l * F, fp32 accumulation). Unrouted (pair, expert) rows have S = 0: zero
        contribution forward, zero hidden gradient backward (no dx / dw contribution), as in the compact layout.
        Numerics: the score multiplies the bf16 hidden state (rounded to bf16 unless it is a power of two) instead
        of the bf16 expert output, and the expert sum is accumulated in fp32 before one rounding (bf16 level).
        ``recv_meta`` [M, 2 Kl]: per column ``E_l - local id`` (fp32) then the score; decoded after the gate / up
        matmul is issued (it only needs ``recv_x``). ``w13_t`` [D, E_l * 2F] = w13 as [E_l * 2F, D] transposed,
        ``w2_t`` [E_l * F, D] = [w2_1 | ... | w2_El]^T."""
        f = w2_t.shape[0] // el
        m, kl = recv_x.shape[0], recv_meta.shape[1] // 2
        gu = recv_x @ w13_t                                                               # [M, E_l * 2F]
        local_ML = (el - recv_meta[:, :kl].detach()).round().clamp(0, el)
        match = local_ML[:, :, None] == torch.arange(el, dtype=local_ML.dtype, device=local_ML.device)  # [M, Kl, E_l]
        s_ME = (match * recv_meta[:, kl:, None]).sum(1)                                   # [M, E_l] fp32
        gate, up = gu.view(m, el, 2, f).unbind(2)                                         # backward: a stack
        h = self.activation_fn._activation_fn(gate, up)                                   # [M, E_l, F]
        hs = (h * s_ME[:, :, None]).to(h.dtype)
        return hs.reshape(m, el * f) @ w2_t                                               # [M, D]

    def forward(self, x_TD: torch.Tensor, topk_scores_TK: torch.Tensor, topk_expert_ids_TK: torch.Tensor,
                num_local_tokens_per_expert_E: torch.Tensor, *, padding_mask_T: torch.Tensor | None = None) -> torch.Tensor:
        del num_local_tokens_per_expert_E, padding_mask_T
        if self.dispatch_kernel == "nki" and x_TD.device.type == "neuron":
            if self.ep_group is not None and self.ep_ranks_per_token is not None:
                n = self.ep_chunks
                if n == 1:
                    return self._forward_nki_pairs(x_TD, topk_scores_TK, topk_expert_ids_TK)
                if x_TD.shape[0] % n:
                    raise ValueError(f"{x_TD.shape[0]} tokens do not split into ep_chunks={n}")
                return torch.cat([self._forward_nki_pairs(x, s, i) for x, s, i in
                                  zip(x_TD.chunk(n), topk_scores_TK.chunk(n), topk_expert_ids_TK.chunk(n))])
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
