# Created by Neuron Agentic Development (NAD)
"""NKI backward of the chunked gated delta rule (GDN, Qwen3.5 linear attention) on Trainium2.

``gdn_bwd`` is an ``@nki.jit`` kernel computing (dq, dk, dv, dg, dbeta) of ``sum(grad_out * out)`` for the
forward of nkilib's ``gdn_cte`` (same contract: q, k ``[B, Hk, S, Dk]`` L2-normalized, q scaled on device by
``scale``, v ``[B, Hv, S, Dv]``, per-token log decay g and beta ``[B, Hv, S]`` fp32, GQA head h -> key head
h // (Hv // Hk), zero initial state, final state not an output). It implements, on device, the explicit chunked
backward specified by ``gdn_bwd.gdn_backward`` (the oracle).

Per LANE (one (batch, value head) pair; lanes are split across the programs of the launch grid like gdn_cte):

  GROUP GATES  (per group of chunks, once, shared by both sweeps)
      log_G = cumsum(g) per chunk (one vector instruction per group); the masked row broadcast -log_G_j + (-1e9
      above the diagonal) is built by the DMA engines (private-HBM round trip + dma_compute), so M = exp(it + G_i)
      is ONE scalar-engine instruction per chunk; every per-token gate column (E, W, L, beta*E, ...) is ONE
      instruction per group on a (CHUNK, group) tile.
  FORWARD SWEEP  (Schur inverse of nkilib ``gdn_cte_schur``)
      per group: M, A = beta M (k k^T), the level-major Schur-complement merge giving T = (I + A)^-1, with every
      elementwise step and PSUM evacuation issued ONCE per group (bf16 masks on the vector engine's fast path).
      The chunk step is AFFINE in the state, S1 = L S0 + Xi^T S0 + K~^T (beta v) with K~ = T^T (W k) and
      Xi = (-beta E k)^T K~ state-independent, so the recurrence is one matmul pair plus the fp32 state update;
      delta^T is rebuilt off the chain. Groups are pipelined: the state-independent prep of the next groups runs
      alongside the current group's recurrence. Kept on chip for the reverse sweep: S0 (fp32, for dL), S0^T,
      delta^T, T, W k, K~ (bf16), M and A (fp32).
  REVERSE SWEEP  chunks last -> first, carrying dS (fp32 + bf16 operand copy; 0 after the last chunk)
      state-independent stage (level-major over the group, batched evacuations): scale*(q k^T)*M, QKm^T dO (hi and
      lo bf16 parts), dO S0^T, dO delta^T, P = (dO delta^T) * M, dq (complete), K~^T, c0 = T^T QKm^T dO and
      F = K~^T (-beta E k).
      dS chain (affine as well): dS0 = L dS + Psi + F^T dS, Psi = (q_s E)^T dO + (-beta E k)^T c0, i.e. one matmul
      plus the fp32 update per chunk.
      Off the chain: db = K~ dS + T^T QKm^T dO, db^T, dS^T (PE transpose), delta dS^T, db S0^T,
      dA = -(db delta^T) strict, dk, dv.
      Per group tail: dg = reverse cumsum of dG inside each chunk and dbeta, for the whole group at once as fp32
      matmuls with (CHUNK, group) stationaries (triangular ones matrices as the moving operand), stored as rows.
  LANE PIPELINE  the forward sweep of lane i+1 is emitted interleaved with the reverse sweep of lane i (every
      engine executes its queue in program order; the two are independent, so each fills the other's stalls).

All matmul operands are bf16 (q/k L2-normalized, like the forward), PSUM accumulates fp32, every gate quantity,
the carried states and all reductions are fp32; the small reductions feeding dg run as fp32 matmuls.

``gdn_backward_nki`` is the torch launcher (eager or under ``torch.compile``): it builds the constant mask planes,
calls the kernel through ``torch_neuronx.nki_hop.wrap_nki`` and sums dq/dk over the value heads sharing a key head.
"""

from __future__ import annotations

import functools

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np
import torch
from nkilib.core.utils.kernel_assert import kernel_assert
from nkilib.experimental.gdn.gdn_cte_utils import (
    CHUNK,
    COPY_ENGINE,
    IDX_EYE,
    IDX_NEG_OFF,
    IDX_OFF0,
    IDX_UPPER_NEG,
    MAX_HEAD_DIM,
    N_MASKS,
    N_MERGE_LEVELS,
    build_mask_pack,
    group_layout,
    transpose_tile,
)

DEFAULT_GROUP_SIZE = 8
"""Chunks per group (as gdn_cte): the Schur merge levels and the reverse sweep's state-independent stage are
emitted group-wide so sibling chunks fill each other's dependency stalls."""

# Extra planes appended after nkilib's Schur mask pack (planes 0 .. N_MASKS-1).
BIDX_NEG_STRICT = N_MASKS + 0  # -(strictly lower)                 [i, j] = -1 for i > j
BIDX_LOWER_INCL = N_MASKS + 1  # lower incl. diagonal ones         [t, s] =  1 for t >= s (reverse cumsum)
BIDX_STRICT_UPPER = N_MASKS + 2  # strictly upper ones             [t, s] =  1 for t <  s
BIDX_ONES = N_MASKS + 3  # all ones
N_BWD_MASKS = N_MASKS + 4


def build_bwd_mask_pack(chunk_len: int = CHUNK) -> np.ndarray:
    """(N_BWD_MASKS, CHUNK, CHUNK) fp32: nkilib's Schur mask pack followed by the backward's four planes."""
    ones = np.ones((chunk_len, chunk_len), dtype=np.float32)
    extra = np.stack([-np.tril(ones, k=-1), np.tril(ones, k=0), np.triu(ones, k=1), ones], axis=0)
    return np.ascontiguousarray(np.concatenate([build_mask_pack(chunk_len), extra], axis=0).astype(np.float32))


# ----------------------------------------------------------------------------------------------------------------
# Kernel helpers (plain traced functions, inlined into gdn_bwd)
# ----------------------------------------------------------------------------------------------------------------


def _run_interleaved(streams):
    """Emit several independent instruction streams (generators yielding their progress) interleaved: always
    advance the stream that has made the least progress, so they run side by side to the end."""
    active = [[stream, 0.0] for stream in streams]
    while active:
        entry = min(active, key=lambda item: item[1])
        try:
            entry[1] += next(entry[0])
        except StopIteration:
            active.remove(entry)


FP32_TILES_PER_BANK = 4
"""(CHUNK, CHUNK) fp32 tiles per 2 KiB PSUM bank: the batch of one group-wide PSUM evacuation."""


def _bcast_group(plane, n_group_chunks):
    """(CHUNK, CHUNK) constant plane viewed as (CHUNK, n, CHUNK), stride 0 along the chunk axis."""
    return plane.expand_dim(1).broadcast(1, n_group_chunks)


def _transpose_group(src_g, n_group_chunks, compute_dtype):
    """Per-chunk PE transposes of a (CHUNK, n, CHUNK) group tile into ONE bf16 PSUM bank, evacuated by one copy."""
    psum = nl.ndarray((CHUNK, n_group_chunks, CHUNK), dtype=compute_dtype, buffer=nl.psum)
    for member_idx in range(n_group_chunks):
        nisa.nc_transpose(dst=psum[:, member_idx, :], data=src_g[:, member_idx, :], engine=nisa.tensor_engine)
    out = nl.ndarray((CHUNK, n_group_chunks, CHUNK), dtype=compute_dtype, buffer=nl.sbuf)
    nisa.tensor_copy(dst=out, src=psum, engine=COPY_ENGINE)
    return out


def _interleave_gen(streams):
    """``_run_interleaved`` as a generator: emits the streams side by side and passes their progress upward."""
    active = [[stream, 0.0] for stream in streams]
    while active:
        entry = min(active, key=lambda item: item[1])
        try:
            step = next(entry[0])
        except StopIteration:
            active.remove(entry)
            continue
        entry[1] += step
        yield step


def _schur_inverse_group(interaction_g, n_group_chunks, eye_mat, off0, neg_off_masks, compute_dtype, progress=0.0):
    """(I + A)^-1 for every chunk of a group: nkilib gdn_cte_schur's level-major Schur-complement merge, with every
    elementwise step and every PSUM evacuation issued ONCE for the whole group (group tiles (CHUNK, n, CHUNK)).

    Only the strictly lower part of A is read (every mask is strictly lower), so A may carry its diagonal.
    ``interaction_g`` is A in the operand dtype and the masks are operand-dtype 0/+-1 planes: masking is exact,
    and the bf16-in/bf16-out elementwise steps run in the vector engine's fast mode. A generator (``progress`` in total over its yields). Returns (Inv_T, Inv) group tiles in ``compute_dtype``:
    Inv_T[:, m, :] = T_m^T ([j, i] = T[i, j]) and Inv[:, m, :] = T_m.
    """
    n = n_group_chunks
    step = progress / (1 + 2 * len(neg_off_masks))
    halves = []
    for h0 in range(0, n, FP32_TILES_PER_BANK):
        halves.append((h0, min(n, h0 + FP32_TILES_PER_BANK)))
    # Level 0 (block size 1) is elementwise: Inv = I - A * off0.
    masked = nl.ndarray((CHUNK, n, CHUNK), dtype=compute_dtype, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=masked, data1=interaction_g, data2=_bcast_group(off0, n), op=nl.multiply)
    inv_g = nl.ndarray((CHUNK, n, CHUNK), dtype=compute_dtype, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=inv_g, data1=_bcast_group(eye_mat, n), data2=masked, op=nl.subtract)
    inv_t_g = _transpose_group(inv_g, n, compute_dtype)
    yield step
    for level_idx in range(len(neg_off_masks)):
        if level_idx > 0:
            inv_g = _transpose_group(inv_t_g, n, compute_dtype)
        r_g = nl.ndarray((CHUNK, n, CHUNK), dtype=compute_dtype, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=r_g, data1=interaction_g, data2=_bcast_group(neg_off_masks[level_idx], n),
                           op=nl.multiply)
        mid_g = nl.ndarray((CHUNK, n, CHUNK), dtype=compute_dtype, buffer=nl.sbuf)
        for h0, h1 in halves:
            mid_psum = nl.ndarray((CHUNK, h1 - h0, CHUNK), dtype=nl.float32, buffer=nl.psum)
            for member_idx in range(h0, h1):
                nisa.nc_matmul(dst=mid_psum[:, member_idx - h0, :], stationary=r_g[:, member_idx, :],
                               moving=inv_t_g[:, member_idx, :])
            nisa.tensor_copy(dst=mid_g[:, h0:h1, :], src=mid_psum, engine=COPY_ENGINE)
        yield step
        inv_t_next = nl.ndarray((CHUNK, n, CHUNK), dtype=compute_dtype, buffer=nl.sbuf)
        for h0, h1 in halves:
            off_t_psum = nl.ndarray((CHUNK, h1 - h0, CHUNK), dtype=nl.float32, buffer=nl.psum)
            for member_idx in range(h0, h1):
                nisa.nc_matmul(dst=off_t_psum[:, member_idx - h0, :], stationary=inv_g[:, member_idx, :],
                               moving=mid_g[:, member_idx, :])
            nisa.tensor_tensor(dst=inv_t_next[:, h0:h1, :], data1=inv_t_g[:, h0:h1, :], data2=off_t_psum, op=nl.add)
        inv_t_g = inv_t_next
        yield step
    # T itself (natural orientation): K~ = T^T (W k) and the reverse sweep's T^T products.
    inv_final_g = _transpose_group(inv_t_g, n, compute_dtype)
    return inv_t_g, inv_final_g


def _group_gates(g_log_row_view, beta_row_view, gate_scratch, upper_neg, batch_idx, v_head_idx, chunk_base,
                 n_group_chunks, scale):
    """Every gate quantity of one group of chunks, computed once and shared by both sweeps.

    Returns a dict of fp32 tiles: ``neg_log_diff`` (CHUNK, n, CHUNK) with [p, m, j] = -log_G of chunk m at token j
    plus the -inf stand-in above the diagonal (j > p): built by the DMA engines (exp(it + log_G_p) is M), and
    (CHUNK, n) per-token columns ``log_g``, ``beta``, ``e`` = exp(G), ``w`` =
    exp(G_last - G), ``l`` = exp(G_last) (constant down the partitions), ``be`` = beta E, ``nbe`` = -beta E,
    ``se`` = scale E, ``inv_beta`` = 1 / beta.
    """
    n = n_group_chunks
    g_rows = nl.ndarray((n, CHUNK), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=g_rows, src=g_log_row_view[batch_idx, v_head_idx, chunk_base : chunk_base + n, :],
                  dge_mode=nisa.dge_mode.none)
    # Rows 0..n-1: log_G per chunk (prefix sum along the free axis); rows n..2n-1: beta. One PE transpose gives
    # both as per-token columns.
    gb_rows = nl.ndarray((2 * n, CHUNK), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar_cumulative(dst=gb_rows[0:n, :], src=g_rows, op0=nl.multiply, imm0=1.0, op1=nl.add)
    nisa.dma_copy(dst=gb_rows[n : 2 * n, :], src=beta_row_view[batch_idx, v_head_idx, chunk_base : chunk_base + n, :],
                  dge_mode=nisa.dge_mode.none)
    # -log_G rows, broadcast to every partition and masked, entirely on the DMA engines: SBUF -> private HBM, then
    # a partition-stride-0 read summed with the strictly-upper -1e9 plane (dma_compute).
    neg_rows = nl.ndarray((n, CHUNK), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar_cumulative(dst=neg_rows, src=g_rows, op0=nl.multiply, imm0=-1.0, op1=nl.add)
    nisa.dma_copy(dst=gate_scratch[chunk_base : chunk_base + n, :], src=neg_rows)
    neg_log_diff = nl.ndarray((CHUNK, n, CHUNK), dtype=nl.float32, buffer=nl.sbuf)
    for member_idx in range(n):
        nisa.dma_compute(dst=neg_log_diff[:, member_idx, :],
                         srcs=[gate_scratch.ap(pattern=[[0, CHUNK], [1, CHUNK]],
                                               offset=(chunk_base + member_idx) * CHUNK),
                               upper_neg],
                         reduce_op=nl.add)
    # -log_G_last of each chunk on every partition.
    neg_log_g_last = nl.ndarray((CHUNK, n), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=neg_log_g_last, src=gate_scratch.ap(pattern=[[0, CHUNK], [CHUNK, n]],
                                                          offset=chunk_base * CHUNK + CHUNK - 1))
    cols = transpose_tile(gb_rows, 2 * n, CHUNK)
    log_g = cols[:, 0:n]
    beta = cols[:, n : 2 * n]
    e = nl.ndarray((CHUNK, n), dtype=nl.float32, buffer=nl.sbuf)
    nisa.activation(dst=e, op=nl.exp, data=log_g)
    neg_log_w = nl.ndarray((CHUNK, n), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=neg_log_w, data1=neg_log_g_last, data2=log_g, op=nl.add)
    w = nl.ndarray((CHUNK, n), dtype=nl.float32, buffer=nl.sbuf)
    nisa.activation(dst=w, op=nl.exp, data=neg_log_w, scale=-1.0)
    l_col = nl.ndarray((CHUNK, n), dtype=nl.float32, buffer=nl.sbuf)
    nisa.activation(dst=l_col, op=nl.exp, data=neg_log_g_last, scale=-1.0)
    be = nl.ndarray((CHUNK, n), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=be, data1=e, data2=beta, op=nl.multiply)
    nbe = nl.ndarray((CHUNK, n), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=nbe, data=be, op0=nl.multiply, operand0=-1.0)
    se = nl.ndarray((CHUNK, n), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=se, data=e, op0=nl.multiply, operand0=scale)
    inv_beta = nl.ndarray((CHUNK, n), dtype=nl.float32, buffer=nl.sbuf)
    nisa.reciprocal(dst=inv_beta, data=beta)
    return dict(neg_log_diff=neg_log_diff, log_g=log_g, beta=beta, e=e, w=w, l=l_col, be=be, nbe=nbe, se=se, inv_beta=inv_beta)


# ----------------------------------------------------------------------------------------------------------------
# Kernel
# ----------------------------------------------------------------------------------------------------------------


@nki.jit
def gdn_bwd(
    query: nl.NkiTensor,
    key: nl.NkiTensor,
    value: nl.NkiTensor,
    g_log: nl.NkiTensor,
    beta: nl.NkiTensor,
    grad_out: nl.NkiTensor,
    mask_pack: nl.NkiTensor,
    scale: float = 1.0,
    group_size: int = DEFAULT_GROUP_SIZE,
):
    """
    Backward of the chunked gated delta rule (zero initial state, final state not an output).

    Dimensions:
        B: batch, Hk: key/query heads, Hv: value heads (multiple of Hk), S: sequence (multiple of CHUNK=128),
        Dk, Dv: head dims (<= 128).

    Args:
        query (nl.NkiTensor): [B, Hk, S, Dk] bf16, L2-normalized (NOT pre-scaled). Its dtype is the matmul dtype.
        key (nl.NkiTensor): [B, Hk, S, Dk], L2-normalized, same dtype as query.
        value (nl.NkiTensor): [B, Hv, S, Dv], same dtype as query.
        g_log (nl.NkiTensor): [B, Hv, S] fp32 per-token log decay (negative).
        beta (nl.NkiTensor): [B, Hv, S] fp32 in (0, 1).
        grad_out (nl.NkiTensor): [B, Hv, S, Dv] gradient of the forward output, same dtype as query.
        mask_pack (nl.NkiTensor): [N_BWD_MASKS, CHUNK, CHUNK] fp32, from ``build_bwd_mask_pack()``.
        scale (float): query scale (Dk ** -0.5), applied on device.
        group_size (int): chunks per group.

    Returns:
        dq (nl.NkiTensor): [B, Hv, S, Dk] fp32, PER VALUE HEAD (the launcher sums the GQA group).
        dk (nl.NkiTensor): [B, Hv, S, Dk] fp32, per value head.
        dv (nl.NkiTensor): [B, Hv, S, Dv] fp32.
        dg (nl.NkiTensor): [B, Hv, S] fp32.
        dbeta (nl.NkiTensor): [B, Hv, S] fp32.
    """
    batch, n_k_heads, seqlen, key_head_dim = query.shape
    n_v_heads = value.shape[1]
    value_head_dim = value.shape[-1]
    kernel_assert(key.shape[-1] == key_head_dim, "query and key must have the same head dim")
    kernel_assert(
        key_head_dim <= MAX_HEAD_DIM and value_head_dim <= MAX_HEAD_DIM,
        f"head dims must be at most {MAX_HEAD_DIM}, got {key_head_dim} and {value_head_dim}",
    )
    kernel_assert(seqlen >= CHUNK and seqlen % CHUNK == 0, f"seqlen must be a positive multiple of {CHUNK}")
    kernel_assert(n_v_heads % n_k_heads == 0, "n_v_heads must be divisible by n_k_heads")
    kernel_assert(tuple(grad_out.shape) == tuple(value.shape), "grad_out must have the shape of value")
    kernel_assert(mask_pack.shape[0] == N_BWD_MASKS, f"mask_pack must have {N_BWD_MASKS} planes (build_bwd_mask_pack)")
    kernel_assert(mask_pack.shape[1] == CHUNK and mask_pack.shape[2] == CHUNK, f"mask planes must be {CHUNK}x{CHUNK}")

    v_heads_per_k_head = n_v_heads // n_k_heads
    n_chunks = seqlen // CHUNK
    compute_dtype = query.dtype

    # SPMD: lanes = (batch, value head) pairs, split contiguously across programs (as gdn_cte).
    n_shards = nl.num_programs(axes=0)
    shard_id = nl.program_id(axis=0)
    n_lanes = batch * n_v_heads
    lanes_per_shard, extra_lanes = divmod(n_lanes, n_shards)
    if shard_id < extra_lanes:
        lanes_per_shard += 1
    lane_start = shard_id * (n_lanes // n_shards) + min(shard_id, extra_lanes)

    group_width, n_full_groups, residual = group_layout(n_chunks, group_size)
    groups = []
    for group_idx in range(n_full_groups):
        groups.append((group_idx * group_width, group_width))
    if residual:
        groups.append((n_full_groups * group_width, residual))

    dq_out = nl.ndarray((batch, n_v_heads, seqlen, key_head_dim), dtype=nl.float32, buffer=nl.shared_hbm)
    dk_out = nl.ndarray((batch, n_v_heads, seqlen, key_head_dim), dtype=nl.float32, buffer=nl.shared_hbm)
    dv_out = nl.ndarray((batch, n_v_heads, seqlen, value_head_dim), dtype=nl.float32, buffer=nl.shared_hbm)
    dg_out = nl.ndarray((batch, n_v_heads, seqlen), dtype=nl.float32, buffer=nl.shared_hbm)
    dbeta_out = nl.ndarray((batch, n_v_heads, seqlen), dtype=nl.float32, buffer=nl.shared_hbm)

    query_view = query.reshape((batch, n_k_heads, n_chunks, CHUNK, key_head_dim))
    key_view = key.reshape((batch, n_k_heads, n_chunks, CHUNK, key_head_dim))
    value_view = value.reshape((batch, n_v_heads, n_chunks, CHUNK, value_head_dim))
    grad_view = grad_out.reshape((batch, n_v_heads, n_chunks, CHUNK, value_head_dim))
    g_log_row_view = g_log.reshape((batch, n_v_heads, n_chunks, CHUNK))
    beta_row_view = beta.reshape((batch, n_v_heads, n_chunks, CHUNK))
    dq_view = dq_out.reshape((batch, n_v_heads, n_chunks, CHUNK, key_head_dim))
    dk_view = dk_out.reshape((batch, n_v_heads, n_chunks, CHUNK, key_head_dim))
    dv_view = dv_out.reshape((batch, n_v_heads, n_chunks, CHUNK, value_head_dim))
    dg_row_view = dg_out.reshape((batch, n_v_heads, n_chunks, CHUNK))
    dbeta_row_view = dbeta_out.reshape((batch, n_v_heads, n_chunks, CHUNK))

    def load_plane(idx):
        plane = nl.ndarray((CHUNK, CHUNK), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=plane, src=mask_pack[idx, :, :])
        return plane

    upper_neg = load_plane(IDX_UPPER_NEG)
    eye_mat = load_plane(IDX_EYE)
    off0 = load_plane(IDX_OFF0)
    neg_off_masks = []
    for level in range(N_MERGE_LEVELS - 1):
        neg_off_masks.append(load_plane(IDX_NEG_OFF + level))
    neg_strict = load_plane(BIDX_NEG_STRICT)
    lower_incl = load_plane(BIDX_LOWER_INCL)
    strict_upper = load_plane(BIDX_STRICT_UPPER)
    ones_mat = load_plane(BIDX_ONES)
    ones_col = ones_mat[:, 0:1]

    def operand_copy(plane):
        out = nl.ndarray((CHUNK, CHUNK), dtype=compute_dtype, buffer=nl.sbuf)
        nisa.tensor_copy(dst=out, src=plane, engine=COPY_ENGINE)
        return out

    # The merge's 0/+-1 planes in the operand dtype (exact).
    eye_op = operand_copy(eye_mat)
    off0_op = operand_copy(off0)
    neg_off_ops = []
    for level in range(N_MERGE_LEVELS - 1):
        neg_off_ops.append(operand_copy(neg_off_masks[level]))

    def forward_lane(lane_idx, ctx):
        """Forward sweep of one lane (a generator: yields its progress, in chunks, at emission points)."""
        batch_idx, v_head_idx = divmod(lane_idx, n_v_heads)
        k_head_idx = v_head_idx // v_heads_per_k_head
        gate_scratch = nl.ndarray((n_chunks, CHUNK), dtype=nl.float32, buffer=nl.private_hbm)

        # ======================================================================================================
        # FORWARD SWEEP: per-chunk S0, S0^T, delta^T, T, M and A, kept on chip.
        # ======================================================================================================
        state = nl.ndarray((key_head_dim, value_head_dim), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=state, value=0.0)
        state_operand = nl.ndarray((key_head_dim, value_head_dim), dtype=compute_dtype, buffer=nl.sbuf)
        nisa.memset(dst=state_operand, value=0.0)
        s0_cache = [None] * n_chunks
        s0t_cache = [None] * n_chunks
        delta_t_cache = [None] * n_chunks
        inv_cache = [None] * n_chunks
        decay_cache = [None] * n_chunks
        interaction_cache = [None] * n_chunks
        gate_cache = [None] * len(groups)

        def prefetch_group(group_pos):
            """Gate prep and every load of a group, issued one group AHEAD of its use."""
            chunk_base, n_group_chunks = groups[group_pos]
            gates = _group_gates(g_log_row_view, beta_row_view, gate_scratch, upper_neg, batch_idx, v_head_idx,
                                 chunk_base, n_group_chunks, scale)
            k_tile_g = nl.ndarray((key_head_dim, n_group_chunks, CHUNK), dtype=compute_dtype, buffer=nl.sbuf)
            key_tok_g = nl.ndarray((CHUNK, n_group_chunks, key_head_dim), dtype=compute_dtype, buffer=nl.sbuf)
            value_tok_g = nl.ndarray((CHUNK, n_group_chunks, value_head_dim), dtype=compute_dtype, buffer=nl.sbuf)
            for member_idx in range(n_group_chunks):
                chunk_idx = chunk_base + member_idx
                nisa.dma_transpose(dst=k_tile_g[:, member_idx, :], src=key_view[batch_idx, k_head_idx, chunk_idx, :, :],
                                   dge_mode=nisa.dge_mode.none)
                nisa.dma_copy(dst=key_tok_g[:, member_idx, :], src=key_view[batch_idx, k_head_idx, chunk_idx, :, :],
                              dge_mode=nisa.dge_mode.none)
                nisa.dma_copy(dst=value_tok_g[:, member_idx, :], src=value_view[batch_idx, v_head_idx, chunk_idx, :, :],
                              dge_mode=nisa.dge_mode.none)
            return gates, k_tile_g, key_tok_g, value_tok_g

        loaded = {}

        def get_loaded(group_pos):
            if group_pos not in loaded:
                loaded[group_pos] = prefetch_group(group_pos)
            return loaded[group_pos]

        prep_out = {}

        def prep(group_pos):
            """State-independent part of a group (stage 1, Schur inverse, K~ / Xi / (T Kb')^T): a generator, run
            concurrently with the previous group's recurrence and the next group's prep."""
            chunk_base, n_group_chunks = groups[group_pos]
            gates, k_tile_g, key_tok_g, value_tok_g = get_loaded(group_pos)
            if group_pos + 1 < len(groups):
                get_loaded(group_pos + 1)
            gate_cache[group_pos] = gates
            yield 0.05 * n_group_chunks
            interaction_g = nl.ndarray((CHUNK, n_group_chunks, CHUNK), dtype=nl.float32, buffer=nl.sbuf)
            decay_g = nl.ndarray((CHUNK, n_group_chunks, CHUNK), dtype=nl.float32, buffer=nl.sbuf)
            gates["decay_g"] = decay_g
            fwd_terms = []
            for member_idx in range(n_group_chunks):
                chunk_idx = chunk_base + member_idx
                k_tile = k_tile_g[:, member_idx, :]
                beta_col = gates["beta"][:, member_idx : member_idx + 1]

                # M [i, j] = exp(G_i - G_j) for i >= j, exactly 0 above the diagonal (G_i rides on the bias).
                decay_matrix = decay_g[:, member_idx, :]
                nisa.activation(dst=decay_matrix, op=nl.exp, data=gates["neg_log_diff"][:, member_idx, :],
                                bias=gates["log_g"][:, member_idx : member_idx + 1])
                decay_cache[chunk_idx] = decay_matrix

                # A = beta M (k k^T), lower incl. its diagonal (beta): the merge reads only the strictly lower part.
                key_gram = nl.ndarray((CHUNK, CHUNK), dtype=nl.float32, buffer=nl.psum)
                nisa.nc_matmul(dst=key_gram, stationary=k_tile, moving=k_tile)
                interaction = interaction_g[:, member_idx, :]
                nisa.scalar_tensor_tensor(dst=interaction, data=key_gram, op0=nl.multiply, operand0=beta_col,
                                          op1=nl.multiply, operand1=decay_matrix)
                interaction_cache[chunk_idx] = interaction

                fwd_terms.append(k_tile)
                yield 0.25

            # beta * v, W * k (the state update's decayed keys) and -beta E k: per-token scalings (scalar engine).
            beta_value_g = nl.ndarray((CHUNK, n_group_chunks, value_head_dim), dtype=compute_dtype, buffer=nl.sbuf)
            key_t_g = nl.ndarray((CHUNK, n_group_chunks, key_head_dim), dtype=compute_dtype, buffer=nl.sbuf)
            neg_kb_g = nl.ndarray((CHUNK, n_group_chunks, key_head_dim), dtype=compute_dtype, buffer=nl.sbuf)
            for member_idx in range(n_group_chunks):
                nisa.tensor_scalar(dst=beta_value_g[:, member_idx, :], data=value_tok_g[:, member_idx, :], op0=nl.multiply,
                                   operand0=gates["beta"][:, member_idx : member_idx + 1], engine=nisa.engine.scalar)
                nisa.tensor_scalar(dst=key_t_g[:, member_idx, :], data=key_tok_g[:, member_idx, :], op0=nl.multiply,
                                   operand0=gates["w"][:, member_idx : member_idx + 1], engine=nisa.engine.scalar)
                nisa.tensor_scalar(dst=neg_kb_g[:, member_idx, :], data=key_tok_g[:, member_idx, :], op0=nl.multiply,
                                   operand0=gates["nbe"][:, member_idx : member_idx + 1], engine=nisa.engine.scalar)

            interaction_op_g = nl.ndarray((CHUNK, n_group_chunks, CHUNK), dtype=compute_dtype, buffer=nl.sbuf)
            nisa.tensor_copy(dst=interaction_op_g, src=interaction_g, engine=COPY_ENGINE)
            inv_t_g, inv_final_g = yield from _schur_inverse_group(
                interaction_op_g, n_group_chunks, eye_op, off0_op, neg_off_ops, compute_dtype,
                progress=0.3 * n_group_chunks)

            # The chunk step is AFFINE in the state:  delta = T (beta v - beta E k S0) = T beta v + (T Kb') S0  with
            # Kb' = -beta E k, so  S1 = L S0 + (W k)^T delta = L S0 + Xi^T S0 + K~^T (beta v)  with K~ = T^T (W k)
            # and Xi = Kb'^T K~. Both are state-independent: the recurrence is ONE matmul pair + the state update.
            # delta^T (for the reverse sweep) = S0^T (T Kb')^T + (T beta v)^T, off the chain.
            n = n_group_chunks
            halves = []
            for h0 in range(0, n, FP32_TILES_PER_BANK):
                halves.append((h0, min(n, h0 + FP32_TILES_PER_BANK)))
            kt_g = nl.ndarray((CHUNK, n, key_head_dim), dtype=compute_dtype, buffer=nl.sbuf)          # K~ [t, d]
            tnkb_t_g = nl.ndarray((key_head_dim, n, CHUNK), dtype=compute_dtype, buffer=nl.sbuf)      # (T Kb')^T [d, j]
            for h0, h1 in halves:
                kt_psum = nl.ndarray((CHUNK, h1 - h0, key_head_dim), dtype=nl.float32, buffer=nl.psum)
                for member_idx in range(h0, h1):
                    nisa.nc_matmul(dst=kt_psum[:, member_idx - h0, :], stationary=inv_final_g[:, member_idx, :],
                                   moving=key_t_g[:, member_idx, :])
                nisa.tensor_copy(dst=kt_g[:, h0:h1, :], src=kt_psum, engine=COPY_ENGINE)
                tnkb_psum = nl.ndarray((key_head_dim, h1 - h0, CHUNK), dtype=nl.float32, buffer=nl.psum)
                for member_idx in range(h0, h1):
                    nisa.nc_matmul(dst=tnkb_psum[:, member_idx - h0, :], stationary=neg_kb_g[:, member_idx, :],
                                   moving=inv_t_g[:, member_idx, :])
                nisa.tensor_copy(dst=tnkb_t_g[:, h0:h1, :], src=tnkb_psum, engine=COPY_ENGINE)
            yield 0.05 * n
            xi_g = nl.ndarray((key_head_dim, n, key_head_dim), dtype=compute_dtype, buffer=nl.sbuf)       # Xi [d', d]
            for h0, h1 in halves:
                xi_psum = nl.ndarray((key_head_dim, h1 - h0, key_head_dim), dtype=nl.float32, buffer=nl.psum)
                for member_idx in range(h0, h1):
                    nisa.nc_matmul(dst=xi_psum[:, member_idx - h0, :], stationary=neg_kb_g[:, member_idx, :],
                                   moving=kt_g[:, member_idx, :])
                nisa.tensor_copy(dst=xi_g[:, h0:h1, :], src=xi_psum, engine=COPY_ENGINE)
            gates["kt_g"] = kt_g
            gates["key_t_g"] = key_t_g
            yield 0.05 * n

            prep_out[group_pos] = dict(gates=gates, kt_g=kt_g, xi_g=xi_g, tnkb_t_g=tnkb_t_g, inv_t_g=inv_t_g,
                                       inv_final_g=inv_final_g, beta_value_g=beta_value_g)

        def rec(group_pos):
            """The state recurrence of a group (sequential over its chunks)."""
            chunk_base, n_group_chunks = groups[group_pos]
            po = prep_out.pop(group_pos)
            gates, kt_g, xi_g, tnkb_t_g = po["gates"], po["kt_g"], po["xi_g"], po["tnkb_t_g"]
            inv_t_g, inv_final_g, beta_value_g = po["inv_t_g"], po["inv_final_g"], po["beta_value_g"]
            state, state_operand = carried["state"], carried["state_operand"]
            for member_idx in range(n_group_chunks):
                chunk_idx = chunk_base + member_idx
                gate_last_col = gates["l"][0:key_head_dim, member_idx : member_idx + 1]
                s0_cache[chunk_idx] = state
                inv_cache[chunk_idx] = inv_final_g[:, member_idx, :]
                # The recurrence: K~^T (beta v) (state-independent) then Xi^T S0, then the fp32 / operand update.
                contribution = nl.ndarray((key_head_dim, value_head_dim), dtype=nl.float32, buffer=nl.psum)
                nisa.nc_matmul(dst=contribution, stationary=kt_g[:, member_idx, :], moving=beta_value_g[:, member_idx, :],
                               accumulate=False)
                nisa.nc_matmul(dst=contribution, stationary=xi_g[:, member_idx, :], moving=state_operand,
                               accumulate=True)
                yield 0.03
                state_operand_next = nl.ndarray((key_head_dim, value_head_dim), dtype=compute_dtype, buffer=nl.sbuf)
                nisa.scalar_tensor_tensor(dst=state_operand_next, data=state, op0=nl.multiply,
                                          operand0=gate_last_col, op1=nl.add, operand1=contribution)
                state_next = nl.ndarray((key_head_dim, value_head_dim), dtype=nl.float32, buffer=nl.sbuf)
                nisa.scalar_tensor_tensor(dst=state_next, data=state, op0=nl.multiply, operand0=gate_last_col,
                                          op1=nl.add, operand1=contribution)
                yield 0.03
                # Off the chain: S0^T and delta^T for the reverse sweep.
                s0t_cache[chunk_idx] = transpose_tile(state_operand, key_head_dim, value_head_dim)
                delta_t_psum = nl.ndarray((value_head_dim, CHUNK), dtype=nl.float32, buffer=nl.psum)
                nisa.nc_matmul(dst=delta_t_psum, stationary=state_operand, moving=tnkb_t_g[:, member_idx, :],
                               accumulate=False)
                nisa.nc_matmul(dst=delta_t_psum, stationary=beta_value_g[:, member_idx, :],
                               moving=inv_t_g[:, member_idx, :], accumulate=True)
                delta_t = nl.ndarray((value_head_dim, CHUNK), dtype=compute_dtype, buffer=nl.sbuf)
                nisa.tensor_copy(dst=delta_t, src=delta_t_psum, engine=COPY_ENGINE)
                delta_t_cache[chunk_idx] = delta_t
                state = state_next
                state_operand = state_operand_next
                yield 0.09
            carried["state"], carried["state_operand"] = state, state_operand

        # Group pipeline: prep(g + 1) (and prep(g + 2)) run alongside rec(g); every prep is independent of the state.
        carried = dict(state=state, state_operand=state_operand)
        n_groups = len(groups)
        yield from _interleave_gen([prep(g) for g in range(min(2, n_groups))])
        for group_pos in range(n_groups):
            streams = [rec(group_pos)]
            if group_pos + 2 < n_groups:
                streams.append(prep(group_pos + 2))
            yield from _interleave_gen(streams)

        ctx.update(s0_cache=s0_cache, s0t_cache=s0t_cache, delta_t_cache=delta_t_cache, inv_cache=inv_cache,
                   decay_cache=decay_cache, interaction_cache=interaction_cache, gate_cache=gate_cache)

    def reverse_lane(lane_idx, ctx):
        """Reverse sweep of one lane, from the caches its forward sweep left in ``ctx`` (a generator)."""
        batch_idx, v_head_idx = divmod(lane_idx, n_v_heads)
        k_head_idx = v_head_idx // v_heads_per_k_head
        s0_cache, s0t_cache, delta_t_cache = ctx['s0_cache'], ctx['s0t_cache'], ctx['delta_t_cache']
        inv_cache, decay_cache, interaction_cache = ctx['inv_cache'], ctx['decay_cache'], ctx['interaction_cache']
        gate_cache = ctx['gate_cache']
        # ======================================================================================================
        # REVERSE SWEEP
        # ======================================================================================================
        d_state = nl.ndarray((key_head_dim, value_head_dim), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=d_state, value=0.0)
        d_state_operand = nl.ndarray((key_head_dim, value_head_dim), dtype=compute_dtype, buffer=nl.sbuf)
        nisa.memset(dst=d_state_operand, value=0.0)

        def load_reverse_group(group_pos):
            """Every load of a reverse-sweep group, issued one group AHEAD of its use."""
            chunk_base, n = groups[group_pos]
            q_tile_g = nl.ndarray((key_head_dim, n, CHUNK), dtype=compute_dtype, buffer=nl.sbuf)
            k_tile_g = nl.ndarray((key_head_dim, n, CHUNK), dtype=compute_dtype, buffer=nl.sbuf)
            go_tile_g = nl.ndarray((value_head_dim, n, CHUNK), dtype=compute_dtype, buffer=nl.sbuf)
            q_tok_g = nl.ndarray((CHUNK, n, key_head_dim), dtype=compute_dtype, buffer=nl.sbuf)
            k_tok_g = nl.ndarray((CHUNK, n, key_head_dim), dtype=compute_dtype, buffer=nl.sbuf)
            v_tok_g = nl.ndarray((CHUNK, n, value_head_dim), dtype=compute_dtype, buffer=nl.sbuf)
            go_tok_g = nl.ndarray((CHUNK, n, value_head_dim), dtype=compute_dtype, buffer=nl.sbuf)
            for member_idx in range(n):
                chunk_idx = chunk_base + member_idx
                nisa.dma_transpose(dst=q_tile_g[:, member_idx, :], src=query_view[batch_idx, k_head_idx, chunk_idx, :, :],
                                   dge_mode=nisa.dge_mode.none)
                nisa.dma_transpose(dst=k_tile_g[:, member_idx, :], src=key_view[batch_idx, k_head_idx, chunk_idx, :, :],
                                   dge_mode=nisa.dge_mode.none)
                nisa.dma_transpose(dst=go_tile_g[:, member_idx, :], src=grad_view[batch_idx, v_head_idx, chunk_idx, :, :],
                                   dge_mode=nisa.dge_mode.none)
                nisa.dma_copy(dst=q_tok_g[:, member_idx, :], src=query_view[batch_idx, k_head_idx, chunk_idx, :, :],
                              dge_mode=nisa.dge_mode.none)
                nisa.dma_copy(dst=k_tok_g[:, member_idx, :], src=key_view[batch_idx, k_head_idx, chunk_idx, :, :],
                              dge_mode=nisa.dge_mode.none)
                nisa.dma_copy(dst=v_tok_g[:, member_idx, :], src=value_view[batch_idx, v_head_idx, chunk_idx, :, :],
                              dge_mode=nisa.dge_mode.none)
                nisa.dma_copy(dst=go_tok_g[:, member_idx, :], src=grad_view[batch_idx, v_head_idx, chunk_idx, :, :],
                              dge_mode=nisa.dge_mode.none)

            return q_tile_g, k_tile_g, go_tile_g, q_tok_g, k_tok_g, v_tok_g, go_tok_g

        next_loaded = load_reverse_group(len(groups) - 1)
        for group_rpos in range(len(groups)):
            group_pos = len(groups) - 1 - group_rpos
            chunk_base, n_group_chunks = groups[group_pos]
            gates = gate_cache[group_pos]
            loaded = next_loaded
            if group_pos > 0:
                next_loaded = load_reverse_group(group_pos - 1)
            n = n_group_chunks
            # Per-group (CHUNK, n) accumulators of the per-token reductions; column m = chunk member m.
            d_gate_out_g = nl.ndarray((CHUNK, n), dtype=nl.float32, buffer=nl.sbuf)
            db_v_g = nl.ndarray((CHUNK, n), dtype=nl.float32, buffer=nl.sbuf)
            d_ratio_g = nl.ndarray((CHUNK, n), dtype=nl.float32, buffer=nl.sbuf)
            neg_d_bgate_g = nl.ndarray((CHUNK, n), dtype=nl.float32, buffer=nl.sbuf)
            x_rowsum_g = nl.ndarray((CHUNK, n), dtype=nl.float32, buffer=nl.sbuf)
            y_rowsum_g = nl.ndarray((CHUNK, n), dtype=nl.float32, buffer=nl.sbuf)
            d_last_g = nl.ndarray((key_head_dim, n), dtype=nl.float32, buffer=nl.sbuf)
            y_colsum_g = nl.ndarray((CHUNK, n), dtype=nl.float32, buffer=nl.psum)

            # ---- state-independent stage, LEVEL-MAJOR over the group: every step is issued for all chunks before
            # the next, and every elementwise step / PSUM evacuation covers up to FP32_TILES_PER_BANK chunks ----
            decay_g = gates["decay_g"]
            halves = []
            for h0 in range(0, n, FP32_TILES_PER_BANK):
                halves.append((h0, min(n, h0 + FP32_TILES_PER_BANK)))
            q_tile_g, k_tile_g, go_tile_g, q_tok_g, k_tok_g, v_tok_g, go_tok_g = loaded

            # Operands of dS0 = (q_s E)^T dO - Kb^T db (per-token scalings on the scalar engine).
            q_gate_g = nl.ndarray((CHUNK, n, key_head_dim), dtype=compute_dtype, buffer=nl.sbuf)
            neg_kb_g = nl.ndarray((CHUNK, n, key_head_dim), dtype=compute_dtype, buffer=nl.sbuf)
            for member_idx in range(n):
                nisa.tensor_scalar(dst=q_gate_g[:, member_idx, :], data=q_tok_g[:, member_idx, :], op0=nl.multiply,
                                   operand0=gates["se"][:, member_idx : member_idx + 1], engine=nisa.engine.scalar)
                nisa.tensor_scalar(dst=neg_kb_g[:, member_idx, :], data=k_tok_g[:, member_idx, :], op0=nl.multiply,
                                   operand0=gates["nbe"][:, member_idx : member_idx + 1], engine=nisa.engine.scalar)

            # QKm = scale * (q k^T) * M  (fp32 and the bf16 operand)
            qk_masked_g = nl.ndarray((CHUNK, n, CHUNK), dtype=nl.float32, buffer=nl.sbuf)
            for h0, h1 in halves:
                query_key = nl.ndarray((CHUNK, h1 - h0, CHUNK), dtype=nl.float32, buffer=nl.psum)
                for member_idx in range(h0, h1):
                    nisa.nc_matmul(dst=query_key[:, member_idx - h0, :], stationary=q_tile_g[:, member_idx, :],
                                   moving=k_tile_g[:, member_idx, :])
                nisa.scalar_tensor_tensor(dst=qk_masked_g[:, h0:h1, :], data=query_key, op0=nl.multiply,
                                          operand0=scale, op1=nl.multiply, operand1=decay_g[:, h0:h1, :])
            qk_masked_op_g = nl.ndarray((CHUNK, n, CHUNK), dtype=compute_dtype, buffer=nl.sbuf)
            nisa.tensor_copy(dst=qk_masked_op_g, src=qk_masked_g, engine=COPY_ENGINE)
            yield 0.05 * n

            # dO S0^T -> dE (output part) and the inter-chunk part of dq;  dO delta^T -> P_s, P * QKm.
            dq_inter_g = nl.ndarray((CHUNK, n, key_head_dim), dtype=nl.float32, buffer=nl.sbuf)
            p_scaled_g = nl.ndarray((CHUNK, n, CHUNK), dtype=compute_dtype, buffer=nl.sbuf)
            p_qk_g = nl.ndarray((CHUNK, n, CHUNK), dtype=nl.float32, buffer=nl.sbuf)
            for h0, h1 in halves:
                do_s0t = nl.ndarray((CHUNK, h1 - h0, key_head_dim), dtype=nl.float32, buffer=nl.psum)
                for member_idx in range(h0, h1):
                    nisa.nc_matmul(dst=do_s0t[:, member_idx - h0, :], stationary=go_tile_g[:, member_idx, :],
                                   moving=s0t_cache[chunk_base + member_idx])
                for member_idx in range(h0, h1):
                    scratch_ck = nl.ndarray((CHUNK, key_head_dim), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.scalar_tensor_tensor(dst=scratch_ck, data=do_s0t[:, member_idx - h0, :], op0=nl.multiply,
                                              operand0=scale, op1=nl.multiply, operand1=q_tok_g[:, member_idx, :],
                                              reduce_res=d_gate_out_g[:, member_idx : member_idx + 1])
                nisa.tensor_tensor(dst=dq_inter_g[:, h0:h1, :], data1=do_s0t,
                                   data2=gates["se"][:, h0:h1].expand_dim(2).broadcast(2, key_head_dim),
                                   op=nl.multiply)
                do_delta_t = nl.ndarray((CHUNK, h1 - h0, CHUNK), dtype=nl.float32, buffer=nl.psum)
                for member_idx in range(h0, h1):
                    nisa.nc_matmul(dst=do_delta_t[:, member_idx - h0, :], stationary=go_tile_g[:, member_idx, :],
                                   moving=delta_t_cache[chunk_base + member_idx])
                nisa.scalar_tensor_tensor(dst=p_scaled_g[:, h0:h1, :], data=do_delta_t, op0=nl.multiply,
                                          operand0=scale, op1=nl.multiply, operand1=decay_g[:, h0:h1, :])
                nisa.tensor_tensor(dst=p_qk_g[:, h0:h1, :], data1=do_delta_t, data2=qk_masked_g[:, h0:h1, :],
                                   op=nl.multiply)
            yield 0.05 * n

            # QKm^T dO (the state-independent half of T^T-weighted db).
            # In the operand dtype as a hi part plus the residual lo part: db (-> dv, dbeta) uses both, so it does not
            # pay this rounding (the chain's c0 uses hi only).
            qk_do_g = nl.ndarray((CHUNK, n, value_head_dim), dtype=compute_dtype, buffer=nl.sbuf)
            qk_do_lo_g = nl.ndarray((CHUNK, n, value_head_dim), dtype=compute_dtype, buffer=nl.sbuf)
            for h0, h1 in halves:
                qk_do_psum = nl.ndarray((CHUNK, h1 - h0, value_head_dim), dtype=nl.float32, buffer=nl.psum)
                for member_idx in range(h0, h1):
                    nisa.nc_matmul(dst=qk_do_psum[:, member_idx - h0, :], stationary=qk_masked_op_g[:, member_idx, :],
                                   moving=go_tok_g[:, member_idx, :])
                nisa.tensor_copy(dst=qk_do_g[:, h0:h1, :], src=qk_do_psum, engine=COPY_ENGINE)
                nisa.tensor_tensor(dst=qk_do_lo_g[:, h0:h1, :], data1=qk_do_psum, data2=qk_do_g[:, h0:h1, :],
                                   op=nl.subtract)
            yield 0.05 * n

            # dq = scale * E * (dO S0^T) + P_s k  -- complete here.
            p_scaled_t_g = _transpose_group(p_scaled_g, n, compute_dtype)
            for h0, h1 in halves:
                p_k = nl.ndarray((CHUNK, h1 - h0, key_head_dim), dtype=nl.float32, buffer=nl.psum)
                for member_idx in range(h0, h1):
                    nisa.nc_matmul(dst=p_k[:, member_idx - h0, :], stationary=p_scaled_t_g[:, member_idx, :],
                                   moving=k_tok_g[:, member_idx, :])
                dq_g = nl.ndarray((CHUNK, h1 - h0, key_head_dim), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=dq_g, data1=p_k, data2=dq_inter_g[:, h0:h1, :], op=nl.add)
                for member_idx in range(h0, h1):
                    nisa.dma_copy(dst=dq_view[batch_idx, v_head_idx, chunk_base + member_idx, :, :],
                                  src=dq_g[:, member_idx - h0, :], dge_mode=nisa.dge_mode.none)
            yield 0.05 * n

            # The reverse step is AFFINE in dS:  db = T^T (W (k dS) + QKm^T dO) = K~ dS + c0  with K~ = T^T (W k),
            # c0 = T^T (QKm^T dO), so dS_prev = L dS + Xi dS + Psi with Xi = (-bE k)^T K~ and
            # Psi = (q_s E)^T dO + (-bE k)^T c0, both state-independent. The dS chain is then ONE matmul (+ the
            # fp32 state update) per chunk; db / db^T are recomputed off the chain from K~ and c0.
            key_t_g = gates["key_t_g"]
            kt_g = gates["kt_g"]                                                                     # K~ [t, d]
            ktt_g = nl.ndarray((key_head_dim, n, CHUNK), dtype=compute_dtype, buffer=nl.sbuf)      # K~^T [d, t]
            c0_g = nl.ndarray((CHUNK, n, value_head_dim), dtype=compute_dtype, buffer=nl.sbuf)     # c0 [t, v]
            for h0, h1 in halves:
                ktt_psum = nl.ndarray((key_head_dim, h1 - h0, CHUNK), dtype=nl.float32, buffer=nl.psum)
                for member_idx in range(h0, h1):
                    nisa.nc_matmul(dst=ktt_psum[:, member_idx - h0, :], stationary=key_t_g[:, member_idx, :],
                                   moving=inv_cache[chunk_base + member_idx])
                nisa.tensor_copy(dst=ktt_g[:, h0:h1, :], src=ktt_psum, engine=COPY_ENGINE)
                c0_psum = nl.ndarray((CHUNK, h1 - h0, value_head_dim), dtype=nl.float32, buffer=nl.psum)
                for member_idx in range(h0, h1):
                    nisa.nc_matmul(dst=c0_psum[:, member_idx - h0, :], stationary=inv_cache[chunk_base + member_idx],
                                   moving=qk_do_g[:, member_idx, :])
                nisa.tensor_copy(dst=c0_g[:, h0:h1, :], src=c0_psum, engine=COPY_ENGINE)
            yield 0.05 * n
            # F = K~^T (-bE k) [d, d']: the chain's stationary (F^T dS = Xi dS).
            f_g = nl.ndarray((key_head_dim, n, key_head_dim), dtype=compute_dtype, buffer=nl.sbuf)
            for h0, h1 in halves:
                f_psum = nl.ndarray((key_head_dim, h1 - h0, key_head_dim), dtype=nl.float32, buffer=nl.psum)
                for member_idx in range(h0, h1):
                    nisa.nc_matmul(dst=f_psum[:, member_idx - h0, :], stationary=kt_g[:, member_idx, :],
                                   moving=neg_kb_g[:, member_idx, :])
                nisa.tensor_copy(dst=f_g[:, h0:h1, :], src=f_psum, engine=COPY_ENGINE)
            yield 0.05 * n

            bwd_terms = []
            for member_idx in range(n):
                bwd_terms.append(dict(
                    ktt=ktt_g[:, member_idx, :], c0=c0_g[:, member_idx, :], f=f_g[:, member_idx, :],
                    qk_do_lo=qk_do_lo_g[:, member_idx, :],
                    q_tok=q_tok_g[:, member_idx, :], k_tile=k_tile_g[:, member_idx, :], k_tok=k_tok_g[:, member_idx, :],
                    v_tok=v_tok_g[:, member_idx, :], go_tok=go_tok_g[:, member_idx, :], qk_do=qk_do_g[:, member_idx, :],
                    q_gate=q_gate_g[:, member_idx, :], neg_kb=neg_kb_g[:, member_idx, :],
                    p_scaled=p_scaled_g[:, member_idx, :], p_qk=p_qk_g[:, member_idx, :],
                ))

            # ---- dS-dependent stage, chunks in reverse ----
            for member_pos in range(n_group_chunks):
                member_idx = n_group_chunks - 1 - member_pos
                chunk_idx = chunk_base + member_idx
                t = bwd_terms[member_idx]
                inv = inv_cache[chunk_idx]
                delta_t = delta_t_cache[chunk_idx]
                s0t = s0t_cache[chunk_idx]
                decay_matrix = decay_cache[chunk_idx]
                beta_col = gates["beta"][:, member_idx : member_idx + 1]
                ratio_col = gates["w"][:, member_idx : member_idx + 1]
                neg_beta_gate_col = gates["nbe"][:, member_idx : member_idx + 1]
                gate_last_col = gates["l"][0:key_head_dim, member_idx : member_idx + 1]
                mcol = slice(member_idx, member_idx + 1)

                # dS0 = L dS + Psi + Xi dS: Psi (state-independent) first, then the chain's one matmul.
                d_state_psum = nl.ndarray((key_head_dim, value_head_dim), dtype=nl.float32, buffer=nl.psum)
                nisa.nc_matmul(dst=d_state_psum, stationary=t["q_gate"], moving=t["go_tok"], accumulate=False)
                nisa.nc_matmul(dst=d_state_psum, stationary=t["neg_kb"], moving=t["c0"], accumulate=True)
                nisa.nc_matmul(dst=d_state_psum, stationary=t["f"], moving=d_state_operand, accumulate=True)
                yield 0.03
                d_state_operand_next = nl.ndarray((key_head_dim, value_head_dim), dtype=compute_dtype, buffer=nl.sbuf)
                nisa.scalar_tensor_tensor(dst=d_state_operand_next, data=d_state, op0=nl.multiply,
                                          operand0=gate_last_col, op1=nl.add, operand1=d_state_psum)
                d_state_next = nl.ndarray((key_head_dim, value_head_dim), dtype=nl.float32, buffer=nl.sbuf)
                nisa.scalar_tensor_tensor(dst=d_state_next, data=d_state, op0=nl.multiply,
                                          operand0=gate_last_col, op1=nl.add, operand1=d_state_psum)
                yield 0.03

                # db = K~ dS + c0 (fp32, off the chain)
                db_psum = nl.ndarray((CHUNK, value_head_dim), dtype=nl.float32, buffer=nl.psum)
                nisa.nc_matmul(dst=db_psum, stationary=t["ktt"], moving=d_state_operand, accumulate=False)
                nisa.nc_matmul(dst=db_psum, stationary=inv, moving=t["qk_do"], accumulate=True)
                nisa.nc_matmul(dst=db_psum, stationary=inv, moving=t["qk_do_lo"], accumulate=True)

                # ---- off the chain ----
                # dv = beta * db ; dbeta <- rowsum(db * v)
                dv_tile = nl.ndarray((CHUNK, value_head_dim), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=dv_tile, data=db_psum, op0=nl.multiply, operand0=beta_col,
                                   engine=nisa.engine.scalar)
                nisa.dma_copy(dst=dv_view[batch_idx, v_head_idx, chunk_idx, :, :], src=dv_tile,
                              dge_mode=nisa.dge_mode.none)
                scratch_cv = nl.ndarray((CHUNK, value_head_dim), dtype=nl.float32, buffer=nl.sbuf)
                nisa.scalar_tensor_tensor(dst=scratch_cv, data=db_psum, op0=nl.multiply, operand0=1.0,
                                          op1=nl.multiply, operand1=t["v_tok"], reduce_res=db_v_g[:, mcol])
                yield 0.05

                # db^T = dS^T K~^T + (QKm^T dO)^T T
                db_t_psum = nl.ndarray((value_head_dim, CHUNK), dtype=nl.float32, buffer=nl.psum)
                nisa.nc_matmul(dst=db_t_psum, stationary=d_state_operand, moving=t["ktt"], accumulate=False)
                nisa.nc_matmul(dst=db_t_psum, stationary=t["qk_do"], moving=inv, accumulate=True)
                nisa.nc_matmul(dst=db_t_psum, stationary=t["qk_do_lo"], moving=inv, accumulate=True)
                db_t = nl.ndarray((value_head_dim, CHUNK), dtype=compute_dtype, buffer=nl.sbuf)
                nisa.tensor_copy(dst=db_t, src=db_t_psum, engine=COPY_ENGINE)
                d_state_t = transpose_tile(d_state_operand, key_head_dim, value_head_dim)
                yield 0.05

                # dkW = delta dS^T: dk += W * dkW, dW = rowsum(dkW * k)
                dkw_psum = nl.ndarray((CHUNK, key_head_dim), dtype=nl.float32, buffer=nl.psum)
                nisa.nc_matmul(dst=dkw_psum, stationary=delta_t, moving=d_state_t)
                scratch_ck = nl.ndarray((CHUNK, key_head_dim), dtype=nl.float32, buffer=nl.sbuf)
                nisa.scalar_tensor_tensor(dst=scratch_ck, data=dkw_psum, op0=nl.multiply, operand0=1.0,
                                          op1=nl.multiply, operand1=t["k_tok"], reduce_res=d_ratio_g[:, mcol])
                dk_acc = nl.ndarray((CHUNK, key_head_dim), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=dk_acc, data=dkw_psum, op0=nl.multiply, operand0=ratio_col,
                                   engine=nisa.engine.scalar)

                # db S0^T = -dKb: dk -= bE * (db S0^T), r2 = rowsum((db S0^T) * k) = -dbE
                db_s0t = nl.ndarray((CHUNK, key_head_dim), dtype=nl.float32, buffer=nl.psum)
                nisa.nc_matmul(dst=db_s0t, stationary=db_t, moving=s0t)
                scratch_ck2 = nl.ndarray((CHUNK, key_head_dim), dtype=nl.float32, buffer=nl.sbuf)
                nisa.scalar_tensor_tensor(dst=scratch_ck2, data=db_s0t, op0=nl.multiply, operand0=1.0,
                                          op1=nl.multiply, operand1=t["k_tok"], reduce_res=neg_d_bgate_g[:, mcol])
                dk_acc2 = nl.ndarray((CHUNK, key_head_dim), dtype=nl.float32, buffer=nl.sbuf)
                nisa.scalar_tensor_tensor(dst=dk_acc2, data=db_s0t, op0=nl.multiply,
                                          operand0=neg_beta_gate_col, op1=nl.add, operand1=dk_acc)
                yield 0.05

                # dA = -(db delta^T) strict.  X' = dA * A = beta * (dA M KK)  (rowsum -> beta * dbeta part),
                # Q = dA * beta * M (-> dk), Y = X' + P * QKm (rowsum - colsum -> dG)
                db_delta_t = nl.ndarray((CHUNK, CHUNK), dtype=nl.float32, buffer=nl.psum)
                nisa.nc_matmul(dst=db_delta_t, stationary=db_t, moving=delta_t)
                d_a = nl.ndarray((CHUNK, CHUNK), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=d_a, data1=db_delta_t, data2=neg_strict, op=nl.multiply)
                x_mat = nl.ndarray((CHUNK, CHUNK), dtype=nl.float32, buffer=nl.sbuf)
                nisa.scalar_tensor_tensor(dst=x_mat, data=d_a, op0=nl.multiply, operand0=1.0,
                                          op1=nl.multiply, operand1=interaction_cache[chunk_idx],
                                          reduce_res=x_rowsum_g[:, mcol])
                q_mat = nl.ndarray((CHUNK, CHUNK), dtype=compute_dtype, buffer=nl.sbuf)
                nisa.scalar_tensor_tensor(dst=q_mat, data=d_a, op0=nl.multiply, operand0=beta_col,
                                          op1=nl.multiply, operand1=decay_matrix)
                q_mat_t = nl.ndarray((CHUNK, CHUNK), dtype=compute_dtype, buffer=nl.psum)
                nisa.nc_transpose(dst=q_mat_t, data=q_mat, engine=nisa.tensor_engine)
                q_sym = nl.ndarray((CHUNK, CHUNK), dtype=compute_dtype, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=q_sym, data1=q_mat, data2=q_mat_t, op=nl.add)
                y_mat = nl.ndarray((CHUNK, CHUNK), dtype=nl.float32, buffer=nl.sbuf)
                nisa.scalar_tensor_tensor(dst=y_mat, data=x_mat, op0=nl.multiply, operand0=1.0,
                                          op1=nl.add, operand1=t["p_qk"], reduce_res=y_rowsum_g[:, mcol])
                nisa.nc_matmul(dst=y_colsum_g[:, mcol], stationary=y_mat, moving=ones_col)
                yield 0.05

                # dk = P_s^T q + (Q + Q^T) k + W dkW - bE (db S0^T)
                dk_psum = nl.ndarray((CHUNK, key_head_dim), dtype=nl.float32, buffer=nl.psum)
                nisa.nc_matmul(dst=dk_psum, stationary=t["p_scaled"], moving=t["q_tok"], accumulate=False)
                nisa.nc_matmul(dst=dk_psum, stationary=q_sym, moving=t["k_tok"], accumulate=True)
                dk_tile = nl.ndarray((CHUNK, key_head_dim), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=dk_tile, data1=dk_psum, data2=dk_acc2, op=nl.add)
                nisa.dma_copy(dst=dk_view[batch_idx, v_head_idx, chunk_idx, :, :], src=dk_tile,
                              dge_mode=nisa.dge_mode.none)

                # dL * L per Dk partition: rowsum(L * S0 * dS)
                scratch_kv = nl.ndarray((key_head_dim, value_head_dim), dtype=nl.float32, buffer=nl.sbuf)
                nisa.scalar_tensor_tensor(dst=scratch_kv, data=s0_cache[chunk_idx], op0=nl.multiply,
                                          operand0=gate_last_col, op1=nl.multiply, operand1=d_state,
                                          reduce_res=d_last_g[:, mcol])

                d_state = d_state_next
                d_state_operand = d_state_operand_next
                yield 0.17

            # ---- per-group tail: dG terms, dg = reverse cumsum per chunk, dbeta; all (CHUNK, n) at once ----
            # dG (minus the W and G_last terms) = rowsum(Y) - colsum(Y) + E dE_out - bE r2
            z1 = nl.ndarray((CHUNK, n), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=z1, data1=y_rowsum_g, data2=y_colsum_g, op=nl.subtract)
            z2 = nl.ndarray((CHUNK, n), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=z2, data1=d_gate_out_g, data2=gates["e"], op=nl.multiply)
            z3 = nl.ndarray((CHUNK, n), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=z3, data1=z2, data2=z1, op=nl.add)
            z4 = nl.ndarray((CHUNK, n), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=z4, data1=neg_d_bgate_g, data2=gates["nbe"], op=nl.multiply)
            z5 = nl.ndarray((CHUNK, n), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=z5, data1=z4, data2=z3, op=nl.add)
            w_dw = nl.ndarray((CHUNK, n), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=w_dw, data1=d_ratio_g, data2=gates["w"], op=nl.multiply)
            # dg_s = sum_{t>=s} z5_t + sum_{t<s} W_t dW_t + sum_p L rowsum(S0 dS)_p, as ROWS [member, s]
            dg_psum = nl.ndarray((n, CHUNK), dtype=nl.float32, buffer=nl.psum)
            nisa.nc_matmul(dst=dg_psum, stationary=z5, moving=lower_incl, accumulate=False)
            nisa.nc_matmul(dst=dg_psum, stationary=w_dw, moving=strict_upper, accumulate=True)
            nisa.nc_matmul(dst=dg_psum, stationary=d_last_g, moving=ones_mat[0:key_head_dim, :], accumulate=True)
            dg_rows = nl.ndarray((n, CHUNK), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=dg_rows, src=dg_psum, engine=COPY_ENGINE)
            nisa.dma_copy(dst=dg_row_view[batch_idx, v_head_idx, chunk_base : chunk_base + n, :], src=dg_rows,
                          dge_mode=nisa.dge_mode.none)

            # dbeta = rowsum(db v) - E r2 + rowsum(X'), rowsum(X') = beta * rowsum(dA M KK)
            u1 = nl.ndarray((CHUNK, n), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=u1, data1=neg_d_bgate_g, data2=gates["e"], op=nl.multiply)
            u2 = nl.ndarray((CHUNK, n), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=u2, data1=db_v_g, data2=u1, op=nl.subtract)
            u3 = nl.ndarray((CHUNK, n), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=u3, data1=x_rowsum_g, data2=gates["inv_beta"], op=nl.multiply)
            dbeta_cols = nl.ndarray((CHUNK, n), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=dbeta_cols, data1=u2, data2=u3, op=nl.add)
            dbeta_rows = transpose_tile(dbeta_cols, CHUNK, n)
            nisa.dma_copy(dst=dbeta_row_view[batch_idx, v_head_idx, chunk_base : chunk_base + n, :], src=dbeta_rows,
                          dge_mode=nisa.dge_mode.none)
            yield 0.05 * n


    # Software pipeline over lanes: the forward sweep of lane i+1 is EMITTED interleaved with the reverse sweep
    # of lane i. The two are independent, and every engine executes its queue in program order, so this is what
    # lets one sweep's work fill the other's dependency stalls. On-chip caches stay bounded: the reverse sweep
    # releases chunk caches (last to first) at the rate the forward sweep of the next lane creates them.
    prev_lane = None
    for lane_idx in range(lane_start, lane_start + lanes_per_shard):
        ctx = {}
        streams = [forward_lane(lane_idx, ctx)]
        if prev_lane is not None:
            streams.append(reverse_lane(*prev_lane))
        _run_interleaved(streams)
        prev_lane = (lane_idx, ctx)
    if prev_lane is not None:
        _run_interleaved([reverse_lane(*prev_lane)])

    return dq_out, dk_out, dv_out, dg_out, dbeta_out




# ----------------------------------------------------------------------------------------------------------------
# Torch launcher
# ----------------------------------------------------------------------------------------------------------------


@functools.cache
def _nki_bwd():
    from torch_neuronx.nki_hop import wrap_nki
    from torch_neuronx.utils import get_logical_neuron_cores

    return wrap_nki(gdn_bwd), (int(get_logical_neuron_cores()),)


_HOST_MASK_PACK = torch.from_numpy(build_bwd_mask_pack())  # constant planes, host copy
_DEVICE_MASKS: dict = {}


def _device_mask_pack(device):
    """The constant mask planes on ``device``: cached per device in eager; a lifted constant under torch.compile."""
    if torch.compiler.is_compiling():
        return _HOST_MASK_PACK.to(device)
    key = str(device)
    if key not in _DEVICE_MASKS:
        _DEVICE_MASKS[key] = _HOST_MASK_PACK.to(device)
    return _DEVICE_MASKS[key]


def gdn_backward_nki(q, k, v, g, beta, grad_out, scale, mask_pack=None):
    """(dq, dk, dv, dg, dbeta) of the chunked gated delta rule on Neuron, via the ``gdn_bwd`` NKI kernel.

    Args: q, k ``[B, Hk, S, Dk]`` bf16 L2-normalized (q not pre-scaled); v, grad_out ``[B, Hv, S, Dv]`` bf16;
    g, beta ``[B, Hv, S]`` fp32; scale float. Returns dq, dk ``[B, Hk, S, Dk]`` fp32 (summed over the value heads
    sharing a key head), dv ``[B, Hv, S, Dv]`` fp32, dg, dbeta ``[B, Hv, S]`` fp32. ``mask_pack``: the
    ``build_bwd_mask_pack()`` planes on the device (pass a module buffer under torch.compile: a cached device tensor
    created while AOTAutograd traces the backward would be a fake tensor leaking into the next compilation).
    """
    kernel, grid = _nki_bwd()
    batch, n_k_heads, seqlen, key_head_dim = q.shape
    n_v_heads = v.shape[1]
    dtype = q.dtype
    dq, dk, dv, dg, dbeta = kernel[grid](
        q.contiguous(), k.to(dtype).contiguous(), v.to(dtype).contiguous(), g.to(torch.float32).contiguous(),
        beta.to(torch.float32).contiguous(), grad_out.to(dtype).contiguous(), mask_pack if mask_pack is not None else _device_mask_pack(q.device),
        scale=float(scale),
    )
    rep = n_v_heads // n_k_heads
    if rep > 1:
        dq = dq.reshape(batch, n_k_heads, rep, seqlen, key_head_dim).sum(2)
        dk = dk.reshape(batch, n_k_heads, rep, seqlen, key_head_dim).sum(2)
    return dq, dk, dv, dg, dbeta
