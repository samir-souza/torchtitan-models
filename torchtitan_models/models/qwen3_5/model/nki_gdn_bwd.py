# Created by Neuron Agentic Development (NAD)
"""NKI backward of the chunked gated delta rule (GDN, Qwen3.5 linear attention) on Trainium2.

``gdn_bwd`` is an ``@nki.jit`` kernel computing (dq, dk, dv, dg, dbeta) of ``sum(grad_out * out)`` for the
forward of nkilib's ``gdn_cte`` (same contract: q, k ``[B, Hk, S, Dk]`` L2-normalized, q scaled on device by
``scale``, v ``[B, Hv, S, Dv]``, per-token log decay g and beta ``[B, Hv, S]`` fp32, GQA head h -> key head
h // (Hv // Hk), zero initial state, final state not an output). It implements, on device, the explicit chunked
backward specified by ``gdn_bwd.gdn_backward`` (the oracle).

Per LANE (one (batch, value head) pair; lanes are split across the programs of the launch grid like gdn_cte):

  FORWARD SWEEP  (structure, numerics and Schur inverse of nkilib ``gdn_cte_schur``)
      per group of chunks: gate cumsum, M, A = beta M (k k^T) strict, the level-major Schur-complement merge
      giving T^T = (I + A)^-T, then the sequential state recurrence. Kept ON CHIP per chunk for the reverse
      sweep: S0 (fp32, for dL), S0^T (bf16), delta^T (bf16) and T (bf16, [i, j]). Nothing goes to HBM.
  REVERSE SWEEP  chunks last -> first, carrying dS (fp32 + bf16 operand copy; 0 after the last chunk)
      state-independent part (per group, emitted ahead): M, M*KK, scale*(q k^T)*M, QK^T dO, dO S0^T, dO delta^T,
      P = (dO delta^T) * M, dq (complete).
      dS-dependent chain:  k dS -> d_delta -> db = T^T d_delta -> dS0 = (qE)^T dO + L dS - Kb^T db.
      Off the chain: db^T, dS^T (PE transpose), delta dS^T, db S0^T, dA = -(db delta^T) strict, dk, dv, dbeta, dg.
      dg = reverse cumsum of dG inside the chunk is ONE fp32 matmul with a triangular ones matrix
      (plus two rank-1 terms for the chunk-total gate G_last), so dG never leaves the partition axis.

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
    IDX_TRIL_STRICT,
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


def _group_log_gates(g_log_row_view, batch_idx, v_head_idx, chunk_base, n_group_chunks):
    """log_G = cumsum(g) for every chunk of a group at once (gdn_cte): returns (CHUNK, n_group_chunks) fp32."""
    g_log_rows = nl.ndarray((n_group_chunks, CHUNK), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(
        dst=g_log_rows,
        src=g_log_row_view[batch_idx, v_head_idx, chunk_base : chunk_base + n_group_chunks, :],
        dge_mode=nisa.dge_mode.none,
    )
    log_gate_rows = nl.ndarray((n_group_chunks, CHUNK), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar_cumulative(dst=log_gate_rows, src=g_log_rows, op0=nl.multiply, imm0=1.0, op1=nl.add)
    return transpose_tile(log_gate_rows, n_group_chunks, CHUNK)


def _chunk_gates(log_gate_cols, member_idx, eye_mat, upper_neg, key_head_dim):
    """Per-chunk gate terms from the group's log_G columns.

    Returns:
        (decay_matrix M [i, j] fp32 (upper triangle exactly 0), E col, W col = exp(G_last - G), L col on the Dk
        partitions, log_gate_col view).
    """
    log_gate_col = log_gate_cols[:, member_idx : member_idx + 1]
    # Row broadcast of log_G (every partition holds the whole row); its last column is G_last, broadcast.
    log_gate_bcast = nl.ndarray((CHUNK, CHUNK), dtype=nl.float32, buffer=nl.psum)
    nisa.nc_matmul(dst=log_gate_bcast, stationary=log_gate_col.broadcast(1, CHUNK), moving=eye_mat)
    log_gate_last = log_gate_bcast[:, CHUNK - 1 : CHUNK]
    log_diff = nl.ndarray((CHUNK, CHUNK), dtype=nl.float32, buffer=nl.sbuf)
    nisa.scalar_tensor_tensor(
        dst=log_diff,
        data=log_gate_bcast,
        op0=nl.subtract,
        operand0=log_gate_col,
        reverse0=True,
        op1=nl.add,
        operand1=upper_neg,
    )
    decay_matrix = nl.ndarray((CHUNK, CHUNK), dtype=nl.float32, buffer=nl.sbuf)
    nisa.activation(dst=decay_matrix, op=nl.exp, data=log_diff)
    gate_col = nl.ndarray((CHUNK, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.activation(dst=gate_col, op=nl.exp, data=log_gate_col)
    ratio_col = nl.ndarray((CHUNK, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.activation(dst=ratio_col, op=nl.exp, data=log_gate_col, bias=log_gate_last, scale=-1.0)
    gate_last_col = nl.ndarray((key_head_dim, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.activation(dst=gate_last_col, op=nl.exp, data=log_gate_last[0:key_head_dim, :])
    return decay_matrix, gate_col, ratio_col, gate_last_col


def _schur_inverse_t(interaction_tiles, eye_mat, off0, neg_off_masks, compute_dtype):
    """(I + A)^-T for every chunk of a group: nkilib gdn_cte_schur's level-major Schur-complement merge.

    Returns the list of Inv_T tiles ([j, i] = T[i, j]) in ``compute_dtype``.
    """
    n_group_chunks = len(interaction_tiles)
    masked_tiles = []
    for member_idx in range(n_group_chunks):
        masked = nl.ndarray((CHUNK, CHUNK), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=masked, data1=interaction_tiles[member_idx], data2=off0, op=nl.multiply)
        masked_tiles.append(masked)
    inv_tiles = []
    for member_idx in range(n_group_chunks):
        inv = nl.ndarray((CHUNK, CHUNK), dtype=compute_dtype, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=inv, data1=eye_mat, data2=masked_tiles[member_idx], op=nl.subtract)
        inv_tiles.append(inv)
    inv_t_tiles = []
    for member_idx in range(n_group_chunks):
        inv_t_tiles.append(transpose_tile(inv_tiles[member_idx], CHUNK, CHUNK))
    for level_idx in range(len(neg_off_masks)):
        neg_off_mask = neg_off_masks[level_idx]
        if level_idx > 0:
            inv_tiles = []
            for member_idx in range(n_group_chunks):
                inv_tiles.append(transpose_tile(inv_t_tiles[member_idx], CHUNK, CHUNK))
        r_tiles = []
        for member_idx in range(n_group_chunks):
            r_tile = nl.ndarray((CHUNK, CHUNK), dtype=compute_dtype, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=r_tile, data1=interaction_tiles[member_idx], data2=neg_off_mask, op=nl.multiply)
            r_tiles.append(r_tile)
        mid_tiles = []
        for member_idx in range(n_group_chunks):
            mid_psum = nl.ndarray((CHUNK, CHUNK), dtype=nl.float32, buffer=nl.psum)
            nisa.nc_matmul(dst=mid_psum, stationary=r_tiles[member_idx], moving=inv_t_tiles[member_idx])
            mid_tile = nl.ndarray((CHUNK, CHUNK), dtype=compute_dtype, buffer=nl.sbuf)
            nisa.tensor_copy(dst=mid_tile, src=mid_psum, engine=COPY_ENGINE)
            mid_tiles.append(mid_tile)
        off_t_tiles = []
        for member_idx in range(n_group_chunks):
            off_t_psum = nl.ndarray((CHUNK, CHUNK), dtype=nl.float32, buffer=nl.psum)
            nisa.nc_matmul(dst=off_t_psum, stationary=inv_tiles[member_idx], moving=mid_tiles[member_idx])
            off_t_tiles.append(off_t_psum)
        for member_idx in range(n_group_chunks):
            inv_t_next = nl.ndarray((CHUNK, CHUNK), dtype=compute_dtype, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=inv_t_next, data1=inv_t_tiles[member_idx], data2=off_t_tiles[member_idx], op=nl.add)
            inv_t_tiles[member_idx] = inv_t_next
    return inv_t_tiles


def _load_transposed(view_chunk, rows, cols, dtype):
    """(CHUNK, D) token-major HBM chunk -> (D, CHUNK) SBUF tile; the permute rides on the DMA."""
    tile = nl.ndarray((cols, rows), dtype=dtype, buffer=nl.sbuf)
    nisa.dma_transpose(dst=tile, src=view_chunk, dge_mode=nisa.dge_mode.none)
    return tile


def _load(view_chunk, shape, dtype):
    tile = nl.ndarray(shape, dtype=dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=tile, src=view_chunk, dge_mode=nisa.dge_mode.none)
    return tile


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
    beta_view = beta.reshape((batch, n_v_heads, n_chunks, CHUNK, 1))
    dq_view = dq_out.reshape((batch, n_v_heads, n_chunks, CHUNK, key_head_dim))
    dk_view = dk_out.reshape((batch, n_v_heads, n_chunks, CHUNK, key_head_dim))
    dv_view = dv_out.reshape((batch, n_v_heads, n_chunks, CHUNK, value_head_dim))
    dg_view = dg_out.reshape((batch, n_v_heads, n_chunks, CHUNK, 1))
    dbeta_view = dbeta_out.reshape((batch, n_v_heads, n_chunks, CHUNK, 1))

    def load_plane(idx):
        plane = nl.ndarray((CHUNK, CHUNK), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=plane, src=mask_pack[idx, :, :])
        return plane

    upper_neg = load_plane(IDX_UPPER_NEG)
    tril_strict = load_plane(IDX_TRIL_STRICT)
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

    for lane_idx in range(lane_start, lane_start + lanes_per_shard):
        batch_idx, v_head_idx = divmod(lane_idx, n_v_heads)
        k_head_idx = v_head_idx // v_heads_per_k_head

        # ======================================================================================================
        # FORWARD SWEEP: per-chunk S0, S0^T, delta^T and T, kept on chip.
        # ======================================================================================================
        state = nl.ndarray((key_head_dim, value_head_dim), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=state, value=0.0)
        state_operand = nl.ndarray((key_head_dim, value_head_dim), dtype=compute_dtype, buffer=nl.sbuf)
        nisa.memset(dst=state_operand, value=0.0)
        s0_cache = [None] * n_chunks
        s0t_cache = [None] * n_chunks
        delta_t_cache = [None] * n_chunks
        inv_cache = [None] * n_chunks

        for chunk_base, n_group_chunks in groups:
            log_gate_cols = _group_log_gates(g_log_row_view, batch_idx, v_head_idx, chunk_base, n_group_chunks)
            interaction_tiles = []
            fwd_terms = []
            for member_idx in range(n_group_chunks):
                chunk_idx = chunk_base + member_idx
                k_tile = _load_transposed(key_view[batch_idx, k_head_idx, chunk_idx, :, :], CHUNK, key_head_dim,
                                          compute_dtype)
                key_token_major = _load(key_view[batch_idx, k_head_idx, chunk_idx, :, :], (CHUNK, key_head_dim),
                                        compute_dtype)
                v_tile = _load(value_view[batch_idx, v_head_idx, chunk_idx, :, :], (CHUNK, value_head_dim),
                               compute_dtype)
                beta_col = _load(beta_view[batch_idx, v_head_idx, chunk_idx, :, :], (CHUNK, 1), nl.float32)
                decay_matrix, gate_col, ratio_col, gate_last_col = _chunk_gates(
                    log_gate_cols, member_idx, eye_mat, upper_neg, key_head_dim)

                key_gram = nl.ndarray((CHUNK, CHUNK), dtype=nl.float32, buffer=nl.psum)
                nisa.nc_matmul(dst=key_gram, stationary=k_tile, moving=k_tile)
                decay_gram = nl.ndarray((CHUNK, CHUNK), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=decay_gram, data1=decay_matrix, data2=key_gram, op=nl.multiply)
                interaction = nl.ndarray((CHUNK, CHUNK), dtype=nl.float32, buffer=nl.sbuf)
                nisa.scalar_tensor_tensor(dst=interaction, data=decay_gram, op0=nl.multiply, operand0=beta_col,
                                          op1=nl.multiply, operand1=tril_strict)
                interaction_tiles.append(interaction)

                beta_gate_col = nl.ndarray((CHUNK, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=beta_gate_col, data1=gate_col, data2=beta_col, op=nl.multiply)
                beta_value = nl.ndarray((CHUNK, value_head_dim), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=beta_value, data=v_tile, op0=nl.multiply, operand0=beta_col,
                                   engine=nisa.engine.scalar)
                key_t = nl.ndarray((CHUNK, key_head_dim), dtype=compute_dtype, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=key_t, data=key_token_major, op0=nl.multiply, operand0=ratio_col,
                                   engine=nisa.engine.scalar)
                fwd_terms.append((k_tile, key_t, beta_value, beta_gate_col, gate_last_col))

            inv_t_tiles = _schur_inverse_t(interaction_tiles, eye_mat, off0, neg_off_masks, compute_dtype)

            for member_idx in range(n_group_chunks):
                chunk_idx = chunk_base + member_idx
                k_tile, key_t, beta_value, beta_gate_col, gate_last_col = fwd_terms[member_idx]
                inv_t = inv_t_tiles[member_idx]
                s0_cache[chunk_idx] = state
                s0t_cache[chunk_idx] = transpose_tile(state_operand, key_head_dim, value_head_dim)
                inv_cache[chunk_idx] = transpose_tile(inv_t, CHUNK, CHUNK)

                key_state = nl.ndarray((CHUNK, value_head_dim), dtype=nl.float32, buffer=nl.psum)
                nisa.nc_matmul(dst=key_state, stationary=k_tile, moving=state_operand)
                b_vec = nl.ndarray((CHUNK, value_head_dim), dtype=compute_dtype, buffer=nl.sbuf)
                nisa.scalar_tensor_tensor(dst=b_vec, data=key_state, op0=nl.multiply, operand0=beta_gate_col,
                                          op1=nl.subtract, operand1=beta_value, reverse1=True)
                delta_psum = nl.ndarray((CHUNK, value_head_dim), dtype=nl.float32, buffer=nl.psum)
                nisa.nc_matmul(dst=delta_psum, stationary=inv_t, moving=b_vec)
                delta_operand = nl.ndarray((CHUNK, value_head_dim), dtype=compute_dtype, buffer=nl.sbuf)
                nisa.activation(dst=delta_operand, op=nl.copy, data=delta_psum)
                # delta^T = b_vec^T T^T: the sibling matmul of delta, off the recurrence.
                delta_t_psum = nl.ndarray((value_head_dim, CHUNK), dtype=nl.float32, buffer=nl.psum)
                nisa.nc_matmul(dst=delta_t_psum, stationary=b_vec, moving=inv_t)
                delta_t = nl.ndarray((value_head_dim, CHUNK), dtype=compute_dtype, buffer=nl.sbuf)
                nisa.tensor_copy(dst=delta_t, src=delta_t_psum, engine=COPY_ENGINE)
                delta_t_cache[chunk_idx] = delta_t

                contribution = nl.ndarray((key_head_dim, value_head_dim), dtype=nl.float32, buffer=nl.psum)
                nisa.nc_matmul(dst=contribution, stationary=key_t, moving=delta_operand)
                state_next = nl.ndarray((key_head_dim, value_head_dim), dtype=nl.float32, buffer=nl.sbuf)
                nisa.scalar_tensor_tensor(dst=state_next, data=state, op0=nl.multiply, operand0=gate_last_col,
                                          op1=nl.add, operand1=contribution)
                state_operand = nl.ndarray((key_head_dim, value_head_dim), dtype=compute_dtype, buffer=nl.sbuf)
                nisa.scalar_tensor_tensor(dst=state_operand, data=state, op0=nl.multiply, operand0=gate_last_col,
                                          op1=nl.add, operand1=contribution)
                state = state_next

        # ======================================================================================================
        # REVERSE SWEEP
        # ======================================================================================================
        d_state = nl.ndarray((key_head_dim, value_head_dim), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=d_state, value=0.0)
        d_state_operand = nl.ndarray((key_head_dim, value_head_dim), dtype=compute_dtype, buffer=nl.sbuf)
        nisa.memset(dst=d_state_operand, value=0.0)

        for group_pos in range(len(groups)):
            chunk_base, n_group_chunks = groups[len(groups) - 1 - group_pos]
            log_gate_cols = _group_log_gates(g_log_row_view, batch_idx, v_head_idx, chunk_base, n_group_chunks)

            # ---- state-independent stage, group-wide ----
            bwd_terms = []
            for member_idx in range(n_group_chunks):
                chunk_idx = chunk_base + member_idx
                q_tile = _load_transposed(query_view[batch_idx, k_head_idx, chunk_idx, :, :], CHUNK, key_head_dim,
                                          compute_dtype)
                k_tile = _load_transposed(key_view[batch_idx, k_head_idx, chunk_idx, :, :], CHUNK, key_head_dim,
                                          compute_dtype)
                go_tile = _load_transposed(grad_view[batch_idx, v_head_idx, chunk_idx, :, :], CHUNK, value_head_dim,
                                           compute_dtype)
                q_tok = _load(query_view[batch_idx, k_head_idx, chunk_idx, :, :], (CHUNK, key_head_dim), compute_dtype)
                k_tok = _load(key_view[batch_idx, k_head_idx, chunk_idx, :, :], (CHUNK, key_head_dim), compute_dtype)
                v_tok = _load(value_view[batch_idx, v_head_idx, chunk_idx, :, :], (CHUNK, value_head_dim),
                              compute_dtype)
                go_tok = _load(grad_view[batch_idx, v_head_idx, chunk_idx, :, :], (CHUNK, value_head_dim),
                               compute_dtype)
                beta_col = _load(beta_view[batch_idx, v_head_idx, chunk_idx, :, :], (CHUNK, 1), nl.float32)
                decay_matrix, gate_col, ratio_col, gate_last_col = _chunk_gates(
                    log_gate_cols, member_idx, eye_mat, upper_neg, key_head_dim)

                beta_gate_col = nl.ndarray((CHUNK, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=beta_gate_col, data1=gate_col, data2=beta_col, op=nl.multiply)
                neg_beta_gate_col = nl.ndarray((CHUNK, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=neg_beta_gate_col, data=beta_gate_col, op0=nl.multiply, operand0=-1.0)
                scaled_gate_col = nl.ndarray((CHUNK, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=scaled_gate_col, data=gate_col, op0=nl.multiply, operand0=scale)

                # -M * KK (strict) and -(beta M) (strict): the dA-side weights.
                key_gram = nl.ndarray((CHUNK, CHUNK), dtype=nl.float32, buffer=nl.psum)
                nisa.nc_matmul(dst=key_gram, stationary=k_tile, moving=k_tile)
                decay_gram = nl.ndarray((CHUNK, CHUNK), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=decay_gram, data1=decay_matrix, data2=key_gram, op=nl.multiply)
                neg_mkk = nl.ndarray((CHUNK, CHUNK), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=neg_mkk, data1=decay_gram, data2=neg_strict, op=nl.multiply,
                                   engine=nisa.engine.gpsimd)
                neg_beta_m = nl.ndarray((CHUNK, CHUNK), dtype=nl.float32, buffer=nl.sbuf)
                nisa.scalar_tensor_tensor(dst=neg_beta_m, data=decay_matrix, op0=nl.multiply, operand0=beta_col,
                                          op1=nl.multiply, operand1=neg_strict)

                # QKm = scale * (q k^T) * M  (fp32 and the bf16 operand)
                query_key = nl.ndarray((CHUNK, CHUNK), dtype=nl.float32, buffer=nl.psum)
                nisa.nc_matmul(dst=query_key, stationary=q_tile, moving=k_tile)
                qk_masked = nl.ndarray((CHUNK, CHUNK), dtype=nl.float32, buffer=nl.sbuf)
                nisa.scalar_tensor_tensor(dst=qk_masked, data=query_key, op0=nl.multiply, operand0=scale,
                                          op1=nl.multiply, operand1=decay_matrix)
                qk_masked_op = nl.ndarray((CHUNK, CHUNK), dtype=compute_dtype, buffer=nl.sbuf)
                nisa.tensor_copy(dst=qk_masked_op, src=qk_masked, engine=COPY_ENGINE)

                # QKm^T dO: the state-independent half of d_delta.
                qk_do_psum = nl.ndarray((CHUNK, value_head_dim), dtype=nl.float32, buffer=nl.psum)
                nisa.nc_matmul(dst=qk_do_psum, stationary=qk_masked_op, moving=go_tok)
                qk_do = nl.ndarray((CHUNK, value_head_dim), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_copy(dst=qk_do, src=qk_do_psum, engine=COPY_ENGINE)

                # Operands of dS0 = (q_s E)^T dO - Kb^T db.
                q_gate = nl.ndarray((CHUNK, key_head_dim), dtype=compute_dtype, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=q_gate, data=q_tok, op0=nl.multiply, operand0=scaled_gate_col,
                                   engine=nisa.engine.scalar)
                neg_kb = nl.ndarray((CHUNK, key_head_dim), dtype=compute_dtype, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=neg_kb, data=k_tok, op0=nl.multiply, operand0=neg_beta_gate_col,
                                   engine=nisa.engine.scalar)

                # dO S0^T -> dE (output part) and the inter-chunk part of dq.
                do_s0t = nl.ndarray((CHUNK, key_head_dim), dtype=nl.float32, buffer=nl.psum)
                nisa.nc_matmul(dst=do_s0t, stationary=go_tile, moving=s0t_cache[chunk_idx])
                scratch_ck = nl.ndarray((CHUNK, key_head_dim), dtype=nl.float32, buffer=nl.sbuf)
                d_gate_out = nl.ndarray((CHUNK, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.scalar_tensor_tensor(dst=scratch_ck, data=do_s0t, op0=nl.multiply, operand0=scale,
                                          op1=nl.multiply, operand1=q_tok, reduce_res=d_gate_out)
                dq_inter = nl.ndarray((CHUNK, key_head_dim), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=dq_inter, data=do_s0t, op0=nl.multiply, operand0=scaled_gate_col,
                                   engine=nisa.engine.scalar)

                # dO delta^T -> P_s = scale * (dO delta^T) * M, and (dO delta^T) * QKm for dM.
                do_delta_t = nl.ndarray((CHUNK, CHUNK), dtype=nl.float32, buffer=nl.psum)
                nisa.nc_matmul(dst=do_delta_t, stationary=go_tile, moving=delta_t_cache[chunk_idx])
                p_scaled = nl.ndarray((CHUNK, CHUNK), dtype=compute_dtype, buffer=nl.sbuf)
                nisa.scalar_tensor_tensor(dst=p_scaled, data=do_delta_t, op0=nl.multiply, operand0=scale,
                                          op1=nl.multiply, operand1=decay_matrix)
                p_qk = nl.ndarray((CHUNK, CHUNK), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=p_qk, data1=do_delta_t, data2=qk_masked, op=nl.multiply)
                p_scaled_t = transpose_tile(p_scaled, CHUNK, CHUNK)

                # dq = scale * E * (dO S0^T) + P_s k  -- complete here.
                p_k = nl.ndarray((CHUNK, key_head_dim), dtype=nl.float32, buffer=nl.psum)
                nisa.nc_matmul(dst=p_k, stationary=p_scaled_t, moving=k_tok)
                dq_tile = nl.ndarray((CHUNK, key_head_dim), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=dq_tile, data1=p_k, data2=dq_inter, op=nl.add)
                nisa.dma_copy(dst=dq_view[batch_idx, v_head_idx, chunk_idx, :, :], src=dq_tile,
                              dge_mode=nisa.dge_mode.none)

                bwd_terms.append(dict(
                    q_tok=q_tok, k_tile=k_tile, k_tok=k_tok, v_tok=v_tok, go_tok=go_tok, beta_col=beta_col,
                    gate_col=gate_col, ratio_col=ratio_col, gate_last_col=gate_last_col,
                    neg_beta_gate_col=neg_beta_gate_col, neg_mkk=neg_mkk, neg_beta_m=neg_beta_m, qk_do=qk_do,
                    q_gate=q_gate, neg_kb=neg_kb, d_gate_out=d_gate_out, p_scaled=p_scaled, p_qk=p_qk,
                ))

            # ---- dS-dependent stage, chunks in reverse ----
            for member_pos in range(n_group_chunks):
                member_idx = n_group_chunks - 1 - member_pos
                chunk_idx = chunk_base + member_idx
                t = bwd_terms[member_idx]
                inv = inv_cache[chunk_idx]
                delta_t = delta_t_cache[chunk_idx]
                s0t = s0t_cache[chunk_idx]

                # d_delta = QKm^T dO + W * (k dS)
                k_ds = nl.ndarray((CHUNK, value_head_dim), dtype=nl.float32, buffer=nl.psum)
                nisa.nc_matmul(dst=k_ds, stationary=t["k_tile"], moving=d_state_operand)
                d_delta = nl.ndarray((CHUNK, value_head_dim), dtype=compute_dtype, buffer=nl.sbuf)
                nisa.scalar_tensor_tensor(dst=d_delta, data=k_ds, op0=nl.multiply, operand0=t["ratio_col"],
                                          op1=nl.add, operand1=t["qk_do"])
                # db = T^T d_delta
                db_psum = nl.ndarray((CHUNK, value_head_dim), dtype=nl.float32, buffer=nl.psum)
                nisa.nc_matmul(dst=db_psum, stationary=inv, moving=d_delta)
                db_operand = nl.ndarray((CHUNK, value_head_dim), dtype=compute_dtype, buffer=nl.sbuf)
                nisa.tensor_copy(dst=db_operand, src=db_psum, engine=COPY_ENGINE)
                # dS0 = (q_s E)^T dO - Kb^T db + L dS
                d_state_psum = nl.ndarray((key_head_dim, value_head_dim), dtype=nl.float32, buffer=nl.psum)
                nisa.nc_matmul(dst=d_state_psum, stationary=t["q_gate"], moving=t["go_tok"], accumulate=False)
                nisa.nc_matmul(dst=d_state_psum, stationary=t["neg_kb"], moving=db_operand, accumulate=True)
                d_state_next = nl.ndarray((key_head_dim, value_head_dim), dtype=nl.float32, buffer=nl.sbuf)
                nisa.scalar_tensor_tensor(dst=d_state_next, data=d_state, op0=nl.multiply,
                                          operand0=t["gate_last_col"], op1=nl.add, operand1=d_state_psum)
                d_state_operand_next = nl.ndarray((key_head_dim, value_head_dim), dtype=compute_dtype, buffer=nl.sbuf)
                nisa.scalar_tensor_tensor(dst=d_state_operand_next, data=d_state, op0=nl.multiply,
                                          operand0=t["gate_last_col"], op1=nl.add, operand1=d_state_psum)

                # ---- off the chain ----
                # dv = beta * db ; dbeta <- rowsum(db * v)
                dv_tile = nl.ndarray((CHUNK, value_head_dim), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=dv_tile, data=db_psum, op0=nl.multiply, operand0=t["beta_col"],
                                   engine=nisa.engine.scalar)
                nisa.dma_copy(dst=dv_view[batch_idx, v_head_idx, chunk_idx, :, :], src=dv_tile,
                              dge_mode=nisa.dge_mode.none)
                scratch_cv = nl.ndarray((CHUNK, value_head_dim), dtype=nl.float32, buffer=nl.sbuf)
                db_v = nl.ndarray((CHUNK, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.scalar_tensor_tensor(dst=scratch_cv, data=db_psum, op0=nl.multiply, operand0=1.0,
                                          op1=nl.multiply, operand1=t["v_tok"], reduce_res=db_v)

                # db^T = d_delta^T T
                db_t_psum = nl.ndarray((value_head_dim, CHUNK), dtype=nl.float32, buffer=nl.psum)
                nisa.nc_matmul(dst=db_t_psum, stationary=d_delta, moving=inv)
                db_t = nl.ndarray((value_head_dim, CHUNK), dtype=compute_dtype, buffer=nl.sbuf)
                nisa.tensor_copy(dst=db_t, src=db_t_psum, engine=COPY_ENGINE)
                d_state_t = transpose_tile(d_state_operand, key_head_dim, value_head_dim)

                # dkW = delta dS^T: dk += W * dkW, dW = rowsum(dkW * k)
                dkw_psum = nl.ndarray((CHUNK, key_head_dim), dtype=nl.float32, buffer=nl.psum)
                nisa.nc_matmul(dst=dkw_psum, stationary=delta_t, moving=d_state_t)
                scratch_ck = nl.ndarray((CHUNK, key_head_dim), dtype=nl.float32, buffer=nl.sbuf)
                d_ratio = nl.ndarray((CHUNK, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.scalar_tensor_tensor(dst=scratch_ck, data=dkw_psum, op0=nl.multiply, operand0=1.0,
                                          op1=nl.multiply, operand1=t["k_tok"], reduce_res=d_ratio)
                dk_acc = nl.ndarray((CHUNK, key_head_dim), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=dk_acc, data=dkw_psum, op0=nl.multiply, operand0=t["ratio_col"],
                                   engine=nisa.engine.scalar)

                # db S0^T = -dKb: dk -= bE * (db S0^T), r2 = rowsum((db S0^T) * k) = -dbE
                db_s0t = nl.ndarray((CHUNK, key_head_dim), dtype=nl.float32, buffer=nl.psum)
                nisa.nc_matmul(dst=db_s0t, stationary=db_t, moving=s0t)
                scratch_ck2 = nl.ndarray((CHUNK, key_head_dim), dtype=nl.float32, buffer=nl.sbuf)
                neg_d_bgate = nl.ndarray((CHUNK, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.scalar_tensor_tensor(dst=scratch_ck2, data=db_s0t, op0=nl.multiply, operand0=1.0,
                                          op1=nl.multiply, operand1=t["k_tok"], reduce_res=neg_d_bgate)
                dk_acc2 = nl.ndarray((CHUNK, key_head_dim), dtype=nl.float32, buffer=nl.sbuf)
                nisa.scalar_tensor_tensor(dst=dk_acc2, data=db_s0t, op0=nl.multiply,
                                          operand0=t["neg_beta_gate_col"], op1=nl.add, operand1=dk_acc)

                # db delta^T: X = dA*M*KK (rowsum -> dbeta), Q = dA*beta*M (-> dk), Y = beta*X + P*QKm (-> dG)
                db_delta_t = nl.ndarray((CHUNK, CHUNK), dtype=nl.float32, buffer=nl.psum)
                nisa.nc_matmul(dst=db_delta_t, stationary=db_t, moving=delta_t)
                x_mat = nl.ndarray((CHUNK, CHUNK), dtype=nl.float32, buffer=nl.sbuf)
                x_rowsum = nl.ndarray((CHUNK, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.scalar_tensor_tensor(dst=x_mat, data=db_delta_t, op0=nl.multiply, operand0=1.0,
                                          op1=nl.multiply, operand1=t["neg_mkk"], reduce_res=x_rowsum)
                q_mat = nl.ndarray((CHUNK, CHUNK), dtype=compute_dtype, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=q_mat, data1=db_delta_t, data2=t["neg_beta_m"], op=nl.multiply)
                q_mat_t = nl.ndarray((CHUNK, CHUNK), dtype=compute_dtype, buffer=nl.psum)
                nisa.nc_transpose(dst=q_mat_t, data=q_mat, engine=nisa.tensor_engine)
                q_sym = nl.ndarray((CHUNK, CHUNK), dtype=compute_dtype, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=q_sym, data1=q_mat, data2=q_mat_t, op=nl.add)
                y_mat = nl.ndarray((CHUNK, CHUNK), dtype=nl.float32, buffer=nl.sbuf)
                y_rowsum = nl.ndarray((CHUNK, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.scalar_tensor_tensor(dst=y_mat, data=x_mat, op0=nl.multiply, operand0=t["beta_col"],
                                          op1=nl.add, operand1=t["p_qk"], reduce_res=y_rowsum)
                y_colsum = nl.ndarray((CHUNK, 1), dtype=nl.float32, buffer=nl.psum)
                nisa.nc_matmul(dst=y_colsum, stationary=y_mat, moving=ones_col)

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
                d_last = nl.ndarray((key_head_dim, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.scalar_tensor_tensor(dst=scratch_kv, data=s0_cache[chunk_idx], op0=nl.multiply,
                                          operand0=t["gate_last_col"], op1=nl.multiply, operand1=d_state,
                                          reduce_res=d_last)

                # dG (minus the W and G_last terms) = rowsum(Y) - colsum(Y) + E dE_out - bE r2
                z1 = nl.ndarray((CHUNK, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=z1, data1=y_rowsum, data2=y_colsum, op=nl.subtract)
                z2 = nl.ndarray((CHUNK, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.scalar_tensor_tensor(dst=z2, data=t["d_gate_out"], op0=nl.multiply, operand0=t["gate_col"],
                                          op1=nl.add, operand1=z1)
                z3 = nl.ndarray((CHUNK, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.scalar_tensor_tensor(dst=z3, data=neg_d_bgate, op0=nl.multiply,
                                          operand0=t["neg_beta_gate_col"], op1=nl.add, operand1=z2)
                w_dw = nl.ndarray((CHUNK, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=w_dw, data1=d_ratio, data2=t["ratio_col"], op=nl.multiply)
                # dg_s = sum_{t>=s} z3_t + sum_{t<s} W_t dW_t + sum_p L rowsum(S0 dS)_p
                dg_psum = nl.ndarray((CHUNK, 1), dtype=nl.float32, buffer=nl.psum)
                nisa.nc_matmul(dst=dg_psum, stationary=lower_incl, moving=z3, accumulate=False)
                nisa.nc_matmul(dst=dg_psum, stationary=strict_upper, moving=w_dw, accumulate=True)
                nisa.nc_matmul(dst=dg_psum, stationary=ones_mat[0:key_head_dim, :], moving=d_last, accumulate=True)
                dg_col = nl.ndarray((CHUNK, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_copy(dst=dg_col, src=dg_psum, engine=COPY_ENGINE)
                nisa.dma_copy(dst=dg_view[batch_idx, v_head_idx, chunk_idx, :, :], src=dg_col,
                              dge_mode=nisa.dge_mode.none)

                # dbeta = rowsum(db v) - E r2 + rowsum(X)
                dbeta_1 = nl.ndarray((CHUNK, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.scalar_tensor_tensor(dst=dbeta_1, data=neg_d_bgate, op0=nl.multiply, operand0=t["gate_col"],
                                          op1=nl.subtract, operand1=db_v, reverse1=True)
                dbeta_col = nl.ndarray((CHUNK, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=dbeta_col, data1=dbeta_1, data2=x_rowsum, op=nl.add)
                nisa.dma_copy(dst=dbeta_view[batch_idx, v_head_idx, chunk_idx, :, :], src=dbeta_col,
                              dge_mode=nisa.dge_mode.none)

                d_state = d_state_next
                d_state_operand = d_state_operand_next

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
