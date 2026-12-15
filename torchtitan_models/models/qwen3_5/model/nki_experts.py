# Created by Neuron Agentic Development (NAD)
"""NKI kernels (forward + backward) for the routed-expert SwiGLU MLP of the static-capacity MoE layer.

The op (``StaticRoutedExperts._experts``): every expert ``e`` owns ``N`` fixed token slots (unused slots are zero
rows), so the layout is dense and contiguous -- "N / 128 blocks of 128 tokens per expert, one expert per block":

    g, u = x[e] @ w13[e, 0].T, x[e] @ w13[e, 1].T        x [E, N, D], w13 [E, 2, F, D]
    h    = silu(g) * u
    y[e] = h @ w2[e].T                                   w2 [E, D, F], y [E, N, D]

``expert_mlp_fwd`` (kernel) -> (y, gu): gu [E, N, 2F] = bf16 (g | u), saved for the backward (cheaper than recomputing
the gate/up GEMM: 1/3 of the forward FLOPs against E*N*2F*2 bytes written once and read once).
``expert_mlp_bwd`` (kernel) -> (dx, dw13, dw2) from (x, w13, w2, gu, dy).

Design (per expert; experts are split contiguously over the programs of the launch grid, one per physical core):
  forward, per 128-token tile:  x^T (one DMA transpose from HBM), [g | u] = x^T-stationary matmuls against w13^T
      (16 K-tiles of D, two fp32 PSUM banks), g/u -> bf16 (saved), h = silu(g) * u (ScalarE + VectorE), h^T (4 PE
      transposes), y = h^T-stationary matmuls against w2^T (4 K-tiles of F, 4 PSUM banks of 512 columns of D) -> bf16.
      w13^T and w2^T are built once per expert: PE transposes of the natural-layout weights, or DMA transposes when
      an expert has few tokens (then x^T uses PE transposes; see ``expert_mlp_fwd``'s auto flags).
  backward, per block of ``token_block`` (512) tokens, three phases (so the in-order PE stream always has
      independent work while VectorE / ScalarE finish a tile):
      A, per 128-token tile: dy^T (16 PE transposes), dh = dy^T-stationary matmuls against w2 (natural layout),
         SwiGLU backward in [token, F] layout from the saved bf16 g/u: silu, silu' on ScalarE, products on VectorE:
         dg = dh * u * silu'(g), du = dh * silu(g), h = silu(g) * u (all kept in SBUF for phase C);
      B, per tile: [dg | du]^T (8 PE transposes), dx = [dg | du]^T-stationary matmuls against w13 (natural) -> bf16;
      C: weight gradients contract over tokens: each [128, 512] output tile accumulates the block's 4 token tiles in
         PSUM (dw13 = [dg | du]-stationary x x, dw2 = dy-stationary x h), is added into an fp32 SBUF accumulator
         (one expert's dw13 + dw2 in fp32: 96 KiB per partition) and cast to the parameter dtype on the last block.
  All matmul operands are bf16 (the activation dtype), PSUM accumulates in fp32.

The nkilib blockwise MoE kernels (``nkilib.experimental.moe``: ``bwmm_shard_on_H`` / ``bwmm_shard_on_block`` forward,
``blockwise_mm_bwd`` backward) are not called: they gather tokens through ``token_position_to_id`` and scale by
expert affinities ([T * E] fp32), take the weights as [E, H, 2, I] / [E, I, H] (the transposes of the torch
``Linear`` layout used here), and their backward needs a [N_blocks, B, H] down-projection checkpoint plus produces
affinity gradients -- all unnecessary for the dense static-capacity layout. This module follows their structure
(128-token tiles, PE transposes of the hidden states through bf16 PSUM, one expert per block, fp32 PSUM
accumulation, LNC programs splitting the work) with dense per-expert addressing instead.

``expert_mlp_nki(x, w13, w2)`` is the torch entry point: a custom op (``torch_neuronx.nki_hop.nki_op``) with autograd,
usable eagerly and inside ``torch.compile(backend="neuron")``; off Neuron it falls back to the einsum reference.
"""

from __future__ import annotations

import functools

import nki
import nki.isa as nisa
import nki.language as nl
import torch
from nkilib.core.utils.kernel_assert import kernel_assert
from nkilib.core.utils.kernel_helpers import div_ceil

P = 128  # partitions / PE rows
BANK_F32 = 512  # fp32 elements per PSUM bank (matmul moving free size on trn2)
TRANSPOSES_PER_BANK = 8  # bf16 [128, 128] PE transposes packed into one 2 KiB PSUM bank
DEFAULT_TOKEN_BLOCK = 512  # tokens per weight-gradient PSUM accumulation in the backward
DMA_TRANSPOSE_W_MAX_TILES = 4  # forward: DMA-transpose the weights when an expert has at most this many token tiles


def _program_experts(n_experts):
    """Contiguous range of experts for this program (SPMD over the launch grid)."""
    n_programs = nl.num_programs(axes=0)
    program = nl.program_id(axis=0)
    per_program, extra = divmod(n_experts, n_programs)
    count = per_program + (1 if program < extra else 0)
    start = program * per_program + min(program, extra)
    return start, count


def _evict(dst, src, idx):
    """PSUM -> SBUF copy, alternating ScalarE / VectorE so evictions run on two engines."""
    nisa.tensor_copy(dst=dst, src=src, engine=nisa.engine.scalar if idx % 2 == 0 else nisa.engine.vector)


def _transpose_blocks(dst, dst_offsets, src_blocks, dtype, evict_idx=0):
    """PE-transpose a list of [128, 128] SBUF blocks; block i lands at dst[:, dst_offsets[i] : + 128].

    Blocks are packed 8 to a bf16 PSUM bank; consecutive destination offsets are evicted with one copy.
    """
    n_blocks = len(src_blocks)
    for group_start in range(0, n_blocks, TRANSPOSES_PER_BANK):
        group = min(TRANSPOSES_PER_BANK, n_blocks - group_start)
        tr_psum = nl.ndarray((P, TRANSPOSES_PER_BANK * P), dtype=dtype, buffer=nl.psum)
        for j in range(group):
            nisa.nc_transpose(dst=tr_psum[0:P, j * P : (j + 1) * P], data=src_blocks[group_start + j])
        offsets = dst_offsets[group_start : group_start + group]
        contiguous = all(offsets[j] == offsets[0] + j * P for j in range(group))
        if contiguous:
            _evict(dst[0:P, offsets[0] : offsets[0] + group * P], tr_psum[0:P, 0 : group * P], evict_idx + group_start)
        else:
            for j in range(group):
                _evict(dst[0:P, offsets[j] : offsets[j] + P], tr_psum[0:P, j * P : (j + 1) * P], evict_idx + j)


def _check_shapes(x, w13, w2):
    n_experts, n_tokens, d_model = x.shape
    kernel_assert(len(w13.shape) == 4 and w13.shape[0] == n_experts and w13.shape[1] == 2, "w13 must be [E, 2, F, D]")
    d_ff = w13.shape[2]
    kernel_assert(w13.shape[3] == d_model, "w13 must be [E, 2, F, D]")
    kernel_assert(tuple(w2.shape) == (n_experts, d_model, d_ff), "w2 must be [E, D, F]")
    kernel_assert(n_tokens % P == 0, f"N (token slots per expert) must be a multiple of {P}, got {n_tokens}")
    kernel_assert(d_model % BANK_F32 == 0, f"D must be a multiple of {BANK_F32}, got {d_model}")
    kernel_assert(d_ff % P == 0 and d_ff <= BANK_F32, f"F must be a multiple of {P} and at most {BANK_F32}, got {d_ff}")
    return n_experts, n_tokens, d_model, d_ff


def _load_w13_natural(w13, expert, d_ff, d_model, dtype):
    """w13[e] as [2F, D] rows -> SBUF [128, (2F / 128) * D]: row j*128 + p at partition p, columns j*D : (j+1)*D."""
    n_gu = 2 * d_ff // P
    w13_nat = nl.ndarray((P, n_gu * d_model), dtype=dtype, buffer=nl.sbuf)
    nisa.dma_copy(
        dst=w13_nat.ap(pattern=[[n_gu * d_model, P], [d_model, n_gu], [1, d_model]]),
        src=w13.ap(pattern=[[d_model, P], [P * d_model, n_gu], [1, d_model]], offset=expert * 2 * d_ff * d_model),
    )
    return w13_nat


def _load_w2_natural(w2, expert, d_ff, d_model, dtype):
    """w2[e] as [D, F] rows -> SBUF [128, (D / 128) * F]: row j*128 + p at partition p, columns j*F : (j+1)*F."""
    n_d = d_model // P
    w2_nat = nl.ndarray((P, n_d * d_ff), dtype=dtype, buffer=nl.sbuf)
    nisa.dma_copy(
        dst=w2_nat.ap(pattern=[[n_d * d_ff, P], [d_ff, n_d], [1, d_ff]]),
        src=w2.ap(pattern=[[d_ff, P], [P * d_ff, n_d], [1, d_ff]], offset=expert * d_model * d_ff),
    )
    return w2_nat


def _load_rows(src_hbm, row0, n_cols, dtype):
    """[128, n_cols] tile of a row-major HBM tensor (flat row index ``row0``)."""
    tile = nl.ndarray((P, n_cols), dtype=dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=tile, src=src_hbm.ap(pattern=[[n_cols, P], [1, n_cols]], offset=row0 * n_cols))
    return tile


def _store_rows(dst_hbm, row0, tile, n_cols):
    nisa.dma_copy(dst=dst_hbm.ap(pattern=[[n_cols, P], [1, n_cols]], offset=row0 * n_cols), src=tile)


@nki.jit
def expert_mlp_fwd(x, w13, w2, dma_transpose_x=None, dma_transpose_w=None):
    """
    Forward of the per-expert SwiGLU MLP over a dense [E, N, D] capacity buffer.

    Dimensions:
        E: experts (local), N: token slots per expert (multiple of 128), D: model dim (multiple of 512),
        F: expert hidden dim (multiple of 128, at most 512).

    Args:
        x (nl.NkiTensor): [E, N, D] bf16 tokens (zero rows for unused slots).
        w13 (nl.NkiTensor): [E, 2, F, D] gate (index 0) and up (index 1) projections, torch Linear layout.
        w2 (nl.NkiTensor): [E, D, F] down projection, torch Linear layout.
        dma_transpose_x (bool): load x^T with a DMA transpose instead of PE transposes. None (default): auto,
            = not dma_transpose_w.
        dma_transpose_w (bool): load w13^T / w2^T with DMA transposes instead of PE transposes. None (default):
            auto, True when an expert has at most ``DMA_TRANSPOSE_W_MAX_TILES`` token tiles (the per-expert weight
            transposes would dominate the PE time; the kernel is then HBM-bound on the weights anyway).

    Returns:
        y (nl.NkiTensor): [E, N, D], dtype of x.
        gu (nl.NkiTensor): [E, N, 2F], dtype of x: pre-activation gate (columns 0:F) and up (F:2F), for backward.
    """
    n_experts, n_tokens, d_model, d_ff = _check_shapes(x, w13, w2)
    dtype = x.dtype
    n_d = d_model // P
    n_f = d_ff // P
    n_gu = 2 * n_f
    n_dc = d_model // BANK_F32
    n_tok_tiles = n_tokens // P
    if dma_transpose_w is None:
        dma_transpose_w = n_tok_tiles <= DMA_TRANSPOSE_W_MAX_TILES
    if dma_transpose_x is None:
        dma_transpose_x = not dma_transpose_w

    y = nl.ndarray((n_experts, n_tokens, d_model), dtype=dtype, buffer=nl.shared_hbm)
    gu = nl.ndarray((n_experts, n_tokens, 2 * d_ff), dtype=dtype, buffer=nl.shared_hbm)

    expert_start, expert_count = _program_experts(n_experts)
    for expert in range(expert_start, expert_start + expert_count):
        # --- weights with the contraction dim on partitions: w13_t [128 (d % 128), n_d * 2F] (block dt holds
        # w13[e][:, dt*128 : +128]^T), w2_t [128 (f % 128), n_f * D] (block ft holds w2[e][:, ft*128 : +128]^T)
        w13_t = nl.ndarray((P, n_d * 2 * d_ff), dtype=dtype, buffer=nl.sbuf)
        w2_t = nl.ndarray((P, n_f * d_model), dtype=dtype, buffer=nl.sbuf)
        if dma_transpose_w:
            nisa.dma_transpose(
                dst=w13_t.ap(pattern=[[n_d * 2 * d_ff, P], [2 * d_ff, n_d], [1, 2 * d_ff]]),
                src=w13.ap(pattern=[[d_model, 2 * d_ff], [P, n_d], [1, P]], offset=expert * 2 * d_ff * d_model),
            )
            nisa.dma_transpose(
                dst=w2_t.ap(pattern=[[n_f * d_model, P], [d_model, n_f], [1, d_model]]),
                src=w2.ap(pattern=[[d_ff, d_model], [P, n_f], [1, P]], offset=expert * d_model * d_ff),
            )
        else:  # natural-layout loads + PE transposes
            w13_nat = _load_w13_natural(w13, expert, d_ff, d_model, dtype)
            w2_nat = _load_w2_natural(w2, expert, d_ff, d_model, dtype)
            blocks, offsets = [], []
            for dt in range(n_d):
                for j in range(n_gu):
                    blocks.append(w13_nat[0:P, j * d_model + dt * P : j * d_model + (dt + 1) * P])
                    offsets.append(dt * 2 * d_ff + j * P)
            _transpose_blocks(w13_t, offsets, blocks, dtype)
            blocks, offsets = [], []
            for ft in range(n_f):
                for dt in range(n_d):
                    blocks.append(w2_nat[0:P, dt * d_ff + ft * P : dt * d_ff + (ft + 1) * P])
                    offsets.append(ft * d_model + dt * P)
            _transpose_blocks(w2_t, offsets, blocks, dtype, evict_idx=1)

        for tok_tile in range(n_tok_tiles):
            row0 = expert * n_tokens + tok_tile * P
            # x^T [128 (d % 128), n_d * 128 tokens]
            x_t = nl.ndarray((P, n_d * P), dtype=dtype, buffer=nl.sbuf)
            if dma_transpose_x:
                nisa.dma_transpose(
                    dst=x_t.ap(pattern=[[n_d * P, P], [P, n_d], [1, P]]),
                    src=x.ap(pattern=[[d_model, P], [P, n_d], [1, P]], offset=row0 * d_model),
                )
            else:
                x_sb = _load_rows(x, row0, d_model, dtype)
                _transpose_blocks(x_t, [dt * P for dt in range(n_d)], [x_sb[0:P, dt * P : (dt + 1) * P] for dt in range(n_d)], dtype)

            # gate / up [tokens, F] (fp32 PSUM, accumulate over D)
            g_psum = nl.ndarray((P, d_ff), dtype=nl.float32, buffer=nl.psum)
            u_psum = nl.ndarray((P, d_ff), dtype=nl.float32, buffer=nl.psum)
            for dt in range(n_d):
                stationary = x_t[0:P, dt * P : (dt + 1) * P]
                base = dt * 2 * d_ff
                nisa.nc_matmul(dst=g_psum, stationary=stationary, moving=w13_t[0:P, base : base + d_ff], accumulate=(dt > 0))
                nisa.nc_matmul(dst=u_psum, stationary=stationary, moving=w13_t[0:P, base + d_ff : base + 2 * d_ff], accumulate=(dt > 0))
            gu_sb = nl.ndarray((P, 2 * d_ff), dtype=dtype, buffer=nl.sbuf)
            nisa.tensor_copy(dst=gu_sb[0:P, 0:d_ff], src=g_psum, engine=nisa.engine.scalar)
            nisa.tensor_copy(dst=gu_sb[0:P, d_ff : 2 * d_ff], src=u_psum, engine=nisa.engine.vector)
            _store_rows(gu, row0, gu_sb, 2 * d_ff)

            # h = silu(g) * u  (from the bf16 g / u the backward sees)
            silu_g = nl.ndarray((P, d_ff), dtype=nl.float32, buffer=nl.sbuf)
            nisa.activation(dst=silu_g, op=nl.silu, data=gu_sb[0:P, 0:d_ff])
            h_sb = nl.ndarray((P, d_ff), dtype=dtype, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=h_sb, data1=silu_g, data2=gu_sb[0:P, d_ff : 2 * d_ff], op=nl.multiply)
            # h^T [128 (f % 128), n_f * 128 tokens]
            h_t = nl.ndarray((P, n_f * P), dtype=dtype, buffer=nl.sbuf)
            _transpose_blocks(h_t, [ft * P for ft in range(n_f)], [h_sb[0:P, ft * P : (ft + 1) * P] for ft in range(n_f)], dtype, evict_idx=1)

            # y [tokens, D] = h @ w2^T (accumulate over F), 512 columns of D per PSUM bank
            y_sb = nl.ndarray((P, d_model), dtype=dtype, buffer=nl.sbuf)
            for dc in range(n_dc):
                y_psum = nl.ndarray((P, BANK_F32), dtype=nl.float32, buffer=nl.psum)
                for ft in range(n_f):
                    nisa.nc_matmul(
                        dst=y_psum,
                        stationary=h_t[0:P, ft * P : (ft + 1) * P],
                        moving=w2_t[0:P, ft * d_model + dc * BANK_F32 : ft * d_model + (dc + 1) * BANK_F32],
                        accumulate=(ft > 0),
                    )
                _evict(y_sb[0:P, dc * BANK_F32 : (dc + 1) * BANK_F32], y_psum, dc)
            _store_rows(y, row0, y_sb, d_model)
    return y, gu


@nki.jit
def expert_mlp_bwd(x, w13, w2, gu, dy, token_block=DEFAULT_TOKEN_BLOCK, dma_transpose_dy=False):
    """
    Backward of ``expert_mlp_fwd``.

    Args:
        x (nl.NkiTensor): [E, N, D] forward input (bf16).
        w13 (nl.NkiTensor): [E, 2, F, D].
        w2 (nl.NkiTensor): [E, D, F].
        gu (nl.NkiTensor): [E, N, 2F] saved pre-activations from ``expert_mlp_fwd``.
        dy (nl.NkiTensor): [E, N, D] upstream gradient (dtype of x).
        token_block (int): tokens per weight-gradient PSUM accumulation (multiple of 128).
        dma_transpose_dy (bool): load dy^T with a DMA transpose (a second read of dy) instead of PE transposes.

    Returns:
        dx (nl.NkiTensor): [E, N, D], dtype of x.
        dw13 (nl.NkiTensor): [E, 2, F, D], dtype of w13 (fp32 accumulation).
        dw2 (nl.NkiTensor): [E, D, F], dtype of w2 (fp32 accumulation).
    """
    n_experts, n_tokens, d_model, d_ff = _check_shapes(x, w13, w2)
    kernel_assert(tuple(dy.shape) == tuple(x.shape), "dy must have the shape of x")
    kernel_assert(tuple(gu.shape) == (n_experts, n_tokens, 2 * d_ff), "gu must be [E, N, 2F]")
    kernel_assert(token_block % P == 0, f"token_block must be a multiple of {P}")
    dtype = x.dtype
    n_d = d_model // P
    n_f = d_ff // P
    n_gu = 2 * n_f
    n_dc = d_model // BANK_F32
    n_tok_tiles = n_tokens // P
    tiles_per_block = min(token_block // P, n_tok_tiles)
    n_blocks = div_ceil(n_tok_tiles, tiles_per_block)

    dx = nl.ndarray((n_experts, n_tokens, d_model), dtype=dtype, buffer=nl.shared_hbm)
    dw13 = nl.ndarray(tuple(w13.shape), dtype=w13.dtype, buffer=nl.shared_hbm)
    dw2 = nl.ndarray(tuple(w2.shape), dtype=w2.dtype, buffer=nl.shared_hbm)

    expert_start, expert_count = _program_experts(n_experts)
    for expert in range(expert_start, expert_start + expert_count):
        w13_nat = _load_w13_natural(w13, expert, d_ff, d_model, dtype)  # [128 (f), n_gu * D]
        w2_nat = _load_w2_natural(w2, expert, d_ff, d_model, dtype)  # [128 (d), n_d * F]
        if n_blocks > 1:
            dw13_acc = nl.ndarray((P, n_gu * d_model), dtype=nl.float32, buffer=nl.sbuf)
            dw2_acc = nl.ndarray((P, n_d * d_ff), dtype=nl.float32, buffer=nl.sbuf)
        else:
            dw13_acc = None
            dw2_acc = None

        for block in range(n_blocks):
            tile0 = block * tiles_per_block
            block_tiles = min(tiles_per_block, n_tok_tiles - tile0)
            # Phase A (per tile): loads, dy^T, dh = dy @ w2, SwiGLU backward. Phase B (per tile): [dg | du]^T and
            # dx. Phase C: weight gradients. The phase split gives the in-order PE stream independent work (the next
            # tile's dh) while VectorE / ScalarE finish a tile's SwiGLU backward.
            x_blk, dy_blk, dgu_blk, h_blk, rows = [], [], [], [], []
            for bt in range(block_tiles):
                row0 = expert * n_tokens + (tile0 + bt) * P
                x_sb = _load_rows(x, row0, d_model, dtype)
                dy_sb = _load_rows(dy, row0, d_model, dtype)
                gu_sb = _load_rows(gu, row0, 2 * d_ff, dtype)
                # dy^T [128 (d % 128), n_d * 128 tokens]
                dy_t = nl.ndarray((P, n_d * P), dtype=dtype, buffer=nl.sbuf)
                if dma_transpose_dy:
                    nisa.dma_transpose(
                        dst=dy_t.ap(pattern=[[n_d * P, P], [P, n_d], [1, P]]),
                        src=dy.ap(pattern=[[d_model, P], [P, n_d], [1, P]], offset=row0 * d_model),
                    )
                else:
                    _transpose_blocks(dy_t, [dt * P for dt in range(n_d)], [dy_sb[0:P, dt * P : (dt + 1) * P] for dt in range(n_d)], dtype)
                # dh [tokens, F] = dy @ w2
                dh_psum = nl.ndarray((P, d_ff), dtype=nl.float32, buffer=nl.psum)
                for dt in range(n_d):
                    nisa.nc_matmul(
                        dst=dh_psum,
                        stationary=dy_t[0:P, dt * P : (dt + 1) * P],
                        moving=w2_nat[0:P, dt * d_ff : (dt + 1) * d_ff],
                        accumulate=(dt > 0),
                    )
                # SwiGLU backward: dg = dh * u * silu'(g), du = dh * silu(g); h = silu(g) * u for dw2
                g_view = gu_sb[0:P, 0:d_ff]
                u_view = gu_sb[0:P, d_ff : 2 * d_ff]
                silu_g = nl.ndarray((P, d_ff), dtype=nl.float32, buffer=nl.sbuf)
                nisa.activation(dst=silu_g, op=nl.silu, data=g_view)
                dsilu_g = nl.ndarray((P, d_ff), dtype=nl.float32, buffer=nl.sbuf)
                nisa.activation(dst=dsilu_g, op=nl.silu_dx, data=g_view)
                h_sb = nl.ndarray((P, d_ff), dtype=dtype, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=h_sb, data1=silu_g, data2=u_view, op=nl.multiply)
                dgu_sb = nl.ndarray((P, 2 * d_ff), dtype=dtype, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=dgu_sb[0:P, d_ff : 2 * d_ff], data1=dh_psum, data2=silu_g, op=nl.multiply)
                dh_u = nl.ndarray((P, d_ff), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=dh_u, data1=dh_psum, data2=u_view, op=nl.multiply)
                nisa.tensor_tensor(dst=dgu_sb[0:P, 0:d_ff], data1=dh_u, data2=dsilu_g, op=nl.multiply)
                x_blk.append(x_sb)
                dy_blk.append(dy_sb)
                dgu_blk.append(dgu_sb)
                h_blk.append(h_sb)
                rows.append(row0)

            for bt in range(block_tiles):
                # [dg | du]^T [128 (f % 128), n_gu * 128 tokens]
                dgu_sb = dgu_blk[bt]
                dgu_t = nl.ndarray((P, n_gu * P), dtype=dtype, buffer=nl.sbuf)
                _transpose_blocks(dgu_t, [j * P for j in range(n_gu)], [dgu_sb[0:P, j * P : (j + 1) * P] for j in range(n_gu)], dtype, evict_idx=1)
                # dx [tokens, D] = dg @ w13[0] + du @ w13[1]
                dx_sb = nl.ndarray((P, d_model), dtype=dtype, buffer=nl.sbuf)
                for dc in range(n_dc):
                    dx_psum = nl.ndarray((P, BANK_F32), dtype=nl.float32, buffer=nl.psum)
                    for j in range(n_gu):
                        nisa.nc_matmul(
                            dst=dx_psum,
                            stationary=dgu_t[0:P, j * P : (j + 1) * P],
                            moving=w13_nat[0:P, j * d_model + dc * BANK_F32 : j * d_model + (dc + 1) * BANK_F32],
                            accumulate=(j > 0),
                        )
                    _evict(dx_sb[0:P, dc * BANK_F32 : (dc + 1) * BANK_F32], dx_psum, dc)
                _store_rows(dx, rows[bt], dx_sb, d_model)

            first = block == 0
            last = block == n_blocks - 1
            # dw13 [2F, D] += [dg | du]^T @ x    (row tile j of 2F, 512-column chunk dc of D)
            for j in range(n_gu):
                out_tile = nl.ndarray((P, d_model), dtype=w13.dtype, buffer=nl.sbuf) if last else None
                for dc in range(n_dc):
                    w_psum = nl.ndarray((P, BANK_F32), dtype=nl.float32, buffer=nl.psum)
                    for bt in range(block_tiles):
                        nisa.nc_matmul(
                            dst=w_psum,
                            stationary=dgu_blk[bt][0:P, j * P : (j + 1) * P],
                            moving=x_blk[bt][0:P, dc * BANK_F32 : (dc + 1) * BANK_F32],
                            accumulate=(bt > 0),
                        )
                    _accumulate_grad_tile(w_psum, dw13_acc, out_tile, j * d_model + dc * BANK_F32, dc * BANK_F32, BANK_F32, first, last, dc)
                if last:
                    nisa.dma_copy(
                        dst=dw13.ap(pattern=[[d_model, P], [1, d_model]], offset=(expert * 2 * d_ff + j * P) * d_model),
                        src=out_tile,
                    )
            # dw2 [D, F] += dy^T @ h    (row tile dt of D)
            for dt in range(n_d):
                out_tile = nl.ndarray((P, d_ff), dtype=w2.dtype, buffer=nl.sbuf) if last else None
                w_psum = nl.ndarray((P, d_ff), dtype=nl.float32, buffer=nl.psum)
                for bt in range(block_tiles):
                    nisa.nc_matmul(
                        dst=w_psum,
                        stationary=dy_blk[bt][0:P, dt * P : (dt + 1) * P],
                        moving=h_blk[bt],
                        accumulate=(bt > 0),
                    )
                _accumulate_grad_tile(w_psum, dw2_acc, out_tile, dt * d_ff, 0, d_ff, first, last, dt + 1)
                if last:
                    nisa.dma_copy(
                        dst=dw2.ap(pattern=[[d_ff, P], [1, d_ff]], offset=(expert * d_model + dt * P) * d_ff),
                        src=out_tile,
                    )
    return dx, dw13, dw2


def _accumulate_grad_tile(psum_tile, acc, out_tile, acc_col, out_col, n_cols, first, last, idx):
    """Fold one block's PSUM partial weight gradient into the fp32 SBUF accumulator ``acc`` (columns
    ``acc_col:+n_cols``); on the last block the sum lands in ``out_tile`` (columns ``out_col:+n_cols``, param dtype).
    ``acc`` is None when the expert has a single token block (PSUM goes straight to ``out_tile``)."""
    if acc is None:
        _evict(out_tile[0:P, out_col : out_col + n_cols], psum_tile, idx)
        return
    acc_view = acc[0:P, acc_col : acc_col + n_cols]
    if first:
        _evict(acc_view, psum_tile, idx)
    elif last:
        nisa.tensor_tensor(dst=out_tile[0:P, out_col : out_col + n_cols], data1=acc_view, data2=psum_tile, op=nl.add)
    else:
        nisa.tensor_tensor(dst=acc_view, data1=acc_view, data2=psum_tile, op=nl.add)


# ----------------------------------------------------------------------------------------------------------------
# Torch launcher
# ----------------------------------------------------------------------------------------------------------------


def reference_experts(x: torch.Tensor, w13: torch.Tensor, w2: torch.Tensor) -> torch.Tensor:
    """The PyTorch op (``StaticRoutedExperts._experts`` with SiLU-gated activation)."""
    gate = torch.einsum("ecd,efd->ecf", x, w13[:, 0])
    up = torch.einsum("ecd,efd->ecf", x, w13[:, 1])
    return torch.einsum("ecf,edf->ecd", torch.nn.functional.silu(gate) * up, w2)


@functools.cache
def _nki():
    """(wrapped forward, wrapped backward, launch grid); imported lazily so CPU-only use needs no Neuron stack."""
    from torch_neuronx.nki_hop import wrap_nki
    from torch_neuronx.utils import get_logical_neuron_cores

    return wrap_nki(expert_mlp_fwd), wrap_nki(expert_mlp_bwd), (int(get_logical_neuron_cores()),)


def _fwd_impl(x: torch.Tensor, w13: torch.Tensor, w2: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    fwd, _, grid = _nki()
    dtype = x.dtype
    y, gu = fwd[grid](x.contiguous(), w13.to(dtype).contiguous(), w2.to(dtype).contiguous())
    return y, gu


def _fwd_fake(x, w13, w2):
    e, n, _ = x.shape
    return torch.empty_like(x), x.new_empty((e, n, 2 * w13.shape[2]))


def _bwd_impl(x: torch.Tensor, w13: torch.Tensor, w2: torch.Tensor, gu: torch.Tensor,
              dy: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    _, bwd, grid = _nki()
    dtype = x.dtype
    return bwd[grid](x.contiguous(), w13.to(dtype).contiguous(), w2.to(dtype).contiguous(), gu.contiguous(),
                     dy.to(dtype).contiguous())


def _bwd_fake(x, w13, w2, gu, dy):
    return torch.empty_like(x), torch.empty_like(w13, dtype=x.dtype), torch.empty_like(w2, dtype=x.dtype)


def _register():
    """Register the forward / backward ops: torch-neuronx's ``nki_op`` (lowered into compiled graphs) when available,
    else plain custom ops whose implementations only run on Neuron."""
    try:
        from torch_neuronx.nki_hop import nki_op
    except ImportError:
        fwd = torch.library.custom_op("qwen35::expert_mlp_fwd", mutates_args=())(_fwd_impl)
        fwd.register_fake(_fwd_fake)
        bwd = torch.library.custom_op("qwen35::expert_mlp_bwd", mutates_args=())(_bwd_impl)
        bwd.register_fake(_bwd_fake)
        return fwd, bwd
    return (nki_op("qwen35::expert_mlp_fwd", _fwd_impl, mutates_args={}, fake_fn=_fwd_fake),
            nki_op("qwen35::expert_mlp_bwd", _bwd_impl, mutates_args={}, fake_fn=_bwd_fake))


expert_mlp_fwd_op, expert_mlp_bwd_op = _register()


def _setup_context(ctx, inputs, output):
    x, w13, w2 = inputs
    _, gu = output
    ctx.save_for_backward(x, w13, w2, gu)
    ctx.mark_non_differentiable(gu)


def _backward(ctx, dy, _dgu):
    x, w13, w2, gu = ctx.saved_tensors
    dx, dw13, dw2 = expert_mlp_bwd_op(x, w13, w2, gu, dy)
    return dx.to(x.dtype), dw13.to(w13.dtype), dw2.to(w2.dtype)


expert_mlp_fwd_op.register_autograd(_backward, setup_context=_setup_context)


def expert_mlp_nki(x: torch.Tensor, w13: torch.Tensor, w2: torch.Tensor) -> torch.Tensor:
    """Routed-expert SwiGLU MLP ``y[e] = (silu(x[e] w13[e,0]^T) * (x[e] w13[e,1]^T)) w2[e]^T`` with autograd.

    x [E, N, D], w13 [E, 2, F, D], w2 [E, D, F] (bf16); returns y [E, N, D] in x's dtype. Saves x, the weights and
    the bf16 pre-activations gu [E, N, 2F] for the backward. On non-Neuron devices it runs ``reference_experts``.
    """
    if x.device.type != "neuron":
        return reference_experts(x, w13, w2)
    y, _ = expert_mlp_fwd_op(x, w13, w2)
    return y
