# Created by Neuron Agentic Development (NAD)
"""NKI kernels for the token DISPATCH and COMBINE of the static-capacity MoE layer (Qwen3.5 MoE on Trainium2).

Every expert owns C fixed slots, S = E * C slots in total. The router produces, per token t and assignment k,
``slot_TK[t, k]`` in [0, S] (S = dropped) and the inverse map ``slot_token[s]`` in [0, T] (T = empty slot); every slot
is used by at most one (t, k). The four memory-bound row gathers of the layer:

    1. moe_dispatch      x_S[s]   = x[slot_token[s]]                     (0 for empty slots)      dispatch forward
    2. moe_gather_sum    out[t]   = sum_k w[t, k] * g[slot_TK[t, k]]     (dropped -> 0, w=None: 1) combine forward /
                                                                                                    dispatch backward
    3. moe_scatter_scaled dy[s]   = s_slot[s] * dout[slot_token[s]]      (0 for empty slots)      combine backward
    4. moe_pair_dots     ds[t, k] = dot(dout[t], y[slot_TK[t, k]])       (0 if dropped)           score gradient

Design. The rows are moved by indirect DMA: an SBUF index tile is the ``vector_offset`` of an HBM access pattern
(``tensor.ap(pattern=[[D, rows], [1, D]], vector_offset=idx, indirect_dim=0)``, as nkilib's blockwise MoE kernels load
tokens through ``token_position_to_id``). Indirect DMAs use software DGE: the GpSimd engine only writes the DMA
descriptors (~3 us per 1024 rows), the 16 DMA queues of the core move the data; no data passes through GpSimd.
A 2-D index tile ``[128, M]`` ("DMA batching") gathers 128 * M rows with one instruction, the row j = m * 128 + q
of the batch coming from ``idx[q, m]`` and landing at linear position j of the (contiguous) SBUF destination. All
index tiles are therefore loaded "column major" (``idx[q, c] = index[row0 + c * 128 + q]``, one DMA), which
puts gathered row r of a batch at SBUF partition r // M, columns (r % M) * D: kernel 1/3 batches are stored with one
contiguous DMA (M * D elements per partition), and in kernel 2/4 a 128-token tile's K rows of token p all land on
partition p (batch = the tile's 128 * K assignments, M = K).

  1/3 ``moe_gather_rows_kernel``: per batch of 128 * M slots (M = ``rows_per_dma``, 8): memset the SBUF tile (VectorE),
      indirect gather with ``oob_mode.skip`` (an empty slot's index T is out of bounds of x -> its row stays 0),
      optional per-row scale (fp32 math, alternating ScalarE / VectorE), one contiguous store. Bitwise equal to torch.
  2   ``moe_gather_sum_kernel``: per 128-token tile one gather of the K rows of every token (dropped assignments are
      clamped to row S - 1 and get weight 0), then the weighted sum split over three engines:
        ScalarE: k = 0, w0 * g0 (fp32) written into PSUM;
        PE: the last ``n_pe`` assignments as diag(w_k) [128, 128] stationaries against the gathered rows, accumulating
            in fp32 PSUM; w_k is split into ``n_split`` bf16 pieces whose sum is exactly the fp32 weight (3 pieces), so
            every PE product is exact and only fp32 summation-order rounding differs from torch;
        VectorE: the remaining k as fp32 multiply-adds (scalar_tensor_tensor) starting from the PSUM partial, the last
            one writing the bf16 output.
      w = None (dispatch backward): weights are the 0/1 validity mask (exact in bf16), all K go to the PE and the
      index tables are loaded per tile (VectorE is idle, the first gather starts earlier).
      ``n_pe=0, scalar_init=True`` accumulates k = 0 .. K-1 in order on ScalarE / VectorE: bitwise equal to torch.
  4   ``moe_pair_dots_kernel``: same gather as 2 plus the [128, D] dout tile; K VectorE multiply + free-axis add
      reductions (fp32), multiplied by the validity mask.

Gathered tiles rotate through ``nbuf`` explicitly allocated SBUF buffers (4 by default), so the gather of tile i + 3
overlaps the arithmetic of tile i (allocating per iteration let the scheduler serialize gather and compute: kernel 2
weighted 0.40 ms -> 0.33 ms with explicit rotation). Work is split contiguously over the launch-grid programs
(``[2]`` on LNC 2: each physical core handles half the slots / tokens).

Torch entry points ``moe_dispatch``, ``moe_gather_sum``, ``moe_scatter_scaled``, ``moe_pair_dots``: custom ops
``qwen35::...`` (``torch_neuronx.nki_hop.nki_op`` with fake impls, usable eagerly and inside
``torch.compile(backend="neuron")``); off Neuron they run the torch references ``ref_*``. Index tensors may be int32 or
int64 (int64 is cast to int32 before the custom op; pass int32 to avoid the cast). ``moe_dispatch_autograd`` and
``moe_combine_autograd`` wire the four ops into autograd (dispatch backward = gather_sum with w = None; combine backward
= scatter_scaled for the expert outputs and pair_dots for the routing weights).

Limitations: shapes must split into 128-row tiles per program (T and S multiples of 128 * programs); kernel 2/4 need
K * D * 2 bytes * nbuf of SBUF per partition (D = 2048, K = 8: 128 KiB) and the PE path D % 512 == 0, D <= 2048 (PSUM);
non-finite values in g / y are not isolated per token in kernel 2/4 (a dropped assignment reads row S - 1 with weight 0,
and PE off-diagonal zeros times inf give NaN for the whole 128-token tile).
"""

from __future__ import annotations

import functools
from typing import Optional

import nki
import nki.isa as nisa
import nki.language as nl
import torch
from nkilib.core.utils.kernel_assert import kernel_assert
from nkilib.core.utils.kernel_helpers import div_ceil

P = 128  # partitions; rows per gathered column
PSUM_BANK_F32 = 512  # fp32 elements per PSUM bank (nc_matmul moving free size)
PSUM_F32_PER_PARTITION = 4096  # 16 KiB of PSUM per partition
DEFAULT_ROWS_PER_DMA = 8  # kernel 1/3: 128 * 8 rows (4 MiB at D = 2048) per indirect DMA
DEFAULT_NBUF = 4  # rotating gathered-tile buffers
DEFAULT_N_PE_WEIGHTED = 3  # kernel 2 (weighted): assignments summed on the PE
DEFAULT_N_SPLIT = 3  # bf16 pieces of an fp32 weight on the PE path (3 = exact)


# ----------------------------------------------------------------------------------------------------------------
# Kernel helpers
# ----------------------------------------------------------------------------------------------------------------


def _program_rows(n_rows):
    """Contiguous [start, start + count) share of ``n_rows`` for this program of the launch grid."""
    n_programs = nl.num_programs(axes=0)
    program = nl.program_id(axis=0)
    kernel_assert(n_rows % (P * n_programs) == 0, f"row count {n_rows} must be a multiple of {P} * {n_programs} programs")
    count = n_rows // n_programs
    return program * count, count


def _load_index_columns(index_hbm, elem0, n_elems):
    """SBUF int32 [128, n_elems / 128] with ``idx[q, c] = flat(index_hbm)[elem0 + c * 128 + q]`` (one DMA)."""
    n_cols = n_elems // P
    idx = nl.ndarray((P, n_cols), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=idx, src=index_hbm.ap(pattern=[[1, P], [P, n_cols]], offset=elem0))
    return idx


def _identity_bf16():
    """[128, 128] bf16 identity (iota p - j, == 0)."""
    iota = nl.ndarray((P, P), dtype=nl.int32, buffer=nl.sbuf)
    nisa.iota(dst=iota, pattern=[[-1, P]], offset=0, channel_multiplier=1)
    ident = nl.ndarray((P, P), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=ident, data=iota, op0=nl.equal, operand0=0, engine=nisa.engine.vector)
    return ident


def _token_assignment_tables(slot_tk, w, tok0, n_tiles, n_slots, clamp=True):
    """Per-token tables of tokens [tok0, tok0 + 128 * n_tiles) for kernels 2 / 4, layout [128 (token % 128),
    tile * K + k]: column-major gather indices (clamped to S - 1 unless ``clamp=False``: dropped = S, out of
    bounds), fp32 validity (slot != S) and fp32 effective weight (w * valid, or valid when w is None)."""
    K = slot_tk.shape[1]
    n_tok = n_tiles * P
    idx = _load_index_columns(slot_tk, tok0 * K, n_tok * K)
    if clamp:
        nisa.tensor_scalar(dst=idx, data=idx, op0=nl.minimum, operand0=n_slots - 1, engine=nisa.engine.vector)
    slots = nl.ndarray((P, n_tiles * K), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=slots, src=slot_tk.ap(pattern=[[K, P], [P * K, n_tiles], [1, K]], offset=tok0 * K))
    valid = nl.ndarray((P, n_tiles * K), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=valid, data=slots, op0=nl.not_equal, operand0=n_slots, engine=nisa.engine.vector)
    if w is None:
        return idx, valid, valid
    w_sb = nl.ndarray((P, n_tiles * K), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=w_sb, src=w.ap(pattern=[[K, P], [P * K, n_tiles], [1, K]], offset=tok0 * K))
    w_eff = nl.ndarray((P, n_tiles * K), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=w_eff, data1=w_sb, data2=valid, op=nl.multiply)
    return idx, valid, w_eff


def _bf16_pieces(values, n_split):
    """Split fp32 ``values`` into ``n_split`` fp32 tiles holding bf16-representable values whose sum is ``values``
    (exact for n_split = 3: each RNE bf16 piece takes >= 8 significant bits of the remainder)."""
    pieces = []
    rem = values
    for j in range(n_split):
        piece_bf16 = nl.ndarray(tuple(values.shape), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.tensor_copy(dst=piece_bf16, src=rem, engine=nisa.engine.vector)
        piece = nl.ndarray(tuple(values.shape), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=piece, src=piece_bf16, engine=nisa.engine.vector)
        pieces.append(piece)
        if j < n_split - 1:
            nrem = nl.ndarray(tuple(values.shape), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=nrem, data1=rem, data2=piece, op=nl.subtract)
            rem = nrem
    return pieces


def _gather_tile(dst, src_hbm, idx, col0, n_cols, oob_skip):
    """Indirect gather of 128 * n_cols rows of ``src_hbm`` ([rows, D]) into the contiguous SBUF ``dst``."""
    d = src_hbm.shape[1]
    nisa.dma_copy(
        dst=dst,
        src=src_hbm.ap(pattern=[[d, P * n_cols], [1, d]], vector_offset=idx[0:P, col0 : col0 + n_cols], indirect_dim=0),
        oob_mode=nisa.oob_mode.skip if oob_skip else nisa.oob_mode.error,
    )


# ----------------------------------------------------------------------------------------------------------------
# Kernels
# ----------------------------------------------------------------------------------------------------------------


@nki.jit
def moe_gather_rows_kernel(src, slot_index, scale=None, rows_per_dma=DEFAULT_ROWS_PER_DMA, nbuf=DEFAULT_NBUF,
                           store_hwdge=False):
    """
    Row gather with zero rows for out-of-range indices and an optional per-row scale (kernels 1 and 3).

        out[s] = scale[s] * src[slot_index[s]]   if slot_index[s] < N   else 0

    Dimensions:
        N: source rows (tokens), D: row size, S: output rows (slots, multiple of 128 * programs).

    Args:
        src (nl.NkiTensor): [N, D] rows (bf16).
        slot_index (nl.NkiTensor): [S] int32 source row per output row; N (or anything >= N) means "empty".
        scale (nl.NkiTensor): optional [S] fp32 row scales (applied in fp32, rounded to src.dtype).
        rows_per_dma (int): M, index columns per indirect DMA (128 * M rows per instruction).
        nbuf (int): rotating SBUF tile buffers.
        store_hwdge (bool): force the stores onto a hardware-DGE queue (default: compiler's choice, measured 5%
            faster).

    Returns:
        out (nl.NkiTensor): [S, D], dtype of src.
    """
    return _gather_rows(src, slot_index, scale, rows_per_dma, nbuf, store_hwdge)


@nki.jit
def moe_gather_rows_pair_kernel(src, slot_index, src2, slot_index2, rows_per_dma=DEFAULT_ROWS_PER_DMA,
                                nbuf=DEFAULT_NBUF):
    """
    Two independent row gathers (kernel 1 twice) in one kernel: ``out[s] = src[slot_index[s]]``,
    ``out2[s] = src2[slot_index2[s]]`` (0 for out-of-range indices). One kernel instead of two lets the second
    (small) gather's inputs be built while the first one's index maps are being produced, instead of after it.

    Returns:
        out (nl.NkiTensor): [S, D], dtype of src.
        out2 (nl.NkiTensor): [S2, D2], dtype of src2.
    """
    out = _gather_rows(src, slot_index, None, rows_per_dma, nbuf, False)
    out2 = _gather_rows(src2, slot_index2, None, rows_per_dma, 2, False)
    return out, out2


def _gather_rows(src, slot_index, scale, rows_per_dma, nbuf, store_hwdge):
    """Body of ``moe_gather_rows_kernel``."""
    n_src, d = src.shape
    n_slots = slot_index.shape[0]
    kernel_assert(len(slot_index.shape) == 1, "slot_index must be 1-D [S]")
    kernel_assert(scale is None or tuple(scale.shape) == (n_slots,), "scale must be [S]")
    kernel_assert(rows_per_dma >= 1 and nbuf >= 1, "rows_per_dma and nbuf must be >= 1")
    out = nl.ndarray((n_slots, d), dtype=src.dtype, buffer=nl.shared_hbm)

    row0, n_rows = _program_rows(n_slots)
    n_cols = n_rows // P
    idx = _load_index_columns(slot_index, row0, n_rows)
    m_max = min(rows_per_dma, n_cols)
    bufs = [nl.ndarray((P, m_max * d), dtype=src.dtype, buffer=nl.sbuf) for _ in range(nbuf)]
    store_kw = {"dge_mode": nisa.dge_mode.hwdge} if store_hwdge else {}

    n_batches = div_ceil(n_cols, m_max)
    for batch in range(n_batches):
        col0 = batch * m_max
        m = min(m_max, n_cols - col0)
        tile = bufs[batch % nbuf][0:P, 0 : m * d]
        nisa.memset(dst=tile, value=0.0, engine=nisa.engine.vector)
        _gather_tile(tile, src, idx, col0, m, oob_skip=True)
        # gathered row r of the batch (slot row0 + col0 * 128 + r) sits at partition r // m, columns (r % m) * d
        batch_row0 = row0 + col0 * P
        if scale is not None:
            sc = nl.ndarray((P, m), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dst=sc, src=scale.ap(pattern=[[m, P], [1, m]], offset=batch_row0), dge_mode=nisa.dge_mode.hwdge)
            for j in range(m):
                view = tile[0:P, j * d : (j + 1) * d]
                if j % 2 == 0:
                    nisa.activation(dst=view, op=nl.copy, data=view, scale=sc[0:P, j : j + 1])
                else:
                    nisa.tensor_scalar(dst=view, data=view, op0=nl.multiply, operand0=sc[0:P, j : j + 1],
                                       engine=nisa.engine.vector)
        nisa.dma_copy(dst=out.ap(pattern=[[m * d, P], [1, m * d]], offset=batch_row0 * d), src=tile, **store_kw)
    return out


@nki.jit
def moe_gather_sum_kernel(g, slot_tk, w=None, n_pe=None, n_split=None, scalar_init=None, nbuf=DEFAULT_NBUF,
                          store_hwdge=False, tile_tables=None, skip_dropped=None):
    """
    Weighted sum of gathered rows per token (kernel 2).

        out[t] = sum_k w[t, k] * g[slot_tk[t, k]]     (slot_tk == S: dropped, contributes 0; w = None: all ones)

    Dimensions:
        S: rows of g (slots), D: row size, T: tokens (multiple of 128 * programs), K: assignments per token.

    Args:
        g (nl.NkiTensor): [S, D] rows (bf16).
        slot_tk (nl.NkiTensor): [T, K] int32 slot per assignment, S = dropped.
        w (nl.NkiTensor): optional [T, K] fp32 weights.
        n_pe (int): assignments (the last n_pe of K) summed on the PE. None: K if w is None else 3; 0 if
            D % 512 != 0.
            n_pe = 0 with scalar_init: k = 0 .. K-1 accumulated in order in fp32, bitwise equal to torch (~7% slower).
        n_split (int): bf16 pieces per weight on the PE (3: exact fp32 weight). None: 1 if w is None else 3.
        scalar_init (bool): k = 0 on ScalarE (w0 * g0 into the fp32 accumulator). Only used when n_pe = 0 (SBUF
            accumulator): seeding a PSUM accumulation from ScalarE and then accumulating matmuls onto it gives wrong
            sums on a bank's first use after other kernels (measured: k = 0 weight ~0.5x on the first two tiles per
            program inside the MoE block). None: n_pe == 0 and w is not None.
        nbuf (int): rotating gathered-tile buffers ([128, K * D] each).
        store_hwdge (bool): force the output stores onto a hardware-DGE queue.
        tile_tables (bool): load / prepare the index and weight tables per 128-token tile (the first gather starts
            earlier; costs VectorE time) instead of once per program. None: w is None (VectorE idle there).
        skip_dropped (bool): dropped assignments are not read (out-of-bounds index, skipped by the DMA) instead of
            reading row S - 1: their tile rows keep earlier gathered (finite) data, weighted 0. Saves the HBM
            reads of dropped rows (collect: 6 of a token's 8 assignments carry nothing under 2 ranks per token).
            The rotating buffers are zeroed once first. All-PE sums only (n_pe = K). None: w is None and n_pe = K.

    Returns:
        out (nl.NkiTensor): [T, D], dtype of g (fp32 accumulation).
    """
    n_slots, d = g.shape
    n_tok, k_assign = slot_tk.shape
    kernel_assert(w is None or tuple(w.shape) == (n_tok, k_assign), "w must be [T, K]")
    if n_pe is None:  # the PE path needs whole PSUM banks of D; small rows (e.g. routing scores) sum on VectorE
        n_pe = (k_assign if w is None else min(DEFAULT_N_PE_WEIGHTED, k_assign)) if d % PSUM_BANK_F32 == 0 else 0
    if n_split is None:
        n_split = 1 if w is None else DEFAULT_N_SPLIT
    if scalar_init is None:
        scalar_init = n_pe == 0 and w is not None
    kernel_assert(not (scalar_init and n_pe > 0), "scalar_init needs n_pe = 0: the PE accumulation must start PSUM")
    if tile_tables is None:
        tile_tables = w is None
    if skip_dropped is None:
        skip_dropped = w is None and n_pe == k_assign
    kernel_assert(not skip_dropped or n_pe == k_assign, "skip_dropped needs n_pe = K (stale rows times weight 0)")
    kernel_assert(0 <= n_pe <= k_assign, "n_pe must be in [0, K]")
    kernel_assert(n_pe == 0 or (d % PSUM_BANK_F32 == 0 and 2 * d <= PSUM_F32_PER_PARTITION),
                  f"the PE path needs D % {PSUM_BANK_F32} == 0 and D <= {PSUM_F32_PER_PARTITION // 2}")
    kernel_assert(w is not None or n_split == 1, "w = None: weights are 0/1, use n_split = 1")
    out = nl.ndarray((n_tok, d), dtype=g.dtype, buffer=nl.shared_hbm)

    tok0, n_my_tok = _program_rows(n_tok)
    n_tiles = n_my_tok // P
    k_scalar = 1 if scalar_init else 0
    k_pe0 = k_assign - n_pe
    k_scalar = min(k_scalar, k_pe0)  # all-PE: no ScalarE term
    if not tile_tables:
        idx, _, w_eff = _token_assignment_tables(slot_tk, w, tok0, n_tiles, n_slots, clamp=not skip_dropped)
        pieces = _bf16_pieces(w_eff, n_split) if n_pe > 0 else None
    if n_pe > 0:
        ident = _identity_bf16()
    bufs = [nl.ndarray((P, k_assign * d), dtype=g.dtype, buffer=nl.sbuf) for _ in range(nbuf)]
    if skip_dropped:
        for buf in bufs:
            nisa.memset(dst=buf, value=0.0, engine=nisa.engine.gpsimd)
    store_kw = {"dge_mode": nisa.dge_mode.hwdge} if store_hwdge else {}
    n_banks = d // PSUM_BANK_F32

    for tile_idx in range(n_tiles):
        if tile_tables:
            idx, _, w_eff = _token_assignment_tables(slot_tk, w, tok0 + tile_idx * P, 1, n_slots,
                                                     clamp=not skip_dropped)
            pieces = _bf16_pieces(w_eff, n_split) if n_pe > 0 else None
            col0 = 0
        else:
            col0 = tile_idx * k_assign  # this tile's assignments in the column-major index / weight tables
        rows = bufs[tile_idx % nbuf]
        _gather_tile(rows, g, idx, col0, k_assign, oob_skip=skip_dropped)

        def row_k(k):
            return rows[0:P, k * d : (k + 1) * d]

        def w_col(table, k):
            return table[0:P, col0 + k : col0 + k + 1]

        running = None  # fp32 partial sum (PSUM or SBUF)
        if n_pe > 0:
            running = nl.ndarray((P, d), dtype=nl.float32, buffer=nl.psum)
        if k_scalar:
            if running is None:
                running = nl.ndarray((P, d), dtype=nl.float32, buffer=nl.sbuf)
            nisa.activation(dst=running, op=nl.copy, data=row_k(0), scale=w_col(w_eff, 0))
        first_mm = not k_scalar
        for k in range(k_pe0, k_assign):
            for j in range(n_split):
                diag = nl.ndarray((P, P), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.activation(dst=diag, op=nl.copy, data=ident, scale=w_col(pieces[j], k))
                for bank in range(n_banks):
                    cols = slice(bank * PSUM_BANK_F32, (bank + 1) * PSUM_BANK_F32)
                    nisa.nc_matmul(dst=running[0:P, cols], stationary=diag,
                                   moving=rows[0:P, k * d + cols.start : k * d + cols.stop], accumulate=not first_mm)
                first_mm = False

        out_tile = nl.ndarray((P, d), dtype=g.dtype, buffer=nl.sbuf)
        vec_ks = list(range(k_scalar, k_pe0))
        if not vec_ks:
            half = d // 2
            nisa.tensor_copy(dst=out_tile[0:P, 0:half], src=running[0:P, 0:half], engine=nisa.engine.scalar)
            nisa.tensor_copy(dst=out_tile[0:P, half:d], src=running[0:P, half:d], engine=nisa.engine.vector)
        else:
            acc = nl.ndarray((P, d), dtype=nl.float32, buffer=nl.sbuf)
            for i, k in enumerate(vec_ks):
                dst = out_tile if i == len(vec_ks) - 1 else acc
                if running is None:
                    nisa.tensor_scalar(dst=dst, data=row_k(k), op0=nl.multiply, operand0=w_col(w_eff, k),
                                       engine=nisa.engine.vector)
                else:
                    nisa.scalar_tensor_tensor(dst=dst, data=row_k(k), op0=nl.multiply, operand0=w_col(w_eff, k),
                                              op1=nl.add, operand1=running)
                running = acc
        nisa.dma_copy(dst=out.ap(pattern=[[d, P], [1, d]], offset=(tok0 + tile_idx * P) * d), src=out_tile, **store_kw)
    return out


@nki.jit
def moe_pair_dots_kernel(dout, y, slot_tk, nbuf=3, tile_tables=False):
    """
    Per-assignment dot products (kernel 4): ds[t, k] = dot(dout[t], y[slot_tk[t, k]]), 0 where slot_tk == S.

    Args:
        dout (nl.NkiTensor): [T, D] (bf16).
        y (nl.NkiTensor): [S, D] (bf16).
        slot_tk (nl.NkiTensor): [T, K] int32, S = dropped.
        nbuf (int): rotating gathered-tile buffers.
        tile_tables (bool): index / validity tables per 128-token tile instead of once per program.

    Returns:
        ds (nl.NkiTensor): [T, K] fp32 (products and sums in fp32).
    """
    n_slots, d = y.shape
    n_tok, k_assign = slot_tk.shape
    kernel_assert(tuple(dout.shape) == (n_tok, d), "dout must be [T, D]")
    ds = nl.ndarray((n_tok, k_assign), dtype=nl.float32, buffer=nl.shared_hbm)
    tok0, n_my_tok = _program_rows(n_tok)
    n_tiles = n_my_tok // P
    if not tile_tables:
        idx, valid, _ = _token_assignment_tables(slot_tk, None, tok0, n_tiles, n_slots)
    bufs = [nl.ndarray((P, k_assign * d), dtype=y.dtype, buffer=nl.sbuf) for _ in range(nbuf)]
    for tile_idx in range(n_tiles):
        if tile_tables:
            idx, valid, _ = _token_assignment_tables(slot_tk, None, tok0 + tile_idx * P, 1, n_slots)
            col0 = 0
        else:
            col0 = tile_idx * k_assign
        rows = bufs[tile_idx % nbuf]
        _gather_tile(rows, y, idx, col0, k_assign, oob_skip=False)
        dout_tile = nl.ndarray((P, d), dtype=dout.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=dout_tile, src=dout.ap(pattern=[[d, P], [1, d]], offset=(tok0 + tile_idx * P) * d),
                      dge_mode=nisa.dge_mode.hwdge)
        dots = nl.ndarray((P, k_assign), dtype=nl.float32, buffer=nl.sbuf)
        for k in range(k_assign):
            prod = nl.ndarray((P, d), dtype=nl.bfloat16, buffer=nl.sbuf)  # discarded elementwise products
            nisa.scalar_tensor_tensor(dst=prod, data=rows[0:P, k * d : (k + 1) * d], op0=nl.multiply, operand0=1.0,
                                      op1=nl.multiply, operand1=dout_tile, reduce_op=nl.add,
                                      reduce_res=dots[0:P, k : k + 1])
        ds_tile = nl.ndarray((P, k_assign), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=ds_tile, data1=dots, data2=valid[0:P, col0 : col0 + k_assign], op=nl.multiply)
        nisa.dma_copy(dst=ds.ap(pattern=[[k_assign, P], [1, k_assign]], offset=(tok0 + tile_idx * P) * k_assign),
                      src=ds_tile, dge_mode=nisa.dge_mode.hwdge)
    return ds


@nki.jit
def moe_scatter_index_kernel(values, dest, n_out, n_parts=1):
    """
    Scatter of int32 values (kernel 5, the inverse of a routing map):

        out[dest[n]] = values[n]   for dest[n] < n_out (out-of-range entries are skipped)

    Rows of ``out`` that no entry writes are left unwritten (undefined); callers mask them (the maps built from a
    per-destination cumsum fill each destination's rows ``0 .. count - 1``). Every in-range ``dest`` value must be
    unique. One indirect-DMA scatter of 128 entries per index column (a scatter takes a [128, 1] index tile).

    ``n_parts`` > 1: the entries are split into ``n_parts`` contiguous parts, part q scattered into its own output
    (each part split over the programs), the parts' scatters interleaved: consecutive scatters into one tensor
    wait for each other (~2.4 us per 128 entries), into different tensors they overlap (131072 entries, 2
    programs: 1.63 ms -> 1.0 ms with 4 parts). The caller merges the parts (it knows which part wrote a row).

    Args:
        values (nl.NkiTensor): [N] int32 (N multiple of 128 * programs * n_parts).
        dest (nl.NkiTensor): [N] int32 destination rows.
        n_out (int): rows of the output.
        n_parts (int): independent output parts.

    Returns:
        out (nl.NkiTensor): [n_out, 1] int32 (n_parts = 1), else a tuple of n_parts such outputs.
    """
    n = values.shape[0]
    kernel_assert(tuple(dest.shape) == (n,), "dest must be [N] like values")
    kernel_assert(n % n_parts == 0, "N must split into n_parts parts")
    outs = [nl.ndarray((n_out, 1), dtype=values.dtype, buffer=nl.shared_hbm) for _ in range(n_parts)]
    part = n // n_parts
    idxs, vals = [], []
    for q in range(n_parts):
        row0, n_rows = _program_rows(part)
        idxs.append(_load_index_columns(dest, q * part + row0, n_rows))
        vals.append(_load_index_columns(values, q * part + row0, n_rows))
    n_cols = n_rows // P
    for col in range(n_cols):
        for q in range(n_parts):
            nisa.dma_copy(dst=outs[q].ap(pattern=[[1, P], [1, 1]], vector_offset=idxs[q][0:P, col : col + 1],
                                         indirect_dim=0),
                          src=vals[q][0:P, col : col + 1], oob_mode=nisa.oob_mode.skip)
    return outs[0] if n_parts == 1 else tuple(outs)


# ----------------------------------------------------------------------------------------------------------------
# Torch references (CPU / eager; the semantics the kernels are tested against)
# ----------------------------------------------------------------------------------------------------------------


def _pad_row(t: torch.Tensor) -> torch.Tensor:
    return torch.cat([t, t.new_zeros(1, t.shape[1])])


def ref_dispatch(x: torch.Tensor, slot_token: torch.Tensor) -> torch.Tensor:
    """x_S[s] = x[slot_token[s]], zero row where slot_token[s] == T."""
    return _pad_row(x)[slot_token.long()]


def ref_gather_sum(g: torch.Tensor, slot_tk: torch.Tensor, w: Optional[torch.Tensor] = None) -> torch.Tensor:
    """out[t] = sum_k w[t, k] g[slot_tk[t, k]] (fp32 accumulation, dtype of g); slot_tk == S contributes 0."""
    rows = _pad_row(g)[slot_tk.long()].float()
    if w is not None:
        rows = rows * w.float()[..., None]
    return rows.sum(1).to(g.dtype)


def ref_scatter_scaled(dout: torch.Tensor, slot_token: torch.Tensor, s_slot: torch.Tensor) -> torch.Tensor:
    """dy[s] = s_slot[s] * dout[slot_token[s]] (fp32 product, dtype of dout), zero where slot_token[s] == T."""
    return (_pad_row(dout)[slot_token.long()] * s_slot.float()[:, None]).to(dout.dtype)


def ref_pair_dots(dout: torch.Tensor, y: torch.Tensor, slot_tk: torch.Tensor) -> torch.Tensor:
    """ds[t, k] = dot(dout[t], y[slot_tk[t, k]]) in fp32, 0 where slot_tk == S."""
    return (_pad_row(y)[slot_tk.long()].float() * dout.float()[:, None]).sum(-1)


def ref_scatter_index(values: torch.Tensor, dest: torch.Tensor, n_out: int, n_parts: int = 1) -> torch.Tensor:
    """out[dest[n]] = values[n] for dest[n] < n_out; rows nobody writes are 0 here (undefined on Neuron).
    ``n_parts`` > 1: [n_parts, n_out], part q holding the scatter of the q-th contiguous part of the entries."""
    if n_parts > 1:
        return torch.stack([ref_scatter_index(v, d, n_out) for v, d in zip(values.chunk(n_parts), dest.chunk(n_parts))])
    d = dest.long().clamp(0, n_out)
    return values.new_zeros(n_out + 1).scatter(0, d, values)[:n_out]


# ----------------------------------------------------------------------------------------------------------------
# Torch custom ops
# ----------------------------------------------------------------------------------------------------------------


@functools.cache
def _nki():
    """(wrapped kernels, launch grid); imported lazily so CPU-only use needs no Neuron stack."""
    from torch_neuronx.nki_hop import wrap_nki
    from torch_neuronx.utils import get_logical_neuron_cores

    kernels = {
        "gather_rows": wrap_nki(moe_gather_rows_kernel),
        "gather_sum": wrap_nki(moe_gather_sum_kernel),
        "pair_dots": wrap_nki(moe_pair_dots_kernel),
        "scatter_index": wrap_nki(moe_scatter_index_kernel),
        "gather_rows_pair": wrap_nki(moe_gather_rows_pair_kernel),
    }
    return kernels, (int(get_logical_neuron_cores()),)


def _i32(index: torch.Tensor) -> torch.Tensor:
    return (index if index.dtype == torch.int32 else index.to(torch.int32)).contiguous()


def _dispatch_impl(x: torch.Tensor, slot_token: torch.Tensor) -> torch.Tensor:
    kernels, grid = _nki()
    return kernels["gather_rows"][grid](x.contiguous(), slot_token.contiguous())


def _dispatch_fake(x, slot_token):
    return x.new_empty((slot_token.shape[0], x.shape[1]))


def _scatter_scaled_impl(dout: torch.Tensor, slot_token: torch.Tensor, s_slot: torch.Tensor) -> torch.Tensor:
    kernels, grid = _nki()
    return kernels["gather_rows"][grid](dout.contiguous(), slot_token.contiguous(), s_slot.float().contiguous())


def _scatter_scaled_fake(dout, slot_token, s_slot):
    return dout.new_empty((slot_token.shape[0], dout.shape[1]))


def _gather_sum_impl(g: torch.Tensor, slot_tk: torch.Tensor, w: Optional[torch.Tensor]) -> torch.Tensor:
    kernels, grid = _nki()
    return kernels["gather_sum"][grid](g.contiguous(), slot_tk.contiguous(), None if w is None else w.float().contiguous())


def _gather_sum_fake(g, slot_tk, w):
    return g.new_empty((slot_tk.shape[0], g.shape[1]))


def _pair_dots_impl(dout: torch.Tensor, y: torch.Tensor, slot_tk: torch.Tensor) -> torch.Tensor:
    kernels, grid = _nki()
    return kernels["pair_dots"][grid](dout.contiguous(), y.to(dout.dtype).contiguous(), slot_tk.contiguous())


def _pair_dots_fake(dout, y, slot_tk):
    return dout.new_empty(tuple(slot_tk.shape), dtype=torch.float32)


def _dispatch_pair_impl(x: torch.Tensor, slot_token: torch.Tensor, x2: torch.Tensor,
                        slot_token2: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    kernels, grid = _nki()
    return kernels["gather_rows_pair"][grid](x.contiguous(), slot_token.contiguous(), x2.contiguous(),
                                             slot_token2.contiguous())


def _dispatch_pair_fake(x, slot_token, x2, slot_token2):
    return x.new_empty((slot_token.shape[0], x.shape[1])), x2.new_empty((slot_token2.shape[0], x2.shape[1]))


def _scatter_index_impl(values: torch.Tensor, dest: torch.Tensor, n_out: int) -> torch.Tensor:
    kernels, grid = _nki()
    return kernels["scatter_index"][grid](values.contiguous(), dest.contiguous(), n_out).view(n_out)


def _scatter_index_fake(values, dest, n_out):
    return values.new_empty((n_out,))


def _scatter_index4_impl(values: torch.Tensor, dest: torch.Tensor,
                         n_out: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    kernels, grid = _nki()
    outs = kernels["scatter_index"][grid](values.contiguous(), dest.contiguous(), n_out, 4)
    return tuple(o.view(n_out) for o in outs)


def _scatter_index4_fake(values, dest, n_out):
    return tuple(values.new_empty((n_out,)) for _ in range(4))


def _register():
    """Custom ops: torch-neuronx ``nki_op`` (lowered into compiled graphs) when available, else plain custom ops."""
    specs = (
        ("qwen35::moe_dispatch", _dispatch_impl, _dispatch_fake),
        ("qwen35::moe_scatter_scaled", _scatter_scaled_impl, _scatter_scaled_fake),
        ("qwen35::moe_gather_sum", _gather_sum_impl, _gather_sum_fake),
        ("qwen35::moe_pair_dots", _pair_dots_impl, _pair_dots_fake),
        ("qwen35::moe_scatter_index", _scatter_index_impl, _scatter_index_fake),
        ("qwen35::moe_dispatch_pair", _dispatch_pair_impl, _dispatch_pair_fake),
        ("qwen35::moe_scatter_index4", _scatter_index4_impl, _scatter_index4_fake),
    )
    try:
        from torch_neuronx.nki_hop import nki_op
    except ImportError:
        ops = []
        for name, impl, fake in specs:
            op = torch.library.custom_op(name, mutates_args=())(impl)
            op.register_fake(fake)
            ops.append(op)
        return tuple(ops)
    return tuple(nki_op(name, impl, mutates_args={}, fake_fn=fake) for name, impl, fake in specs)


(moe_dispatch_op, moe_scatter_scaled_op, moe_gather_sum_op, moe_pair_dots_op, moe_scatter_index_op,
 moe_dispatch_pair_op, moe_scatter_index4_op) = _register()


def moe_dispatch(x: torch.Tensor, slot_token: torch.Tensor) -> torch.Tensor:
    """x_S [S, D] = x [T, D] gathered by slot_token [S] (T = empty slot -> zero row). Kernel 1 on Neuron."""
    if x.device.type != "neuron":
        return ref_dispatch(x, slot_token)
    return moe_dispatch_op(x, _i32(slot_token))


def moe_gather_sum(g: torch.Tensor, slot_tk: torch.Tensor, w: Optional[torch.Tensor] = None) -> torch.Tensor:
    """out [T, D] = sum_k w[t, k] g[slot_tk[t, k]] (slot_tk == S dropped, w None = ones). Kernel 2 on Neuron."""
    if g.device.type != "neuron":
        return ref_gather_sum(g, slot_tk, w)
    return moe_gather_sum_op(g, _i32(slot_tk), w)


def moe_scatter_scaled(dout: torch.Tensor, slot_token: torch.Tensor, s_slot: torch.Tensor) -> torch.Tensor:
    """dy [S, D] = s_slot[s] * dout[slot_token[s]] (T = empty -> zero row). Kernel 3 on Neuron."""
    if dout.device.type != "neuron":
        return ref_scatter_scaled(dout, slot_token, s_slot)
    return moe_scatter_scaled_op(dout, _i32(slot_token), s_slot)


def moe_pair_dots(dout: torch.Tensor, y: torch.Tensor, slot_tk: torch.Tensor) -> torch.Tensor:
    """ds [T, K] fp32 = dot(dout[t], y[slot_tk[t, k]]) (0 if dropped). Kernel 4 on Neuron."""
    if dout.device.type != "neuron":
        return ref_pair_dots(dout, y, slot_tk)
    return moe_pair_dots_op(dout, y, _i32(slot_tk))


def moe_dispatch_pair(x: torch.Tensor, slot_token: torch.Tensor, x2: torch.Tensor,
                      slot_token2: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``(moe_dispatch(x, slot_token), moe_dispatch(x2, slot_token2))`` in one kernel on Neuron."""
    if x.device.type != "neuron":
        return ref_dispatch(x, slot_token), ref_dispatch(x2, slot_token2)
    return moe_dispatch_pair_op(x, _i32(slot_token), x2, _i32(slot_token2))


def moe_scatter_index(values: torch.Tensor, dest: torch.Tensor, n_out: int, n_parts: int = 1) -> torch.Tensor:
    """out [n_out] = values [N] scattered to rows dest [N] (dest >= n_out skipped; in-range dest unique). Rows nobody
    writes are UNDEFINED on Neuron (0 elsewhere): mask them. Kernel 5 on Neuron (replaces an XLA scatter, which
    runs serially on GpSimd: ~19 ms for 131072 entries). ``n_parts`` (1 or 4): [n_parts, n_out], part q = the
    scatter of the q-th contiguous quarter of the entries (faster; the caller merges)."""
    if n_parts not in (1, 4):
        raise ValueError(f"n_parts must be 1 or 4, got {n_parts}")
    if values.device.type != "neuron":
        return ref_scatter_index(values, dest, n_out, n_parts)
    if n_parts == 4:
        return torch.stack(moe_scatter_index4_op(_i32(values), _i32(dest), n_out))
    return moe_scatter_index_op(_i32(values), _i32(dest), n_out)


# ----------------------------------------------------------------------------------------------------------------
# Autograd compositions
# ----------------------------------------------------------------------------------------------------------------


class _Dispatch(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, slot_token, slot_tk):
        ctx.save_for_backward(slot_tk)
        return moe_dispatch(x, slot_token)

    @staticmethod
    def backward(ctx, dx_s):
        (slot_tk,) = ctx.saved_tensors
        return moe_gather_sum(dx_s.contiguous(), slot_tk, None), None, None


class _Combine(torch.autograd.Function):
    @staticmethod
    def forward(ctx, y, w, slot_tk, slot_token, s_slot):
        ctx.save_for_backward(y, w, slot_tk, slot_token, s_slot)
        return moe_gather_sum(y, slot_tk, w)

    @staticmethod
    def backward(ctx, dout):
        y, w, slot_tk, slot_token, s_slot = ctx.saved_tensors
        dout = dout.contiguous()
        dy = moe_scatter_scaled(dout, slot_token, s_slot) if ctx.needs_input_grad[0] else None
        dw = moe_pair_dots(dout, y, slot_tk).to(w.dtype) if ctx.needs_input_grad[1] else None
        return dy, dw, None, None, None


class _Collect(torch.autograd.Function):
    @staticmethod
    def forward(ctx, g, slot_tk, slot_token):
        ctx.save_for_backward(slot_token)
        return moe_gather_sum(g, slot_tk, None)

    @staticmethod
    def backward(ctx, dout):
        (slot_token,) = ctx.saved_tensors
        return moe_dispatch(dout.contiguous(), slot_token), None, None


class _Rows(torch.autograd.Function):
    @staticmethod
    def forward(ctx, src, index, inv_index):
        ctx.save_for_backward(inv_index)
        return moe_dispatch(src, index)

    @staticmethod
    def backward(ctx, dout):
        (inv_index,) = ctx.saved_tensors
        return moe_dispatch(dout.contiguous(), inv_index), None, None


def moe_rows_autograd(src: torch.Tensor, index: torch.Tensor, inv_index: torch.Tensor) -> torch.Tensor:
    """out [S, D] = src [N, D] gathered by index [S] (index >= N -> zero row; each src row used at most once), any
    dtype / row size, with autograd: dsrc = dout gathered by ``inv_index`` [N] (the inverse map, >= S -> zero row).
    Kernel 1 both ways."""
    return _Rows.apply(src, index, inv_index)


class _DispatchPair(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, slot_token, slot_tk, x2, slot_token2, slot_tk2):
        ctx.shared = slot_token2 is None  # dynamo traces no autograd.Function with a tensor passed twice
        ctx.save_for_backward(slot_tk, slot_tk if ctx.shared else slot_tk2)
        return moe_dispatch_pair(x, slot_token, x2, slot_token if ctx.shared else slot_token2)

    @staticmethod
    def backward(ctx, dx_s, dx2_s):
        slot_tk, slot_tk2 = ctx.saved_tensors
        dx = moe_gather_sum(dx_s.contiguous(), slot_tk, None) if ctx.needs_input_grad[0] else None
        dx2 = moe_gather_sum(dx2_s.contiguous(), slot_tk2, None) if ctx.needs_input_grad[3] else None
        return dx, None, None, dx2, None, None


def moe_dispatch_pair_autograd(x: torch.Tensor, slot_token: torch.Tensor, slot_tk: torch.Tensor, x2: torch.Tensor,
                               slot_token2: Optional[torch.Tensor] = None,
                               slot_tk2: Optional[torch.Tensor] = None) -> tuple[torch.Tensor, torch.Tensor]:
    """``(moe_dispatch_autograd(x, slot_token, slot_tk), moe_dispatch_autograd(x2, slot_token2, slot_tk2))`` with
    both forward gathers in one kernel (``x2`` may be small rows of any dtype, e.g. [T, K] fp32 routing scores;
    its backward then sums on VectorE). ``slot_token2`` / ``slot_tk2`` None: the same maps as ``x``."""
    return _DispatchPair.apply(x, slot_token, slot_tk, x2, slot_token2, slot_tk2)


def slot_scores(w: torch.Tensor, slot_tk: torch.Tensor, n_slots: int) -> torch.Tensor:
    """s_slot [S] fp32: the weight of the assignment that owns each slot (0 for empty slots)."""
    s = w.new_zeros(n_slots + 1, dtype=torch.float32)
    s = s.scatter(0, slot_tk.reshape(-1).long(), w.reshape(-1).float())
    return s[:n_slots]


def moe_dispatch_autograd(x: torch.Tensor, slot_token: torch.Tensor, slot_tk: torch.Tensor) -> torch.Tensor:
    """moe_dispatch with autograd: dx = moe_gather_sum(dx_S, slot_tk, None)."""
    return _Dispatch.apply(x, slot_token, slot_tk)


def moe_combine_autograd(y: torch.Tensor, w: torch.Tensor, slot_tk: torch.Tensor, slot_token: torch.Tensor,
                         s_slot: Optional[torch.Tensor] = None) -> torch.Tensor:
    """out [T, D] = sum_k w[t, k] y[slot_tk[t, k]] with autograd: dy = moe_scatter_scaled(dout, slot_token, s_slot),
    dw = moe_pair_dots(dout, y, slot_tk). ``s_slot`` (slot-major w, see ``slot_scores``) is built if not given."""
    if s_slot is None:
        s_slot = slot_scores(w.detach(), slot_tk, y.shape[0])
    return _Combine.apply(y, w, slot_tk, slot_token, s_slot)


def moe_collect_autograd(g: torch.Tensor, slot_tk: torch.Tensor, slot_token: torch.Tensor) -> torch.Tensor:
    """out [T, D] = sum_k g[slot_tk[t, k]] (unweighted; each slot owned by at most one (t, k)) with autograd:
    dg = moe_dispatch(dout, slot_token). The transpose of ``moe_dispatch_autograd``."""
    return _Collect.apply(g, slot_tk, slot_token)
