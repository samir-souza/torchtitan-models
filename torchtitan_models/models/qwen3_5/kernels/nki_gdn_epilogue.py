# Created by Neuron Agentic Development (NAD)
"""Fused GDN epilogue (forward + backward) for Qwen3.5 training on Trainium2.

Replaces the PyTorch ops between the GDN core kernel and ``out_proj`` (``RowInnerGDN.run_stages``' head-major ->
token-major transpose and ``GDN.forward``'s ``GatedRMSNorm`` (SiLU gate) + reshape): per (token t, value head h)

    y[t, h * V + v] = o[b, h, s, v] * rsqrt(mean_v o[b, h, s, :]^2 + eps) * weight[v] * silu(z[t, h * V + v])

with t = b * S + s, from the head-major GDN core output ``o [B, Hv, S, V]`` and the token-major gate
``z [T, Hv * V]`` (``in_proj_z`` output) straight into the token-major ``out_proj`` input ``y [T, Hv * V]``.

Layout ("partition-major tokens", as ``nki_gdn_prologue``). Inside a row, token s = p * n + j (n = S / 128) lives
on partition p, block j: every partition holds n CONSECUTIVE tokens, so a work unit (row, nj blocks, G heads) is
  * per head of o / do ``[S, V]``: one DMA with nj * 256 contiguous bytes per partition,
  * z / dy / y / dz: one DMA with G * 256-byte runs (row stride Hv * V),
  * per-(token, head) statistics: [128, G, nj] tiles; rstd ([B, Hv, S] fp32) is one DMA with nj * 4-byte runs.
No layout change is ever materialized: the head-major -> token-major "transpose" is just these access patterns.

Engines (one NeuronCore, per head and block of 16 tokens per partition, i.e. [128, 2048] elements):
  * VectorE: the elementwise products. bf16 x bf16 -> bf16 SBUF operands run in the 2x mode (~1.2 us), also with a
    stride-0 broadcast of ``weight`` along the middle axis; a per-(token, head) statistic broadcast along V
    (innermost stride 0) or any fp32 operand runs at 1x (~2.3 us).
  * Per-token sums over V (sum o^2; backward: sum A' o) never touch the VectorE (``_RowSums``): TensorE transposes
    into bf16 PSUM, ScalarE square / copy straight from PSUM, TensorE ones-matmuls (contraction over V).
  * ScalarE: silu / silu_dx (whole groups), the PSUM evacuations above, rsqrt for a whole group in one instruction.
  * TensorE: also the dw reduction (diagonal of sum_tok A^T o in one PSUM bank per program) and the weight broadcast.
  * GpSimd: only the store queue (software DGE). Its elementwise rate is ~15x below the VectorE 2x mode, and it
    shares the VectorE perf-mode SBUF port, so it does no compute.
Each unit is emitted in two stages, the second one unit late (``_skewed``): loads / ScalarE / TensorE work of the
next unit are queued ahead of the statistics-dependent VectorE work of this one.

Forward:  g = silu(z) (in place); per head ss = sum_v o^2; r = rsqrt(ss / V + eps) (ScalarE, from PSUM, saved as
          rstd); y = ((o * g) * w) * r (VectorE, written over g, stored as y).
Backward (o, z, w, rstd saved; dy given):
    dyr = dy * r;  A = dyr * g;  A' = A * w (= r dL/dn);  m = sum_v A' o (``_RowSums``);  kappa = r^2 m / V
    do = A' - kappa * o;   dz = dyr * (o * w) * g';   dw = sum_tok A * o  (summed over heads and rows)
    [d/do of rms_norm: r (a - n mean_v(a n)) with a = dy w g, n = o r; rewritten so that only dy * r and kappa * o
    multiply by a per-token statistic.]

Numerics: fp32 math in every instruction (ScalarE / VectorE compute in fp32), bf16 rounding of the products between
instructions (needed for the VectorE 2x mode). Relative L2 vs the fp32 reference ~3.4e-3 (y) and ~3.7-3.9e-3 (do, dz)
(today's path: 1.7e-3, the final rounding only); dw ~2.5e-3 (fp32 accumulation). rstd ~1.5e-4 (ScalarE rsqrt over
bf16 squares). Non-bf16 weights are used exactly (hi + lo split, fp32 tile; their products run at 1x).

Measured (trn2, LNC=2, B=1, S=4096, Hv=32, bf16, device profile): forward 0.22 ms, backward 0.46-0.47 ms (today's
transpose + GatedRMSNorm compiled with torch.compile(backend="neuron"): 1.56 ms / 1.40 ms).

SPMD: the value heads are split contiguously over the launch-grid programs ([2] on LNC=2); dw is returned per
program ([programs, V] fp32) and summed by the torch wrapper.

Torch entry point: ``gdn_epilogue`` (autograd through the custom ops ``qwen35::gdn_epilogue_fwd`` ->
(y, rstd) and ``qwen35::gdn_epilogue_bwd``, torch-neuronx ``nki_op``); off Neuron it runs ``reference_epilogue``
(fp32 math).

Restrictions: V = 128, S a multiple of 128, Hv divisible by the program count, bf16 o / z / dy, SiLU gate.
"""

from __future__ import annotations

import functools

import nki
import nki.isa as nisa
import nki.language as nl
import torch
import torch.nn.functional as F
from nkilib.core.utils.kernel_assert import kernel_assert

P = 128  # partitions = tokens per block = head dim V

LOAD_DMA = {"dge_mode": nisa.dge_mode.hwdge, "engine": nisa.engine.sync}  # loads: hardware DGE, Sync queue
STORE_DMA = {"dge_mode": nisa.dge_mode.swdge}  # stores: GpSimd (software DGE) queue
STATIC_DMA = {"dge_mode": nisa.dge_mode.none}  # descriptors precomputed by the runtime (no on-device generation)
# token-major DMAs (z, dy loads; y, dz stores: 128 * nj descriptors of group_heads * 256 bytes) by mode
_TOKEN_LOAD = {0: LOAD_DMA, 1: STATIC_DMA, 2: STORE_DMA}
_TOKEN_STORE = {0: STORE_DMA, 1: STATIC_DMA, 2: LOAD_DMA}

F32 = nl.float32
BF16 = nl.bfloat16


# ----------------------------------------------------------------------------------------------------------------
# PyTorch reference (fp32 math), the CPU path and the test oracle
# ----------------------------------------------------------------------------------------------------------------


def reference_epilogue(o_BHSV: torch.Tensor, z_TC: torch.Tensor, weight: torch.Tensor, *, eps: float,
                       out_dtype: torch.dtype | None = None) -> torch.Tensor:
    """The epilogue in plain PyTorch with fp32 math (differentiable), same semantics as today's path

        o_THV = o_BHSV.transpose(1, 2).reshape(T, Hv, V); z_THV = z_TC.view(T, Hv, V)
        y = GatedRMSNorm(o_THV, z_THV).reshape(T, Hv * V)
          = (F.rms_norm(o.float(), (V,), weight.float(), eps) * silu(z.float())).to(o.dtype)

    ``out_dtype``: dtype of y (default: the dtype of ``o_BHSV``; ``torch.float32`` for an fp32 oracle)."""
    b, hv, s, v = o_BHSV.shape
    t = b * s
    out_dtype = o_BHSV.dtype if out_dtype is None else out_dtype
    o_THV = o_BHSV.float().transpose(1, 2).reshape(t, hv, v)
    z_THV = z_TC.float().reshape(t, hv, v)
    y = F.rms_norm(o_THV, (v,), weight.float(), eps) * F.silu(z_THV)
    return y.reshape(t, hv * v).to(out_dtype)


# ----------------------------------------------------------------------------------------------------------------
# Kernel helpers (traced inline, no @nki.jit)
# ----------------------------------------------------------------------------------------------------------------


def _program_heads(n_heads):
    """Contiguous [start, start + count) share of ``n_heads`` for this program of the launch grid."""
    n_programs = nl.num_programs(axes=0)
    program = nl.program_id(axis=0)
    kernel_assert(n_heads % n_programs == 0, f"head count {n_heads} must be divisible by {n_programs} programs")
    count = n_heads // n_programs
    return program * count, count


def _head_view(t_hbm, row, head, j0, nj):
    """[128 p, nj, V] view of head-major ``t_hbm[row, head]`` ([B, H, S, V]): token p * n + j0 + jj at (p, jj)."""
    n_heads, seq = t_hbm.shape[1], t_hbm.shape[2]
    n = seq // P
    return t_hbm.ap(pattern=[[n * P, P], [P, nj], [1, P]], offset=((row * n_heads + head) * seq + j0) * P)


def _token_view(t_hbm, row, seq, c0, width, j0, nj):
    """[128 p, nj, width] view of token-major ``t_hbm[row * S + p * n + j0 + jj, c0:c0 + width]`` ([T, C])."""
    n_ch = t_hbm.shape[1]
    n = seq // P
    return t_hbm.ap(pattern=[[n * n_ch, P], [n_ch, nj], [1, width]], offset=(row * seq + j0) * n_ch + c0)


def _rows_view(t_hbm, row, h0, hp, j0, nj):
    """[128 p, hp, nj] view of ``t_hbm[row, h0:h0 + hp, p * n + j0 + jj]`` ([B, H, S] fp32 per-head statistics)."""
    n_heads, seq = t_hbm.shape[1], t_hbm.shape[2]
    n = seq // P
    return t_hbm.ap(pattern=[[n, P], [seq, hp], [1, nj]], offset=(row * n_heads + h0) * seq + j0)


def _weight_tile(w_hbm):
    """weight [V] on every partition, [128, V]: bf16 for bf16 weights (the w products stay bf16 x bf16, VectorE 2x
    mode), fp32 = hi + lo (two bf16 pieces, exact to ~2^-17) for other dtypes (the w products run at 1x).

    One contiguous 1-partition load, broadcast over the partitions on the TensorE (K = 1 outer products with ones,
    accumulated in fp32 PSUM): a partition-stride-0 DMA of the 256-byte row takes ~13 us on the load queue."""
    w_raw = nl.ndarray((1, P), dtype=w_hbm.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=w_raw, src=w_hbm.ap(pattern=[[P, 1], [1, P]], offset=0), **LOAD_DMA)
    ones = nl.ndarray((1, P), dtype=BF16, buffer=nl.sbuf)
    nisa.memset(dst=ones, value=1.0)
    hi = nl.ndarray((1, P), dtype=BF16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=hi, src=w_raw, engine=nisa.engine.vector)
    pieces = [hi]
    if w_hbm.dtype != BF16:
        w_f = nl.ndarray((1, P), dtype=F32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=w_f, src=w_raw, engine=nisa.engine.vector)
        lo = nl.ndarray((1, P), dtype=BF16, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=lo, data1=w_f, data2=hi, op=nl.subtract, engine=nisa.engine.vector)
        pieces.append(lo)
    ps = nl.ndarray((P, P), dtype=F32, buffer=nl.psum)
    for i, piece in enumerate(pieces):
        nisa.nc_matmul(dst=ps, stationary=ones, moving=piece, accumulate=i > 0)
    w_t = nl.ndarray((P, P), dtype=BF16 if w_hbm.dtype == BF16 else F32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=w_t, src=ps, engine=nisa.engine.vector)
    return w_t


def _bcast_v(stat):
    """[128, nj] -> stride-0 view [128, nj, V] (innermost broadcast: VectorE runs these at 1x)."""
    return stat.expand_dim(2).broadcast(2, P)


def _bcast_j(w_tile, nj):
    """[128, V] -> stride-0 view [128, nj, V] (middle broadcast: keeps the 2x VectorE mode for a bf16 tile)."""
    return w_tile.expand_dim(1).broadcast(1, nj)


class _RowSums:
    """Per-token sums over V off the VectorE: dst[tok, j] = sum_v act(x[tok, j, v]) for x [128 tok, nj, V] bf16.

    TensorE transposes of the [128 tok, 128 v] blocks into bf16 PSUM (one bank = 8 blocks), ScalarE ``act`` straight
    from PSUM into SBUF (channel-major, bf16: square for the forward's sum of squares, copy for the backward's
    sum_v A' o), TensorE ones-matmuls (contraction over v) into the fp32 PSUM column of each block. The ones-matmuls
    of a bank are emitted one bank late (also across heads), so the TensorE queue never waits for the ScalarE work
    of the bank it just transposed; ``finish`` flushes."""

    BANK = 8  # bf16 128 x 128 blocks per 2 KiB PSUM bank

    def __init__(self, act):
        self.act = act
        self.ones = nl.ndarray((P, 1), dtype=BF16, buffer=nl.sbuf)
        nisa.memset(dst=self.ones, value=1.0)
        self.pending = None

    def _flush(self):
        if self.pending is not None:
            xc, dst, nb = self.pending
            for i in range(nb):
                nisa.nc_matmul(dst=dst[:, i:i + 1], stationary=xc[:, i, :], moving=self.ones, accumulate=False)
            self.pending = None

    def head(self, x_t, nj, dst):
        """x_t [128, nj, V] bf16 -> dst [128, nj] (fp32 PSUM)."""
        for b0 in range(0, nj, self.BANK):
            nb = min(self.BANK, nj - b0)
            pt = nl.ndarray((P, nb, P), dtype=BF16, buffer=nl.psum)
            for i in range(nb):
                nisa.nc_transpose(dst=pt[:, i, :], data=x_t[:, b0 + i, :], engine=nisa.engine.tensor)
            self._flush()
            xc = nl.ndarray((P, nb, P), dtype=BF16, buffer=nl.sbuf)
            nisa.activation(dst=xc, op=self.act, data=pt)
            self.pending = (xc, dst[:, b0:b0 + nb], nb)

    def finish(self):
        self._flush()


def _units(n_heads, n_rows, seq, block_tokens, group_heads):
    """This program's (row, j0, nj, g0, gh) work units."""
    h_start, h_count = _program_heads(n_heads)
    n = seq // P
    units = []
    for row in range(n_rows):
        for j0 in range(0, n, block_tokens):
            nj = min(block_tokens, n - j0)
            for g0 in range(h_start, h_start + h_count, group_heads):
                units.append((row, j0, nj, g0, min(group_heads, h_start + h_count - g0)))
    return units


def _skewed(units, stage_a, stage_b):
    """Emit stage_a(u) for every unit and stage_b(u, state) one unit late (stage_a(u + 1) is queued before
    stage_b(u)), so the loads / ScalarE / TensorE work of the next unit is ahead of the VectorE work of this one."""
    prev = None
    for u in units:
        state = stage_a(*u)
        if prev is not None:
            stage_b(*prev)
        prev = (u, state)
    if prev is not None:
        stage_b(*prev)


def _check(o, z):
    n_rows, n_heads, seq, v = o.shape
    kernel_assert(v == P, f"value head dim must be {P}")
    kernel_assert(seq % P == 0, "seq_len must be a multiple of 128")
    kernel_assert(z.shape[0] == n_rows * seq and z.shape[1] == n_heads * P, "z must be [B * S, Hv * V]")
    return n_rows, n_heads, seq


# ----------------------------------------------------------------------------------------------------------------
# Forward kernel
# ----------------------------------------------------------------------------------------------------------------


@nki.jit
def gdn_epilogue_fwd_kernel(o, z, weight, eps, block_tokens=16, group_heads=4, rsqrt_gpsimd=0, skew=1,
                            token_load=0, token_store=0):
    """Fused GDN epilogue forward.

    Args:
        o: [B, Hv, S, V] bf16 head-major GDN core output.
        z: [B * S, Hv * V] bf16 token-major gate (in_proj_z output).
        weight: [V] norm weight (any float dtype).
        eps: rms_norm epsilon.
        block_tokens: tokens per partition per work unit (<= S / 128).
        group_heads: heads per z / y DMA (run length group_heads * 256 bytes).
        rsqrt_gpsimd: 1: rsqrt on GpSimd (higher precision, slower) instead of ScalarE.
        skew: 1: emit the VectorE stage of a unit after the load / ScalarE stage of the next one.
        token_load, token_store: DGE mode of the z (dy) loads / y (dz) stores: 0 hardware DGE (Sync) loads and
            software DGE (GpSimd) stores, 1 precomputed descriptors, 2 the other way round (no gain measured).

    Returns:
        y: [B * S, Hv * V] (dtype of o), token-major;
        rstd: [B, Hv, S] fp32, rsqrt(mean_v o^2 + eps) (saved for the backward).

    Per unit (row, block of tokens, group of heads): silu(z) in place (ScalarE); per head the sum of squares
    (``_RowSums``); r = rsqrt(ss / V + eps) for the group (one ScalarE instruction, from PSUM); per head on the VectorE
    y = ((o * g) * w) * r, written over g (the y tile is the z tile).
    """
    n_rows, n_heads, seq = _check(o, z)
    y = nl.ndarray(z.shape, dtype=o.dtype, buffer=nl.shared_hbm)
    rstd = nl.ndarray((n_rows, n_heads, seq), dtype=F32, buffer=nl.shared_hbm)
    w_b = _weight_tile(weight)
    sumsq = _RowSums(nl.square)

    def stage_a(row, j0, nj, g0, gh):  # loads, silu, sums of squares, rstd (DMA / ScalarE / TensorE)
        width = gh * P
        zg = nl.ndarray((P, nj, width), dtype=z.dtype, buffer=nl.sbuf)  # z -> silu(z) -> y
        nisa.dma_copy(dst=zg, src=_token_view(z, row, seq, g0 * P, width, j0, nj), **_TOKEN_LOAD[token_load])
        nisa.activation(dst=zg, op=nl.silu, data=zg)
        ss = nl.ndarray((P, gh, nj), dtype=F32, buffer=nl.psum)
        for hh in range(gh):
            o_t = nl.ndarray((P, nj, P), dtype=o.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=o_t, src=_head_view(o, row, g0 + hh, j0, nj), **LOAD_DMA)
            sumsq.head(o_t, nj, ss[:, hh, :])
            # (o * g) * w needs no statistics: queued on the VectorE as soon as g and o are there
            yh = zg[:, :, hh * P:(hh + 1) * P]
            nisa.tensor_tensor(dst=yh, data1=o_t, data2=yh, op=nl.multiply, engine=nisa.engine.vector)
            nisa.tensor_tensor(dst=yh, data1=yh, data2=_bcast_j(w_b, nj), op=nl.multiply, engine=nisa.engine.vector)
        sumsq.finish()
        r = nl.ndarray((P, gh, nj), dtype=F32, buffer=nl.sbuf)
        if rsqrt_gpsimd:
            ms = nl.ndarray((P, gh, nj), dtype=F32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=ms, data=ss, op0=nl.multiply, operand0=1.0 / P, op1=nl.add, operand1=eps,
                               engine=nisa.engine.vector)
            nisa.tensor_scalar(dst=r, data=ms, op0=nl.rsqrt, operand0=0.0, engine=nisa.engine.gpsimd)
        else:
            nisa.activation(dst=r, op=nl.rsqrt, data=ss, scale=1.0 / P, bias=eps)
        nisa.dma_copy(dst=_rows_view(rstd, row, g0, gh, j0, nj), src=r, **STORE_DMA)
        return zg, r

    def stage_b(unit, state):  # y = ((o * g) * w) * r: the r multiply on the VectorE, store
        row, j0, nj, g0, gh = unit
        zg, r = state
        for hh in range(gh):
            yh = zg[:, :, hh * P:(hh + 1) * P]
            nisa.tensor_tensor(dst=yh, data1=yh, data2=_bcast_v(r[:, hh, :]), op=nl.multiply,
                               engine=nisa.engine.vector)
        nisa.dma_copy(dst=_token_view(y, row, seq, g0 * P, gh * P, j0, nj), src=zg, **_TOKEN_STORE[token_store])

    units = _units(n_heads, n_rows, seq, block_tokens, group_heads)
    if skew:
        _skewed(units, stage_a, lambda u, st: stage_b(u, st))
    else:
        for u in units:
            stage_b(u, stage_a(*u))
    return y, rstd


# ----------------------------------------------------------------------------------------------------------------
# Backward kernel
# ----------------------------------------------------------------------------------------------------------------


@nki.jit
def gdn_epilogue_bwd_kernel(o, z, weight, rstd, dy, block_tokens=16, group_heads=2, skew=1, r_tile=0, kappa_tile=0,
                            token_load=0, token_store=0):
    """Fused GDN epilogue backward.

    Args:
        o, z, weight: the forward inputs; rstd: the forward's second output ([B, Hv, S] fp32);
        dy: [B * S, Hv * V] bf16 output gradient (token-major).
        block_tokens, group_heads, skew, token_load, token_store: see ``gdn_epilogue_fwd_kernel``.
        r_tile: 1: materialize r along V as a bf16 tile on the ScalarE so that dy * r runs in the VectorE 2x mode
            (~15 us faster at B=1, S=4096, one more bf16 rounding: do / dz ~4.2e-3 instead of ~3.9e-3).
        kappa_tile: 1: same for kappa (measured slower: the ScalarE becomes the bottleneck).

    Returns:
        do: [B, Hv, S, V] (dtype of o, head-major); dz: [B * S, Hv * V] (dtype of z);
        dw: [programs, V] fp32 per-program partial weight gradients (sum over axis 0).

    Per unit: g = silu(z), g' = silu_dx(z) (ScalarE, whole group); per head on the VectorE
        dyr = dy * r; A = dyr * g; dw += sum_tok A * o (TensorE, diagonal of A^T o); A' = A * w (= r * dL/dn);
        m = sum_v A' * o (``_RowSums``); dz = dyr * (o * w) * g'
    and one unit later (needs m): kappa = r^2 m / V; do = A' - kappa * o.
    """
    n_rows, n_heads, seq = _check(o, z)
    n_programs = nl.num_programs(axes=0)
    program = nl.program_id(axis=0)
    do = nl.ndarray(o.shape, dtype=o.dtype, buffer=nl.shared_hbm)
    dz = nl.ndarray(z.shape, dtype=z.dtype, buffer=nl.shared_hbm)
    dw = nl.ndarray((n_programs, P), dtype=F32, buffer=nl.shared_hbm)
    w_b = _weight_tile(weight)
    iota = nl.ndarray((P, P), dtype=nl.int32, buffer=nl.sbuf)
    nisa.iota(dst=iota, pattern=[[-1, P]], offset=0, channel_multiplier=1)
    ident_f = nl.ndarray((P, P), dtype=F32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=ident_f, data=iota, op0=nl.equal, operand0=0, engine=nisa.engine.vector)
    ps_dw = nl.ndarray((P, P), dtype=F32, buffer=nl.psum)  # [v, v'] = sum_tok A[:, v] o[:, v']
    rowsum = _RowSums(nl.copy)
    dw_state = {"first": True}

    def stage_a(row, j0, nj, g0, gh):
        width = gh * P
        zt = nl.ndarray((P, nj, width), dtype=z.dtype, buffer=nl.sbuf)  # z -> g'
        nisa.dma_copy(dst=zt, src=_token_view(z, row, seq, g0 * P, width, j0, nj), **_TOKEN_LOAD[token_load])
        dyt = nl.ndarray((P, nj, width), dtype=dy.dtype, buffer=nl.sbuf)  # dy -> dyr
        nisa.dma_copy(dst=dyt, src=_token_view(dy, row, seq, g0 * P, width, j0, nj), **_TOKEN_LOAD[token_load])
        r = nl.ndarray((P, gh, nj), dtype=F32, buffer=nl.sbuf)
        nisa.dma_copy(dst=r, src=_rows_view(rstd, row, g0, gh, j0, nj), **LOAD_DMA)
        gt = nl.ndarray((P, nj, width), dtype=BF16, buffer=nl.sbuf)  # g -> A -> A' o
        nisa.activation(dst=gt, op=nl.silu, data=zt)
        nisa.activation(dst=zt, op=nl.silu_dx, data=zt)
        mm = nl.ndarray((P, gh, nj), dtype=F32, buffer=nl.psum)
        heads = []
        for hh in range(gh):
            cols = slice(hh * P, (hh + 1) * P)
            o_t = nl.ndarray((P, nj, P), dtype=o.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=o_t, src=_head_view(o, row, g0 + hh, j0, nj), **LOAD_DMA)
            rt = nl.ndarray((P, nj, P), dtype=BF16, buffer=nl.sbuf)  # R -> A'
            dyr = dyt[:, :, cols]
            if r_tile:  # bf16 R tile (ScalarE): dy * R is a 2x VectorE instruction
                nisa.activation(dst=rt, op=nl.copy, data=_bcast_v(r[:, hh, :]))
                nisa.tensor_tensor(dst=dyr, data1=dyr, data2=rt, op=nl.multiply, engine=nisa.engine.vector)
            else:  # fp32 r broadcast (1x VectorE instruction, one bf16 rounding less)
                nisa.tensor_tensor(dst=dyr, data1=dyr, data2=_bcast_v(r[:, hh, :]), op=nl.multiply,
                                   engine=nisa.engine.vector)
            a1 = gt[:, :, cols]
            nisa.tensor_tensor(dst=a1, data1=dyr, data2=a1, op=nl.multiply, engine=nisa.engine.vector)
            for j in range(nj):
                nisa.nc_matmul(dst=ps_dw, stationary=a1[:, j, :], moving=o_t[:, j, :],
                               accumulate=not dw_state["first"])
                dw_state["first"] = False
            nisa.tensor_tensor(dst=rt, data1=a1, data2=_bcast_j(w_b, nj), op=nl.multiply, engine=nisa.engine.vector)
            nisa.tensor_tensor(dst=a1, data1=rt, data2=o_t, op=nl.multiply, engine=nisa.engine.vector)
            rowsum.head(a1, nj, mm[:, hh, :])
            # dz = dyr * (o * w) * g' needs no statistics
            tw = nl.ndarray((P, nj, P), dtype=BF16, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=tw, data1=o_t, data2=_bcast_j(w_b, nj), op=nl.multiply, engine=nisa.engine.vector)
            nisa.tensor_tensor(dst=tw, data1=tw, data2=dyr, op=nl.multiply, engine=nisa.engine.vector)
            nisa.tensor_tensor(dst=zt[:, :, cols], data1=tw, data2=zt[:, :, cols], op=nl.multiply,
                               engine=nisa.engine.vector)
            heads.append((o_t, rt))
        rowsum.finish()
        nisa.dma_copy(dst=_token_view(dz, row, seq, g0 * P, width, j0, nj), src=zt, **_TOKEN_STORE[token_store])
        return gt, r, mm, heads

    def stage_b(unit, state):
        row, j0, nj, g0, gh = unit
        gt, r, mm, heads = state
        kap = nl.ndarray((P, gh, nj), dtype=F32, buffer=nl.sbuf)  # kappa = r^2 m / V
        nisa.tensor_tensor(dst=kap, data1=r, data2=r, op=nl.multiply, engine=nisa.engine.vector)
        nisa.scalar_tensor_tensor(dst=kap, data=mm, op0=nl.multiply, operand0=1.0 / P, op1=nl.multiply,
                                  operand1=kap)
        for hh in range(gh):
            cols = slice(hh * P, (hh + 1) * P)
            o_t, ap = heads[hh]
            ko = gt[:, :, cols]
            if kappa_tile:
                kt = nl.ndarray((P, nj, P), dtype=BF16, buffer=nl.sbuf)
                nisa.activation(dst=kt, op=nl.copy, data=_bcast_v(kap[:, hh, :]))
                nisa.tensor_tensor(dst=ko, data1=o_t, data2=kt, op=nl.multiply, engine=nisa.engine.vector)
            else:
                nisa.tensor_tensor(dst=ko, data1=o_t, data2=_bcast_v(kap[:, hh, :]), op=nl.multiply,
                                   engine=nisa.engine.vector)
            nisa.tensor_tensor(dst=ap, data1=ap, data2=ko, op=nl.subtract, engine=nisa.engine.vector)
            nisa.dma_copy(dst=_head_view(do, row, g0 + hh, j0, nj), src=ap, **STORE_DMA)

    units = _units(n_heads, n_rows, seq, block_tokens, group_heads)
    if skew:
        _skewed(units, stage_a, lambda u, st: stage_b(u, st))
    else:
        for u in units:
            stage_b(u, stage_a(*u))
    # dw[v] = diag(ps_dw)
    prod = nl.ndarray((P, P), dtype=F32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=prod, data1=ps_dw, data2=ident_f, op=nl.multiply, engine=nisa.engine.vector)
    dw_sb = nl.ndarray((P, 1), dtype=F32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=dw_sb, op=nl.add, data=prod, axis=(1,))
    nisa.dma_copy(dst=dw.ap(pattern=[[1, P], [1, 1]], offset=program * P), src=dw_sb)
    return do, dz, dw


# ----------------------------------------------------------------------------------------------------------------
# Torch custom ops + autograd
# ----------------------------------------------------------------------------------------------------------------


@functools.cache
def _nki():
    """(wrapped forward kernel, wrapped backward kernel, launch grid); lazy so CPU-only use needs no Neuron stack."""
    from torch_neuronx.nki_hop import wrap_nki
    from torch_neuronx.utils import get_logical_neuron_cores

    return wrap_nki(gdn_epilogue_fwd_kernel), wrap_nki(gdn_epilogue_bwd_kernel), (int(get_logical_neuron_cores()),)


def reference_rstd(o_BHSV: torch.Tensor, eps: float) -> torch.Tensor:
    """rsqrt(mean_v o^2 + eps) [B, Hv, S] fp32 (the forward kernel's second output)."""
    return torch.rsqrt(o_BHSV.float().pow(2).mean(-1) + eps)


def _fwd_impl(o: torch.Tensor, z: torch.Tensor, weight: torch.Tensor,
              eps: float) -> tuple[torch.Tensor, torch.Tensor]:
    if o.device.type != "neuron":
        with torch.no_grad():
            return reference_epilogue(o, z, weight, eps=eps), reference_rstd(o, eps)
    fwd, _, grid = _nki()
    return tuple(fwd[grid](o, z, weight, eps=eps))


def _fwd_fake(o, z, weight, eps):
    return z.new_empty(z.shape, dtype=o.dtype), o.new_empty(o.shape[:3], dtype=torch.float32)


def _bwd_impl(o: torch.Tensor, z: torch.Tensor, weight: torch.Tensor, rstd: torch.Tensor,
              dy: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if o.device.type != "neuron":  # runs below autograd: the VJP needs a fresh graph, see _reference_vjp
        raise NotImplementedError("qwen35::gdn_epilogue_bwd runs on Neuron; off Neuron use _reference_vjp")
    _, bwd, grid = _nki()
    return tuple(bwd[grid](o, z, weight, rstd, dy))


def _bwd_fake(o, z, weight, rstd, dy):
    from torch_neuronx.utils import get_logical_neuron_cores

    return (torch.empty_like(o), torch.empty_like(z),
            weight.new_empty((int(get_logical_neuron_cores()), weight.shape[0]), dtype=torch.float32))


def _reference_vjp(o, z, weight, dy, eps):
    """VJP of the fp32 reference (CPU path of the autograd backward); grads in fp32."""
    leaves = [x.detach().float().requires_grad_() for x in (o, z, weight)]
    with torch.enable_grad():
        y = reference_epilogue(*leaves, eps=eps, out_dtype=torch.float32)
        return torch.autograd.grad(y, leaves, dy.float())


def _register(name, impl, fake):
    """torch-neuronx ``nki_op`` (lowered into compiled graphs) when available, else a plain custom op."""
    try:
        from torch_neuronx.nki_hop import nki_op
    except ImportError:
        op = torch.library.custom_op(name, mutates_args=())(impl)
        op.register_fake(fake)
        return op
    return nki_op(name, impl, mutates_args={}, fake_fn=fake)


gdn_epilogue_fwd = _register("qwen35::gdn_epilogue_fwd", _fwd_impl, _fwd_fake)
gdn_epilogue_bwd = _register("qwen35::gdn_epilogue_bwd", _bwd_impl, _bwd_fake)


def _setup_context(ctx, inputs, output):
    o, z, weight, eps = inputs
    ctx.save_for_backward(o, z, weight, output[1])
    ctx.mark_non_differentiable(output[1])  # rstd: auxiliary (saved statistics), no gradient flows through it
    ctx.set_materialize_grads(False)
    ctx.eps = eps


def _backward(ctx, dy, _d_rstd):
    o, z, weight, rstd = ctx.saved_tensors
    if dy is None:
        return None, None, None, None
    if o.device.type == "neuron":
        d_o, d_z, dw = gdn_epilogue_bwd(o, z, weight, rstd, dy.contiguous())
        dw = dw.sum(0)
    else:
        d_o, d_z, dw = _reference_vjp(o, z, weight, dy, ctx.eps)
    return d_o.to(o.dtype), d_z.to(z.dtype), dw.to(weight.dtype), None


gdn_epilogue_fwd.register_autograd(_backward, setup_context=_setup_context)


def gdn_epilogue(o_BHSV: torch.Tensor, z_TC: torch.Tensor, weight: torch.Tensor, *, eps: float) -> torch.Tensor:
    """GDN epilogue: gated RMSNorm of the head-major GDN core output, token-major result (the out_proj input).

    Args:
        o_BHSV: [B, Hv, S, V] GDN core output (head-major, bf16).
        z_TC: [B * S, Hv * V] gate (in_proj_z output, token-major, bf16); head h = columns h * V .. h * V + V - 1.
        weight: [V] GatedRMSNorm weight (any float dtype). eps: GatedRMSNorm epsilon.
    Returns:
        y [B * S, Hv * V] (dtype of o_BHSV) = GatedRMSNorm(o.transpose(1, 2).reshape(T, Hv, V), z.view(T, Hv, V))
        reshaped to [T, Hv * V]; differentiable w.r.t. o, z and weight.

    On Neuron tensors: the NKI kernels (custom op with autograd); elsewhere ``reference_epilogue`` (fp32 math).
    """
    if o_BHSV.device.type != "neuron":
        return reference_epilogue(o_BHSV, z_TC, weight, eps=eps)
    b, hv, s, v = o_BHSV.shape
    if v != P or s % P:
        raise ValueError(f"the NKI GDN epilogue needs V = {P} and S % {P} == 0, got V = {v}, S = {s}")
    if tuple(z_TC.shape) != (b * s, hv * v):
        raise ValueError(f"z_TC must be [{b * s}, {hv * v}], got {tuple(z_TC.shape)}")
    if o_BHSV.dtype != torch.bfloat16 or z_TC.dtype != torch.bfloat16:
        raise ValueError("the NKI GDN epilogue needs bf16 o / z")
    if not torch.compiler.is_compiling():  # the logical-core query is compiler-disabled: a graph break if traced
        programs = _nki()[2][0]
        if hv % programs:
            raise ValueError(f"the NKI GDN epilogue splits the {hv} value heads over {programs} logical-core programs")
    return gdn_epilogue_fwd(o_BHSV.contiguous(), z_TC.contiguous(), weight.contiguous(), float(eps))[0]
