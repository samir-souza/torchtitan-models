# Created by Neuron Agentic Development (NAD)
"""Fused elementwise work around Qwen3.5's full-attention flash kernel (forward + backward), Trainium2.

Replaces the PyTorch ops of ``Qwen35Attention.forward`` between the projections and ``wo``:

    prologue   q / gate split of the wq output, OffsetRMSNorm(q), OffsetRMSNorm(k) (fp32:
               x * rsqrt(mean(x^2) + eps) * (1 + w)), partial RoPE (rotate-half on the first R channels of every
               head), and the head-major layouts of q / k / v the flash kernels read
    core       causal flash attention: nkilib ``attention_cte`` forward / ``attention_bwd`` backward called directly
               in their native layouts (native GQA: no K/V head expansion, no transposes around the kernels)
    epilogue   out * sigmoid(gate) in the token-major layout ``wo`` reads

Layouts (B rows of S tokens, T = B * S; H query heads, Hk KV heads, head dim D, rotary dim R):

    xqg  [T, H * 2D]   wq output, per head [q (D) | gate (D)] (bf16)     xk, xv [T, Hk * D]
    cs   [2R, T] fp32  RoPE cos (rows 0..R-1) and sin (rows R..2R-1) per token (``rope_tables``)
    qT   [B, H, D, S]  kT, vT [B, Hk, D, S]   v [B, Hk, S, D]            (what attention_cte / attention_bwd read)
    o    [B, H, S, D]  attention_cte output (tp_out=False); oT [B, H, D, S] (attention_bwd's ``o``, written by the
                       epilogue backward); lse [B, H, 128, S / 128] fp32 (attention_cte's tiled softmax statistics)
    y    [T, H * D]    epilogue output (``wo`` input)

Entry points (torch-neuronx ``nki_op`` custom ops with ``register_autograd``; off Neuron the PyTorch references):
  * ``attn_fused`` / op ``qwen35::attn_fused_fwd`` + ``_bwd`` (used by ``fused_attention_forward``): the whole chain
    as ONE op. Forward: prologue kernel -> attention_cte (q / k channel-major, natural output) -> epilogue kernel,
    which reads the gate in place from xqg (no gate copy). Backward: epilogue backward (do^T, dgate and o^T) ->
    attention_bwd -> prologue backward (writes dxqg's q and gate halves, dxk, dxv, dw).
  * ``attn_prologue`` / ``attn_core`` / ``attn_epilogue``: the three pieces as separate ops (prologue also returns
    the gate as a token-major copy [T, H * D]; the core uses tp_out=True, oT [B, H, D, S]). Same math; ~1 ms per
    layer slower (the gate copy and the transposed flash output, measured).
  * ``rope_tables`` (cos / sin from the module's RoPE cache) and ``fused_attention_forward`` (drop-in body of
    ``Qwen35Attention.forward``: projections -> ``attn_fused`` as the ``inner_attention`` remat region -> ``wo``).

Prologue kernels ("transposed" compute). A work unit is (row, 512 consecutive tokens, all heads). Each head block
[128 tokens, 128 channels] is moved to [128 channels, 128 tokens] on the TensorE (``nc_transpose``), so in SBUF the
head dim lives on partitions and tokens on the free axis:
  * per-token sums over the head dim (sum x^2; backward: sum (1 + w) du n) are ones-matmuls on the TensorE whose
    result is already broadcast to every partition (no per-token broadcast instructions),
  * the per-channel weights (1 + w) are per-partition scalars (fused into scalar_tensor_tensor operands),
  * the outputs are already in the [D, S] layouts of the flash kernels.
RoPE: rotate_half needs channel d +- R/2. Forward: the rotated channels are free-axis copies of the token-major
tile, transposed like the rest (the sign goes into a rotated weight vector). Backward: the incoming gradient is
already channel-major; its shifted copy is a matmul with a signed shift matrix (exact for bf16 data).

Forward math per (token, head), fp32 in every instruction; only the outputs are rounded to bf16:
    r = rsqrt(sum_d x^2 / D + eps);  out = r * (x * (1 + w) * cos + rot(x * (1 + w)) * sin)   (cos = 1, sin = 0
    beyond R)
Backward (recomputes r from x; dq / dk arrive channel-major from attention_bwd):
    du = cos * g + rot^T(sin * g);   n = r x;   dw += sum_tok du n;   m = sum_d (1 + w) du n
    dx = r * ((1 + w) du - n m / D)
bf16 roundings inside: x^2 (ss operand of the ones-matmul) and du n (operand of the m matmul); (1 + w) enters that
matmul exactly (bf16 hi + lo pieces). ``fast=1`` (KERNEL_OPTIONS["pro_bwd"]): bf16 SBUF intermediates (VectorE fast
mode) and the dw sums on the ScalarE: 2.96 ms instead of 3.55 ms at 4 x 4096, dx error ~3e-3 instead of ~1.7e-3.

Epilogue kernels (token-major compute, unit = (row, block_j * 128 tokens, all heads)): y = o * sigmoid(gate) with o
loaded token-major (``o_hm=1``) or transposed from oT on the TensorE. Backward: do = dy * s and o itself are
transposed to channel-major for attention_bwd, dgate = dy * o * s (1 - s).

SPMD: work units are split contiguously over the launch-grid programs ([2] on LNC=2); norm-weight gradients come
back per program ([2, D] fp32, zero rows for absent programs) and are summed by the torch wrapper.

Measured (trn2, LNC=2, 4 rows x 4096 tokens, H=16, Hk=2, D=256, device profile, standalone): prologue forward
1.3-1.5 ms, prologue backward 3.5 ms (2.96 ms with fast=1), epilogue forward 0.7 ms, epilogue backward 1.3 ms;
attention_cte 5.6 ms with this layout vs 7.4 ms for torch-neuronx's SDPA lowering (tp_q / tp_k, expanded K / V).

Restrictions: D a multiple of 128, R even with R / 2 a multiple of 32 and R <= 128, S a multiple of 128, bf16
activations, causal attention over rows of ``seq_len`` tokens, one epsilon for both norms.
"""

from __future__ import annotations

import functools

import nki
import nki.isa as nisa
import nki.language as nl
import torch
import torch.nn.functional as F
from nkilib.core.utils.kernel_assert import kernel_assert
from nkilib.core.utils.kernel_helpers import div_ceil

P = 128
F32 = nl.float32
BF16 = nl.bfloat16
DW_ROWS = 2  # rows of the per-program weight-gradient outputs (launch grids of 1 or 2 programs)
LSE_TILE = 128  # attention_cte / attention_bwd softmax-statistics tile (query tokens per tile)

_HW_SYNC = {"dge_mode": nisa.dge_mode.hwdge, "engine": nisa.engine.sync}
_HW_ACT = {"dge_mode": nisa.dge_mode.hwdge, "engine": nisa.engine.scalar}
_SW = {"dge_mode": nisa.dge_mode.swdge}
# dma_mode -> (loads, stores, HBM -> HBM copies): 0 compiler default; 1 loads / copies on the Sync queue (hardware
# DGE), stores on GpSimd (software DGE); 2 everything on the Sync queue; 3 loads Sync, stores / copies on the ACT queue
_DMA_MODES = {0: ({}, {}, {}), 1: (_HW_SYNC, _SW, _HW_SYNC), 2: (_HW_SYNC, _HW_SYNC, _HW_SYNC),
              3: (_HW_SYNC, _HW_ACT, _HW_ACT)}


# ----------------------------------------------------------------------------------------------------------------
# PyTorch references (fp32 math, differentiable): the CPU path and the test oracles
# ----------------------------------------------------------------------------------------------------------------


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def reference_prologue(xqg, xk, xv, q_weight, k_weight, cs, *, n_heads, n_kv_heads, seq_len, eps,
                       out_dtype=None):
    # eps: one epsilon for both norms (Qwen3.5: 1e-6)
    """Prologue in plain PyTorch (fp32 math). Same semantics as ``Qwen35Attention.forward`` up to bf16 rounding
    (today's path rounds the normed q / k to bf16 before RoPE; here only the outputs are rounded).

    Returns qT, kT [B, H(k), D, S], v [B, Hk, S, D], vT [B, Hk, D, S], gate [T, H * D] (``out_dtype``, default the
    dtype of ``xqg``)."""
    t = xqg.shape[0]
    s = seq_len
    b = t // s
    d = xqg.shape[1] // (2 * n_heads)
    r = cs.shape[0] // 2
    out_dtype = xqg.dtype if out_dtype is None else out_dtype
    cos = cs[:r].float().t()[:, None, :]  # [T, 1, R]
    sin = cs[r:].float().t()[:, None, :]
    xqg_THC = xqg.float().view(t, n_heads, 2 * d)
    q, gate = xqg_THC[..., :d], xqg_THC[..., d:]
    k = xk.float().view(t, n_kv_heads, d)

    def norm_rope(x, w):
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * (1.0 + w.float())
        xr = x[..., :r]
        return torch.cat([xr * cos + _rotate_half(xr) * sin, x[..., r:]], dim=-1)

    def chan_major(x):  # [T, H, D] -> [B, H, D, S]
        return x.view(b, s, x.shape[1], d).permute(0, 2, 3, 1)

    v = xv.float().view(b, s, n_kv_heads, d).transpose(1, 2)  # [B, Hk, S, D]
    return (chan_major(norm_rope(q, q_weight)).to(out_dtype).contiguous(),
            chan_major(norm_rope(k, k_weight)).to(out_dtype).contiguous(),
            v.to(out_dtype).contiguous(), v.transpose(2, 3).to(out_dtype).contiguous(),
            gate.reshape(t, n_heads * d).to(out_dtype).contiguous())


def reference_core(qT, kT, v, vT, *, scale, out_dtype=None, with_lse=True):
    """Causal attention in fp32 on the prologue layouts. Returns oT [B, H, D, S] and (``with_lse``) lse
    [B, H, 128, S / 128] fp32 in attention_cte's tiled layout (lse[b, h, p, i] is query token i * 128 + p), else
    None. ``vT`` is unused (it only feeds the device backward)."""
    del vT
    out_dtype = qT.dtype if out_dtype is None else out_dtype
    b, h, d, s = qT.shape
    rep = h // kT.shape[1]
    q = qT.float().transpose(2, 3)
    k = kT.float().transpose(2, 3).repeat_interleave(rep, dim=1)
    vv = v.float().repeat_interleave(rep, dim=1)
    o = F.scaled_dot_product_attention(q, k, vv, is_causal=True, scale=scale)
    lse_t = None
    if with_lse:
        scores = (q @ k.transpose(2, 3)) * scale
        mask = torch.ones(s, s, dtype=torch.bool, device=q.device).tril()
        lse = torch.logsumexp(scores.masked_fill(~mask, float("-inf")), dim=-1)  # [B, H, S]
        lse_t = lse.view(b, h, s // LSE_TILE, LSE_TILE).transpose(2, 3).contiguous()
    return o.transpose(2, 3).to(out_dtype).contiguous(), lse_t


def reference_epilogue(oT, gate, *, out_dtype=None):
    """y [T, H * D] = o * sigmoid(gate) (fp32 math), token-major."""
    b, h, d, s = oT.shape
    out_dtype = oT.dtype if out_dtype is None else out_dtype
    o = oT.float().permute(0, 3, 1, 2).reshape(b * s, h * d)
    return (o * torch.sigmoid(gate.float())).to(out_dtype)


def rope_tables(rope, positions: torch.Tensor | None, like_T: torch.Tensor) -> torch.Tensor:
    """cs [2R, T] fp32 (cos rows, then sin rows) from a torchtitan CosSinRoPE / MRoPE module: exactly the cache
    ``rope.apply_rotary_emb`` uses for these positions (1D text positions, 2D MRoPE positions or None). ``like_T``:
    any tensor with T leading rows (only its shape is read)."""
    r = rope.config.dim
    num_tokens = like_T.shape[0]
    cache = rope._reshape_cache(like_T, positions)  # [T, 1, 2R]
    return cache.reshape(num_tokens, 2 * r).float().t().contiguous()


# ----------------------------------------------------------------------------------------------------------------
# Kernel helpers (traced inline, no @nki.jit)
# ----------------------------------------------------------------------------------------------------------------


def _program_units(n_rows, n_blocks, block_j):
    """This program's contiguous share of the (row, first 128-token block, number of blocks) work units."""
    units = [(row, j0, min(block_j, n_blocks - j0)) for row in range(n_rows) for j0 in range(0, n_blocks, block_j)]
    n_programs = nl.num_programs(axes=0)
    program = nl.program_id(axis=0)
    per = div_ceil(len(units), n_programs)
    return units[program * per:(program + 1) * per]


def _w1_cols(w_hbm, nd):
    """[128, nd] fp32: 1 + w[db * 128 + p] (the OffsetRMSNorm scale per head-dim block, per partition)."""
    raw = nl.ndarray((P, nd), dtype=w_hbm.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=raw, src=w_hbm.ap(pattern=[[1, P], [P, nd]], offset=0))
    w1 = nl.ndarray((P, nd), dtype=F32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=w1, data=raw, op0=nl.add, operand0=1.0, engine=nisa.engine.vector)
    return w1


def _w1_rot(w_hbm, rdim):
    """[R, 1] fp32 signed rotated scale: -(1 + w[d + R/2]) for d < R/2, (1 + w[d - R/2]) above (rotate_half)."""
    half = rdim // 2
    raw = nl.ndarray((rdim, 1), dtype=w_hbm.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=raw[0:half, :], src=w_hbm.ap(pattern=[[1, half], [1, 1]], offset=half))
    nisa.dma_copy(dst=raw[half:rdim, :], src=w_hbm.ap(pattern=[[1, half], [1, 1]], offset=0))
    wr = nl.ndarray((rdim, 1), dtype=F32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=wr[0:half, :], data=raw[0:half, :], op0=nl.add, operand0=1.0, op1=nl.multiply,
                       operand1=-1.0, engine=nisa.engine.vector)
    nisa.tensor_scalar(dst=wr[half:rdim, :], data=raw[half:rdim, :], op0=nl.add, operand0=1.0,
                       engine=nisa.engine.vector)
    return wr


def _ones(dtype):
    ones = nl.ndarray((P, P), dtype=dtype, buffer=nl.sbuf)
    nisa.memset(dst=ones, value=1.0)
    return ones


def _weight_matrices(w1, nd, ones_f):
    """Per head-dim block, bf16 hi / lo stationaries [128 d, 128] with every column = 1 + w (exact in two pieces):
    the matmul sum_d (1 + w[d]) a[d, tok] lands broadcast on all 128 output partitions."""
    mats = []
    for db in range(nd):
        full = nl.ndarray((P, P), dtype=F32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=full, data=ones_f, op0=nl.multiply, operand0=w1[:, db:db + 1],
                           engine=nisa.engine.vector)
        hi = nl.ndarray((P, P), dtype=BF16, buffer=nl.sbuf)
        nisa.tensor_copy(dst=hi, src=full, engine=nisa.engine.vector)
        lo = nl.ndarray((P, P), dtype=BF16, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=lo, data1=full, data2=hi, op=nl.subtract, engine=nisa.engine.vector)
        mats.append((hi, lo))
    return mats


def _shift_matrix(rdim):
    """Signed rotate_half^T as a stationary [R (d), R (d')]: +1 at (d' + R/2, d') for d' < R/2, -1 at (d' - R/2, d')
    above, i.e. out[d'] = sum_d sh[d, d'] g[d] = +g[d' + R/2] / -g[d' - R/2]."""
    half = rdim // 2
    iota = nl.ndarray((rdim, rdim), dtype=nl.int32, buffer=nl.sbuf)
    nisa.iota(dst=iota, pattern=[[-1, rdim]], offset=0, channel_multiplier=1)  # d - d'
    sh_f = nl.ndarray((rdim, rdim), dtype=F32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=sh_f[:, 0:half], data=iota[:, 0:half], op0=nl.equal, operand0=half,
                       engine=nisa.engine.vector)
    nisa.tensor_scalar(dst=sh_f[:, half:rdim], data=iota[:, half:rdim], op0=nl.equal, operand0=-half,
                       op1=nl.multiply, operand1=-1.0, engine=nisa.engine.vector)
    sh = nl.ndarray((rdim, rdim), dtype=BF16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=sh, src=sh_f, engine=nisa.engine.vector)
    return sh


def _tok_view(t_hbm, tok0, nj, c0, n_heads, head_stride, width):
    """[128 p, nj, n_heads, width] view of token-major ``t_hbm[tok0 + jj * 128 + p, c0 + h * head_stride + c]``."""
    n_ch = t_hbm.shape[1]
    return t_hbm.ap(pattern=[[n_ch, P], [P * n_ch, nj], [head_stride, n_heads], [1, width]],
                    offset=tok0 * n_ch + c0)


def _cm_view(t_hbm, row, head, j0, nj):
    """[128 p, nd, nj * 128] view of channel-major ``t_hbm[row, head, db * 128 + p, j0 * 128 + tok]``
    ([B, H, D, S])."""
    n_heads, dim, seq = t_hbm.shape[1], t_hbm.shape[2], t_hbm.shape[3]
    return t_hbm.ap(pattern=[[seq, P], [P * seq, dim // P], [1, nj * P]],
                    offset=((row * n_heads + head) * dim) * seq + j0 * P)


def _hm_view(t_hbm, row, head, j0, nj):
    """[128 p, nj, D] view of head-major ``t_hbm[row, head, (j0 + jj) * 128 + p, :]`` ([B, H, S, D])."""
    n_heads, seq, dim = t_hbm.shape[1], t_hbm.shape[2], t_hbm.shape[3]
    return t_hbm.ap(pattern=[[dim, P], [P * dim, nj], [1, dim]], offset=((row * n_heads + head) * seq + j0 * P) * dim)


def _rows_view(cs_hbm, r0, nrows, tok0, ntok):
    """[nrows, ntok] view of ``cs_hbm[r0:r0 + nrows, tok0:tok0 + ntok]`` ([2R, T] fp32)."""
    n_tok = cs_hbm.shape[1]
    return cs_hbm.ap(pattern=[[n_tok, nrows], [1, ntok]], offset=r0 * n_tok + tok0)


def _to_chan_major(dst_ps, x_t, h, nj, nd):
    """TensorE: token-major head ``x_t[:, jj, h, db*128:(db+1)*128]`` -> ``dst_ps[:, db, jj*128:(jj+1)*128]``."""
    for db in range(nd):
        for jj in range(nj):
            nisa.nc_transpose(dst=dst_ps[:, db, jj * P:(jj + 1) * P], data=x_t[:, jj, h, db * P:(db + 1) * P],
                              engine=nisa.engine.tensor)


def _to_tok_major(dst_ps, xT, nj, nd):
    """TensorE: channel-major ``xT[:, db, jj*128:(jj+1)*128]`` -> token-major ``dst_ps[:, jj, db*128:(db+1)*128]``."""
    for db in range(nd):
        for jj in range(nj):
            nisa.nc_transpose(dst=dst_ps[:, jj, db * P:(db + 1) * P], data=xT[:, db, jj * P:(jj + 1) * P],
                              engine=nisa.engine.tensor)


def _rstd(xT_ps, ones, nd, ntok, dim, eps, dtype=F32):
    """r [128, ntok] (``dtype``) = rsqrt(sum_d x^2 / D + eps) per token, broadcast on all partitions."""
    sq = nl.ndarray((P, nd, ntok), dtype=BF16, buffer=nl.sbuf)
    nisa.activation(dst=sq, op=nl.square, data=xT_ps)
    ss = nl.ndarray((P, ntok), dtype=F32, buffer=nl.psum)
    for db in range(nd):
        nisa.nc_matmul(dst=ss, stationary=ones, moving=sq[:, db, :], accumulate=db > 0)
    r = nl.ndarray((P, ntok), dtype=dtype, buffer=nl.sbuf)
    nisa.activation(dst=r, op=nl.rsqrt, data=ss, scale=1.0 / dim, bias=eps)
    return r


def _bwd_head_fast(g, xT_ps, ones, sh, cos_b, sin_p, w1, wmats, acc, col, nd, ntok, dim, rdim, eps, dxT):
    """Backward of one head block (``attn_prologue_bwd_kernel(fast=1)``): the same math with bf16 SBUF operands, so
    the VectorE elementwise instructions qualify for the bf16 fast mode, and sum_tok du n on the ScalarE
    accumulator. One more bf16 rounding per intermediate than ``fast=0``."""
    xb = nl.ndarray((P, nd, ntok), dtype=BF16, buffer=nl.sbuf)
    nisa.activation(dst=xb, op=nl.copy, data=xT_ps)
    r = _rstd(xT_ps, ones, nd, ntok, dim, eps, dtype=BF16)
    gs_ps = nl.ndarray((rdim, ntok), dtype=F32, buffer=nl.psum)
    nisa.nc_matmul(dst=gs_ps, stationary=sh, moving=g[0:rdim, 0, :], accumulate=False)
    du0 = nl.ndarray((P, ntok), dtype=BF16, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=du0, data1=g[:, 0, :], data2=cos_b, op=nl.multiply, engine=nisa.engine.vector)
    tmp = nl.ndarray((rdim, ntok), dtype=BF16, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=tmp, data1=gs_ps, data2=sin_p, op=nl.multiply, engine=nisa.engine.vector)
    nisa.tensor_tensor(dst=du0[0:rdim, :], data1=du0[0:rdim, :], data2=tmp, op=nl.add, engine=nisa.engine.vector)
    dus = [du0] + [g[:, db, :] for db in range(1, nd)]
    ns = []
    m_ps = nl.ndarray((P, ntok), dtype=F32, buffer=nl.psum)
    for db in range(nd):
        n_db = nl.ndarray((P, ntok), dtype=BF16, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=n_db, data1=xb[:, db, :], data2=r, op=nl.multiply, engine=nisa.engine.vector)
        pr = nl.ndarray((P, ntok), dtype=BF16, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=pr, data1=dus[db], data2=n_db, op=nl.multiply, engine=nisa.engine.vector)
        junk = nl.ndarray((P, ntok), dtype=BF16, buffer=nl.sbuf)
        nisa.activation_reduce(dst=junk, op=nl.copy, data=pr, reduce_op=nl.add, reduce_res=acc[:, db, col:col + 1])
        hi, lo = wmats[db]
        nisa.nc_matmul(dst=m_ps, stationary=hi, moving=pr, accumulate=db > 0)
        nisa.nc_matmul(dst=m_ps, stationary=lo, moving=pr, accumulate=True)
        ns.append(n_db)
    m_d = nl.ndarray((P, ntok), dtype=BF16, buffer=nl.sbuf)  # m / D
    nisa.activation(dst=m_d, op=nl.copy, data=m_ps, scale=1.0 / dim)
    for db in range(nd):
        t = nl.ndarray((P, ntok), dtype=BF16, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=t, data1=m_d, data2=ns[db], op=nl.multiply, engine=nisa.engine.vector)
        u = nl.ndarray((P, ntok), dtype=BF16, buffer=nl.sbuf)
        nisa.scalar_tensor_tensor(dst=u, data=dus[db], op0=nl.multiply, operand0=w1[:, db:db + 1], op1=nl.subtract,
                                  operand1=t)
        nisa.tensor_tensor(dst=dxT[:, db, :], data1=u, data2=r, op=nl.multiply, engine=nisa.engine.vector)


def _check_prologue(xqg, xk, cs, n_heads, n_kv_heads, seq_len):
    n_tok, cq = xqg.shape
    kernel_assert(cq % (2 * n_heads) == 0, "xqg must be [T, H * 2D]")
    dim = cq // (2 * n_heads)
    rdim = cs.shape[0] // 2
    kernel_assert(dim % P == 0, f"head dim must be a multiple of {P}")
    kernel_assert(rdim <= P and rdim % 64 == 0 and rdim <= dim, "rotary dim must be 64 or 128 (R / 2 % 32 == 0)")
    kernel_assert(seq_len % P == 0 and n_tok % seq_len == 0, "seq_len must be a multiple of 128 dividing T")
    kernel_assert(xk.shape[0] == n_tok and xk.shape[1] == n_kv_heads * dim, "xk must be [T, Hk * D]")
    kernel_assert(cs.shape[1] == n_tok, "cs must be [2R, T]")
    return n_tok, dim, rdim, n_tok // seq_len, seq_len // P


# ----------------------------------------------------------------------------------------------------------------
# Prologue kernels
# ----------------------------------------------------------------------------------------------------------------


@nki.jit
def attn_prologue_fwd_kernel(xqg, xk, xv, q_weight, k_weight, cs, n_heads, n_kv_heads, seq_len, eps, block_j=4,
                             dma_mode=1, copy_gate=1):
    """Fused prologue forward.

    Args:
        xqg: [T, H * 2D] wq output (per head [q | gate]); xk, xv: [T, Hk * D]; q_weight, k_weight: [D] OffsetRMSNorm
        weights (any float dtype); cs: [2R, T] fp32 cos / sin; n_heads, n_kv_heads, seq_len, eps: ints / float.
        block_j: 128-token blocks per work unit (4: 512 tokens). dma_mode: DMA queues (``_DMA_MODES``).
        copy_gate: 0: no gate output (the epilogue reads the gate in place from xqg).

    Returns:
        qT [B, H, D, S], kT [B, Hk, D, S], v [B, Hk, S, D], vT [B, Hk, D, S] and (copy_gate) gate [T, H * D] (dtype of
        xqg).
    """
    n_tok, dim, rdim, n_rows, n_blocks = _check_prologue(xqg, xk, cs, n_heads, n_kv_heads, seq_len)
    nd = dim // P
    half = rdim // 2
    dt = xqg.dtype
    LD, ST, CP = _DMA_MODES[dma_mode]
    qT = nl.ndarray((n_rows, n_heads, dim, seq_len), dtype=dt, buffer=nl.shared_hbm)
    kT = nl.ndarray((n_rows, n_kv_heads, dim, seq_len), dtype=dt, buffer=nl.shared_hbm)
    v = nl.ndarray((n_rows, n_kv_heads, seq_len, dim), dtype=dt, buffer=nl.shared_hbm)
    vT = nl.ndarray((n_rows, n_kv_heads, dim, seq_len), dtype=dt, buffer=nl.shared_hbm)
    if copy_gate:
        gate = nl.ndarray((n_tok, n_heads * dim), dtype=dt, buffer=nl.shared_hbm)

    ones = _ones(BF16)
    tensors = [(xqg, n_heads, 0, 2 * dim, _w1_cols(q_weight, nd), _w1_rot(q_weight, rdim), qT),
               (xk, n_kv_heads, 0, dim, _w1_cols(k_weight, nd), _w1_rot(k_weight, rdim), kT)]

    for row, j0, nj in _program_units(n_rows, n_blocks, block_j):
        ntok = nj * P
        tok0 = row * seq_len + j0 * P
        if copy_gate:  # HBM -> HBM copy of the gate halves (token-major)
            nisa.dma_copy(dst=gate.ap(pattern=[[n_heads * dim, ntok], [dim, n_heads], [1, dim]],
                                      offset=tok0 * n_heads * dim),
                          src=xqg.ap(pattern=[[2 * n_heads * dim, ntok], [2 * dim, n_heads], [1, dim]],
                                     offset=tok0 * 2 * n_heads * dim + dim), **CP)
        cos_e = nl.ndarray((P, ntok), dtype=F32, buffer=nl.sbuf)  # cos, 1 beyond R
        if rdim < P:
            nisa.memset(dst=cos_e[rdim:P, :], value=1.0)
        nisa.dma_copy(dst=cos_e[0:rdim, :], src=_rows_view(cs, 0, rdim, tok0, ntok), **LD)
        sin_t = nl.ndarray((rdim, ntok), dtype=F32, buffer=nl.sbuf)
        nisa.dma_copy(dst=sin_t, src=_rows_view(cs, rdim, rdim, tok0, ntok), **LD)

        for x_hbm, nh, c0, hstride, w1, wr, out in tensors:
            cosw = nl.ndarray((P, ntok), dtype=F32, buffer=nl.sbuf)  # (1 + w) * cos
            nisa.tensor_scalar(dst=cosw, data=cos_e, op0=nl.multiply, operand0=w1[:, 0:1], engine=nisa.engine.vector)
            sinw = nl.ndarray((rdim, ntok), dtype=F32, buffer=nl.sbuf)  # signed rotated (1 + w) * sin
            nisa.tensor_scalar(dst=sinw, data=sin_t, op0=nl.multiply, operand0=wr, engine=nisa.engine.vector)
            x_t = nl.ndarray((P, nj, nh, dim), dtype=dt, buffer=nl.sbuf)
            nisa.dma_copy(dst=x_t, src=_tok_view(x_hbm, tok0, nj, c0, nh, hstride, dim), **LD)
            xr_t = nl.ndarray((P, nj, nh, rdim), dtype=dt, buffer=nl.sbuf)  # channel d +- R/2 (unsigned)
            nisa.tensor_copy(dst=xr_t[:, :, :, 0:half], src=x_t[:, :, :, half:rdim], engine=nisa.engine.gpsimd)
            nisa.tensor_copy(dst=xr_t[:, :, :, half:rdim], src=x_t[:, :, :, 0:half], engine=nisa.engine.gpsimd)
            for h in range(nh):
                xT_ps = nl.ndarray((P, nd, ntok), dtype=dt, buffer=nl.psum)
                _to_chan_major(xT_ps, x_t, h, nj, nd)
                xr_ps = nl.ndarray((rdim, ntok), dtype=dt, buffer=nl.psum)
                for jj in range(nj):
                    nisa.nc_transpose(dst=xr_ps[:, jj * P:(jj + 1) * P], data=xr_t[:, jj, h, :],
                                      engine=nisa.engine.tensor)
                r = _rstd(xT_ps, ones, nd, ntok, dim, eps)
                o_t = nl.ndarray((P, nd, ntok), dtype=dt, buffer=nl.sbuf)
                acc = nl.ndarray((P, ntok), dtype=F32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=acc, data1=xT_ps[:, 0, :], data2=cosw, op=nl.multiply,
                                   engine=nisa.engine.vector)
                rot = nl.ndarray((rdim, ntok), dtype=F32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=rot, data1=xr_ps, data2=sinw, op=nl.multiply, engine=nisa.engine.vector)
                nisa.tensor_tensor(dst=acc[0:rdim, :], data1=acc[0:rdim, :], data2=rot, op=nl.add,
                                   engine=nisa.engine.vector)
                nisa.tensor_tensor(dst=o_t[:, 0, :], data1=acc, data2=r, op=nl.multiply, engine=nisa.engine.vector)
                for db in range(1, nd):
                    nisa.scalar_tensor_tensor(dst=o_t[:, db, :], data=xT_ps[:, db, :], op0=nl.multiply,
                                              operand0=w1[:, db:db + 1], op1=nl.multiply, operand1=r)
                nisa.dma_copy(dst=_cm_view(out, row, h, j0, nj), src=o_t, **ST)

        xv_t = nl.ndarray((P, nj, n_kv_heads, dim), dtype=dt, buffer=nl.sbuf)
        nisa.dma_copy(dst=xv_t, src=_tok_view(xv, tok0, nj, 0, n_kv_heads, dim, dim), **LD)
        for h in range(n_kv_heads):
            nisa.dma_copy(dst=_hm_view(v, row, h, j0, nj), src=xv_t[:, :, h, :], **ST)
            vT_ps = nl.ndarray((P, nd, ntok), dtype=dt, buffer=nl.psum)
            _to_chan_major(vT_ps, xv_t, h, nj, nd)
            vT_t = nl.ndarray((P, nd, ntok), dtype=dt, buffer=nl.sbuf)
            nisa.activation(dst=vT_t, op=nl.copy, data=vT_ps)
            nisa.dma_copy(dst=_cm_view(vT, row, h, j0, nj), src=vT_t, **ST)
    if copy_gate:
        return qT, kT, v, vT, gate
    return qT, kT, v, vT


@nki.jit
def attn_prologue_bwd_kernel(xqg, xk, q_weight, k_weight, cs, dqT, dkT, dvT, dgate, n_heads, n_kv_heads, seq_len,
                             eps, block_j=4, dma_mode=1, fast=0):
    """Fused prologue backward (recomputes the norm statistics from xqg / xk).

    Args:
        xqg, xk, q_weight, k_weight, cs, n_heads, n_kv_heads, seq_len, eps: the forward inputs.
        dqT [B, H, D, S], dkT, dvT [B, Hk, D, S], dgate [T, H * D]: gradients of qT, kT, vT, gate (the gradient of v
        is carried by vT, see ``attn_core``).

    Returns:
        dxqg [T, H * 2D] (dtype of xqg), dxk, dxv [T, Hk * D], dwq, dwk [2, D] fp32 per-program partial weight
        gradients (sum over axis 0; zero rows for absent programs).
    """
    n_tok, dim, rdim, n_rows, n_blocks = _check_prologue(xqg, xk, cs, n_heads, n_kv_heads, seq_len)
    nd = dim // P
    half = rdim // 2
    dt = xqg.dtype
    LD, ST, CP = _DMA_MODES[dma_mode]
    n_programs = nl.num_programs(axes=0)
    program = nl.program_id(axis=0)
    dxqg = nl.ndarray(xqg.shape, dtype=dt, buffer=nl.shared_hbm)
    dxk = nl.ndarray(xk.shape, dtype=dt, buffer=nl.shared_hbm)
    dxv = nl.ndarray(xk.shape, dtype=dt, buffer=nl.shared_hbm)
    kernel_assert(n_programs <= DW_ROWS, f"at most {DW_ROWS} programs")
    dwq = nl.ndarray((DW_ROWS, dim), dtype=F32, buffer=nl.shared_hbm)
    dwk = nl.ndarray((DW_ROWS, dim), dtype=F32, buffer=nl.shared_hbm)

    units = _program_units(n_rows, n_blocks, block_j)
    ones = _ones(BF16)
    ones_f = _ones(F32)
    sh = _shift_matrix(rdim)
    tensors = []
    for x_hbm, nh, hstride, w, g_hbm, dx_hbm, dw_hbm in ((xqg, n_heads, 2 * dim, q_weight, dqT, dxqg, dwq),
                                                         (xk, n_kv_heads, dim, k_weight, dkT, dxk, dwk)):
        w1 = _w1_cols(w, nd)
        acc = nl.ndarray((P, nd, max(1, len(units)) * nh), dtype=F32, buffer=nl.sbuf)  # sum_tok du n per head
        nisa.memset(dst=acc, value=0.0)
        tensors.append((x_hbm, nh, hstride, w1, _weight_matrices(w1, nd, ones_f), g_hbm, dx_hbm, dw_hbm, acc))

    for u_idx, (row, j0, nj) in enumerate(units):
        ntok = nj * P
        tok0 = row * seq_len + j0 * P
        # gate gradient: HBM -> HBM copy into the gate halves of dxqg
        nisa.dma_copy(dst=dxqg.ap(pattern=[[2 * n_heads * dim, ntok], [2 * dim, n_heads], [1, dim]],
                                  offset=tok0 * 2 * n_heads * dim + dim),
                      src=dgate.ap(pattern=[[n_heads * dim, ntok], [dim, n_heads], [1, dim]],
                                   offset=tok0 * n_heads * dim), **CP)
        cos_e = nl.ndarray((P, ntok), dtype=F32, buffer=nl.sbuf)
        if rdim < P:
            nisa.memset(dst=cos_e[rdim:P, :], value=1.0)
        nisa.dma_copy(dst=cos_e[0:rdim, :], src=_rows_view(cs, 0, rdim, tok0, ntok), **LD)
        sin_p = nl.ndarray((rdim, ntok), dtype=F32, buffer=nl.sbuf)  # sin[d' + R/2] / sin[d' - R/2]
        nisa.dma_copy(dst=sin_p[0:half, :], src=_rows_view(cs, rdim + half, half, tok0, ntok), **LD)
        nisa.dma_copy(dst=sin_p[half:rdim, :], src=_rows_view(cs, rdim, half, tok0, ntok), **LD)
        if fast:
            cos_b = nl.ndarray((P, ntok), dtype=BF16, buffer=nl.sbuf)
            nisa.tensor_copy(dst=cos_b, src=cos_e, engine=nisa.engine.gpsimd)

        for x_hbm, nh, hstride, w1, wmats, g_hbm, dx_hbm, dw_hbm, acc in tensors:
            x_t = nl.ndarray((P, nj, nh, dim), dtype=dt, buffer=nl.sbuf)
            nisa.dma_copy(dst=x_t, src=_tok_view(x_hbm, tok0, nj, 0, nh, hstride, dim), **LD)
            dx_t = nl.ndarray((P, nj, nh, dim), dtype=dt, buffer=nl.sbuf)
            for h in range(nh):
                col = u_idx * nh + h
                g = nl.ndarray((P, nd, ntok), dtype=g_hbm.dtype, buffer=nl.sbuf)
                nisa.dma_copy(dst=g, src=_cm_view(g_hbm, row, h, j0, nj), **LD)
                xT_ps = nl.ndarray((P, nd, ntok), dtype=dt, buffer=nl.psum)
                _to_chan_major(xT_ps, x_t, h, nj, nd)
                dxT = nl.ndarray((P, nd, ntok), dtype=dt, buffer=nl.sbuf)
                if fast:
                    _bwd_head_fast(g, xT_ps, ones, sh, cos_b, sin_p, w1, wmats, acc, col, nd, ntok, dim, rdim, eps,
                                   dxT)
                    dx_ps = nl.ndarray((P, nj, dim), dtype=dt, buffer=nl.psum)
                    _to_tok_major(dx_ps, dxT, nj, nd)
                    nisa.activation(dst=dx_t[:, :, h, :], op=nl.copy, data=dx_ps)
                    continue
                r = _rstd(xT_ps, ones, nd, ntok, dim, eps)
                # du = cos * g + rot^T(sin * g) (block 0); du = g beyond R
                gs_ps = nl.ndarray((rdim, ntok), dtype=F32, buffer=nl.psum)
                nisa.nc_matmul(dst=gs_ps, stationary=sh, moving=g[0:rdim, 0, :], accumulate=False)
                du0 = nl.ndarray((P, ntok), dtype=F32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=du0, data1=g[:, 0, :], data2=cos_e, op=nl.multiply, engine=nisa.engine.vector)
                tmp = nl.ndarray((rdim, ntok), dtype=F32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=tmp, data1=gs_ps, data2=sin_p, op=nl.multiply, engine=nisa.engine.vector)
                nisa.tensor_tensor(dst=du0[0:rdim, :], data1=du0[0:rdim, :], data2=tmp, op=nl.add,
                                   engine=nisa.engine.vector)
                dus = [du0] + [g[:, db, :] for db in range(1, nd)]
                ns = []
                m_ps = nl.ndarray((P, ntok), dtype=F32, buffer=nl.psum)
                for db in range(nd):
                    n_db = nl.ndarray((P, ntok), dtype=F32, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=n_db, data1=xT_ps[:, db, :], data2=r, op=nl.multiply,
                                       engine=nisa.engine.vector)
                    pr = nl.ndarray((P, ntok), dtype=BF16, buffer=nl.sbuf)  # du n (and sum_tok du n -> dw)
                    nisa.scalar_tensor_tensor(dst=pr, data=dus[db], op0=nl.multiply, operand0=1.0, op1=nl.multiply,
                                              operand1=n_db, reduce_res=acc[:, db, col:col + 1])
                    hi, lo = wmats[db]
                    nisa.nc_matmul(dst=m_ps, stationary=hi, moving=pr, accumulate=db > 0)
                    nisa.nc_matmul(dst=m_ps, stationary=lo, moving=pr, accumulate=True)
                    ns.append(n_db)
                for db in range(nd):
                    t = nl.ndarray((P, ntok), dtype=F32, buffer=nl.sbuf)  # n m / D
                    nisa.scalar_tensor_tensor(dst=t, data=m_ps, op0=nl.multiply, operand0=1.0 / dim, op1=nl.multiply,
                                              operand1=ns[db])
                    u = nl.ndarray((P, ntok), dtype=F32, buffer=nl.sbuf)  # (1 + w) du - n m / D
                    nisa.scalar_tensor_tensor(dst=u, data=dus[db], op0=nl.multiply, operand0=w1[:, db:db + 1],
                                              op1=nl.subtract, operand1=t)
                    nisa.tensor_tensor(dst=dxT[:, db, :], data1=u, data2=r, op=nl.multiply, engine=nisa.engine.vector)
                dx_ps = nl.ndarray((P, nj, dim), dtype=dt, buffer=nl.psum)
                _to_tok_major(dx_ps, dxT, nj, nd)
                nisa.activation(dst=dx_t[:, :, h, :], op=nl.copy, data=dx_ps)
            nisa.dma_copy(dst=_tok_view(dx_hbm, tok0, nj, 0, nh, hstride, dim), src=dx_t, **ST)

        dxv_t = nl.ndarray((P, nj, n_kv_heads, dim), dtype=dt, buffer=nl.sbuf)
        for h in range(n_kv_heads):
            g = nl.ndarray((P, nd, ntok), dtype=dvT.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=g, src=_cm_view(dvT, row, h, j0, nj), **LD)
            dv_ps = nl.ndarray((P, nj, dim), dtype=dvT.dtype, buffer=nl.psum)
            _to_tok_major(dv_ps, g, nj, nd)
            nisa.activation(dst=dxv_t[:, :, h, :], op=nl.copy, data=dv_ps)
        nisa.dma_copy(dst=_tok_view(dxv, tok0, nj, 0, n_kv_heads, dim, dim), src=dxv_t, **ST)

    for x_hbm, nh, hstride, w1, wmats, g_hbm, dx_hbm, dw_hbm, acc in tensors:
        dw_t = nl.ndarray((P, nd), dtype=F32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=dw_t, op=nl.add, data=acc, axis=2)
        nisa.dma_copy(dst=dw_hbm.ap(pattern=[[1, P], [P, nd]], offset=program * dim), src=dw_t)
        for unused in range(n_programs, DW_ROWS):  # rows of absent programs (gridless launch): zeros
            if program == 0:
                zeros = nl.ndarray((P, nd), dtype=F32, buffer=nl.sbuf)
                nisa.memset(dst=zeros, value=0.0)
                nisa.dma_copy(dst=dw_hbm.ap(pattern=[[1, P], [P, nd]], offset=unused * dim), src=zeros)
    return dxqg, dxk, dxv, dwq, dwk


# ----------------------------------------------------------------------------------------------------------------
# Epilogue kernels
# ----------------------------------------------------------------------------------------------------------------


def _check_epilogue(o, gate, o_hm):
    """Shapes; ``o`` is oT [B, H, D, S] (``o_hm=0``) or o [B, H, S, D] (``o_hm=1``); the gate is either standalone
    ``[T, H * D]`` or the wq output ``xqg [T, H * 2D]`` (gate half of every head at column h * 2D + D). Returns (B, H,
    D, S, gate head stride, gate column offset)."""
    n_rows, n_heads = o.shape[0], o.shape[1]
    dim, seq = (o.shape[3], o.shape[2]) if o_hm else (o.shape[2], o.shape[3])
    kernel_assert(dim % P == 0 and seq % P == 0, "head dim and seq_len must be multiples of 128")
    kernel_assert(gate.shape[0] == n_rows * seq, "gate must have B * S rows")
    in_xqg = gate.shape[1] == 2 * n_heads * dim
    kernel_assert(in_xqg or gate.shape[1] == n_heads * dim, "gate must be [T, H * D] or xqg [T, H * 2D]")
    return n_rows, n_heads, dim, seq, (2 * dim if in_xqg else dim), (dim if in_xqg else 0)


def _load_o_tok(o, row, h, j0, nj, nd, ntok, dim, o_hm, LD):
    """Head ``h`` of the attention output, token-major [128 tok, nj, D]: a direct load (o_hm) or a channel-major load
    + TensorE transposes into PSUM (oT). Returns (tile, channel-major SBUF tile or None)."""
    if o_hm:
        o_t = nl.ndarray((P, nj, dim), dtype=o.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=o_t, src=_hm_view(o, row, h, j0, nj), **LD)
        return o_t, None
    oT_t = nl.ndarray((P, nd, ntok), dtype=o.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=oT_t, src=_cm_view(o, row, h, j0, nj), **LD)
    o_ps = nl.ndarray((P, nj, dim), dtype=o.dtype, buffer=nl.psum)
    _to_tok_major(o_ps, oT_t, nj, nd)
    return o_ps, oT_t


def _store_chan_major(dst_hbm, src_t, row, h, j0, nj, nd, ntok, ST):
    """TensorE transposes of a token-major head [128 tok, nj, D] -> channel-major ``dst_hbm[row, h]`` ([B, H, D, S])."""
    ps = nl.ndarray((P, nd, ntok), dtype=src_t.dtype, buffer=nl.psum)
    for db in range(nd):
        for jj in range(nj):
            nisa.nc_transpose(dst=ps[:, db, jj * P:(jj + 1) * P], data=src_t[:, jj, db * P:(db + 1) * P],
                              engine=nisa.engine.tensor)
    t = nl.ndarray((P, nd, ntok), dtype=src_t.dtype, buffer=nl.sbuf)
    nisa.activation(dst=t, op=nl.copy, data=ps)
    nisa.dma_copy(dst=_cm_view(dst_hbm, row, h, j0, nj), src=t, **ST)


@nki.jit
def attn_epilogue_fwd_kernel(o, gate, block_j=4, dma_mode=1, o_hm=0):
    """y [T, H * D] = o * sigmoid(gate), from the attention output (oT [B, H, D, S], attention_cte with tp_out; or
    ``o_hm=1``: o [B, H, S, D], no transposes) and the gate ([T, H * D], or read in place from xqg [T, H * 2D])."""
    n_rows, n_heads, dim, seq, g_hs, g_off = _check_epilogue(o, gate, o_hm)
    LD, ST, CP = _DMA_MODES[dma_mode]
    nd = dim // P
    y = nl.ndarray((n_rows * seq, n_heads * dim), dtype=o.dtype, buffer=nl.shared_hbm)
    for row, j0, nj in _program_units(n_rows, seq // P, block_j):
        ntok = nj * P
        tok0 = row * seq + j0 * P
        s_t = nl.ndarray((P, nj, n_heads, dim), dtype=gate.dtype, buffer=nl.sbuf)  # gate -> sigmoid -> y
        nisa.dma_copy(dst=s_t, src=_tok_view(gate, tok0, nj, g_off, n_heads, g_hs, dim), **LD)
        nisa.activation(dst=s_t, op=nl.sigmoid, data=s_t)
        for h in range(n_heads):
            o_tok, _ = _load_o_tok(o, row, h, j0, nj, nd, ntok, dim, o_hm, LD)
            sl = s_t[:, :, h, :]
            nisa.tensor_tensor(dst=sl, data1=o_tok, data2=sl, op=nl.multiply, engine=nisa.engine.vector)
        nisa.dma_copy(dst=_tok_view(y, tok0, nj, 0, n_heads, dim, dim), src=s_t, **ST)
    return y


@nki.jit
def attn_epilogue_bwd_kernel(o, gate, dy, block_j=2, dma_mode=1, o_hm=0):
    """Epilogue backward: doT [B, H, D, S] = (dy * s) channel-major (attention_bwd's dO), dgate [T, H * D] =
    dy * o * s (1 - s), s = sigmoid(gate) (layouts as the forward). ``o_hm=1`` also returns oT [B, H, D, S] (the
    channel-major copy of o that attention_bwd reads)."""
    n_rows, n_heads, dim, seq, g_hs, g_off = _check_epilogue(o, gate, o_hm)
    LD, ST, CP = _DMA_MODES[dma_mode]
    nd = dim // P
    cm_shape = (n_rows, n_heads, dim, seq)
    doT = nl.ndarray(cm_shape, dtype=o.dtype, buffer=nl.shared_hbm)
    dgate = nl.ndarray((n_rows * seq, n_heads * dim), dtype=gate.dtype, buffer=nl.shared_hbm)
    if o_hm:
        oT = nl.ndarray(cm_shape, dtype=o.dtype, buffer=nl.shared_hbm)
    for row, j0, nj in _program_units(n_rows, seq // P, block_j):
        ntok = nj * P
        tok0 = row * seq + j0 * P
        g_t = nl.ndarray((P, nj, n_heads, dim), dtype=gate.dtype, buffer=nl.sbuf)  # gate -> s (1 - s)
        nisa.dma_copy(dst=g_t, src=_tok_view(gate, tok0, nj, g_off, n_heads, g_hs, dim), **LD)
        dy_t = nl.ndarray((P, nj, n_heads, dim), dtype=dy.dtype, buffer=nl.sbuf)  # dy -> dgate
        nisa.dma_copy(dst=dy_t, src=_tok_view(dy, tok0, nj, 0, n_heads, dim, dim), **LD)
        s_t = nl.ndarray((P, nj, n_heads, dim), dtype=gate.dtype, buffer=nl.sbuf)
        nisa.activation(dst=s_t, op=nl.sigmoid, data=g_t)
        for jj in range(nj):  # scalar_tensor_tensor takes at most 2 free dims
            nisa.scalar_tensor_tensor(dst=g_t[:, jj], data=s_t[:, jj], op0=nl.subtract, operand0=1.0, reverse0=True,
                                      op1=nl.multiply, operand1=s_t[:, jj])
        for h in range(n_heads):
            o_tok, _ = _load_o_tok(o, row, h, j0, nj, nd, ntok, dim, o_hm, LD)
            do_t = nl.ndarray((P, nj, dim), dtype=o.dtype, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=do_t, data1=dy_t[:, :, h, :], data2=s_t[:, :, h, :], op=nl.multiply,
                               engine=nisa.engine.vector)
            nisa.tensor_tensor(dst=dy_t[:, :, h, :], data1=o_tok, data2=dy_t[:, :, h, :], op=nl.multiply,
                               engine=nisa.engine.vector)
            nisa.tensor_tensor(dst=dy_t[:, :, h, :], data1=dy_t[:, :, h, :], data2=g_t[:, :, h, :], op=nl.multiply,
                               engine=nisa.engine.vector)
            _store_chan_major(doT, do_t, row, h, j0, nj, nd, ntok, ST)
            if o_hm:
                _store_chan_major(oT, o_tok, row, h, j0, nj, nd, ntok, ST)
        nisa.dma_copy(dst=_tok_view(dgate, tok0, nj, 0, n_heads, dim, dim), src=dy_t, **ST)
    if o_hm:
        return doT, dgate, oT
    return doT, dgate


# ----------------------------------------------------------------------------------------------------------------
# Torch custom ops + autograd
# ----------------------------------------------------------------------------------------------------------------


# compile-time kernel options (block_j, dma_mode) per kernel; tests / sweeps may override before the first call
KERNEL_OPTIONS = {"pro_fwd": {}, "pro_bwd": {}, "epi_fwd": {}, "epi_bwd": {}}
FUSED_SINGLE_OP = True  # fused_attention_forward: one op (attn_fused), not attn_prologue / attn_core / attn_epilogue


@functools.cache
def _kernels():
    """Wrapped kernels; lazy so CPU-only use needs no Neuron stack (and nothing device-related runs at import)."""
    from nkilib.core.attention.attention_bwd import attention_bwd
    from nkilib.core.attention.attention_cte import attention_cte
    from torch_neuronx.nki_hop import wrap_nki

    return {"pro_fwd": wrap_nki(attn_prologue_fwd_kernel), "pro_bwd": wrap_nki(attn_prologue_bwd_kernel),
            "epi_fwd": wrap_nki(attn_epilogue_fwd_kernel), "epi_bwd": wrap_nki(attn_epilogue_bwd_kernel),
            "cte": wrap_nki(attention_cte), "attn_bwd": wrap_nki(attention_bwd)}


@functools.cache
def _grid():
    """Launch grid = logical core count; called only inside op implementations (never in dynamo-traced code)."""
    from torch_neuronx.utils import get_logical_neuron_cores

    return (int(get_logical_neuron_cores()),)


def _register(name, impl, fake):
    """torch-neuronx ``nki_op`` (lowered into compiled graphs) when available, else a plain custom op."""
    try:
        from torch_neuronx.nki_hop import nki_op
    except ImportError:
        op = torch.library.custom_op(name, mutates_args=())(impl)
        op.register_fake(fake)
        return op
    return nki_op(name, impl, mutates_args={}, fake_fn=fake)


def _shapes(xqg, n_heads, n_kv_heads, seq_len):
    t = xqg.shape[0]
    return t // seq_len, xqg.shape[1] // (2 * n_heads)


# --- prologue ---


def _pro_fwd_impl(xqg: torch.Tensor, xk: torch.Tensor, xv: torch.Tensor, q_weight: torch.Tensor,
                  k_weight: torch.Tensor, cs: torch.Tensor, n_heads: int, n_kv_heads: int, seq_len: int,
                  eps: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if xqg.device.type != "neuron":
        with torch.no_grad():
            return reference_prologue(xqg, xk, xv, q_weight, k_weight, cs, n_heads=n_heads, n_kv_heads=n_kv_heads,
                                      seq_len=seq_len, eps=eps)
    return tuple(_kernels()["pro_fwd"][_grid()](xqg, xk, xv, q_weight, k_weight, cs, n_heads=n_heads,
                                                n_kv_heads=n_kv_heads, seq_len=seq_len, eps=eps,
                                                **KERNEL_OPTIONS["pro_fwd"]))


def _pro_fwd_fake(xqg, xk, xv, q_weight, k_weight, cs, n_heads, n_kv_heads, seq_len, eps):
    b, d = _shapes(xqg, n_heads, n_kv_heads, seq_len)
    cm = xqg.new_empty((b, n_kv_heads, d, seq_len))
    return (xqg.new_empty((b, n_heads, d, seq_len)), cm, xqg.new_empty((b, n_kv_heads, seq_len, d)),
            torch.empty_like(cm), xqg.new_empty((xqg.shape[0], n_heads * d)))


def _pro_bwd_impl(xqg: torch.Tensor, xk: torch.Tensor, q_weight: torch.Tensor, k_weight: torch.Tensor,
                  cs: torch.Tensor, dqT: torch.Tensor, dkT: torch.Tensor, dvT: torch.Tensor, dgate: torch.Tensor,
                  n_heads: int, n_kv_heads: int, seq_len: int,
                  eps: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if xqg.device.type != "neuron":
        raise NotImplementedError("qwen35::attn_prologue_bwd runs on Neuron; off Neuron autograd uses the reference")
    return tuple(_kernels()["pro_bwd"][_grid()](xqg, xk, q_weight, k_weight, cs, dqT, dkT, dvT, dgate,
                                                n_heads=n_heads, n_kv_heads=n_kv_heads, seq_len=seq_len, eps=eps,
                                                **KERNEL_OPTIONS["pro_bwd"]))


def _pro_bwd_fake(xqg, xk, q_weight, k_weight, cs, dqT, dkT, dvT, dgate, n_heads, n_kv_heads, seq_len, eps):
    d = xqg.shape[1] // (2 * n_heads)
    programs = DW_ROWS
    f32 = torch.float32
    return (torch.empty_like(xqg), torch.empty_like(xk), torch.empty_like(xk),
            xqg.new_empty((programs, d), dtype=f32), xqg.new_empty((programs, d), dtype=f32))


attn_prologue_fwd = _register("qwen35::attn_prologue_fwd", _pro_fwd_impl, _pro_fwd_fake)
attn_prologue_bwd = _register("qwen35::attn_prologue_bwd", _pro_bwd_impl, _pro_bwd_fake)


def _pro_setup(ctx, inputs, output):
    xqg, xk, xv, q_weight, k_weight, cs, n_heads, n_kv_heads, seq_len, eps = inputs
    ctx.save_for_backward(xqg, xk, q_weight, k_weight, cs)
    ctx.cfg = (n_heads, n_kv_heads, seq_len, eps)
    ctx.xv_meta = (xv.shape, xv.dtype)


def _pro_backward(ctx, dqT, dkT, dv, dvT, dgate):
    del dv  # v feeds only attention_cte; its gradient comes back through vT (see attn_core)
    xqg, xk, q_weight, k_weight, cs = ctx.saved_tensors
    n_heads, n_kv_heads, seq_len, eps = ctx.cfg
    b, d = _shapes(xqg, n_heads, n_kv_heads, seq_len)

    def g(grad, shape):
        return torch.zeros(shape, dtype=xqg.dtype, device=xqg.device) if grad is None else grad.contiguous()

    dqT = g(dqT, (b, n_heads, d, seq_len))
    dkT = g(dkT, (b, n_kv_heads, d, seq_len))
    dvT = g(dvT, (b, n_kv_heads, d, seq_len))
    dgate = g(dgate, (xqg.shape[0], n_heads * d))
    dxqg, dxk, dxv, dwq, dwk = attn_prologue_bwd(xqg, xk, q_weight, k_weight, cs, dqT, dkT, dvT, dgate, n_heads,
                                                 n_kv_heads, seq_len, eps)
    return (dxqg, dxk, dxv, dwq.sum(0).to(q_weight.dtype), dwk.sum(0).to(k_weight.dtype), None, None, None, None,
            None)


attn_prologue_fwd.register_autograd(_pro_backward, setup_context=_pro_setup)


# --- core (nkilib flash attention, native layouts) ---


def _core_fwd_impl(qT: torch.Tensor, kT: torch.Tensor, v: torch.Tensor, vT: torch.Tensor,
                   scale: float) -> tuple[torch.Tensor, torch.Tensor]:
    if qT.device.type != "neuron":
        with torch.no_grad():
            return reference_core(qT, kT, v, vT, scale=scale)
    b, h, d, s = qT.shape
    hk = kT.shape[1]
    o, neg_max, recip = _kernels()["cte"][_grid()](qT.reshape(b * h, d, s), kT.reshape(b * hk, d, s),
                                                   v.reshape(b * hk, s, d), tp_q=False, tp_k=False, tp_out=True,
                                                   scale=scale, causal_mask=True, cache_softmax=True)
    lse = -(neg_max.float() + torch.log(recip.float()))
    return o.reshape(b, h, d, s), lse.reshape(b, h, LSE_TILE, s // LSE_TILE)


def _core_fwd_fake(qT, kT, v, vT, scale):
    b, h, d, s = qT.shape
    return torch.empty_like(qT), qT.new_empty((b, h, LSE_TILE, s // LSE_TILE), dtype=torch.float32)


def _core_bwd_impl(qT: torch.Tensor, kT: torch.Tensor, vT: torch.Tensor, oT: torch.Tensor, doT: torch.Tensor,
                   lse: torch.Tensor, scale: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if qT.device.type != "neuron":
        raise NotImplementedError("qwen35::attn_core_bwd runs on Neuron; off Neuron autograd uses the reference")
    b, hk = kT.shape[0], kT.shape[1]
    grid = _grid()
    grid = grid if (b * hk) % grid[0] == 0 else ()  # as torch-neuronx: gridless when the KV heads do not split
    dq, dk, dv = _kernels()["attn_bwd"][grid](qT, kT, vT, oT, doT, lse, use_causal_mask=True, mixed_precision=True,
                                              softmax_scale=scale)[:3]
    return dq, dk, dv


def _core_bwd_fake(qT, kT, vT, oT, doT, lse, scale):
    return torch.empty_like(qT), torch.empty_like(kT), torch.empty_like(vT)


attn_core_fwd = _register("qwen35::attn_core_fwd", _core_fwd_impl, _core_fwd_fake)
attn_core_bwd = _register("qwen35::attn_core_bwd", _core_bwd_impl, _core_bwd_fake)


def _core_setup(ctx, inputs, output):
    qT, kT, v, vT, scale = inputs
    oT, lse = output
    ctx.save_for_backward(qT, kT, vT, oT, lse)
    ctx.scale = scale


def _core_backward(ctx, doT, dlse):
    del dlse  # lse is an auxiliary output (softmax statistics for the backward)
    qT, kT, vT, oT, lse = ctx.saved_tensors
    doT = torch.zeros_like(oT) if doT is None else doT.contiguous()
    dq, dk, dv = attn_core_bwd(qT, kT, vT, oT, doT, lse, ctx.scale)
    # the V gradient is returned for the vT input (same values as v, channel-major): the prologue maps it to xv
    return dq, dk, None, dv, None


attn_core_fwd.register_autograd(_core_backward, setup_context=_core_setup)


# --- epilogue ---


def _epi_fwd_impl(oT: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    if oT.device.type != "neuron":
        with torch.no_grad():
            return reference_epilogue(oT, gate)
    return _kernels()["epi_fwd"][_grid()](oT, gate, **KERNEL_OPTIONS["epi_fwd"])


def _epi_fwd_fake(oT, gate):
    return gate.new_empty(gate.shape, dtype=oT.dtype)


def _epi_bwd_impl(oT: torch.Tensor, gate: torch.Tensor, dy: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if oT.device.type != "neuron":
        raise NotImplementedError("qwen35::attn_epilogue_bwd runs on Neuron; off Neuron autograd uses the reference")
    return tuple(_kernels()["epi_bwd"][_grid()](oT, gate, dy, **KERNEL_OPTIONS["epi_bwd"]))


def _epi_bwd_fake(oT, gate, dy):
    return torch.empty_like(oT), torch.empty_like(gate)


attn_epilogue_fwd = _register("qwen35::attn_epilogue_fwd", _epi_fwd_impl, _epi_fwd_fake)
attn_epilogue_bwd = _register("qwen35::attn_epilogue_bwd", _epi_bwd_impl, _epi_bwd_fake)


def _epi_setup(ctx, inputs, output):
    ctx.save_for_backward(*inputs)


def _epi_backward(ctx, dy):
    oT, gate = ctx.saved_tensors
    return attn_epilogue_bwd(oT, gate, dy.contiguous())


attn_epilogue_fwd.register_autograd(_epi_backward, setup_context=_epi_setup)


# --- the whole chain as one op (prologue -> core -> epilogue; the epilogue reads the gate in place from xqg) ---


def _fused_fwd_impl(xqg: torch.Tensor, xk: torch.Tensor, xv: torch.Tensor, q_weight: torch.Tensor,
                    k_weight: torch.Tensor, cs: torch.Tensor, n_heads: int, n_kv_heads: int, seq_len: int, eps: float,
                    scale: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
                                           torch.Tensor]:
    if xqg.device.type != "neuron":
        with torch.no_grad():
            qT, kT, v, vT, gate = reference_prologue(xqg, xk, xv, q_weight, k_weight, cs, n_heads=n_heads,
                                                     n_kv_heads=n_kv_heads, seq_len=seq_len, eps=eps)
            oT, lse = reference_core(qT, kT, v, vT, scale=scale)
            return reference_epilogue(oT, gate), qT, kT, vT, oT.transpose(2, 3).contiguous(), lse
    k, grid = _kernels(), _grid()
    qT, kT, v, vT = k["pro_fwd"][grid](xqg, xk, xv, q_weight, k_weight, cs, n_heads=n_heads, n_kv_heads=n_kv_heads,
                                       seq_len=seq_len, eps=eps, copy_gate=0, **KERNEL_OPTIONS["pro_fwd"])
    b, h, d, sq = qT.shape
    hk = kT.shape[1]
    o, neg_max, recip = k["cte"][grid](qT.reshape(b * h, d, sq), kT.reshape(b * hk, d, sq), v.reshape(b * hk, sq, d),
                                       tp_q=False, tp_k=False, tp_out=False, scale=scale, causal_mask=True,
                                       cache_softmax=True)
    lse = (-(neg_max.float() + torch.log(recip.float()))).reshape(b, h, LSE_TILE, sq // LSE_TILE)
    o = o.reshape(b, h, sq, d)
    y = k["epi_fwd"][grid](o, xqg, o_hm=1, **KERNEL_OPTIONS["epi_fwd"])
    return y, qT, kT, vT, o, lse


def _fused_fwd_fake(xqg, xk, xv, q_weight, k_weight, cs, n_heads, n_kv_heads, seq_len, eps, scale):
    b, d = _shapes(xqg, n_heads, n_kv_heads, seq_len)
    qT = xqg.new_empty((b, n_heads, d, seq_len))
    kT = xqg.new_empty((b, n_kv_heads, d, seq_len))
    lse = xqg.new_empty((b, n_heads, LSE_TILE, seq_len // LSE_TILE), dtype=torch.float32)
    o = xqg.new_empty((b, n_heads, seq_len, d))
    return (xqg.new_empty((xqg.shape[0], n_heads * d)), qT, kT, torch.empty_like(kT), o, lse)


def _fused_bwd_impl(xqg: torch.Tensor, xk: torch.Tensor, q_weight: torch.Tensor, k_weight: torch.Tensor,
                    cs: torch.Tensor, qT: torch.Tensor, kT: torch.Tensor, vT: torch.Tensor, o: torch.Tensor,
                    lse: torch.Tensor, dy: torch.Tensor, n_heads: int, n_kv_heads: int, seq_len: int, eps: float,
                    scale: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if xqg.device.type != "neuron":
        raise NotImplementedError("qwen35::attn_fused_bwd runs on Neuron; off Neuron autograd uses the reference")
    k, grid = _kernels(), _grid()
    doT, dgate, oT = k["epi_bwd"][grid](o, xqg, dy, o_hm=1, **KERNEL_OPTIONS["epi_bwd"])
    dq, dk, dv = _core_bwd_impl(qT, kT, vT, oT, doT, lse, scale)
    return tuple(k["pro_bwd"][grid](xqg, xk, q_weight, k_weight, cs, dq, dk, dv, dgate, n_heads=n_heads,
                                    n_kv_heads=n_kv_heads, seq_len=seq_len, eps=eps, **KERNEL_OPTIONS["pro_bwd"]))


def _fused_bwd_fake(xqg, xk, q_weight, k_weight, cs, qT, kT, vT, o, lse, dy, n_heads, n_kv_heads, seq_len, eps,
                    scale):
    return _pro_bwd_fake(xqg, xk, q_weight, k_weight, cs, None, None, None, None, n_heads, n_kv_heads, seq_len, eps)


attn_fused_fwd = _register("qwen35::attn_fused_fwd", _fused_fwd_impl, _fused_fwd_fake)
attn_fused_bwd = _register("qwen35::attn_fused_bwd", _fused_bwd_impl, _fused_bwd_fake)


def _fused_setup(ctx, inputs, output):
    xqg, xk, xv, q_weight, k_weight, cs, n_heads, n_kv_heads, seq_len, eps, scale = inputs
    _, qT, kT, vT, o, lse = output
    ctx.save_for_backward(xqg, xk, q_weight, k_weight, cs, qT, kT, vT, o, lse)
    ctx.cfg = (n_heads, n_kv_heads, seq_len, eps, scale)


def _fused_backward(ctx, dy, *unused):
    del unused  # gradients of the auxiliary outputs (saved activations): never used
    xqg, xk, q_weight, k_weight, cs, qT, kT, vT, o, lse = ctx.saved_tensors
    if dy is None:
        dy = torch.zeros((xqg.shape[0], xqg.shape[1] // 2), dtype=xqg.dtype, device=xqg.device)
    dxqg, dxk, dxv, dwq, dwk = attn_fused_bwd(xqg, xk, q_weight, k_weight, cs, qT, kT, vT, o, lse, dy.contiguous(),
                                              *ctx.cfg)
    return (dxqg, dxk, dxv, dwq.sum(0).to(q_weight.dtype), dwk.sum(0).to(k_weight.dtype), None, None, None, None,
            None, None)


attn_fused_fwd.register_autograd(_fused_backward, setup_context=_fused_setup)


# ----------------------------------------------------------------------------------------------------------------
# Torch entry points
# ----------------------------------------------------------------------------------------------------------------


def attn_prologue(xqg, xk, xv, q_weight, k_weight, cs, *, n_heads: int, n_kv_heads: int, seq_len: int, eps: float):
    """Prologue: (qT, kT, v, vT, gate) from the projections (see the module docstring for layouts)."""
    if xqg.device.type != "neuron":
        return reference_prologue(xqg, xk, xv, q_weight, k_weight, cs, n_heads=n_heads, n_kv_heads=n_kv_heads,
                                  seq_len=seq_len, eps=eps)
    if any(x.dtype != torch.bfloat16 for x in (xqg, xk, xv)):
        raise ValueError("the NKI attention prologue needs bf16 activations")
    return attn_prologue_fwd(xqg.contiguous(), xk.contiguous(), xv.contiguous(), q_weight.contiguous(),
                             k_weight.contiguous(), cs.float().contiguous(), n_heads, n_kv_heads, seq_len, float(eps))


def attn_core(qT, kT, v, vT, *, scale: float) -> torch.Tensor:
    """Causal attention per row on the prologue layouts; returns oT [B, H, D, S]."""
    if qT.device.type != "neuron":
        return reference_core(qT, kT, v, vT, scale=scale, with_lse=False)[0]
    return attn_core_fwd(qT, kT, v, vT, float(scale))[0]


def attn_epilogue(oT, gate) -> torch.Tensor:
    """y [T, H * D] = o * sigmoid(gate), token-major (the ``wo`` input)."""
    if oT.device.type != "neuron":
        return reference_epilogue(oT, gate)
    return attn_epilogue_fwd(oT.contiguous(), gate.contiguous())


def attn_fused(xqg, xk, xv, q_weight, k_weight, cs, *, n_heads: int, n_kv_heads: int, seq_len: int, eps: float,
               scale: float) -> torch.Tensor:
    """prologue -> core -> epilogue as one op: y [T, H * D] (``wo`` input) from the projections. Same math as the three
    ops; on Neuron the gate is read in place from ``xqg`` (no gate copy) and the backward runs epilogue / flash /
    prologue backward kernels back to back."""
    if xqg.device.type != "neuron":
        qT, kT, v, vT, gate = reference_prologue(xqg, xk, xv, q_weight, k_weight, cs, n_heads=n_heads,
                                                 n_kv_heads=n_kv_heads, seq_len=seq_len, eps=eps)
        return reference_epilogue(reference_core(qT, kT, v, vT, scale=scale, with_lse=False)[0], gate)
    if any(x.dtype != torch.bfloat16 for x in (xqg, xk, xv)):
        raise ValueError("the NKI attention prologue needs bf16 activations")
    return attn_fused_fwd(xqg.contiguous(), xk.contiguous(), xv.contiguous(), q_weight.contiguous(),
                          k_weight.contiguous(), cs.float().contiguous(), n_heads, n_kv_heads, seq_len, float(eps),
                          float(scale))[0]


def fused_attention_forward(self, x_TD: torch.Tensor, attention_metadata=None, positions: torch.Tensor | None = None):
    """Drop-in body for ``Qwen35Attention.forward`` (``self``) with a per-row causal ``CausalSDPA`` inner attention
    (``self.inner_attention.seq_len``): projections -> ``attn_fused`` (prologue -> flash -> epilogue as one op, the
    ``inner_attention`` remat region) -> ``wo``; with ``FUSED_SINGLE_OP = False`` the three separate ops (the core as
    the ``inner_attention`` region). Same parameters, same math. Positions: 1D text / 2D MRoPE, as ``self.rope``."""
    import torch_remat as remat
    from torchtitan.models.common.linear import maybe_gather_tp_input

    del attention_metadata  # causal rows of seq_len tokens (CausalSDPA semantics)
    x_TD = maybe_gather_tp_input(self, x_TD)
    num_tokens = x_TD.shape[0]
    seq_len = self.inner_attention.seq_len
    xqg = self.wq(x_TD)
    xk = self.wk(x_TD)
    xv = self.wv(x_TD)
    cs = rope_tables(self.rope, positions, xk)
    remat.recompute_needs_tensor(xqg, xk, xv)
    if not FUSED_SINGLE_OP:  # three ops (prologue, core as the inner_attention region, epilogue)
        qT, kT, v, vT, gate = attn_prologue(xqg, xk, xv, self.q_norm.weight, self.k_norm.weight, cs,
                                            n_heads=self.n_heads, n_kv_heads=self.n_kv_heads, seq_len=seq_len,
                                            eps=self.q_norm.eps)
        oT = remat.region(functools.partial(attn_core, scale=self.scaling), self.remat_region_name("inner_attention"),
                          recompute=self.remat_should_recompute("inner_attention"))(qT, kT, v, vT)
        remat.recompute_needs_tensor(oT, gate)
        return self.wo(attn_epilogue(oT, gate))
    # one op (default): the inner_attention remat region spans prologue + flash + epilogue
    y = remat.region(functools.partial(attn_fused, n_heads=self.n_heads, n_kv_heads=self.n_kv_heads, seq_len=seq_len,
                                       eps=self.q_norm.eps, scale=self.scaling),
                     self.remat_region_name("inner_attention"),
                     recompute=self.remat_should_recompute("inner_attention"))(xqg, xk, xv, self.q_norm.weight,
                                                                              self.k_norm.weight, cs)
    remat.recompute_needs_tensor(y)
    return self.wo(y)
