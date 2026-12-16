# Created by Neuron Agentic Development (NAD)
"""Fused GDN prologue (forward + backward) for Qwen3.5 training on Trainium2.

Replaces the PyTorch ops between the GDN input projections and the GDN core kernel (``RowInnerGDN.run_stages``):
per row of S tokens (rows are independent, zero causal left padding per row)

    q, k:  y = silu(causal_conv4(x)) per channel, z = y * rsqrt(sum_head(y^2) + 1e-6)   -> [B, Hk, S, 128] bf16
    v:     y = silu(causal_conv4(x))                                                    -> [B, Hv, S, 128] bf16
    g    = -exp(A_log) * softplus(a + dt_bias)                                          -> [B, H, S] fp32
    beta = sigmoid(b)                                                                   -> [B, H, S] fp32

from the token-major in_proj outputs ``x [T, C]`` (T = B * S), straight into the head-major layout the GDN core
kernel (``nki_gdn_fwd.gdn_fwd``) reads. All math is fp32 on chip; only the outputs are rounded.

Layout ("partition-major tokens"). Inside a row, token ``t = p * n + j`` (n = S / 128) lives on partition p, block
j: every partition holds n CONSECUTIVE tokens. Then
  * a head-major output head ``[S, 128]`` is one DMA with n * 256 contiguous bytes per partition (8 KiB at S=4096),
  * the 4-tap causal window of block j is blocks j-3..j of the SAME partition; only blocks -3..-1 cross into the
    previous partition, and they come for free from an overlapping DMA (each partition also loads the 3 tokens
    before its own, ``x_tm [128, n + 3, W]``).
Channel-major copies ``x_cm [128 ch, n + 3, 128 p]`` are made with TensorE transposes (one per 128 x 128 block).

Depthwise conv on the TensorE (fused with the transpose back to token-major). For output block j and tap k
    u[p, j, c] = sum_k w[c, k] * x[p, j - 3 + k, c] = sum_k (x_cm[:, j - 3 + k, :]^T @ diag(w[:, k]))[p, c],
i.e. a matmul with the channel-major block as STATIONARY (contraction over channels, output tokens on partitions)
and diag(w_k) as MOVING. One stationary block j' feeds the 4 output blocks j' .. j' + 3 at once: moving =
[diag(w_3) | diag(w_2) | diag(w_1) | diag(w_0)] (N = 512) writes the 4 consecutive 128-column slices of a PSUM bank
that holds 4 output blocks. A bank (4 output blocks) takes 7 matmuls (16 column-blocks of moving), all bf16 x bf16
with fp32 accumulation, i.e. exact for bf16 weights (fp32 weights are split into bf16 hi + lo pieces on chip).
The causal transpose-FIR of the backward (dx[t] = sum_k w_k du[t + 3 - k]) is the same with the time direction
reversed (du_cm blocks n..n+2 come from the next partition: shifted-identity matmuls).

Per-token head reductions (sum y^2, sum y * dz) are per-partition free-axis reductions of one 128-column block, so
the l2norm and its backward use per-partition scalars only. Forward: whole-head instructions (one ScalarE square,
one VectorE reduce over [128, n, 128], one broadcast multiply); a 128-column ScalarE / VectorE instruction costs
~0.3-0.5 us of fixed overhead, about as much as a 512-column one.

Scheduling. The engines execute their instruction streams in program order, so every head is split into stages
(forward: transposes | conv + silu | l2norm + store; backward: transposes + conv recompute + l2norm backward |
du transposes + transpose-FIR + dw) and the stages of consecutive heads of all three tensors are emitted
interleaved (``_run_pipeline``): TensorE work of the next head is queued ahead of what waits for ScalarE /
VectorE results of the previous ones. Loads run on hardware DGE from the Sync queue; stores on the GpSimd
(software DGE) queue, one step late (GpSimd otherwise only runs the tiny rsqrt instructions); ScalarE never
alternates silu / silu_dx per bank (different activation tables, ~1.3 us per switch): the backward keeps u in
SBUF and applies silu_dx once per head. Heads are processed one at a time (``group_heads=1``): bigger groups make
the input / dx DMA runs longer (256 B -> 1 KiB) but cost more in SBUF-reuse waits than they gain.

Measured (trn2, LNC=2, B=1, S=4096, Hk=16, Hv=32, H=32, device profile): forward 0.44 ms, backward 1.35-1.37 ms.

Backward (recomputes u from x; nothing but the inputs is saved):
    y = silu(u), s = silu'(u)                     (ScalarE, from PSUM)
    q/k: r = rsqrt(sum y^2 + eps), m = sum y dz;  du = r * (dz - r^2 m y) * s       else du = dz * s
    dx = transpose-FIR(du)                         (TensorE, du rounded to bf16 as the matmul operand)
    dw[c, k] = sum_t du[t, c] x[t - 3 + k, c]      (TensorE: du_tm block as stationary, the 4 shifted x_tm blocks
                                                    as moving, accumulated in one PSUM bank over the row; the
                                                    diagonal is extracted at the end)
    gates: da = dg * (-exp(A_log)) * sigmoid(a + dt_bias), db = dbeta * beta (1 - beta),
           dA_log = sum dg * g, ddt_bias = sum da   (sums over tokens and rows)

SPMD: the heads of every tensor (and of the gates) are split contiguously over the launch-grid programs ([2] on
LNC=2), so per-head parameter gradients need no cross-program reduction.

Torch entry point: ``gdn_prologue`` (autograd through the custom ops ``qwen35::gdn_prologue_fwd`` /
``qwen35::gdn_prologue_bwd``, torch-neuronx ``nki_op``); off Neuron it runs ``reference_prologue`` (fp32 math).

Restrictions: head dims 128, conv width 4, S a multiple of 128, heads per tensor divisible by the program count.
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

P = 128  # partitions = channels per head = tokens per block
TAPS = 4  # conv width
HALO = TAPS - 1  # causal history tokens
BANK_BLOCKS = 4  # 128-column fp32 blocks per 2 KiB PSUM bank
EPS = 1e-6  # l2norm epsilon (FLA / HF: x * rsqrt(sum x^2 + eps))

LOAD_DMA = {"dge_mode": nisa.dge_mode.hwdge, "engine": nisa.engine.sync}  # loads: hardware DGE, Sync queue
STORE_DMA = {"dge_mode": nisa.dge_mode.swdge}  # stores: GpSimd queue (see _run_pipeline)

F32 = nl.float32
BF16 = nl.bfloat16


# ----------------------------------------------------------------------------------------------------------------
# PyTorch reference (fp32 math), the CPU path and the test oracle
# ----------------------------------------------------------------------------------------------------------------


def _l2norm(x: torch.Tensor, eps: float = EPS) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).sum(-1, keepdim=True) + eps)


def reference_prologue(query_TC, key_TC, value_TC, a_TH, b_TH, w_q, w_k, w_v, A_log, dt_bias, *, seq_len,
                       key_head_dim=128, value_head_dim=128, out_dtype=None):
    """The prologue in plain PyTorch with fp32 math (differentiable).

    Same semantics as ``RowInnerGDN.run_stages``' stages (``_short_convolution_BCS`` + l2norm + gates) up to bf16
    rounding: today's path rounds the conv output to bf16 before the silu and computes beta in bf16; here every
    intermediate is fp32 and only the outputs are cast. ``out_dtype`` is the dtype of q / k / v (default: the dtype
    of ``query_TC``; pass ``torch.float32`` for an fp32 oracle). Returns q, k [B, Hk, S, Dk], v [B, Hv, S, Dv],
    g, beta [B, H, S] (fp32).
    """
    t, s = query_TC.shape[0], seq_len
    b = t // s
    out_dtype = query_TC.dtype if out_dtype is None else out_dtype

    def conv_silu(x_TC, w_C1W):  # [T, C] -> [B, C, S] fp32
        c = x_TC.shape[1]
        width = w_C1W.shape[-1]
        x = F.pad(x_TC.float().reshape(b, s, c).transpose(1, 2), [width - 1, 0])
        w = w_C1W.reshape(c, width).float()
        y = x[..., 0:s] * w[:, 0:1]
        for k in range(1, width):
            y = y + x[..., k:k + s] * w[:, k:k + 1]
        return F.silu(y)

    def heads(y_BCS, d):  # [B, C, S] -> [B, H, S, D]
        return y_BCS.reshape(b, -1, d, s).transpose(2, 3)

    def per_head(x_TH):  # [T, H] -> [B, H, S]
        return x_TH.reshape(b, s, -1).transpose(1, 2)

    q = _l2norm(heads(conv_silu(query_TC, w_q), key_head_dim))
    k = _l2norm(heads(conv_silu(key_TC, w_k), key_head_dim))
    v = heads(conv_silu(value_TC, w_v), value_head_dim)
    g = -torch.exp(A_log.float()) * F.softplus(a_TH.float() + dt_bias.float())
    beta = torch.sigmoid(b_TH.float())
    return (q.to(out_dtype).contiguous(), k.to(out_dtype).contiguous(), v.to(out_dtype).contiguous(),
            per_head(g).contiguous(), per_head(beta).contiguous())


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


def _shift_matrix(shift, dtype):
    """[128, 128] with M[p_in, p_out] = 1 iff p_in == p_out + shift (shift 0: identity)."""
    iota = nl.ndarray((P, P), dtype=nl.int32, buffer=nl.sbuf)
    nisa.iota(dst=iota, pattern=[[-1, P]], offset=-shift, channel_multiplier=1)
    mat = nl.ndarray((P, P), dtype=dtype, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=mat, data=iota, op0=nl.equal, operand0=0, engine=nisa.engine.vector)
    return mat


def _weight_diags(w_hbm, c0, ident, reverse):
    """Moving operands of the FIR matmuls for channels [c0, c0 + 128): a list (one per bf16 piece of the weights)
    of [128, 4, 128] bf16 tiles, block m = diag(w[:, 3 - m]) (``reverse``: forward FIR) or diag(w[:, m]).

    bf16 weights are one exact piece; other dtypes are split into hi = bf16(w), lo = bf16(w - hi)."""
    w_raw = nl.ndarray((P, TAPS), dtype=w_hbm.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=w_raw, src=w_hbm[c0:c0 + P, 0:TAPS], **LOAD_DMA)
    w_f = nl.ndarray((P, TAPS), dtype=F32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=w_f, src=w_raw, engine=nisa.engine.vector)
    pieces = [w_f]
    if w_hbm.dtype != BF16:
        hi_b = nl.ndarray((P, TAPS), dtype=BF16, buffer=nl.sbuf)
        nisa.tensor_copy(dst=hi_b, src=w_f, engine=nisa.engine.vector)
        hi = nl.ndarray((P, TAPS), dtype=F32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=hi, src=hi_b, engine=nisa.engine.vector)
        lo = nl.ndarray((P, TAPS), dtype=F32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=lo, data1=w_f, data2=hi, op=nl.subtract, engine=nisa.engine.vector)
        pieces = [hi, lo]
    diags = []
    for piece in pieces:
        wcat = nl.ndarray((P, TAPS, P), dtype=BF16, buffer=nl.sbuf)
        for m in range(TAPS):
            tap = TAPS - 1 - m if reverse else m
            nisa.tensor_scalar(dst=wcat[:, m, :], data=ident, op0=nl.multiply, operand0=piece[:, tap:tap + 1],
                               engine=nisa.engine.vector)
        diags.append(wcat)
    return diags


def _load_x_overlap(x_hbm, row, c0, width, n):
    """x_tm [128, n + 3, width]: x_tm[p, jj, :] = x[row * S + p * n + jj - 3, c0:c0 + width] (0 before the row)."""
    n_ch = x_hbm.shape[1]
    seq = n * P
    x_tm = nl.ndarray((P, n + HALO, width), dtype=x_hbm.dtype, buffer=nl.sbuf)
    p0 = div_ceil(HALO, n)  # partitions whose halo reaches before the row start
    nisa.memset(dst=x_tm[0:p0, 0:HALO, :], value=0.0)
    nisa.dma_copy(dst=x_tm[p0:P, :, :],
                  src=x_hbm.ap(pattern=[[n * n_ch, P - p0], [n_ch, n + HALO], [1, width]],
                               offset=(row * seq + p0 * n - HALO) * n_ch + c0))
    for p in range(p0):
        first = HALO - p * n
        nisa.dma_copy(dst=x_tm[p:p + 1, first:n + HALO, :],
                      src=x_hbm.ap(pattern=[[n * n_ch, 1], [n_ch, n + HALO - first], [1, width]],
                                   offset=(row * seq + p * n + first - HALO) * n_ch + c0),
                      **LOAD_DMA)
    return x_tm


def _transpose_blocks(dst_cm, src_tm, n_blocks, col0, evac_engine):
    """dst_cm[:, i, :] = transpose(src_tm[:, i, col0:col0 + 128]) for i < n_blocks (TensorE, bf16, exact); one PSUM
    evacuation per 4 blocks on ``evac_engine``."""
    for q0 in range(0, n_blocks, BANK_BLOCKS):
        nq = min(BANK_BLOCKS, n_blocks - q0)
        pt = nl.ndarray((P, nq, P), dtype=src_tm.dtype, buffer=nl.psum)
        for i in range(nq):
            nisa.nc_transpose(dst=pt[:, i, :], data=src_tm[:, q0 + i, col0:col0 + P], engine=nisa.engine.tensor)
        nisa.tensor_copy(dst=dst_cm[:, q0:q0 + nq, :], src=pt, engine=evac_engine)


def _fir_fwd_bank(ps, x_cm, diags, j0, nb):
    """ps [128 p, nb, 128 c] (fp32 PSUM) = causal conv of output blocks j0 .. j0 + nb - 1.

    x_cm [128 c, n + 3, 128 p]: block index jj = j' + 3 holds tokens p * n + j'. Stationary block j' contributes
    w_{3 - m} * x(j') to output block j' + m (m = 0..3); the first matmul (j' = j0) covers the whole bank."""
    order = list(range(j0, j0 + nb)) + [j0 - 1, j0 - 2, j0 - 3]
    first = True
    for wcat in diags:
        for jp in order:
            m_lo = max(0, j0 - jp)
            m_hi = min(TAPS - 1, j0 + nb - 1 - jp)
            if m_lo > m_hi:
                continue
            nisa.nc_matmul(dst=ps[:, jp + m_lo - j0:jp + m_hi + 1 - j0, :], stationary=x_cm[:, jp + HALO, :],
                           moving=wcat[:, m_lo:m_hi + 1, :], accumulate=not first)
            first = False


def _fir_bwd_bank(ps, du_cm, diags, j0, nb):
    """ps [128 p, nb, 128 c] = anti-causal transpose-FIR of output blocks j0 .. j0 + nb - 1.

    du_cm [128 c, n + 3, 128 p]: block j' holds du of tokens p * n + j' (j' >= n: next partitions, 0 past the row).
    Stationary block j' contributes w_i * du(j') to output block j' - 3 + i (i = 0..3); the first matmul
    (j' = j0 + nb - 1) covers the whole bank."""
    first_jp = j0 + nb - 1
    order = [first_jp] + [jp for jp in range(j0, j0 + nb + HALO) if jp != first_jp]
    first = True
    for wcat in diags:
        for jp in order:
            i_lo = max(0, j0 - jp + HALO)
            i_hi = min(TAPS - 1, j0 + nb - 1 - jp + HALO)
            if i_lo > i_hi:
                continue
            nisa.nc_matmul(dst=ps[:, jp - HALO + i_lo - j0:jp - HALO + i_hi + 1 - j0, :], stationary=du_cm[:, jp, :],
                           moving=wcat[:, i_lo:i_hi + 1, :], accumulate=not first)
            first = False


def _head_rows_view(t_hbm, row, head, n):
    """[128 p, n, 128 d] view of head-major ``t_hbm[row, head]`` ([B, H, S, 128]): token p * n + j at (p, j)."""
    n_heads = t_hbm.shape[1]
    return t_hbm.ap(pattern=[[n * P, P], [P, n], [1, P]], offset=(row * n_heads + head) * n * P * P)


# ----------------------------------------------------------------------------------------------------------------
# Forward kernel
# ----------------------------------------------------------------------------------------------------------------


def _inv_norm(y, n, sums=None):
    """r = rsqrt(sum_c y[:, j, c]^2 + eps) [128, n] fp32 for y [128, n, 128] (square on ScalarE, reduce on VectorE).

    ``sums`` (optional [128, 2, n, 128] fp32 scratch whose [:, 1] the caller filled): reduced together, returns
    (r, sums_reduced [128, 2, n])."""
    if sums is None:
        sq = nl.ndarray((P, n, P), dtype=F32, buffer=nl.sbuf)
        nisa.activation(dst=sq, op=nl.square, data=y)
        ss = nl.ndarray((P, n), dtype=F32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=ss, op=nl.add, data=sq, axis=(2,))
        red = None
    else:
        nisa.activation(dst=sums[:, 0, :, :], op=nl.square, data=y)
        red = nl.ndarray((P, 2, n), dtype=F32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=red, op=nl.add, data=sums, axis=(3,))
        ss = red[:, 0, :]
    sse = nl.ndarray((P, n), dtype=F32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=sse, data=ss, op0=nl.add, operand0=EPS, engine=nisa.engine.vector)
    r = nl.ndarray((P, n), dtype=F32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=r, data=sse, op0=nl.rsqrt, operand0=0.0, engine=nisa.engine.gpsimd)
    return r if sums is None else (r, red)


def _head_units(n_heads, n_rows, group_heads):
    """This program's (group start, group heads, row) units and the flat (unit, head-in-group) task list."""
    h_start, h_count = _program_heads(n_heads)
    units = []
    for g0 in range(h_start, h_start + h_count, group_heads):
        gh = min(group_heads, h_start + h_count - g0)
        for row in range(n_rows):
            units.append({"g0": g0, "gh": gh, "row": row, "last_row": row == n_rows - 1})
    return units, [(u, hh) for u in units for hh in range(u["gh"])]


def _run_pipeline(jobs, prefetch=True):
    """Run the per-head stage pipelines of several tensors as ONE software pipeline.

    ``jobs``: (tasks, stages) per tensor; a task is (unit, head-in-group), a unit carries a ``load`` closure (its
    input DMAs); stage 0 is called as ``stage(unit, hh)``, stage k > 0 as ``stage(unit, hh, state)`` with the state
    returned by stage k - 1; the last stage returns store closures. At step t the program emits stage 0 of head t,
    stage 1 of head t - 1, ... -- the engines run their instruction streams in program order, so e.g. the TensorE
    work of head t is queued ahead of what waits for head t - 1's ScalarE / VectorE results; there is no drain between
    units / tensors. ``prefetch``: issue the loads of unit u + 1 when unit u starts (measured: no gain with one head
    per unit). Stores go to the GpSimd (software DGE) queue, which otherwise only holds the tiny rsqrt
    instructions, and are emitted one step late so that they never wait in front of a later rsqrt."""
    flat = [(stages, unit, hh) for tasks, stages in jobs for unit, hh in tasks]
    units = []
    for _, unit, _ in flat:
        if not units or units[-1] is not unit:
            units.append(unit)
    position = {id(unit): i for i, unit in enumerate(units)}

    def ensure_loaded(i):
        if i < len(units) and not units[i].get("loaded"):
            units[i]["load"]()
            units[i]["loaded"] = True

    live = []  # [stages, unit, hh, next stage index, state], oldest first
    pending = []  # stores of the previous step
    for t in range(len(flat) + 1):
        if t < len(flat):  # stage 0 of head t ...
            stages, unit, hh = flat[t]
            ensure_loaded(position[id(unit)])
            if hh == 0 and prefetch:
                ensure_loaded(position[id(unit)] + 1)
            live.append([stages, unit, hh, 1, stages[0](unit, hh)])
            advance = list(reversed(live))[1:]  # ... then the next stage of heads t - 1, t - 2, ...
        else:
            advance = []
        while True:
            stores = []
            for item in advance:
                stages, unit, hh, k, state = item
                item[3], item[4] = k + 1, stages[k](unit, hh, state)
                if k + 1 == len(stages):
                    stores += item[4] or []
                    live.remove(item)
            for store in pending:
                store()
            pending = stores
            if t < len(flat) or not live:
                break
            advance = list(reversed(live))  # drain after the last head
    for store in pending:
        store()


def _conv_fwd(x_hbm, w_hbm, out_hbm, normalize, n, n_rows, group_heads, ident):
    """silu(causal conv) (+ per-head l2norm) of x [T, C] -> out [B, C / 128, S, 128] for this program's heads."""
    units, tasks = _head_units(x_hbm.shape[1] // P, n_rows, group_heads)
    groups = {}

    def make_load(u):
        def load():
            g0 = u["g0"]
            if g0 not in groups:
                groups[g0] = [_weight_diags(w_hbm, (g0 + i) * P, ident, reverse=True) for i in range(u["gh"])]
            u["x_tm"] = _load_x_overlap(x_hbm, u["row"], g0 * P, u["gh"] * P, n)
        return load

    for u in units:
        u["load"] = make_load(u)

    def stage_a(u, hh):  # channel-major transposes
        x_cm = nl.ndarray((P, n + HALO, P), dtype=x_hbm.dtype, buffer=nl.sbuf)
        _transpose_blocks(x_cm, u["x_tm"], n + HALO, hh * P, nisa.engine.vector)
        return x_cm

    def stage_b(u, hh, x_cm):  # conv (TensorE), silu (ScalarE)
        diags = groups[u["g0"]][hh]
        z = nl.ndarray((P, n, P), dtype=out_hbm.dtype, buffer=nl.sbuf)
        y = nl.ndarray((P, n, P), dtype=F32, buffer=nl.sbuf) if normalize else z
        for j0 in range(0, n, BANK_BLOCKS):
            nb = min(BANK_BLOCKS, n - j0)
            ps = nl.ndarray((P, nb, P), dtype=F32, buffer=nl.psum)
            _fir_fwd_bank(ps, x_cm, diags, j0, nb)
            nisa.activation(dst=y[:, j0:j0 + nb, :], op=nl.silu, data=ps)
        return z, y

    def stage_c(u, hh, zy):  # l2norm (whole-head instructions: a 128-column op is overhead-bound), store
        z, y = zy
        if normalize:
            r = _inv_norm(y, n)
            nisa.tensor_tensor(dst=z, data1=y, data2=r.expand_dim(2).broadcast(2, P), op=nl.multiply,
                               engine=nisa.engine.vector)
        return [lambda: nisa.dma_copy(dst=_head_rows_view(out_hbm, u["row"], u["g0"] + hh, n), src=z,
                                      **STORE_DMA)]

    return tasks, (stage_a, stage_b, stage_c)


def _token_tile(t_hbm, row, n):
    """[128 p, n, H] tile of token-major ``t_hbm[row * S + p * n + j, :]`` ([T, H]): one contiguous DMA."""
    n_heads = t_hbm.shape[1]
    tile = nl.ndarray((P, n, n_heads), dtype=t_hbm.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=tile, src=t_hbm.ap(pattern=[[n * n_heads, P], [n_heads, n], [1, n_heads]],
                                         offset=row * n * P * n_heads), **LOAD_DMA)
    return tile


def _head_bcast(v_hbm, h0, hp):
    """[128, hp] fp32 tile of ``v_hbm[h0:h0 + hp]`` on every partition."""
    tile = nl.ndarray((P, hp), dtype=F32, buffer=nl.sbuf)
    nisa.dma_copy(dst=tile, src=v_hbm.ap(pattern=[[0, P], [1, hp]], offset=h0), **LOAD_DMA)
    return tile


def _gate_inputs(a_hbm, A_log_hbm, dt_bias_hbm, row, n, h0, hp):
    """t = a + dt_bias [128 p, hp, n] fp32 (token p * n + j, head h0 + h) and -exp(A_log) [128, hp]."""
    a_sb = _token_tile(a_hbm, row, n)
    dtb = _head_bcast(dt_bias_hbm, h0, hp)
    t = nl.ndarray((P, hp, n), dtype=F32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=t, data1=a_sb[:, :, h0:h0 + hp].permute((0, 2, 1)),
                       data2=dtb.expand_dim(2).broadcast(2, n), op=nl.add, engine=nisa.engine.vector)
    neg_a = _head_bcast(A_log_hbm, h0, hp)
    nisa.activation(dst=neg_a, op=nl.exp, data=neg_a)
    nisa.tensor_scalar(dst=neg_a, data=neg_a, op0=nl.multiply, operand0=-1.0, engine=nisa.engine.vector)
    return t, neg_a


def _gate_rows_view(t_hbm, row, h0, hp, n):
    """[128 p, hp, n] view of ``t_hbm[row, h0:h0 + hp, :]`` ([B, H, S]): token p * n + j (n contiguous)."""
    n_heads, seq = t_hbm.shape[1], t_hbm.shape[2]
    return t_hbm.ap(pattern=[[n, P], [seq, hp], [1, n]], offset=(row * n_heads + h0) * seq)


def _store_token_major(t_hbm, src_phn, row, h0, hp, n):
    """``t_hbm[row * S + p * n + j, h0 + h] = src_phn[p, h, j]`` ([T, H] output, [128, hp, n] fp32 source)."""
    n_heads = t_hbm.shape[1]
    tmp = nl.ndarray((P, n, hp), dtype=t_hbm.dtype, buffer=nl.sbuf)
    nisa.tensor_copy(dst=tmp, src=src_phn.permute((0, 2, 1)), engine=nisa.engine.vector)
    nisa.dma_copy(dst=t_hbm.ap(pattern=[[n * n_heads, P], [n_heads, n], [1, hp]], offset=row * n * P * n_heads + h0),
                  src=tmp)


def _gates_fwd(a_hbm, b_hbm, A_log_hbm, dt_bias_hbm, g_out, beta_out, n, n_rows):
    h0, hp = _program_heads(a_hbm.shape[1])
    for row in range(n_rows):
        t, neg_a = _gate_inputs(a_hbm, A_log_hbm, dt_bias_hbm, row, n, h0, hp)
        sp = nl.ndarray((P, hp, n), dtype=F32, buffer=nl.sbuf)
        nisa.activation(dst=sp, op=nl.softplus, data=t)
        g = nl.ndarray((P, hp, n), dtype=F32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=g, data1=sp, data2=neg_a.expand_dim(2).broadcast(2, n), op=nl.multiply,
                           engine=nisa.engine.vector)
        nisa.dma_copy(dst=_gate_rows_view(g_out, row, h0, hp, n), src=g)
        b_sb = _token_tile(b_hbm, row, n)
        beta = nl.ndarray((P, hp, n), dtype=F32, buffer=nl.sbuf)
        nisa.activation(dst=beta, op=nl.sigmoid, data=b_sb[:, :, h0:h0 + hp].permute((0, 2, 1)))
        nisa.dma_copy(dst=_gate_rows_view(beta_out, row, h0, hp, n), src=beta)


@nki.jit
def gdn_prologue_fwd_kernel(query, key, value, a, b, w_q, w_k, w_v, A_log, dt_bias, seq_len, group_heads=1,
                            prefetch=False):
    """Fused GDN prologue forward.

    Args:
        query, key: [T, Hk * 128] bf16 in_proj outputs (token-major, T = B * seq_len).
        value: [T, Hv * 128] bf16.
        a, b: [T, H] gate inputs (any float dtype).
        w_q, w_k, w_v: [C, 4] depthwise causal conv weights (bf16: exact; other dtypes: split hi + lo bf16).
        A_log, dt_bias: [H] fp32.
        seq_len: S, tokens per row (multiple of 128).
        group_heads: heads loaded together (W = 128 * group_heads channels per token row of the input DMA).
        prefetch: issue the input loads of the next head group one group early.

    Returns:
        q, k: [B, Hk, S, 128] (dtype of query), L2-normalized per head; v: [B, Hv, S, 128];
        g, beta: [B, H, S] fp32.
    """
    n_tok, c_q = query.shape
    kernel_assert(seq_len % P == 0 and n_tok % seq_len == 0, "seq_len must be a multiple of 128 dividing T")
    kernel_assert(c_q % P == 0 and key.shape[1] % P == 0 and value.shape[1] % P == 0, "head dims must be 128")
    kernel_assert(w_q.shape[1] == TAPS and w_k.shape[1] == TAPS and w_v.shape[1] == TAPS, "conv width must be 4")
    n = seq_len // P
    n_rows = n_tok // seq_len
    n_gate_heads = a.shape[1]
    q_out = nl.ndarray((n_rows, c_q // P, seq_len, P), dtype=query.dtype, buffer=nl.shared_hbm)
    k_out = nl.ndarray((n_rows, key.shape[1] // P, seq_len, P), dtype=key.dtype, buffer=nl.shared_hbm)
    v_out = nl.ndarray((n_rows, value.shape[1] // P, seq_len, P), dtype=value.dtype, buffer=nl.shared_hbm)
    g_out = nl.ndarray((n_rows, n_gate_heads, seq_len), dtype=F32, buffer=nl.shared_hbm)
    beta_out = nl.ndarray((n_rows, n_gate_heads, seq_len), dtype=F32, buffer=nl.shared_hbm)

    ident = _shift_matrix(0, BF16)
    _gates_fwd(a, b, A_log, dt_bias, g_out, beta_out, n, n_rows)
    _run_pipeline([_conv_fwd(query, w_q, q_out, True, n, n_rows, group_heads, ident),
                   _conv_fwd(key, w_k, k_out, True, n, n_rows, group_heads, ident),
                   _conv_fwd(value, w_v, v_out, False, n, n_rows, group_heads, ident)], prefetch=prefetch)
    return q_out, k_out, v_out, g_out, beta_out


# ----------------------------------------------------------------------------------------------------------------
# Backward kernel
# ----------------------------------------------------------------------------------------------------------------


def _conv_bwd(x_hbm, w_hbm, dz_hbm, dx_out, dw_out, normalize, n, n_rows, group_heads, ident, ident_f, shifts):
    """dx [T, C] and dw [C, 4] of one conv tensor for this program's heads (recomputes the forward from x).

    Two pipelined stages per head: A = loads, x transposes, conv recompute, silu / silu' and the l2norm backward
    (-> du); B = du transposes, transpose-FIR (-> dx), dw."""
    n_ch = x_hbm.shape[1]
    seq = n * P
    units, tasks = _head_units(n_ch // P, n_rows, group_heads)
    groups = {}

    def make_load(u):
        def load():
            g0, gh = u["g0"], u["gh"]
            if g0 not in groups:
                groups[g0] = {
                    "fwd": [_weight_diags(w_hbm, (g0 + i) * P, ident, reverse=True) for i in range(gh)],
                    "bwd": [_weight_diags(w_hbm, (g0 + i) * P, ident, reverse=False) for i in range(gh)],
                    "dw": nl.ndarray((P, gh, TAPS), dtype=F32, buffer=nl.sbuf),
                }
            u["x_tm"] = _load_x_overlap(x_hbm, u["row"], g0 * P, gh * P, n)
            u["dx"] = nl.ndarray((P, n, gh * P), dtype=dx_out.dtype, buffer=nl.sbuf)
        return load

    for u in units:
        u["load"] = make_load(u)

    def stage_a(u, hh):
        g0, row = u["g0"], u["row"]
        x_tm, col = u["x_tm"], hh * P
        dz = nl.ndarray((P, n, P), dtype=dz_hbm.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=dz, src=_head_rows_view(dz_hbm, row, g0 + hh, n), **LOAD_DMA)
        x_cm = nl.ndarray((P, n + HALO, P), dtype=x_hbm.dtype, buffer=nl.sbuf)
        _transpose_blocks(x_cm, x_tm, n + HALO, col, nisa.engine.scalar)
        # u per PSUM bank: y = silu(u) and the head reductions in the bank loop, u kept in SBUF so that silu'(u)
        # runs once per head (silu / silu_dx live in different ScalarE tables: ~1.3 us per table switch).
        u_sb = nl.ndarray((P, n, P), dtype=F32, buffer=nl.sbuf)
        y = nl.ndarray((P, n, P), dtype=F32, buffer=nl.sbuf) if normalize else None
        ss = nl.ndarray((P, n), dtype=F32, buffer=nl.sbuf) if normalize else None
        mm = nl.ndarray((P, n), dtype=F32, buffer=nl.sbuf) if normalize else None
        for j0 in range(0, n, BANK_BLOCKS):
            nb = min(BANK_BLOCKS, n - j0)
            ps = nl.ndarray((P, nb, P), dtype=F32, buffer=nl.psum)
            _fir_fwd_bank(ps, x_cm, groups[g0]["fwd"][hh], j0, nb)
            nisa.tensor_copy(dst=u_sb[:, j0:j0 + nb, :], src=ps, engine=nisa.engine.vector)
            if not normalize:
                continue
            nisa.activation(dst=y[:, j0:j0 + nb, :], op=nl.silu, data=ps)
            junk_a = nl.ndarray((P, P), dtype=BF16, buffer=nl.sbuf)
            junk_v = nl.ndarray((P, P), dtype=BF16, buffer=nl.sbuf)
            for j in range(j0, j0 + nb):
                nisa.activation(dst=junk_a, op=nl.square, data=y[:, j, :], reduce_op=nl.add,
                                reduce_res=ss[:, j:j + 1], reduce_cmd=nisa.reduce_cmd.reset_reduce)
                nisa.scalar_tensor_tensor(dst=junk_v, data=y[:, j, :], op0=nl.multiply, operand0=1.0,
                                          op1=nl.multiply, operand1=dz[:, j, :], reduce_op=nl.add,
                                          reduce_res=mm[:, j:j + 1])
        nisa.activation(dst=u_sb, op=nl.silu_dx, data=u_sb)  # u_sb := silu'(u)
        du_tm = nl.ndarray((P, n, P), dtype=BF16, buffer=nl.sbuf)
        if not normalize:
            nisa.tensor_tensor(dst=du_tm, data1=dz, data2=u_sb, op=nl.multiply, engine=nisa.engine.vector)
            return du_tm
        # du = r * (dz - r^2 m y) * silu'(u),  r = rsqrt(sum y^2 + eps),  m = sum y dz  (per token)
        nisa.tensor_scalar(dst=ss, data=ss, op0=nl.add, operand0=EPS, engine=nisa.engine.vector)
        r = nl.ndarray((P, n), dtype=F32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=r, data=ss, op0=nl.rsqrt, operand0=0.0, engine=nisa.engine.gpsimd)
        c2 = nl.ndarray((P, n), dtype=F32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=c2, data1=r, data2=r, op=nl.multiply, engine=nisa.engine.vector)
        nisa.tensor_tensor(dst=c2, data1=c2, data2=mm, op=nl.multiply, engine=nisa.engine.vector)
        for j in range(n):
            t1 = nl.ndarray((P, P), dtype=F32, buffer=nl.sbuf)
            nisa.scalar_tensor_tensor(dst=t1, data=y[:, j, :], op0=nl.multiply, operand0=c2[:, j:j + 1],
                                      op1=nl.subtract, operand1=dz[:, j, :], reverse1=True)
            nisa.scalar_tensor_tensor(dst=du_tm[:, j, :], data=t1, op0=nl.multiply, operand0=r[:, j:j + 1],
                                      op1=nl.multiply, operand1=u_sb[:, j, :])
        return du_tm

    def stage_b(u, hh, du_tm):
        g0, gh, row = u["g0"], u["gh"], u["row"]
        x_tm, dx_stage, col = u["x_tm"], u["dx"], hh * P
        # du channel-major; blocks n .. n + 2 = tokens of the next partitions (shifted transposes).
        du_cm = nl.ndarray((P, n + HALO, P), dtype=BF16, buffer=nl.sbuf)
        _transpose_blocks(du_cm, du_tm, n, 0, nisa.engine.vector)
        ps_sh = nl.ndarray((P, HALO, P), dtype=F32, buffer=nl.psum)
        for i in range(HALO):
            shift = (n + i) // n
            blk = n + i - shift * n
            nisa.nc_matmul(dst=ps_sh[:, i, :], stationary=du_tm[:, blk, :], moving=shifts[shift], accumulate=False)
        nisa.tensor_copy(dst=du_cm[:, n:n + HALO, :], src=ps_sh, engine=nisa.engine.vector)
        # dw: sum_t du[t, c] x[t - 3 + k, c'] in one PSUM bank, then the diagonal c == c'.
        ps_dw = nl.ndarray((P, TAPS, P), dtype=F32, buffer=nl.psum)
        for j in range(n):
            nisa.nc_matmul(dst=ps_dw, stationary=du_tm[:, j, :], moving=x_tm[:, j:j + TAPS, col:col + P],
                           accumulate=j > 0)
        for j0 in range(0, n, BANK_BLOCKS):
            nb = min(BANK_BLOCKS, n - j0)
            ps = nl.ndarray((P, nb, P), dtype=F32, buffer=nl.psum)
            _fir_bwd_bank(ps, du_cm, groups[g0]["bwd"][hh], j0, nb)
            nisa.tensor_copy(dst=dx_stage[:, j0:j0 + nb, col:col + P], src=ps, engine=nisa.engine.scalar)
        dw_acc = groups[g0]["dw"]
        prod = nl.ndarray((P, TAPS, P), dtype=F32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=prod, data1=ps_dw, data2=ident_f.expand_dim(1).broadcast(1, TAPS), op=nl.multiply,
                           engine=nisa.engine.vector)
        if row == 0:
            nisa.tensor_reduce(dst=dw_acc[:, hh, :], op=nl.add, data=prod, axis=(2,))
        else:
            dw_row = nl.ndarray((P, TAPS), dtype=F32, buffer=nl.sbuf)
            nisa.tensor_reduce(dst=dw_row, op=nl.add, data=prod, axis=(2,))
            nisa.tensor_tensor(dst=dw_acc[:, hh, :], data1=dw_acc[:, hh, :], data2=dw_row, op=nl.add,
                               engine=nisa.engine.vector)
        stores = []
        if hh == gh - 1:
            stores.append(lambda: nisa.dma_copy(dst=dx_out.ap(pattern=[[n * n_ch, P], [n_ch, n], [1, gh * P]],
                                                              offset=row * seq * n_ch + g0 * P),
                                                src=dx_stage, **STORE_DMA))
            if u["last_row"]:
                stores.append(lambda: nisa.dma_copy(dst=dw_out.ap(pattern=[[TAPS, P], [P * TAPS, gh], [1, TAPS]],
                                                                  offset=g0 * P * TAPS), src=dw_acc, **STORE_DMA))
        return stores

    return tasks, (stage_a, stage_b)


def _gates_bwd(a_hbm, b_hbm, A_log_hbm, dt_bias_hbm, dg_hbm, dbeta_hbm, da_out, db_out, dA_out, ddt_out, n, n_rows):
    h0, hp = _program_heads(a_hbm.shape[1])
    ones = nl.ndarray((P, 1), dtype=F32, buffer=nl.sbuf)
    nisa.memset(dst=ones, value=1.0)
    ps_sum = nl.ndarray((2 * hp, 1), dtype=F32, buffer=nl.psum)
    for row in range(n_rows):
        t, neg_a = _gate_inputs(a_hbm, A_log_hbm, dt_bias_hbm, row, n, h0, hp)
        dg = nl.ndarray((P, hp, n), dtype=dg_hbm.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=dg, src=_gate_rows_view(dg_hbm, row, h0, hp, n))
        sig = nl.ndarray((P, hp, n), dtype=F32, buffer=nl.sbuf)
        nisa.activation(dst=sig, op=nl.sigmoid, data=t)
        sp = nl.ndarray((P, hp, n), dtype=F32, buffer=nl.sbuf)
        nisa.activation(dst=sp, op=nl.softplus, data=t)
        # d(a) = dg * (-exp(A_log)) * sigmoid(a + dt_bias); dA_log = sum dg * g, g = -exp(A_log) * softplus(t).
        dgn = nl.ndarray((P, hp, n), dtype=F32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=dgn, data1=dg, data2=neg_a.expand_dim(2).broadcast(2, n), op=nl.multiply,
                           engine=nisa.engine.vector)
        da = nl.ndarray((P, hp, n), dtype=F32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=da, data1=dgn, data2=sig, op=nl.multiply, engine=nisa.engine.vector)
        dgg = nl.ndarray((P, hp, n), dtype=F32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=dgg, data1=dgn, data2=sp, op=nl.multiply, engine=nisa.engine.vector)
        sums = nl.ndarray((P, 2 * hp), dtype=F32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=sums[:, 0:hp], op=nl.add, data=dgg, axis=(2,))
        nisa.tensor_reduce(dst=sums[:, hp:2 * hp], op=nl.add, data=da, axis=(2,))
        nisa.nc_matmul(dst=ps_sum, stationary=sums, moving=ones, accumulate=row > 0)
        _store_token_major(da_out, da, row, h0, hp, n)
        # d(b) = dbeta * beta * (1 - beta).
        b_sb = _token_tile(b_hbm, row, n)
        dbeta = nl.ndarray((P, hp, n), dtype=dbeta_hbm.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=dbeta, src=_gate_rows_view(dbeta_hbm, row, h0, hp, n))
        beta = nl.ndarray((P, hp, n), dtype=F32, buffer=nl.sbuf)
        nisa.activation(dst=beta, op=nl.sigmoid, data=b_sb[:, :, h0:h0 + hp].permute((0, 2, 1)))
        omb = nl.ndarray((P, hp, n), dtype=F32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=omb, data=beta, op0=nl.multiply, operand0=-1.0, op1=nl.add, operand1=1.0,
                           engine=nisa.engine.vector)
        nisa.tensor_tensor(dst=omb, data1=omb, data2=beta, op=nl.multiply, engine=nisa.engine.vector)
        db = nl.ndarray((P, hp, n), dtype=F32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=db, data1=omb, data2=dbeta, op=nl.multiply, engine=nisa.engine.vector)
        _store_token_major(db_out, db, row, h0, hp, n)
    sums_sb = nl.ndarray((2 * hp, 1), dtype=F32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=sums_sb, src=ps_sum, engine=nisa.engine.vector)
    nisa.dma_copy(dst=dA_out.ap(pattern=[[1, hp], [1, 1]], offset=h0), src=sums_sb[0:hp, :])
    nisa.dma_copy(dst=ddt_out.ap(pattern=[[1, hp], [1, 1]], offset=h0), src=sums_sb[hp:2 * hp, :])


@nki.jit
def gdn_prologue_bwd_kernel(query, key, value, a, b, w_q, w_k, w_v, A_log, dt_bias, dq, dk, dv, dg, dbeta, seq_len,
                            group_heads=1, prefetch=False):
    """Fused GDN prologue backward (recomputes the forward from its inputs).

    Args: the forward inputs, ``seq_len``, ``group_heads`` and ``prefetch`` (see ``gdn_prologue_fwd_kernel``) and the
        output gradients dq, dk: [B, Hk, S, 128] (any float dtype), dv: [B, Hv, S, 128], dg, dbeta: [B, H, S].

    Returns:
        d_query, d_key, d_value: [T, C] (dtype of the inputs); d_a, d_b: [T, H] fp32;
        d_w_q, d_w_k, d_w_v: [C, 4] fp32; d_A_log, d_dt_bias: [H] fp32 (summed over tokens and rows).
    """
    n_tok, c_q = query.shape
    kernel_assert(seq_len % P == 0 and n_tok % seq_len == 0, "seq_len must be a multiple of 128 dividing T")
    n = seq_len // P
    n_rows = n_tok // seq_len
    n_gate_heads = a.shape[1]
    dq_out = nl.ndarray(query.shape, dtype=query.dtype, buffer=nl.shared_hbm)
    dk_out = nl.ndarray(key.shape, dtype=key.dtype, buffer=nl.shared_hbm)
    dv_out = nl.ndarray(value.shape, dtype=value.dtype, buffer=nl.shared_hbm)
    da_out = nl.ndarray((n_tok, n_gate_heads), dtype=F32, buffer=nl.shared_hbm)
    db_out = nl.ndarray((n_tok, n_gate_heads), dtype=F32, buffer=nl.shared_hbm)
    dwq_out = nl.ndarray((c_q, TAPS), dtype=F32, buffer=nl.shared_hbm)
    dwk_out = nl.ndarray((key.shape[1], TAPS), dtype=F32, buffer=nl.shared_hbm)
    dwv_out = nl.ndarray((value.shape[1], TAPS), dtype=F32, buffer=nl.shared_hbm)
    dA_out = nl.ndarray((n_gate_heads,), dtype=F32, buffer=nl.shared_hbm)
    ddt_out = nl.ndarray((n_gate_heads,), dtype=F32, buffer=nl.shared_hbm)

    ident = _shift_matrix(0, BF16)
    ident_f = _shift_matrix(0, F32)
    shifts = {s: _shift_matrix(s, BF16) for s in sorted({(n + i) // n for i in range(HALO)})}
    _gates_bwd(a, b, A_log, dt_bias, dg, dbeta, da_out, db_out, dA_out, ddt_out, n, n_rows)
    _run_pipeline([_conv_bwd(query, w_q, dq, dq_out, dwq_out, True, n, n_rows, group_heads, ident, ident_f, shifts),
                   _conv_bwd(key, w_k, dk, dk_out, dwk_out, True, n, n_rows, group_heads, ident, ident_f, shifts),
                   _conv_bwd(value, w_v, dv, dv_out, dwv_out, False, n, n_rows, group_heads, ident, ident_f, shifts)],
                  prefetch=prefetch)
    return dq_out, dk_out, dv_out, da_out, db_out, dwq_out, dwk_out, dwv_out, dA_out, ddt_out


# ----------------------------------------------------------------------------------------------------------------
# Torch custom ops + autograd
# ----------------------------------------------------------------------------------------------------------------


@functools.cache
def _nki():
    """(wrapped forward kernel, wrapped backward kernel, launch grid); lazy so CPU-only use needs no Neuron stack."""
    from torch_neuronx.nki_hop import wrap_nki
    from torch_neuronx.utils import get_logical_neuron_cores

    return wrap_nki(gdn_prologue_fwd_kernel), wrap_nki(gdn_prologue_bwd_kernel), (int(get_logical_neuron_cores()),)


def _as_C1W(w_CW: torch.Tensor) -> torch.Tensor:
    return w_CW.reshape(w_CW.shape[0], 1, w_CW.shape[1])


def _fwd_impl(xq: torch.Tensor, xk: torch.Tensor, xv: torch.Tensor, a: torch.Tensor, b: torch.Tensor,
              wq: torch.Tensor, wk: torch.Tensor, wv: torch.Tensor, A_log: torch.Tensor, dt_bias: torch.Tensor,
              seq_len: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if xq.device.type != "neuron":
        with torch.no_grad():
            return reference_prologue(xq, xk, xv, a, b, _as_C1W(wq), _as_C1W(wk), _as_C1W(wv), A_log, dt_bias,
                                      seq_len=seq_len)
    fwd, _, grid = _nki()
    return tuple(fwd[grid](xq, xk, xv, a, b, wq, wk, wv, A_log, dt_bias, seq_len=seq_len))


def _fwd_fake(xq, xk, xv, a, b, wq, wk, wv, A_log, dt_bias, seq_len):
    t = xq.shape[0]
    rows = t // seq_len

    def hm(x):
        return x.new_empty((rows, x.shape[1] // 128, seq_len, 128))

    gate = a.new_empty((rows, a.shape[1], seq_len), dtype=torch.float32)
    return hm(xq), hm(xk), hm(xv), gate, torch.empty_like(gate)


def _bwd_impl(xq: torch.Tensor, xk: torch.Tensor, xv: torch.Tensor, a: torch.Tensor, b: torch.Tensor,
              wq: torch.Tensor, wk: torch.Tensor, wv: torch.Tensor, A_log: torch.Tensor, dt_bias: torch.Tensor,
              dq: torch.Tensor, dk: torch.Tensor, dv: torch.Tensor, dg: torch.Tensor, dbeta: torch.Tensor,
              seq_len: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
                                     torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if xq.device.type != "neuron":  # runs below autograd: the VJP needs a fresh graph, see _reference_vjp
        raise NotImplementedError("qwen35::gdn_prologue_bwd runs on Neuron; off Neuron use _reference_vjp")
    _, bwd, grid = _nki()
    return tuple(bwd[grid](xq, xk, xv, a, b, wq, wk, wv, A_log, dt_bias, dq, dk, dv, dg, dbeta, seq_len=seq_len))


def _reference_vjp(inputs, out_grads, seq_len):
    """VJP of the fp32 reference (CPU path of the autograd backward); grads in fp32."""
    leaves = [x.detach().float().requires_grad_() for x in inputs]
    with torch.enable_grad():
        outs = reference_prologue(*leaves[:5], _as_C1W(leaves[5]), _as_C1W(leaves[6]), _as_C1W(leaves[7]), leaves[8],
                                  leaves[9], seq_len=seq_len, out_dtype=torch.float32)
        return torch.autograd.grad(outs, leaves, [g.float() for g in out_grads])


def _bwd_fake(xq, xk, xv, a, b, wq, wk, wv, A_log, dt_bias, dq, dk, dv, dg, dbeta, seq_len):
    f32 = torch.float32
    return (torch.empty_like(xq), torch.empty_like(xk), torch.empty_like(xv), a.new_empty(a.shape, dtype=f32),
            b.new_empty(b.shape, dtype=f32), wq.new_empty(wq.shape, dtype=f32), wk.new_empty(wk.shape, dtype=f32),
            wv.new_empty(wv.shape, dtype=f32), A_log.new_empty(A_log.shape, dtype=f32),
            dt_bias.new_empty(dt_bias.shape, dtype=f32))


def _register(name, impl, fake):
    """torch-neuronx ``nki_op`` (lowered into compiled graphs) when available, else a plain custom op."""
    try:
        from torch_neuronx.nki_hop import nki_op
    except ImportError:
        op = torch.library.custom_op(name, mutates_args=())(impl)
        op.register_fake(fake)
        return op
    return nki_op(name, impl, mutates_args={}, fake_fn=fake)


gdn_prologue_fwd = _register("qwen35::gdn_prologue_fwd", _fwd_impl, _fwd_fake)
gdn_prologue_bwd = _register("qwen35::gdn_prologue_bwd", _bwd_impl, _bwd_fake)


def _setup_context(ctx, inputs, output):
    *tensors, seq_len = inputs
    ctx.save_for_backward(*tensors)
    ctx.seq_len = seq_len


def _backward(ctx, dq, dk, dv, dg, dbeta):
    xq, xk, xv, a, b, wq, wk, wv, A_log, dt_bias = ctx.saved_tensors
    rows, s = xq.shape[0] // ctx.seq_len, ctx.seq_len

    def grad_or_zeros(grad, like_shape, dtype):
        return torch.zeros(like_shape, dtype=dtype, device=xq.device) if grad is None else grad.contiguous()

    dq = grad_or_zeros(dq, (rows, xq.shape[1] // 128, s, 128), xq.dtype)
    dk = grad_or_zeros(dk, (rows, xk.shape[1] // 128, s, 128), xk.dtype)
    dv = grad_or_zeros(dv, (rows, xv.shape[1] // 128, s, 128), xv.dtype)
    dg = grad_or_zeros(dg, (rows, a.shape[1], s), torch.float32)
    dbeta = grad_or_zeros(dbeta, (rows, b.shape[1], s), torch.float32)
    inputs = (xq, xk, xv, a, b, wq, wk, wv, A_log, dt_bias)
    if xq.device.type == "neuron":
        grads = gdn_prologue_bwd(*inputs, dq, dk, dv, dg, dbeta, ctx.seq_len)
    else:
        grads = _reference_vjp(inputs, (dq, dk, dv, dg, dbeta), ctx.seq_len)
    return (*(gr.to(x.dtype) for gr, x in zip(grads, inputs)), None)


gdn_prologue_fwd.register_autograd(_backward, setup_context=_setup_context)


def gdn_prologue(query_TC: torch.Tensor, key_TC: torch.Tensor, value_TC: torch.Tensor, a_TH: torch.Tensor,
                 b_TH: torch.Tensor, w_q: torch.Tensor, w_k: torch.Tensor, w_v: torch.Tensor, A_log: torch.Tensor,
                 dt_bias: torch.Tensor, *, seq_len: int, key_head_dim: int = 128, value_head_dim: int = 128):
    """GDN prologue: per-row causal conv + silu of q / k / v, l2norm of q / k, gates; head-major outputs.

    Args:
        query_TC, key_TC: [T, Hk * Dk], value_TC: [T, Hv * Dv] (in_proj outputs, T = B * seq_len, bf16).
        a_TH, b_TH: [T, H]. w_q, w_k, w_v: [C, 1, 4] depthwise conv weights. A_log, dt_bias: [H].
    Returns:
        q, k [B, Hk, S, Dk] (L2-normalized, dtype of query_TC), v [B, Hv, S, Dv], g, beta [B, H, S] fp32 -- the
        inputs of ``gdn_nki.gdn_cte_fwd``.

    On Neuron tensors: the NKI kernels (custom op with autograd); elsewhere ``reference_prologue`` (fp32 math).
    """
    if query_TC.device.type != "neuron":
        return reference_prologue(query_TC, key_TC, value_TC, a_TH, b_TH, w_q, w_k, w_v, A_log, dt_bias,
                                  seq_len=seq_len, key_head_dim=key_head_dim, value_head_dim=value_head_dim)
    if key_head_dim != 128 or value_head_dim != 128 or w_q.shape[-1] != TAPS:
        raise ValueError("the NKI GDN prologue needs head dims 128 and conv width 4")
    if seq_len % 128 or query_TC.shape[0] % seq_len:
        raise ValueError(f"seq_len {seq_len} must be a multiple of 128 dividing T = {query_TC.shape[0]}")
    if any(x.dtype != torch.bfloat16 for x in (query_TC, key_TC, value_TC)):
        raise ValueError("the NKI GDN prologue needs bf16 q / k / v activations (bf16 TensorE operands)")

    def flat(w):
        return w.reshape(w.shape[0], w.shape[-1]).contiguous()

    return gdn_prologue_fwd(query_TC.contiguous(), key_TC.contiguous(), value_TC.contiguous(), a_TH.contiguous(),
                            b_TH.contiguous(), flat(w_q), flat(w_k), flat(w_v), A_log.float().contiguous(),
                            dt_bias.float().contiguous(), seq_len)
