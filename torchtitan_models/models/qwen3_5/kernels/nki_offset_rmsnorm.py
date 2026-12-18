# Created by Neuron Agentic Development (NAD)
"""OffsetRMSNorm (forward + backward) as NKI kernels: y = x * rsqrt(mean(x^2) + eps) * (1 + w), fp32 math.

For the decoder layers' pre-norms (``attention_norm`` / ``ffn_norm``, x [T, C], C = 2048 on Qwen3.5-35B-A3B), the
same source lines (torchtitan ``qwen3_5/model.py`` 94-96) as the q / k norms. Token-major: a work unit is
``block_j`` tokens per partition (token t0 + p * block_j + j on partition p: one DMA run of block_j * C elements per
partition), so per-token statistics are per-partition scalars:

    forward   ss = sum x^2 (ScalarE square, accumulated per token), r = rsqrt(ss / C + eps),
              n = r x (ScalarE, per-partition scale), y = n * (1 + w) (VectorE, (1 + w) broadcast over partitions)
    backward  a = dy (1 + w); m = sum_c a n; dx = r (a - n m / C) (VectorE + ScalarE)
              dw = sum_tok dy n (TensorE ones-matmuls accumulated in PSUM over the program's tokens)

Numerics: fp32 math; bf16 roundings only of x^2 (ScalarE accumulation operand) and of dy n (dw matmul operand).
Relative L2 vs fp32 at [16384, 2048] bf16: y 1.7e-3, dx 1.7e-3, dw 1.7e-3 (= the bf16 rounding of the result).
Measured (trn2, LNC=2, [16384, 2048] bf16, device profile): forward 0.34 ms, backward 0.73 ms.

Torch entry point: ``offset_rmsnorm(x, weight, eps)`` (custom ops ``qwen35::offset_rmsnorm_fwd`` / ``_bwd`` with
autograd; PyTorch reference off Neuron). ``patch_offset_rmsnorm(module)`` swaps it into an ``OffsetRMSNorm``
instance. Restrictions: C a multiple of 512, T a multiple of 128 (units at the end may hold fewer tokens per
partition), bf16 / fp32 activations.
"""

from __future__ import annotations

import functools
import types

import nki
import nki.isa as nisa
import nki.language as nl
import torch
from nkilib.core.utils.kernel_assert import kernel_assert
from nkilib.core.utils.kernel_helpers import div_ceil

P = 128
F32 = nl.float32
BF16 = nl.bfloat16
NB = 512  # PSUM bank width (fp32) for the dw accumulation
DW_ROWS = 2
LD = {"dge_mode": nisa.dge_mode.hwdge, "engine": nisa.engine.sync}
ST = {"dge_mode": nisa.dge_mode.swdge}


def reference_offset_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """torchtitan ``OffsetRMSNorm.forward`` (fp32 math, output in the input dtype)."""
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * (1.0 + weight.float())).to(x.dtype)


def _units(n_tok, block_j):
    """This program's (t0, nj) units: nj tokens per partition, 128 * nj tokens."""
    units, t0 = [], 0
    while t0 < n_tok:
        nj = min(block_j, (n_tok - t0) // P)
        units.append((t0, nj))
        t0 += nj * P
    n_programs = nl.num_programs(axes=0)
    program = nl.program_id(axis=0)
    per = div_ceil(len(units), n_programs)
    return units[program * per:(program + 1) * per]


def _view(t_hbm, t0, nj):
    c = t_hbm.shape[1]
    return t_hbm.ap(pattern=[[nj * c, P], [c, nj], [1, c]], offset=t0 * c)


def _w1_tile(w_hbm, c):
    """(1 + w) on every partition [128, C] fp32 (one 1-partition load, TensorE broadcast with a ones row)."""
    w_raw = nl.ndarray((1, c), dtype=w_hbm.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=w_raw, src=w_hbm.ap(pattern=[[c, 1], [1, c]], offset=0), **LD)
    w_f = nl.ndarray((1, c), dtype=F32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=w_f, data=w_raw, op0=nl.add, operand0=1.0, engine=nisa.engine.vector)
    ones = nl.ndarray((1, P), dtype=F32, buffer=nl.sbuf)
    nisa.memset(dst=ones, value=1.0)
    w1 = nl.ndarray((P, c), dtype=F32, buffer=nl.sbuf)
    for c0 in range(0, c, NB):
        ps = nl.ndarray((P, NB), dtype=F32, buffer=nl.psum)
        nisa.nc_matmul(dst=ps, stationary=ones, moving=w_f[:, c0:c0 + NB], accumulate=False)
        nisa.tensor_copy(dst=w1[:, c0:c0 + NB], src=ps, engine=nisa.engine.vector)
    return w1


def _stats(x_t, nj, c, eps):
    """r [128, nj] fp32 = rsqrt(sum_c x^2 / C + eps) per token."""
    ss = nl.ndarray((P, nj), dtype=F32, buffer=nl.sbuf)
    for j in range(nj):
        sq = nl.ndarray((P, c), dtype=BF16, buffer=nl.sbuf)
        nisa.activation_reduce(dst=sq, op=nl.square, data=x_t[:, j, :], reduce_op=nl.add, reduce_res=ss[:, j:j + 1])
    r = nl.ndarray((P, nj), dtype=F32, buffer=nl.sbuf)
    nisa.activation(dst=r, op=nl.rsqrt, data=ss, scale=1.0 / c, bias=eps)
    return r


@nki.jit
def offset_rmsnorm_fwd_kernel(x, weight, eps, block_j=4):
    n_tok, c = x.shape
    kernel_assert(c % NB == 0 and n_tok % P == 0, "C must be a multiple of 512 and T of 128")
    y = nl.ndarray(x.shape, dtype=x.dtype, buffer=nl.shared_hbm)
    w1 = _w1_tile(weight, c)
    for t0, nj in _units(n_tok, block_j):
        x_t = nl.ndarray((P, nj, c), dtype=x.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=x_t, src=_view(x, t0, nj), **LD)
        r = _stats(x_t, nj, c, eps)
        y_t = nl.ndarray((P, nj, c), dtype=x.dtype, buffer=nl.sbuf)
        for j in range(nj):
            n = nl.ndarray((P, c), dtype=F32, buffer=nl.sbuf)
            nisa.activation(dst=n, op=nl.copy, data=x_t[:, j, :], scale=r[:, j:j + 1])
            nisa.tensor_tensor(dst=y_t[:, j, :], data1=n, data2=w1, op=nl.multiply, engine=nisa.engine.vector)
        nisa.dma_copy(dst=_view(y, t0, nj), src=y_t, **ST)
    return y


@nki.jit
def offset_rmsnorm_bwd_kernel(x, weight, dy, eps, block_j=4):
    """Returns dx [T, C] (dtype of x) and dw [2, C] fp32 per-program partial weight gradients (sum over axis 0)."""
    n_tok, c = x.shape
    kernel_assert(c % NB == 0 and n_tok % P == 0, "C must be a multiple of 512 and T of 128")
    n_programs = nl.num_programs(axes=0)
    program = nl.program_id(axis=0)
    kernel_assert(n_programs <= DW_ROWS, f"at most {DW_ROWS} programs")
    dx = nl.ndarray(x.shape, dtype=x.dtype, buffer=nl.shared_hbm)
    dw = nl.ndarray((DW_ROWS, c), dtype=F32, buffer=nl.shared_hbm)
    w1 = _w1_tile(weight, c)
    ones = nl.ndarray((P, 1), dtype=BF16, buffer=nl.sbuf)
    nisa.memset(dst=ones, value=1.0)
    nbanks = c // NB
    dw_ps = [nl.ndarray((1, NB), dtype=F32, buffer=nl.psum) for _ in range(nbanks)]
    first = True
    for t0, nj in _units(n_tok, block_j):
        x_t = nl.ndarray((P, nj, c), dtype=x.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=x_t, src=_view(x, t0, nj), **LD)
        dy_t = nl.ndarray((P, nj, c), dtype=dy.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=dy_t, src=_view(dy, t0, nj), **LD)
        r = _stats(x_t, nj, c, eps)
        m = nl.ndarray((P, nj), dtype=F32, buffer=nl.sbuf)
        dx_t = nl.ndarray((P, nj, c), dtype=x.dtype, buffer=nl.sbuf)
        for j in range(nj):
            n = nl.ndarray((P, c), dtype=F32, buffer=nl.sbuf)
            nisa.activation(dst=n, op=nl.copy, data=x_t[:, j, :], scale=r[:, j:j + 1])
            a = nl.ndarray((P, c), dtype=F32, buffer=nl.sbuf)  # dy (1 + w)
            nisa.tensor_tensor(dst=a, data1=dy_t[:, j, :], data2=w1, op=nl.multiply, engine=nisa.engine.vector)
            junk = nl.ndarray((P, c), dtype=BF16, buffer=nl.sbuf)
            nisa.scalar_tensor_tensor(dst=junk, data=a, op0=nl.multiply, operand0=1.0, op1=nl.multiply, operand1=n,
                                      reduce_res=m[:, j:j + 1])
            mc = nl.ndarray((P, 1), dtype=F32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=mc, data=m[:, j:j + 1], op0=nl.multiply, operand0=1.0 / c,
                               engine=nisa.engine.vector)
            u = nl.ndarray((P, c), dtype=F32, buffer=nl.sbuf)  # a - n m / C
            nisa.scalar_tensor_tensor(dst=u, data=n, op0=nl.multiply, operand0=mc, op1=nl.subtract, operand1=a,
                                      reverse1=True)
            nisa.activation(dst=dx_t[:, j, :], op=nl.copy, data=u, scale=r[:, j:j + 1])
            pr = nl.ndarray((P, c), dtype=BF16, buffer=nl.sbuf)  # dy n -> dw (sum over tokens = partitions)
            nisa.tensor_tensor(dst=pr, data1=dy_t[:, j, :], data2=n, op=nl.multiply, engine=nisa.engine.vector)
            for bk in range(nbanks):
                nisa.nc_matmul(dst=dw_ps[bk], stationary=ones, moving=pr[:, bk * NB:(bk + 1) * NB],
                               accumulate=not first)
            first = False
        nisa.dma_copy(dst=_view(dx, t0, nj), src=dx_t, **ST)
    dw_t = nl.ndarray((1, c), dtype=F32, buffer=nl.sbuf)
    for bk in range(nbanks):
        if first:  # no units for this program
            nisa.memset(dst=dw_t[:, bk * NB:(bk + 1) * NB], value=0.0)
        else:
            nisa.tensor_copy(dst=dw_t[:, bk * NB:(bk + 1) * NB], src=dw_ps[bk], engine=nisa.engine.vector)
    nisa.dma_copy(dst=dw.ap(pattern=[[c, 1], [1, c]], offset=program * c), src=dw_t)
    for unused in range(n_programs, DW_ROWS):
        if program == 0:
            zeros = nl.ndarray((1, c), dtype=F32, buffer=nl.sbuf)
            nisa.memset(dst=zeros, value=0.0)
            nisa.dma_copy(dst=dw.ap(pattern=[[c, 1], [1, c]], offset=unused * c), src=zeros)
    return dx, dw


@functools.cache
def _kernels():
    from torch_neuronx.nki_hop import wrap_nki
    from torch_neuronx.utils import get_logical_neuron_cores

    return (wrap_nki(offset_rmsnorm_fwd_kernel), wrap_nki(offset_rmsnorm_bwd_kernel),
            (int(get_logical_neuron_cores()),))


def _fwd_impl(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    if x.device.type != "neuron":
        with torch.no_grad():
            return reference_offset_rmsnorm(x, weight, eps)
    fwd, _, grid = _kernels()
    return fwd[grid](x, weight, eps=eps)


def _fwd_fake(x, weight, eps):
    return torch.empty_like(x)


def _bwd_impl(x: torch.Tensor, weight: torch.Tensor, dy: torch.Tensor,
              eps: float) -> tuple[torch.Tensor, torch.Tensor]:
    if x.device.type != "neuron":
        raise NotImplementedError("qwen35::offset_rmsnorm_bwd runs on Neuron")
    _, bwd, grid = _kernels()
    return tuple(bwd[grid](x, weight, dy, eps=eps))


def _bwd_fake(x, weight, dy, eps):
    return torch.empty_like(x), x.new_empty((DW_ROWS, x.shape[1]), dtype=torch.float32)


def _register(name, impl, fake):
    try:
        from torch_neuronx.nki_hop import nki_op
    except ImportError:
        op = torch.library.custom_op(name, mutates_args=())(impl)
        op.register_fake(fake)
        return op
    return nki_op(name, impl, mutates_args={}, fake_fn=fake)


offset_rmsnorm_fwd = _register("qwen35::offset_rmsnorm_fwd", _fwd_impl, _fwd_fake)
offset_rmsnorm_bwd = _register("qwen35::offset_rmsnorm_bwd", _bwd_impl, _bwd_fake)


def _setup(ctx, inputs, output):
    x, weight, eps = inputs
    ctx.save_for_backward(x, weight)
    ctx.eps = eps


def _backward(ctx, dy):
    x, weight = ctx.saved_tensors
    dx, dw = offset_rmsnorm_bwd(x, weight, dy.contiguous(), ctx.eps)
    return dx, dw.sum(0).to(weight.dtype), None


offset_rmsnorm_fwd.register_autograd(_backward, setup_context=_setup)


def offset_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """OffsetRMSNorm over the last dim; NKI kernels on Neuron (any leading shape), the reference elsewhere."""
    if x.device.type != "neuron":
        return reference_offset_rmsnorm(x, weight, eps)
    shape = x.shape
    return offset_rmsnorm_fwd(x.reshape(-1, shape[-1]).contiguous(), weight.contiguous(), float(eps)).view(shape)


def patch_offset_rmsnorm(module) -> None:
    """Run an ``OffsetRMSNorm`` instance through ``offset_rmsnorm`` (instance-level ``forward`` override)."""
    module.forward = types.MethodType(lambda self, x: offset_rmsnorm(x, self.weight, self.eps), module)
