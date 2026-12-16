"""GDN core on Neuron through the chunked gated-delta-rule forward kernel ``kernels.nki_gdn_fwd.gdn_fwd`` (derived
from nkilib's ``gdn_cte`` Schur variant, same contract and bf16 rounding points, 1.9x faster at the Qwen3.5 shape).

``gdn_cte_fwd`` is a torch custom operator around it:
- 128-token chunks, bf16 matmul operands, fp32 recurrent state, native GQA (value head ``h`` reads key head
  ``h // (Hv / Hk)``, as ``repeat_interleave``), query scale applied on device, zero initial state;
- q and k must arrive L2-normalized.

Its autograd backward is the NKI kernel ``nki_gdn_bwd.gdn_bwd`` on Neuron (the explicit chunked backward of
``gdn_bwd.gdn_backward`` on device), and the VJP of ``reference_fwd`` (a PyTorch function with the same contract,
head-major ``[B, H, S, D]`` layouts) elsewhere.

``NkiGDNKernel`` is the ``GDNKernel`` seam: on Neuron tensors it runs the operator; on other devices (CPU tests) it
falls back to ``ChunkGDNKernel``'s PyTorch rule.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass

import torch

from torchtitan_models.models.qwen3_5.model.gdn import ChunkGDNKernel, gated_delta_rule_chunked, l2norm


@functools.cache
def _nki():
    """(wrapped kernel, launch grid, mask-pack builder); imported lazily so CPU-only use needs no Neuron stack."""
    from torch_neuronx.nki_hop import wrap_nki
    from torch_neuronx.utils import get_logical_neuron_cores

    from torchtitan_models.models.qwen3_5.kernels.nki_gdn_fwd import build_mask_pack, gdn_fwd

    return wrap_nki(gdn_fwd), (int(get_logical_neuron_cores()),), build_mask_pack


def mask_pack() -> torch.Tensor:
    """The constant fp32 mask planes the forward kernel (``kernels.nki_gdn_fwd``) reads (built on the host)."""
    from torchtitan_models.models.qwen3_5.kernels.nki_gdn_fwd import build_mask_pack

    return torch.from_numpy(build_mask_pack())


def bwd_mask_pack() -> torch.Tensor:
    """The constant fp32 mask planes the backward kernel reads (nkilib's planes + the backward's own)."""
    from torchtitan_models.models.qwen3_5.kernels.nki_gdn_bwd import build_bwd_mask_pack

    return torch.from_numpy(build_bwd_mask_pack())


def reference_fwd(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, g: torch.Tensor, beta: torch.Tensor,
                  scale: float) -> torch.Tensor:
    """PyTorch ``gdn_cte``: q, k ``[B, Hk, S, D]`` (L2-normalized), v ``[B, Hv, S, D]``, g / beta ``[B, Hv, S]``."""
    rep = v.shape[1] // q.shape[1]
    qs = (q.float() * scale).repeat_interleave(rep, 1).transpose(1, 2)
    ks = k.float().repeat_interleave(rep, 1).transpose(1, 2)
    out = gated_delta_rule_chunked(qs, ks, v.float().transpose(1, 2), g.float().transpose(1, 2),
                                   beta.float().transpose(1, 2))
    return out.transpose(1, 2).to(v.dtype)


def _gdn_cte_fwd(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, g: torch.Tensor, beta: torch.Tensor,
                 mask: torch.Tensor, bwd_mask: torch.Tensor, scale: float) -> torch.Tensor:
    kernel, grid, _ = _nki()
    out, _ = kernel[grid](q, k, v, g, beta, scale=scale, mask_pack=mask)
    return out


def _gdn_cte_fwd_fake(q, k, v, g, beta, mask, bwd_mask, scale):
    return torch.empty_like(v)


def _register():
    """Register the operator: torch-neuronx's ``nki_op`` (lowered into compiled graphs) when available, else a
    plain custom op whose implementation only runs on Neuron."""
    try:
        from torch_neuronx.nki_hop import nki_op
    except ImportError:
        op = torch.library.custom_op("qwen35::gdn_cte_fwd", mutates_args=())(_gdn_cte_fwd)
        op.register_fake(_gdn_cte_fwd_fake)
        return op
    return nki_op("qwen35::gdn_cte_fwd", _gdn_cte_fwd, mutates_args={}, fake_fn=_gdn_cte_fwd_fake)


gdn_cte_fwd = _register()


def _setup_context(ctx, inputs, output):
    q, k, v, g, beta, mask, bwd_mask, scale = inputs
    ctx.save_for_backward(q, k, v, g, beta, bwd_mask)
    ctx.scale = scale


def _backward(ctx, grad_out):
    q, k, v, g, beta, bwd_mask = ctx.saved_tensors
    if q.device.type == "neuron":  # the NKI backward kernel (nki_gdn_bwd.gdn_bwd)
        from torchtitan_models.models.qwen3_5.kernels.nki_gdn_bwd import gdn_backward_nki

        grads = gdn_backward_nki(q, k, v, g, beta, grad_out, ctx.scale, mask_pack=bwd_mask)
    else:  # VJP of the PyTorch reference
        _, vjp = torch.func.vjp(lambda *x: reference_fwd(*x, ctx.scale), q, k, v, g, beta)
        grads = vjp(grad_out)
    dq, dk, dv, dg, dbeta = (d.to(x.dtype) for d, x in zip(grads, (q, k, v, g, beta)))
    return dq, dk, dv, dg, dbeta, None, None, None


gdn_cte_fwd.register_autograd(_backward, setup_context=_setup_context)


class NkiGDNKernel(ChunkGDNKernel):
    """``GDNKernel`` running nkilib's ``gdn_cte`` on Neuron; rows of ``seq_len`` tokens, zero initial state."""

    @dataclass(kw_only=True, slots=True)
    class Config(ChunkGDNKernel.Config):
        pass

    def __init__(self, config: Config):  # pyrefly: ignore [bad-override]
        super().__init__(config)
        self.register_buffer("mask_pack", mask_pack(), persistent=False)
        self.register_buffer("bwd_mask_pack", bwd_mask_pack(), persistent=False)

    def _init_self_buffers(self, *, buffer_device: torch.device | None = None) -> None:
        device = buffer_device if buffer_device is not None else self.mask_pack.device
        self.mask_pack, self.bwd_mask_pack = mask_pack().to(device), bwd_mask_pack().to(device)

    def _apply(self, fn, recurse=True):
        # The kernel needs the fp32 planes exactly (-1e9 does not survive bf16): a model-wide dtype cast must not
        # touch them, so rebuild them from the host constant on whatever device the cast left them.
        super()._apply(fn, recurse)
        if self.mask_pack.dtype != torch.float32 and self.mask_pack.device.type != "meta":
            self.mask_pack = mask_pack().to(self.mask_pack.device)
        if self.bwd_mask_pack.dtype != torch.float32 and self.bwd_mask_pack.device.type != "meta":
            self.bwd_mask_pack = bwd_mask_pack().to(self.bwd_mask_pack.device)
        return self

    def forward_head_major(self, q_BHSK: torch.Tensor, k_BHSK: torch.Tensor, v_BHSV: torch.Tensor,
                           g_BHS: torch.Tensor, beta_BHS: torch.Tensor) -> torch.Tensor:
        """The GDN core on head-major inputs (un-normalized q / k), output ``[B, Hv, S, Dv]``: lets the caller hand
        over the short convolution's ``[B, C, S]`` output without a round trip through ``[T, C]``."""
        if q_BHSK.device.type != "neuron":  # chunked rule on token-major tensors
            b, _, s, _ = q_BHSK.shape
            tok = lambda x: x.transpose(1, 2).reshape(b * s, *x.shape[1:2], *x.shape[3:])  # noqa: E731
            out = super().forward(tok(q_BHSK), tok(k_BHSK), tok(v_BHSV), tok(g_BHS), tok(beta_BHS))
            return out.reshape(b, s, *out.shape[1:]).transpose(1, 2)
        dtype = v_BHSV.dtype
        q = l2norm(q_BHSK.float()).to(dtype).contiguous()
        k = l2norm(k_BHSK.float()).to(dtype).contiguous()
        return gdn_cte_fwd(q, k, v_BHSV.contiguous(), g_BHS.float().contiguous(), beta_BHS.float().contiguous(),
                           self.mask_pack, self.bwd_mask_pack, q_BHSK.shape[-1] ** -0.5)

    def forward(self, xq_THK: torch.Tensor, xk_THK: torch.Tensor, xv_THV: torch.Tensor, g_TH: torch.Tensor,
                beta_TH: torch.Tensor, *, cu_seqlens: torch.Tensor | None = None) -> torch.Tensor:
        if xq_THK.device.type != "neuron":
            return super().forward(xq_THK, xk_THK, xv_THV, g_TH, beta_TH, cu_seqlens=cu_seqlens)
        del cu_seqlens
        t, s = xq_THK.shape[0], self.seq_len
        dtype = xv_THV.dtype

        def head_major(x: torch.Tensor, dt: torch.dtype) -> torch.Tensor:  # [T, H, ...] -> [B, H, S, ...]
            x = x.reshape(t // s, s, *x.shape[1:]).transpose(1, 2)
            return x.to(dt).contiguous()

        q = head_major(l2norm(xq_THK.float()), dtype)
        k = head_major(l2norm(xk_THK.float()), dtype)
        out = gdn_cte_fwd(q, k, head_major(xv_THV, dtype), head_major(g_TH, torch.float32),
                          head_major(beta_TH, torch.float32), self.mask_pack, self.bwd_mask_pack,
                          xq_THK.shape[-1] ** -0.5)
        return out.transpose(1, 2).reshape(t, *out.shape[1::2])
