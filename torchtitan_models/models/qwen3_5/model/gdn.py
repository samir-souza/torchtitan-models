"""Gated DeltaNet (GDN) without attn-gym: plain-PyTorch chunked gated delta rule, per fixed-length row.

torchtitan's Qwen3.5 runs GDN through attn-gym (Triton / cuDNN / CuTe). Here the two attn-gym seams are
replaced:

* ``ChunkGDNKernel`` (for ``GDNKernel``): L2-normalized q / k, scale ``K**-0.5``, the gated delta rule

      S_t = exp(g_t) S_{t-1} + beta_t k_t (v_t - exp(g_t) S_{t-1}^T k_t)^T,      o_t = S_t^T q_t

  in the chunked (WY) form. The in-chunk inverse ``(I - N)^{-1}`` of the strictly lower-triangular ``N`` is
  matmul-only (no sequential forward substitution): 2 x 2 block (Schur) recursion down to 16 x 16 blocks, each
  inverted by the Neumann product ``(I + N)(I + N^2)(I + N^4)(I + N^8)`` (nkilib's ``gdn_cte_schur`` /
  ``gdn_cte_neumann``). A single Neumann product over a 64-wide chunk loses fp32 accuracy on real inputs. Query / key heads are shared by
  ``value_heads / key_heads`` consecutive value heads (Hugging Face ``repeat_interleave``).
* ``RowInnerGDN`` (for ``InnerGDN``): the depthwise causal short convolution (SiLU) and the gate transforms,
  per row of ``seq_len`` tokens. The state starts at zero for every row: one document per row, the batch
  layout of ``models/qwen3_5/data`` (no packed documents inside a row).

Computation is in fp32 (as the reference kernels).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

import torch_remat as remat
from torchtitan.models.common.attention.gdn import GDN, GDNKernel, InnerGDN, local_head_split
from torchtitan.models.common.linear import maybe_gather_tp_input
from torchtitan.models.common.attention.linear_attention import LinearAttentionMetadata


def l2norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """FLA / Hugging Face ``l2norm``: ``x / sqrt(sum(x^2) + eps)``."""
    return x * torch.rsqrt(x.pow(2).sum(-1, keepdim=True) + eps)


def gated_delta_rule_recurrent(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, g: torch.Tensor,
                               beta: torch.Tensor) -> torch.Tensor:
    """Token-by-token reference. q, k: [B, S, H, K] (normalized, q scaled), v: [B, S, H, V], g, beta: [B, S, H]."""
    b, s, h, kd = k.shape
    state = q.new_zeros(b, h, kd, v.shape[-1])
    out = []
    for t in range(s):
        state = state * g[:, t].exp()[..., None, None]
        delta = (v[:, t] - (state * k[:, t, :, :, None]).sum(-2)) * beta[:, t, :, None]
        state = state + k[:, t, :, :, None] * delta[:, :, None, :]
        out.append((state * q[:, t, :, :, None]).sum(-2))
    return torch.stack(out, 1)


def _neumann_inverse(n: torch.Tensor) -> torch.Tensor:
    """``(I - N)^{-1}`` for strictly lower-triangular N [..., C, C] by repeated squaring (N is nilpotent)."""
    c = n.shape[-1]
    eye = torch.eye(c, dtype=n.dtype, device=n.device)
    result, power = eye + n, n
    for _ in range(max(0, math.ceil(math.log2(c)) - 1)):
        power = power @ power
        result = result @ (eye + power)
    return result


def _strict_lower_inverse(n: torch.Tensor, base: int = 16) -> torch.Tensor:
    """``(I - N)^{-1}`` for strictly lower-triangular N: 2 x 2 block (Schur) recursion down to ``base`` x ``base``
    Neumann blocks. Repeated squaring over a whole 64-wide chunk loses fp32 accuracy (cancellation in the
    powers); 16-wide blocks keep it at ~1e-7 relative.

        [[A, 0], [C, B]]^{-1} = [[A^{-1}, 0], [-B^{-1} C A^{-1}, B^{-1}]],   A = I - N_11, B = I - N_22, C = -N_21
    """
    c = n.shape[-1]
    if c <= base:
        return _neumann_inverse(n)
    h = c // 2
    a_inv = _strict_lower_inverse(n[..., :h, :h], base)
    b_inv = _strict_lower_inverse(n[..., h:, h:], base)
    low = b_inv @ n[..., h:, :h] @ a_inv
    top = torch.cat([a_inv, torch.zeros_like(n[..., :h, h:])], -1)
    return torch.cat([top, torch.cat([low, b_inv], -1)], -2)


def gated_delta_rule_chunked(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, g: torch.Tensor, beta: torch.Tensor,
                             chunk: int = 64) -> torch.Tensor:
    """Chunked gated delta rule, same contract as ``gated_delta_rule_recurrent`` (fp32 inside)."""
    dtype = v.dtype
    q, k, v, g, beta = (x.float().transpose(1, 2) for x in (q, k, v, g, beta))  # [B, H, S, ...]
    b, h, s, kd = k.shape
    vd = v.shape[-1]
    pad = (-s) % chunk
    if pad:
        q, k, v = (F.pad(x, (0, 0, 0, pad)) for x in (q, k, v))
        g, beta = (F.pad(x, (0, pad)) for x in (g, beta))
    n = (s + pad) // chunk
    q, k, v = (x.reshape(b, h, n, chunk, x.shape[-1]) for x in (q, k, v))
    g, beta = (x.reshape(b, h, n, chunk) for x in (g, beta))
    g = g.cumsum(-1)                                                     # in-chunk cumulative log-decay
    causal = torch.tril(torch.ones(chunk, chunk, dtype=torch.bool, device=q.device))
    decay = torch.where(causal, (g[..., :, None] - g[..., None, :]), -torch.inf).exp()   # exp(G_i - G_j), i >= j
    k_beta, v_beta = k * beta[..., None], v * beta[..., None]
    strict = torch.tril(torch.ones(chunk, chunk, dtype=torch.bool, device=q.device), -1)
    nmat = -(k_beta @ k.transpose(-1, -2) * decay).masked_fill(~strict, 0.0)
    t_inv = _strict_lower_inverse(nmat)                                  # (I + kβ kᵀ ∘ D)^{-1}
    u = t_inv @ v_beta                                                   # pseudo-values
    w = t_inv @ (k_beta * g.exp()[..., None])                            # decayed keys
    qk = (q @ k.transpose(-1, -2) * decay).masked_fill(~causal, 0.0)
    # Per-chunk views via unbind (backward: one stack). Indexing ``x[:, :, i]`` inside the loop makes the backward
    # materialize a full-size gradient per iteration (memory ~ chunks^2: 35 GB at 4096 tokens on Neuron).
    q_decay = q * g.exp()[..., None]
    k_decay = k * (g[..., -1:] - g).exp()[..., None]
    last_decay = g[..., -1].exp()[..., None, None]
    state = q.new_zeros(b, h, kd, vd)
    outs = []
    for u_i, w_i, qd_i, qk_i, kd_i, ld_i in zip(u.unbind(2), w.unbind(2), q_decay.unbind(2), qk.unbind(2),
                                                k_decay.unbind(2), last_decay.unbind(2)):
        v_new = u_i - w_i @ state
        outs.append(qd_i @ state + qk_i @ v_new)
        state = state * ld_i + kd_i.transpose(-1, -2) @ v_new
    out = torch.stack(outs, 2).reshape(b, h, n * chunk, vd)[:, :, :s]
    return out.transpose(1, 2).to(dtype)


class ChunkGDNKernel(GDNKernel):
    """``GDNKernel`` with the plain-PyTorch chunked rule; rows of ``seq_len`` tokens, zero initial state."""

    @dataclass(kw_only=True, slots=True)
    class Config(GDNKernel.Config):
        seq_len: int
        chunk_size: int = 64

    def __init__(self, config: Config):  # pyrefly: ignore [bad-override]
        torch.nn.Module.__init__(self)  # GDNKernel.__init__ only checks for attn-gym
        self.seq_len, self.chunk = config.seq_len, config.chunk_size

    def forward(self, xq_THK: torch.Tensor, xk_THK: torch.Tensor, xv_THV: torch.Tensor, g_TH: torch.Tensor,
                beta_TH: torch.Tensor, *, cu_seqlens: torch.Tensor | None = None) -> torch.Tensor:
        del cu_seqlens
        t, s = xq_THK.shape[0], self.seq_len
        rep = xv_THV.shape[1] // xq_THK.shape[1]

        def rows(x: torch.Tensor) -> torch.Tensor:
            return x.reshape(t // s, s, *x.shape[1:])

        q = l2norm(xq_THK.float()) * xq_THK.shape[-1] ** -0.5
        k = l2norm(xk_THK.float())
        if rep > 1:
            q, k = (x.repeat_interleave(rep, dim=1) for x in (q, k))
        out = gated_delta_rule_chunked(rows(q), rows(k), rows(xv_THV), rows(g_TH), rows(beta_TH.float()), self.chunk)
        return out.reshape(t, *out.shape[2:]).to(xv_THV.dtype)


class RowInnerGDN(InnerGDN):
    """``InnerGDN`` on rows of ``seq_len`` tokens: per-row causal short convolution, no attn-gym."""

    @dataclass(kw_only=True, slots=True)
    class Config(InnerGDN.Config):
        seq_len: int

        def build_attention_metadata(self, positions, *, padding_mask=None, max_num_documents=None,
                                     max_context_length=None) -> LinearAttentionMetadata | None:
            return None  # rows, not packed documents

    def __init__(self, config: Config):  # pyrefly: ignore [bad-override]
        torch.nn.Module.__init__(self)  # InnerGDN.__init__ only checks for attn-gym before building the kernel
        self.kernel = config.kernel.build()
        self.seq_len = config.seq_len
        self.fused_epilogue = False  # set by RowGDN: on the NKI path, return the core output head-major

    def short_convolution(self, x_TC: torch.Tensor, weight_C1W: torch.Tensor, initial_state=None, *,
                          cu_seqlens=None, routing=None) -> torch.Tensor:
        del initial_state, cu_seqlens, routing
        # Depthwise causal conv as W shifted multiply-adds along time in the [rows, channels, time] layout (fp32 accumulation), the
        # same as ``F.silu(F.conv1d(F.pad(x, [W - 1, 0]), w, groups=C))`` per row. neuronx-cc lowers the grouped
        # conv1d through a [B, C, S] layout at ~20x the elementwise cost: at 4 rows it was the largest VectorE item of
        # the GDN half (62 of 108 ms forward, 69 of 213 ms backward, plus GpSimd and spills).
        t, c = x_TC.shape
        return self._short_convolution_BCS(x_TC, weight_C1W).transpose(1, 2).reshape(t, c)

    def _short_convolution_BCS(self, x_TC: torch.Tensor, weight_C1W: torch.Tensor) -> torch.Tensor:
        """``short_convolution`` with its output left in the ``[rows, channels, time]`` layout it is computed in."""
        t, c = x_TC.shape
        w = weight_C1W.shape[-1]
        x_BCS = F.pad(x_TC.reshape(t // self.seq_len, self.seq_len, c).transpose(1, 2), [w - 1, 0])
        w_CW = weight_C1W.reshape(c, w).float()
        y = x_BCS[..., 0:self.seq_len].float() * w_CW[:, 0:1]
        for k in range(1, w):
            y = y + x_BCS[..., k:k + self.seq_len].float() * w_CW[:, k:k + 1]
        return F.silu(y.to(x_TC.dtype))

    def run_stages(self, query_TC, key_TC, value_TC, a_TH, b_TH, conv_q_weight_C1W, conv_k_weight_C1W,
                   conv_v_weight_C1W, A_log_H, dt_bias_H, *, cu_seqlens, key_head_dim, value_head_dim, routing):
        """torchtitan's stages; with the NKI kernel on Neuron the fused NKI prologue (``kernels.nki_gdn_prologue``:
        short convolution + silu, l2norm(q, k), decay / beta gates, head-major outputs, forward + backward) feeds the
        GDN core op. Off Neuron (CPU tests) the same math runs in PyTorch, head-major."""
        from ..kernels.gdn_nki import NkiGDNKernel

        if not isinstance(self.kernel, NkiGDNKernel) and query_TC.device.type == "neuron":
            raise RuntimeError(
                "The plain-PyTorch GDN (gdn_kernel='pytorch') is a CPU reference only: compiled for Neuron it fails "
                "in neuronx-cc 2.28 (NCC_INAS001) or, with the short convolution as F.conv1d, compiles to wrong "
                "gradients (docs/STATUS.md). Use gdn_kernel='nki' (QWEN35_GDN_KERNEL=nki) on Neuron.")
        if not isinstance(self.kernel, NkiGDNKernel) or cu_seqlens is not None or routing is not None:
            return super().run_stages(query_TC, key_TC, value_TC, a_TH, b_TH, conv_q_weight_C1W, conv_k_weight_C1W,
                                      conv_v_weight_C1W, A_log_H, dt_bias_H, cu_seqlens=cu_seqlens,
                                      key_head_dim=key_head_dim, value_head_dim=value_head_dim, routing=routing)
        t, s = query_TC.shape[0], self.seq_len
        b = t // s
        if query_TC.device.type == "neuron":
            # fused NKI prologue (conv + silu, l2norm, gates, head-major out) straight into the GDN core op
            from ..kernels.gdn_nki import gdn_cte_fwd
            from ..kernels.nki_gdn_prologue import gdn_prologue

            q, k, v, g, beta = gdn_prologue(query_TC, key_TC, value_TC, a_TH, b_TH, conv_q_weight_C1W,
                                            conv_k_weight_C1W, conv_v_weight_C1W, A_log_H, dt_bias_H, seq_len=s,
                                            key_head_dim=key_head_dim, value_head_dim=value_head_dim)
            out = gdn_cte_fwd(q, k, v, g, beta, self.kernel.mask_pack, self.kernel.bwd_mask_pack, key_head_dim ** -0.5)
            if self.fused_epilogue:  # RowGDN applies the fused gated-norm epilogue to the head-major output
                return out
            return out.transpose(1, 2).reshape(t, *out.shape[1::2])

        def heads(x_TC, w, d):  # [B, C, S] -> [B, H, S, D]
            return self._short_convolution_BCS(x_TC, w).reshape(b, -1, d, s).transpose(2, 3)

        def per_head(x_TH):  # [T, H] -> [B, H, S]
            return x_TH.reshape(b, s, -1).transpose(1, 2)

        g_TH = -torch.exp(A_log_H.float()) * F.softplus(a_TH.float() + dt_bias_H)
        out = self.kernel.forward_head_major(heads(query_TC, conv_q_weight_C1W, key_head_dim),
                                             heads(key_TC, conv_k_weight_C1W, key_head_dim),
                                             heads(value_TC, conv_v_weight_C1W, value_head_dim),
                                             per_head(g_TH), per_head(torch.sigmoid(b_TH)))
        return out.transpose(1, 2).reshape(t, *out.shape[1::2])



class RowGDN(GDN):
    """torchtitan's ``GDN`` layer whose gated RMSNorm runs as the fused NKI epilogue (``kernels.nki_gdn_epilogue``)
    when the inner attention takes the NKI path on Neuron: the GDN core output stays head-major
    ``[B, Hv, S, V]`` and the epilogue writes the token-major ``out_proj`` input (rms-norm over V, weight,
    silu(z), in one forward and one backward kernel). Elsewhere it is torchtitan's forward unchanged.
    Same parameters and state-dict keys as ``GDN``."""

    @dataclass(kw_only=True, slots=True)
    class Config(GDN.Config):
        fused_epilogue: bool = True

    def __init__(self, config: Config):
        super().__init__(config)
        from torchtitan.models.common.activation import SiLU

        fused = config.fused_epilogue and isinstance(self.inner_attention, RowInnerGDN)
        if fused and not isinstance(self.norm.activation_fn, SiLU):
            raise ValueError("the fused GDN epilogue implements a SiLU gate")
        if fused:
            self.inner_attention.fused_epilogue = True

    def forward(self, x_TD: torch.Tensor, attention_metadata: LinearAttentionMetadata | None = None) -> torch.Tensor:
        x_TD = maybe_gather_tp_input(self, x_TD)
        num_tokens = x_TD.shape[0]
        query_TC = self.in_proj_q(x_TD)
        key_TC = self.in_proj_k(x_TD)
        value_TC = self.in_proj_v(x_TD)
        gate_TC = self.in_proj_z(x_TD)
        a_TH = self.in_proj_a(x_TD)
        b_TH = self.in_proj_b(x_TD)
        output = remat.region(
            self.inner_attention,
            self.remat_region_name("inner_attention"),
            recompute=self.remat_should_recompute("inner_attention"),
        )(query_TC, key_TC, value_TC, a_TH, b_TH, self.conv_q.weight, self.conv_k.weight, self.conv_v.weight,
          self.A_log, self.dt_bias, key_head_dim=self.key_head_dim, value_head_dim=self.value_head_dim,
          attention_metadata=attention_metadata)
        if output.dim() == 4:  # head-major core output (fused epilogue path)
            from ..kernels.nki_gdn_epilogue import gdn_epilogue

            remat.recompute_needs_tensor(output, gate_TC)
            return self.out_proj(gdn_epilogue(output, gate_TC, self.norm.weight, eps=self.norm.eps))
        gate_THV = local_head_split(gate_TC, self.value_head_dim, cp_shard_dim=0)
        remat.recompute_needs_tensor(output, gate_THV)
        output = self.norm(output, gate_THV)
        return self.out_proj(output.reshape(num_tokens, -1))
