"""Gemma layers of π0.5 (PaliGemma's Gemma 2B + the Gemma 300M action expert) as torchtitan ``Module``s.

Numerics follow openpi's PyTorch port (``openpi/models_pytorch/gemma_pytorch.py`` and its patched
``transformers`` Gemma, ``transformers_replace/models/gemma/modeling_gemma.py``), itself checked by
openpi against the JAX model (``openpi/models/gemma.py``):

* RMSNorm: ``x * rsqrt(mean(x^2) + 1e-6)`` in fp32, times ``(1 + weight)``. The action expert uses
  adaptive RMSNorm (adaRMS): a Linear of the time conditioning gives (scale, shift, gate),
  ``y = norm(x) * (1 + scale) + shift``, and the residual becomes ``x + y * gate``;
* MLP: GeGLU with tanh-approximated GELU; attention: multi-query (8 query heads, 1 KV head,
  head_dim 256), RoPE (theta 1e4, half-split rotation), scores scaled by ``head_dim ** -0.5``, fp32
  softmax, no soft-capping;
* mixture of transformers: per layer, both experts project their own tokens to q / k / v; one
  attention runs over the concatenated sequence ``[prefix (VLM); suffix (expert)]``; outputs are
  split back for each expert's o_proj / MLP (``Pi05Block``).

Shape suffixes: B = batch, L = tokens, H = heads, D = hidden.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from torchtitan.models.base.module import Module
from torchtitan.models.common import Linear


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def rope_cos_sin(position_ids: torch.Tensor, head_dim: int, theta: float, dtype: torch.dtype):
    """Gemma RoPE tables for ``position_ids`` [B, L] -> cos / sin [B, 1, L, head_dim] (fp32 math)."""
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=position_ids.device) / head_dim))
    freqs = position_ids.float()[..., None] * inv_freq
    emb = torch.cat([freqs, freqs], dim=-1)
    return emb.cos().to(dtype)[:, None], emb.sin().to(dtype)[:, None]


class GemmaRMSNorm(Module):
    """Gemma RMSNorm; with ``cond_dim`` the adaptive variant (``dense``: cond -> scale, shift, gate)."""

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        dim: int
        eps: float = 1e-6
        dense: Linear.Config | None = None
        """adaRMS modulation ``Linear(cond_dim, 3 * dim)`` (action expert); None = learned ``weight``."""

    def __init__(self, config: Config):
        super().__init__()
        self.eps = config.eps
        if config.dense is not None:
            self.dense = config.dense.build()
            self.weight = None
        else:
            self.dense = None
            self.weight = nn.Parameter(torch.empty(config.dim))

    def forward(self, x: torch.Tensor, cond: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor | None]:
        dtype = x.dtype
        xf = x.float()
        y = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + self.eps)
        if self.dense is None:
            return (y * (1.0 + self.weight.float())).to(dtype), None
        mod = self.dense(cond)
        if x.dim() == 3:
            mod = mod[:, None]
        scale, shift, gate = mod.chunk(3, dim=-1)
        return (y * (1 + scale.float()) + shift.float()).to(dtype), gate.to(dtype)


def gated_residual(x: torch.Tensor, y: torch.Tensor, gate: torch.Tensor | None) -> torch.Tensor:
    return x + y if gate is None else x + y * gate


class GemmaMLP(Module):
    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        gate_proj: Linear.Config
        up_proj: Linear.Config
        down_proj: Linear.Config

    def __init__(self, config: Config):
        super().__init__()
        self.gate_proj = config.gate_proj.build()
        self.up_proj = config.up_proj.build()
        self.down_proj = config.down_proj.build()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.gelu(self.gate_proj(x), approximate="tanh") * self.up_proj(x))


class GemmaAttention(Module):
    """Projections of one expert (the attention itself is joint, in ``Pi05Block``)."""

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        num_heads: int
        num_kv_heads: int
        head_dim: int
        q_proj: Linear.Config
        k_proj: Linear.Config
        v_proj: Linear.Config
        o_proj: Linear.Config

    def __init__(self, config: Config):
        super().__init__()
        self.nh, self.nkv, self.hd = config.num_heads, config.num_kv_heads, config.head_dim
        self.q_proj = config.q_proj.build()
        self.k_proj = config.k_proj.build()
        self.v_proj = config.v_proj.build()
        self.o_proj = config.o_proj.build()

    def qkv(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, l, _ = x.shape

        def heads(t: torch.Tensor, n: int) -> torch.Tensor:
            return t.view(b, l, n, self.hd).transpose(1, 2)

        return heads(self.q_proj(x), self.nh), heads(self.k_proj(x), self.nkv), heads(self.v_proj(x), self.nkv)


class GemmaLayer(Module):
    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        input_layernorm: GemmaRMSNorm.Config
        self_attn: GemmaAttention.Config
        post_attention_layernorm: GemmaRMSNorm.Config
        mlp: GemmaMLP.Config

    def __init__(self, config: Config):
        super().__init__()
        self.input_layernorm = config.input_layernorm.build()
        self.self_attn = config.self_attn.build()
        self.post_attention_layernorm = config.post_attention_layernorm.build()
        self.mlp = config.mlp.build()

    def pre_attention(self, x: torch.Tensor, cond: torch.Tensor | None):
        h, gate = self.input_layernorm(x, cond)
        return (*self.self_attn.qkv(h), gate)

    def post_attention(self, x: torch.Tensor, attn: torch.Tensor, gate, cond: torch.Tensor | None) -> torch.Tensor:
        """``attn`` [B, L, H * hd] -> layer output (o_proj, gated residual, norm, MLP, gated residual)."""
        x = gated_residual(x, self.self_attn.o_proj(attn.to(self.self_attn.o_proj.weight.dtype)), gate)
        h, gate2 = self.post_attention_layernorm(x, cond)
        return gated_residual(x, self.mlp(h), gate2)


def attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor, impl: str = "matmul") -> torch.Tensor:
    """q [B, H, Lq, hd], k / v [B, 1, Lk, hd] (multi-query), mask bool [B, 1, Lq, Lk] -> [B, Lq, H * hd].

    ``matmul`` follows Gemma's eager attention: additive -2.3819763e38 on masked keys, fp32 softmax
    (a query whose keys are all masked gets a uniform average; its output is never used).
    """
    b, h, lq, hd = q.shape
    if impl == "sdpa":
        out = F.scaled_dot_product_attention(q, k.expand(b, h, -1, hd), v.expand(b, h, -1, hd), attn_mask=mask)
    else:
        scores = (q @ k.transpose(-1, -2)) * (hd**-0.5)
        scores = scores.float() + torch.where(mask, 0.0, -2.3819763e38)
        out = torch.softmax(scores, dim=-1).to(q.dtype) @ v
    return out.transpose(1, 2).reshape(b, lq, h * hd)


class Pi05Block(Module):
    """Layer ``i`` of both experts: VLM (prefix tokens) + action expert (suffix tokens), joint attention."""

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        vlm: GemmaLayer.Config
        expert: GemmaLayer.Config
        attn_impl: str = "matmul"

    def __init__(self, config: Config):
        super().__init__()
        self.vlm = config.vlm.build()
        self.expert = config.expert.build()
        self.attn_impl = config.attn_impl

    def forward(self, prefix: torch.Tensor, suffix: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
                mask: torch.Tensor, cond: torch.Tensor, *, prefix_out: bool = True):
        """Training layer over ``[prefix; suffix]`` (cos / sin / mask cover the joint sequence).

        ``prefix_out=False`` skips the prefix's o_proj / MLP (the last layer: its prefix output is
        unused, as in the reference where it only feeds the discarded final norm).
        """
        qp, kp, vp, gp = self.vlm.pre_attention(prefix, None)
        qs, ks, vs, gs = self.expert.pre_attention(suffix, cond)
        q, k, v = (torch.cat([a, b.to(a.dtype)], dim=2) for a, b in ((qp, qs), (kp, ks), (vp, vs)))
        q = q * cos + rotate_half(q) * sin
        k = k * cos + rotate_half(k) * sin
        out = attention(q, k, v, mask, self.attn_impl)
        lp = prefix.shape[1]
        new_suffix = self.expert.post_attention(suffix, out[:, lp:], gs, cond)
        new_prefix = self.vlm.post_attention(prefix, out[:, :lp], gp, None) if prefix_out else prefix
        return new_prefix, new_suffix

    def prefix_kv(self, prefix: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, mask: torch.Tensor, *,
                  prefix_out: bool = True):
        """Inference: the prefix alone (it never attends to the suffix) -> (output, rotated k, v)."""
        q, k, v, g = self.vlm.pre_attention(prefix, None)
        q = q * cos + rotate_half(q) * sin
        k = k * cos + rotate_half(k) * sin
        out = attention(q, k, v, mask, self.attn_impl)
        new = self.vlm.post_attention(prefix, out, g, None) if prefix_out else prefix
        return new, k, v

    def suffix_step(self, suffix: torch.Tensor, k_prefix: torch.Tensor, v_prefix: torch.Tensor, cos: torch.Tensor,
                    sin: torch.Tensor, mask: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """Inference: the suffix attending to the cached prefix k / v and to itself."""
        q, k, v, g = self.expert.pre_attention(suffix, cond)
        q = q * cos + rotate_half(q) * sin
        k = k * cos + rotate_half(k) * sin
        k = torch.cat([k_prefix.to(k.dtype), k], dim=2)
        v = torch.cat([v_prefix.to(v.dtype), v], dim=2)
        return self.expert.post_attention(suffix, attention(q, k, v, mask, self.attn_impl), g, cond)
