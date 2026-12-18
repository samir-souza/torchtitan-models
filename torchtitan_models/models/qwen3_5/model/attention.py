"""Qwen3.5 full attention with its elementwise work fused into NKI kernels on Neuron.

* ``RowQwen35Attention`` (for torchtitan's ``Qwen35Attention``): on Neuron, the q / k OffsetRMSNorm, partial RoPE,
  nkilib's flash attention and the sigmoid output gate run as one fused op (``kernels.nki_attn_fused``, forward and
  backward) between the projections and ``wo``; it is the module's ``inner_attention`` remat region. Elsewhere
  torchtitan's forward, unchanged. Needs the per-row ``CausalSDPA`` inner attention (causal rows of ``seq_len``
  tokens, no packed documents).
* ``NkiOffsetRMSNorm`` (for ``OffsetRMSNorm``): the decoder layer's pre-norms through ``kernels.nki_offset_rmsnorm``
  on Neuron. Used on the full-attention layers only, together with the fused attention (measured there; alone, with
  the stock attention, it is slower).

Same parameters and state-dict keys as torchtitan's modules.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torchtitan.models.qwen3_5.model import OffsetRMSNorm, Qwen35Attention


class RowQwen35Attention(Qwen35Attention):
    @dataclass(kw_only=True, slots=True)
    class Config(Qwen35Attention.Config):
        pass

    def __init__(self, config: Config):
        super().__init__(config)
        if self.q_norm.eps != self.k_norm.eps:
            raise ValueError("the fused attention prologue uses one epsilon for q_norm and k_norm")

    def forward(self, x_TD: torch.Tensor, attention_metadata=None, positions: torch.Tensor | None = None):
        if x_TD.device.type == "neuron":
            from ..kernels.nki_attn_fused import fused_attention_forward

            return fused_attention_forward(self, x_TD, attention_metadata, positions)
        return super().forward(x_TD, attention_metadata, positions)


class NkiOffsetRMSNorm(OffsetRMSNorm):
    @dataclass(kw_only=True, slots=True)
    class Config(OffsetRMSNorm.Config):
        pass

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        if input.device.type == "neuron":
            from ..kernels.nki_offset_rmsnorm import offset_rmsnorm

            return offset_rmsnorm(input, self.weight, self.eps)
        return super().forward(input)
