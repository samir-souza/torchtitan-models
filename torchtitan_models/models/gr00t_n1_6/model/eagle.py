"""Eagle-Block2A-2B-v2 backbone of GR00T N1.6 as torchtitan ``Module``s.

Numerically follows Isaac-GR00T n1d6 ``EagleBackbone`` (vendored ``modeling_eagle3_vl.py`` /
``modeling_siglip2.py``, transformers 4.51.3) with ``output_hidden_states=True`` and
``hidden_states[-1]``:

* **vision**: SigLIP2 ViT (27 pre-LN layers, no RoPE, ``use_windows_attn=False``): every image
  attends to its own patches only (the reference packs images and uses flash-attention
  ``cu_seqlens``); the learned 16x16 position table is bilinearly resized (antialias) to the patch
  grid. The resize is linear in the table, so it is a constant ``[P, 256]`` matrix here;
* **projector** (``mlp1``): ``pixel_unshuffle(2)`` (2x2 patches -> 4C channels), LayerNorm, Linear,
  GELU, Linear;
* **LLM**: Qwen3-1.7B truncated to ``select_layer=16`` layers, 1-D RoPE at positions
  ``arange(S)`` (``position_ids=None`` in the reference; left padding only shifts all positions),
  image embeddings substituted for the ``<IMG_CONTEXT>`` tokens. ``hidden_states[-1]`` in
  transformers 4.51 is *after* the final RMSNorm.

Static-shape restructuring as in N1.7: one patch grid for all images (batched per-image attention),
patchification and the image-token gather index on the host. The Qwen3 decoder reuses the N1.7
modules: with the three M-RoPE axes at the same position, interleaved M-RoPE is plain 1-D RoPE.

``tune_top_llm_layers`` (NVIDIA: 4) splits the LLM: the frozen prefix (vision, projector,
embedding, the first ``L - k`` layers) runs without autograd; the top ``k`` layers and the final
norm run with it. ``forward_frozen`` is the compile region of the prefix.

Shape suffixes: N = images, P = patches per image, D = hidden, B = batch, S = sequence.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from torchtitan.models.base.module import Module
from torchtitan.models.common import Linear
from torchtitan.models.common.nn_modules import LayerNorm

from torchtitan_models.models.gr00t_n1_7.model.backbone import Qwen3VLTextModel, causal_padding_mask


from torchtitan_models.models.common.siglip import (  # noqa: E402,F401  (re-exported for the flavors)
    Siglip2VisionModel,
    SiglipAttention,
    SiglipEmbeddings,
    SiglipEncoder,
    SiglipEncoderLayer,
    SiglipMLP,
    position_resize_matrix,
)

# --------------------------------------------------------------------------------------
# Projector (Eagle ``mlp1``)
# --------------------------------------------------------------------------------------


class EagleProjector(Module):
    """``pixel_unshuffle`` + ``mlp1`` (LayerNorm -> Linear -> GELU -> Linear)."""

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        downsample: int = 2
        norm: LayerNorm.Config
        fc1: Linear.Config
        fc2: Linear.Config

    def __init__(self, config: Config):
        super().__init__()
        self.r = config.downsample
        self.norm = config.norm.build()
        self.fc1 = config.fc1.build()
        self.fc2 = config.fc2.build()

    def forward(self, x_NPD: torch.Tensor, grid_hw: tuple[int, int]) -> torch.Tensor:
        """``[N, gh * gw, D]`` (row-major patches) -> ``[N * gh/r * gw/r, out]``."""
        n, _, d = x_NPD.shape
        gh, gw = grid_hw
        x = x_NPD.transpose(1, 2).reshape(n, d, gh, gw)
        x = F.pixel_unshuffle(x, self.r).flatten(2).transpose(1, 2)  # [N, gh/r * gw/r, D r^2]
        x = self.fc2(F.gelu(self.fc1(self.norm(x))))
        return x.reshape(-1, x.shape[-1])


# --------------------------------------------------------------------------------------
# Backbone
# --------------------------------------------------------------------------------------


class EagleBackbone(Module):
    """SigLIP2 + projector + truncated Qwen3; returns GR00T ``backbone_features``."""

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        image_token_id: int
        grid_hw: tuple[int, int]
        """Patch grid of every image (static)."""
        trainable_top_layers: int = 0
        """LLM layers at the top that need autograd (``tune_top_llm_layers``); the prefix below them
        runs under ``no_grad``. Set by the model from its trainability."""
        vision_model: Siglip2VisionModel.Config
        mlp1: EagleProjector.Config
        language_model: Qwen3VLTextModel.Config

    def __init__(self, config: Config):
        super().__init__()
        self.cfg = config
        self.image_token_id = config.image_token_id
        self.grid_hw = tuple(config.grid_hw)
        self.vision_model = config.vision_model.build()
        self.mlp1 = config.mlp1.build()
        self.language_model = config.language_model.build()

    @property
    def num_frozen_layers(self) -> int:
        return len(self.language_model.layers) - self.cfg.trainable_top_layers

    def image_embeddings(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """``[N * P, C*p*p]`` patches -> merged image tokens ``[N * P / r^2, hidden]``."""
        p = self.grid_hw[0] * self.grid_hw[1]
        return self.mlp1(self.vision_model(pixel_values, p), self.grid_hw)

    def _rope_and_mask(self, attention_mask: torch.Tensor, dtype: torch.dtype):
        b, s = attention_mask.shape
        pos = torch.arange(s, device=attention_mask.device)[None, None, :].expand(3, b, s)
        cos, sin = self.language_model.mrope_cos_sin(pos, dtype)
        return cos, sin, causal_padding_mask(attention_mask.bool())

    def forward_frozen(self, input_ids, attention_mask, pixel_values, image_token_index) -> torch.Tensor:
        """Vision + projector + embedding + the frozen LLM layers -> residual stream ``[B, S, D]``."""
        lm = self.language_model
        text = lm.embed_tokens(input_ids)
        image = self.image_embeddings(pixel_values).to(text.dtype)
        image_mask = input_ids == self.image_token_id
        h = torch.where(image_mask[..., None], image[image_token_index.reshape(-1)].view(*input_ids.shape, -1), text)
        cos, sin, mask = self._rope_and_mask(attention_mask, h.dtype)
        for layer in lm.layers[: self.num_frozen_layers]:
            h = layer(h, cos, sin, mask)
        return h

    def forward_trainable(self, h: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        lm = self.language_model
        cos, sin, mask = self._rope_and_mask(attention_mask, h.dtype)
        for layer in lm.layers[self.num_frozen_layers:]:
            h = layer(h.to(layer.input_layernorm.weight.dtype), cos, sin, mask)
        h = h.to(lm.norm.weight.dtype)
        return lm.norm(h) if lm.cfg.final_norm else h

    def forward(self, input_ids, attention_mask, pixel_values, image_token_index, *, frozen_prefix: bool = True):
        """
        Args:
            input_ids: [B, S] tokens with expanded ``<IMG_CONTEXT>`` placeholders (left padded).
            attention_mask: [B, S] bool, True for real tokens.
            pixel_values: [N * P, 3*14*14] patches in (py, px, c) order; images in token order.
            image_token_index: [B, S] row of the merged image embedding for each image token.
            frozen_prefix: run the prefix (below ``trainable_top_layers``) without autograd.
        Returns:
            backbone_features [B, S, hidden] (after the final RMSNorm).
        """
        if frozen_prefix:
            with torch.no_grad():
                h = self.forward_frozen(input_ids, attention_mask, pixel_values, image_token_index)
        else:
            h = self.forward_frozen(input_ids, attention_mask, pixel_values, image_token_index)
        return self.forward_trainable(h, attention_mask)

    def blocks(self) -> list[Module]:
        return list(self.vision_model.encoder.layers) + list(self.language_model.layers)

    def trainable_blocks(self) -> list[Module]:
        return list(self.language_model.layers[self.num_frozen_layers:])
