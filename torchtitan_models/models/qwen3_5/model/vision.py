"""Qwen3.5 vision encoder at a fixed image size: per-image SDPA instead of flex attention over packed images.

torchtitan's ``Qwen35VisionEncoder`` packs every image's patches into one sequence and masks attention to the
image with a flex ``BlockMask``. With every image at the same resolution (``patches_per_image`` patches, the
data pipeline's fixed size), the packed sequence views as ``[images, patches, heads, head_dim]`` and plain
bidirectional SDPA per image is exact. ``RowVisionEncoder.forward`` is the parent's without the mask.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from torchtitan.models.base.module import Module
from torchtitan.models.common.rope import CosSinRoPE
from torchtitan.models.qwen3_5.vision_encoder import Qwen35VisionEncoder


class ImageSDPA(Module):
    """Bidirectional SDPA within each image of ``patches_per_image`` packed patches."""

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        patches_per_image: int

    def __init__(self, config: Config):
        super().__init__()
        self.patches = config.patches_per_image

    def forward(self, q_THD: torch.Tensor, k_THD: torch.Tensor, v_THD: torch.Tensor, *, attention_metadata=None,
                **kwargs) -> torch.Tensor:
        del attention_metadata, kwargs
        t, h, d = q_THD.shape
        p = t if t < self.patches else self.patches  # text-only batches run one small dummy image
        if t % p:
            raise ValueError(f"{t} patches is not a multiple of patches_per_image={self.patches} (fixed image size)")

        def per_image(x: torch.Tensor) -> torch.Tensor:
            return x.view(t // p, p, h, d).transpose(1, 2)

        out = F.scaled_dot_product_attention(per_image(q_THD), per_image(k_THD), per_image(v_THD))
        return out.transpose(1, 2).reshape(t, h, d)


class RowVisionEncoder(Qwen35VisionEncoder):
    @dataclass(kw_only=True, slots=True)
    class Config(Qwen35VisionEncoder.Config):
        pass

    def forward(self, pixel_values: torch.Tensor, *, grid_thw: torch.Tensor) -> torch.Tensor:  # pyrefly: ignore [bad-override]
        grids = grid_thw.tolist()
        if pixel_values.shape[0] != sum(t * h * w for t, h, w in grids):
            raise ValueError("pixel_values and grid_thw disagree")
        x = self.patch_embed(pixel_values)
        learned_pos, rope_cache = self.compute_position_embeddings(grids)
        x = x + learned_pos
        for layer in self.layers.values():
            x = layer(x, rope_cache=rope_cache, rope_apply=CosSinRoPE.apply_rotary_emb, attention_mask=None)
        return self.merger(x)
