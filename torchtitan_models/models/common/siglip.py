"""SigLIP vision tower as torchtitan ``Module``s, shared by the ports that use it (π0.5's PaliGemma).

Numerically follows Hugging Face ``SiglipVisionModel`` / the SigLIP2 variant without RoPE or window
attention (``use_rope=False``, ``use_windows_attn=False``): a patch ``Linear`` over flattened 14 x 14 x 3
patches in (py, px, c) order (equivalent to the stride-14 ``Conv2d``; see ``patchify``), a learned
position table (bilinearly resized, with antialias, when the patch grid differs from it), pre-LN
encoder layers with biased q / k / v / out projections and a tanh-GELU MLP, and a post LayerNorm (no
pooling head). Every image attends only to its own patches (batched ``[N, P, D]`` attention).

Parameter names mirror the HF checkpoints (``embeddings.*``, ``encoder.layers.N.*``, ``post_layernorm``).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from torchtitan.models.base.module import Module, ModuleList
from torchtitan.models.common import Linear
from torchtitan.models.common.embedding import Embedding
from torchtitan.models.common.nn_modules import LayerNorm


def patchify(chw: np.ndarray, patch: int = 14) -> np.ndarray:
    """SigLIP ``convert_image_to_patches``: [C, H, W] -> [H/p * W/p, p * p * C] in (py, px, c) order."""
    c, h, w = chw.shape
    x = chw.reshape(c, h // patch, patch, w // patch, patch).transpose(1, 3, 2, 4, 0)
    return np.ascontiguousarray(x.reshape((h // patch) * (w // patch), patch * patch * c))


def position_resize_matrix(num_patches: int, grid_hw: tuple[int, int]) -> torch.Tensor:
    """``[gh * gw, num_patches]`` fp32 matrix ``M`` with ``M @ table == resize(table)``.

    ``resize`` is SigLIP2's ``F.interpolate(mode="bilinear", align_corners=False, antialias=True)``
    of the ``sqrt(num_patches)``-square table, applied here to the identity basis.
    """
    side = int(round(num_patches**0.5))
    if tuple(grid_hw) == (side, side):  # no resize (e.g. PaliGemma at 224 px): exactly the table
        return torch.eye(num_patches, dtype=torch.float32)
    basis = torch.eye(num_patches, dtype=torch.float32).reshape(num_patches, 1, side, side)
    out = F.interpolate(basis, size=tuple(grid_hw), mode="bilinear", align_corners=False, antialias=True)
    return out.reshape(num_patches, -1).T.contiguous()


class SiglipEmbeddings(Module):
    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        num_patches: int
        """Learned position table size (16 x 16)."""
        grid_hw: tuple[int, int]
        """Patch grid of every image (e.g. 224 px / 14 = 16 x 16); the resize matrix is built for it."""
        patch_embedding: Linear.Config
        position_embedding: Embedding.Config

    def __init__(self, config: Config):
        super().__init__()
        self.cfg = config
        self.patch_embedding = config.patch_embedding.build()
        self.position_embedding = config.position_embedding.build()
        self.register_buffer("pos_resize", position_resize_matrix(config.num_patches, config.grid_hw), persistent=False)

    def _init_self_buffers(self, *, buffer_device: torch.device | None = None) -> None:
        device = buffer_device or self.pos_resize.device
        self.pos_resize = position_resize_matrix(self.cfg.num_patches, self.cfg.grid_hw).to(device)

    def _apply(self, fn, recurse=True):
        """Keep the resize matrix in fp32 across ``.to(dtype)``."""
        out = super()._apply(fn, recurse)
        if self.pos_resize.dtype != torch.float32:
            if self.pos_resize.device.type == "meta":
                self.pos_resize = self.pos_resize.float()
            else:
                self._init_self_buffers(buffer_device=self.pos_resize.device)
        return out

    def forward(self, pixel_values: torch.Tensor, patches_per_image: int) -> torch.Tensor:
        """``[N * P, C*p*p]`` patches -> ``[N, P, D]`` embeddings."""
        w = self.patch_embedding.weight
        x = self.patch_embedding(pixel_values.to(w.dtype))
        if patches_per_image == self.pos_resize.shape[0]:
            m = self.pos_resize
        else:  # eager fallback for other (square) grids
            side = int(round(patches_per_image**0.5))
            m = position_resize_matrix(self.cfg.num_patches, (side, side)).to(x.device)
        pos = (m @ self.position_embedding.weight.float()).to(x.dtype)
        return x.view(-1, patches_per_image, x.shape[-1]) + pos[None]


class SiglipAttention(Module):
    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        num_heads: int
        q_proj: Linear.Config
        k_proj: Linear.Config
        v_proj: Linear.Config
        out_proj: Linear.Config
        attn_impl: str = "matmul"
        """``matmul`` (two batched matmuls, fp32 softmax; fastest in compiled Neuron graphs, see the
        N1.7 PROFILING.md §10) or ``sdpa``. Same math."""

    def __init__(self, config: Config):
        super().__init__()
        if config.attn_impl not in ("matmul", "sdpa"):
            raise ValueError(f"attn_impl must be 'matmul' or 'sdpa', got {config.attn_impl!r}")
        self.num_heads, self.attn_impl = config.num_heads, config.attn_impl
        self.q_proj = config.q_proj.build()
        self.k_proj = config.k_proj.build()
        self.v_proj = config.v_proj.build()
        self.out_proj = config.out_proj.build()

    def forward(self, x_NPD: torch.Tensor) -> torch.Tensor:
        n, p, d = x_NPD.shape
        hd = d // self.num_heads

        def heads(t: torch.Tensor) -> torch.Tensor:
            return t.view(n, p, self.num_heads, hd).transpose(1, 2)

        q, k, v = heads(self.q_proj(x_NPD)), heads(self.k_proj(x_NPD)), heads(self.v_proj(x_NPD))
        if self.attn_impl == "sdpa":
            out = F.scaled_dot_product_attention(q, k, v)
        else:
            scores = (q @ k.transpose(-1, -2)).float() * (hd**-0.5)
            out = torch.softmax(scores, dim=-1).to(q.dtype) @ v
        return self.out_proj(out.transpose(1, 2).reshape(n, p, d))


class SiglipMLP(Module):
    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        fc1: Linear.Config
        fc2: Linear.Config

    def __init__(self, config: Config):
        super().__init__()
        self.fc1 = config.fc1.build()
        self.fc2 = config.fc2.build()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x), approximate="tanh"))  # gelu_pytorch_tanh


class SiglipEncoderLayer(Module):
    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        layer_norm1: LayerNorm.Config
        self_attn: SiglipAttention.Config
        layer_norm2: LayerNorm.Config
        mlp: SiglipMLP.Config

    def __init__(self, config: Config):
        super().__init__()
        self.layer_norm1 = config.layer_norm1.build()
        self.self_attn = config.self_attn.build()
        self.layer_norm2 = config.layer_norm2.build()
        self.mlp = config.mlp.build()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.self_attn(self.layer_norm1(x))
        return x + self.mlp(self.layer_norm2(x))


class SiglipEncoder(Module):
    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        layers: list[SiglipEncoderLayer.Config]

    def __init__(self, config: Config):
        super().__init__()
        self.layers = ModuleList([c.build() for c in config.layers])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x


class Siglip2VisionModel(Module):
    """SigLIP vision transformer without the pooling head."""

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        embeddings: SiglipEmbeddings.Config
        encoder: SiglipEncoder.Config
        post_layernorm: LayerNorm.Config

    def __init__(self, config: Config):
        super().__init__()
        self.embeddings = config.embeddings.build()
        self.encoder = config.encoder.build()
        self.post_layernorm = config.post_layernorm.build()

    def forward(self, pixel_values: torch.Tensor, patches_per_image: int) -> torch.Tensor:
        return self.post_layernorm(self.encoder(self.embeddings(pixel_values, patches_per_image)))
