"""Qwen3-VL (Cosmos-Reason2-2B) backbone of GR00T N1.7 as torchtitan ``Module``s.

Numerically follows transformers 4.57 ``Qwen3VLForConditionalGeneration`` with
``output_hidden_states=True`` and ``hidden_states[-1]`` (the residual stream after the last
kept decoder layer, *without* the final RMSNorm; see ``Qwen3VLTextModel.Config.final_norm``),
restructured for static-shape accelerators:

* every image in a batch shares one patch grid, so block-diagonal vision attention becomes a
  batched SDPA over ``[num_images, patches, ...]``;
* M-RoPE position ids and the image-token gather index are computed on the host;
* the Conv3d patch embedding (stride == kernel) is an equivalent ``Linear``.

Parameter names mirror the HF checkpoint (``visual.*``, ``language_model.*``); see
``state_dict_adapter.py``.

Shape suffixes: N = images, P = patches per image, D = hidden, B = batch, S = sequence.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from torchtitan.models.base.module import Module, ModuleList
from torchtitan.models.common import Linear
from torchtitan.models.common.embedding import Embedding
from torchtitan.models.common.nn_modules import LayerNorm, RMSNorm


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


# --------------------------------------------------------------------------------------
# Vision tower
# --------------------------------------------------------------------------------------


class VisionPatchEmbed(Module):
    """Conv3d(kernel=stride=(T, P, P)) expressed as a Linear over flattened patches."""

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        proj: Linear.Config

    def __init__(self, config: Config):
        super().__init__()
        self.proj = config.proj.build()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x.to(self.proj.weight.dtype))


class VisionMLP(Module):
    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        linear_fc1: Linear.Config
        linear_fc2: Linear.Config

    def __init__(self, config: Config):
        super().__init__()
        self.linear_fc1 = config.linear_fc1.build()
        self.linear_fc2 = config.linear_fc2.build()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear_fc2(F.gelu(self.linear_fc1(x), approximate="tanh"))


class VisionAttention(Module):
    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        num_heads: int
        qkv: Linear.Config
        proj: Linear.Config
        attn_impl: str = "matmul"
        """``matmul``: softmax(q k^T / sqrt(d)) v as two batched matmuls with an fp32 softmax.
        ``sdpa``: ``F.scaled_dot_product_attention``. Same math. On Trainium the SDPA path (NKI
        flash attention at 256 tokens x head_dim 64) is ~3x slower inside the compiled backbone:
        a ViT block takes 8.8 ms vs 3.8 ms at 32 images (PROFILING.md §10)."""

    def __init__(self, config: Config):
        super().__init__()
        self.num_heads = config.num_heads
        self.qkv = config.qkv.build()
        self.proj = config.proj.build()
        if config.attn_impl not in ("matmul", "sdpa"):
            raise ValueError(f"attn_impl must be 'matmul' or 'sdpa', got {config.attn_impl!r}")
        self.attn_impl = config.attn_impl

    def forward(self, x_NPD: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        n, p, d = x_NPD.shape
        q, k, v = self.qkv(x_NPD).view(n, p, 3, self.num_heads, d // self.num_heads).unbind(2)
        dtype = q.dtype
        c, s = cos[None, :, None, :], sin[None, :, None, :]
        qf, kf = q.float(), k.float()
        q = (qf * c + rotate_half(qf) * s).to(dtype).transpose(1, 2)
        k = (kf * c + rotate_half(kf) * s).to(dtype).transpose(1, 2)
        v = v.transpose(1, 2)
        if self.attn_impl == "sdpa":
            out = F.scaled_dot_product_attention(q, k, v)
        else:
            scores = (q @ k.transpose(-1, -2)).float() * (q.shape[-1] ** -0.5)
            out = torch.softmax(scores, dim=-1).to(dtype) @ v
        return self.proj(out.transpose(1, 2).reshape(n, p, d))


class VisionBlock(Module):
    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        norm1: LayerNorm.Config
        norm2: LayerNorm.Config
        attn: VisionAttention.Config
        mlp: VisionMLP.Config

    def __init__(self, config: Config):
        super().__init__()
        self.norm1 = config.norm1.build()
        self.norm2 = config.norm2.build()
        self.attn = config.attn.build()
        self.mlp = config.mlp.build()

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), cos, sin)
        return x + self.mlp(self.norm2(x))


class VisionPatchMerger(Module):
    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        merged_hidden_size: int
        use_postshuffle_norm: bool
        norm: LayerNorm.Config
        linear_fc1: Linear.Config
        linear_fc2: Linear.Config

    def __init__(self, config: Config):
        super().__init__()
        self.merged = config.merged_hidden_size
        self.use_postshuffle_norm = config.use_postshuffle_norm
        self.norm = config.norm.build()
        self.linear_fc1 = config.linear_fc1.build()
        self.linear_fc2 = config.linear_fc2.build()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_postshuffle_norm:
            x = self.norm(x.reshape(-1, self.merged))
        else:
            x = self.norm(x).reshape(-1, self.merged)
        return self.linear_fc2(F.gelu(self.linear_fc1(x)))


def vision_position_tables(
    *,
    hidden_size: int,
    num_heads: int,
    num_position_embeddings: int,
    spatial_merge_size: int,
    rope_theta: float,
    grid_h: int,
    grid_w: int,
    device: torch.device | str | None = None,
) -> dict[str, torch.Tensor]:
    """Constant tables for one (grid_h, grid_w) grid, in the processor's merge-block patch order.

    Mirrors ``Qwen3VLVisionModel.fast_pos_embed_interpolate`` (bilinear interpolation of the
    learned position grid) and ``rot_pos_emb`` (2D rotary cos / sin).
    """
    m = spatial_merge_size
    n_side = int(num_position_embeddings**0.5)
    kw = {"device": device}
    h_idx = torch.linspace(0, n_side - 1, grid_h, **kw)
    w_idx = torch.linspace(0, n_side - 1, grid_w, **kw)
    h_floor, w_floor = h_idx.int(), w_idx.int()
    h_ceil = (h_floor + 1).clip(max=n_side - 1)
    w_ceil = (w_floor + 1).clip(max=n_side - 1)
    dh, dw = h_idx - h_floor, w_idx - w_floor
    bh, bhc = h_floor * n_side, h_ceil * n_side
    idx = torch.stack(
        [
            (bh[:, None] + w_floor[None]).flatten(),
            (bh[:, None] + w_ceil[None]).flatten(),
            (bhc[:, None] + w_floor[None]).flatten(),
            (bhc[:, None] + w_ceil[None]).flatten(),
        ]
    ).long()
    wts = torch.stack(
        [
            ((1 - dh)[:, None] * (1 - dw)[None]).flatten(),
            ((1 - dh)[:, None] * dw[None]).flatten(),
            (dh[:, None] * (1 - dw)[None]).flatten(),
            (dh[:, None] * dw[None]).flatten(),
        ]
    ).float()

    def to_block_order(t: torch.Tensor) -> torch.Tensor:
        return t.view(t.shape[0], grid_h // m, m, grid_w // m, m).permute(0, 1, 3, 2, 4).reshape(t.shape[0], -1)

    idx, wts = to_block_order(idx), to_block_order(wts)
    rot_dim = hidden_size // num_heads // 2
    inv_freq = 1.0 / (rope_theta ** (torch.arange(0, rot_dim, 2, dtype=torch.float, **kw) / rot_dim))
    ar = lambda n: torch.arange(n, **kw)  # noqa: E731
    rows = (ar(grid_h // m)[:, None, None, None] * m + ar(m)[None, None, :, None]).expand(grid_h // m, grid_w // m, m, m)
    cols = (ar(grid_w // m)[None, :, None, None] * m + ar(m)[None, None, None, :]).expand(grid_h // m, grid_w // m, m, m)
    pos = torch.stack([rows.reshape(-1), cols.reshape(-1)], dim=-1).float()
    freqs = (pos[:, :, None] * inv_freq[None, None, :]).flatten(1)
    emb = torch.cat([freqs, freqs], dim=-1)
    return {"pos_idx": idx, "pos_w": wts, "rope_cos": emb.cos(), "rope_sin": emb.sin()}


class Qwen3VLVisionModel(Module):
    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        hidden_size: int
        num_heads: int
        num_position_embeddings: int
        spatial_merge_size: int
        rope_theta: float
        grid_hw: tuple[int, int]
        """Patch grid of every image (static for the accelerator); buffers are built for it."""
        in_channels: int = 3
        temporal_patch_size: int = 2
        patch_size: int = 16
        deepstack_visual_indexes: tuple[int, ...]
        patch_embed: VisionPatchEmbed.Config
        pos_embed: Embedding.Config
        blocks: list[VisionBlock.Config]
        merger: VisionPatchMerger.Config
        deepstack_merger_list: list[VisionPatchMerger.Config]

    def __init__(self, config: Config):
        super().__init__()
        self.cfg = config
        self.patch_embed = config.patch_embed.build()
        self.pos_embed = config.pos_embed.build()
        self.blocks = ModuleList([c.build() for c in config.blocks])
        self.merger = config.merger.build()
        self.deepstack_visual_indexes = tuple(config.deepstack_visual_indexes)
        self.deepstack_merger_list = ModuleList([c.build() for c in config.deepstack_merger_list])
        for name, t in self._tables(None).items():
            self.register_buffer(name, t, persistent=False)

    def _tables(self, device, grid_hw: tuple[int, int] | None = None) -> dict[str, torch.Tensor]:
        c = self.cfg
        gh, gw = grid_hw or c.grid_hw
        return vision_position_tables(
            hidden_size=c.hidden_size, num_heads=c.num_heads, num_position_embeddings=c.num_position_embeddings,
            spatial_merge_size=c.spatial_merge_size, rope_theta=c.rope_theta, grid_h=gh, grid_w=gw, device=device,
        )

    def _init_self_buffers(self, *, buffer_device: torch.device | None = None) -> None:
        """Recompute the constant position / rotary tables on the target device after ``to_empty``."""
        device = buffer_device or self.pos_idx.device
        for name, t in self._tables(device).items():
            setattr(self, name, t)

    def _apply(self, fn, recurse=True):
        """Keep the constant tables in fp32 across ``.to(dtype)`` (as GR00T re-derives fp32 RoPE)."""
        out = super()._apply(fn, recurse)
        if self.rope_cos.dtype != torch.float32 and self.rope_cos.device.type != "meta":
            self._init_self_buffers(buffer_device=self.rope_cos.device)
        elif self.rope_cos.dtype != torch.float32:
            for name in ("pos_w", "rope_cos", "rope_sin"):
                setattr(self, name, getattr(self, name).float())
        return out

    def forward(self, pixel_values: torch.Tensor, grid_hw: tuple[int, int]) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """
        Args:
            pixel_values: ``[N * P, C*T*p*p]`` patches in Qwen2-VL processor (merge-block) order.
            grid_hw: shared ``(grid_h, grid_w)`` of all images (temporal grid 1).
        Returns:
            merged image embeddings ``[N * P / m^2, out_hidden]`` and the DeepStack features.
        """
        grid_hw = tuple(int(g) for g in grid_hw)
        if grid_hw == tuple(self.cfg.grid_hw):
            pos_idx, pos_w, cos, sin = self.pos_idx, self.pos_w, self.rope_cos, self.rope_sin
        else:  # eager fallback for other grids
            t = self._tables(pixel_values.device, grid_hw)
            pos_idx, pos_w, cos, sin = t["pos_idx"], t["pos_w"], t["rope_cos"], t["rope_sin"]
        p = grid_hw[0] * grid_hw[1]
        x = self.patch_embed(pixel_values)
        pos = (self.pos_embed.weight[pos_idx] * pos_w[..., None].to(x.dtype)).sum(0)
        x = x.view(-1, p, x.shape[-1]) + pos[None]
        deepstack = []
        for i, blk in enumerate(self.blocks):
            x = blk(x, cos, sin)
            if i in self.deepstack_visual_indexes:
                deepstack.append(self.deepstack_merger_list[self.deepstack_visual_indexes.index(i)](x))
        return self.merger(x), deepstack


# --------------------------------------------------------------------------------------
# Text decoder
# --------------------------------------------------------------------------------------


class TextAttention(Module):
    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        num_heads: int
        num_kv_heads: int
        head_dim: int
        q_proj: Linear.Config
        k_proj: Linear.Config
        v_proj: Linear.Config
        o_proj: Linear.Config
        q_norm: RMSNorm.Config
        k_norm: RMSNorm.Config

    def __init__(self, config: Config):
        super().__init__()
        self.nh, self.nkv, self.hd = config.num_heads, config.num_kv_heads, config.head_dim
        self.q_proj = config.q_proj.build()
        self.k_proj = config.k_proj.build()
        self.v_proj = config.v_proj.build()
        self.o_proj = config.o_proj.build()
        self.q_norm = config.q_norm.build()
        self.k_norm = config.k_norm.build()

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        b, s, _ = x.shape
        q = self.q_norm(self.q_proj(x).view(b, s, self.nh, self.hd)).transpose(1, 2)
        k = self.k_norm(self.k_proj(x).view(b, s, self.nkv, self.hd)).transpose(1, 2)
        v = self.v_proj(x).view(b, s, self.nkv, self.hd).transpose(1, 2)
        c, sn = cos[:, None], sin[:, None]
        q = q * c + rotate_half(q) * sn
        k = k * c + rotate_half(k) * sn
        if self.nkv != self.nh:
            k = k.repeat_interleave(self.nh // self.nkv, dim=1)
            v = v.repeat_interleave(self.nh // self.nkv, dim=1)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.o_proj(out.transpose(1, 2).reshape(b, s, -1))


class TextMLP(Module):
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
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class TextDecoderLayer(Module):
    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        self_attn: TextAttention.Config
        mlp: TextMLP.Config
        input_layernorm: RMSNorm.Config
        post_attention_layernorm: RMSNorm.Config

    def __init__(self, config: Config):
        super().__init__()
        self.self_attn = config.self_attn.build()
        self.mlp = config.mlp.build()
        self.input_layernorm = config.input_layernorm.build()
        self.post_attention_layernorm = config.post_attention_layernorm.build()

    def forward(self, x, cos, sin, mask):
        x = x + self.self_attn(self.input_layernorm(x), cos, sin, mask)
        return x + self.mlp(self.post_attention_layernorm(x))


def causal_padding_mask(attention_mask: torch.Tensor) -> torch.Tensor:
    """[B, S] bool (True = real token) -> [B, 1, S, S] SDPA mask (causal + key padding).

    Padded query rows attend to themselves so no row is fully masked (avoids NaN); their
    outputs are masked downstream.
    """
    s = attention_mask.shape[-1]
    idx = torch.arange(s, device=attention_mask.device)
    causal = idx[None, :] <= idx[:, None]
    eye = idx[None, :] == idx[:, None]
    return ((causal[None] & attention_mask[:, None, :]) | eye[None])[:, None]


class Qwen3VLTextModel(Module):
    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        head_dim: int
        rope_theta: float
        mrope_section: tuple[int, int, int]
        final_norm: bool = False
        """GR00T uses transformers-4.57 ``hidden_states[-1]``: no final RMSNorm (verified numerically)."""
        embed_tokens: Embedding.Config
        layers: list[TextDecoderLayer.Config]
        norm: RMSNorm.Config

    def __init__(self, config: Config):
        super().__init__()
        self.cfg = config
        self.embed_tokens = config.embed_tokens.build()
        self.layers = ModuleList([c.build() for c in config.layers])
        self.norm = config.norm.build()
        self.register_buffer("inv_freq", self._inv_freq(None), persistent=False)
        self.register_buffer("mrope_axis_onehot", self._axis_onehot(None), persistent=False)

    def _inv_freq(self, device) -> torch.Tensor:
        hd = self.cfg.head_dim
        return 1.0 / (self.cfg.rope_theta ** (torch.arange(0, hd, 2, dtype=torch.float32, device=device) / hd))

    def _axis_onehot(self, device) -> torch.Tensor:
        """[3, head_dim/2] selector of the interleaved M-RoPE layout (T, H, W)."""
        half, sec = self.cfg.head_dim // 2, self.cfg.mrope_section
        sel = torch.zeros(half, dtype=torch.long)
        for axis, offset in ((1, 1), (2, 2)):
            sel[offset : sec[axis] * 3 : 3] = axis
        return F.one_hot(sel, 3).T.float().to(device)

    def _init_self_buffers(self, *, buffer_device: torch.device | None = None) -> None:
        device = buffer_device or self.inv_freq.device
        self.inv_freq = self._inv_freq(device)
        self.mrope_axis_onehot = self._axis_onehot(device)

    def _apply(self, fn, recurse=True):
        """Keep RoPE frequencies in fp32 across ``.to(dtype)``."""
        out = super()._apply(fn, recurse)
        if self.inv_freq.dtype != torch.float32:
            if self.inv_freq.device.type == "meta":
                self.inv_freq, self.mrope_axis_onehot = self.inv_freq.float(), self.mrope_axis_onehot.float()
            else:
                self._init_self_buffers(buffer_device=self.inv_freq.device)
        return out

    def mrope_cos_sin(self, position_ids: torch.Tensor, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        """Interleaved multimodal RoPE: position_ids [3, B, S] -> cos / sin [B, S, head_dim]."""
        freqs = position_ids.float()[..., None] * self.inv_freq  # [3, B, S, half]
        freqs = (freqs * self.mrope_axis_onehot[:, None, None, :]).sum(0)
        emb = torch.cat([freqs, freqs], dim=-1)
        return emb.cos().to(dtype), emb.sin().to(dtype)

    def forward(self, inputs_embeds, attention_mask, position_ids, deepstack_embeds=None, visual_mask=None):
        cos, sin = self.mrope_cos_sin(position_ids, inputs_embeds.dtype)
        mask = causal_padding_mask(attention_mask)
        h = inputs_embeds
        for i, layer in enumerate(self.layers):
            h = layer(h, cos, sin, mask)
            if deepstack_embeds is not None and i < len(deepstack_embeds):
                h = h + deepstack_embeds[i] * visual_mask[..., None].to(h.dtype)
        return self.norm(h) if self.cfg.final_norm else h


class Qwen3VLBackbone(Module):
    """Vision tower + truncated text decoder; returns GR00T ``backbone_features``."""

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        image_token_id: int
        visual: Qwen3VLVisionModel.Config
        language_model: Qwen3VLTextModel.Config

    def __init__(self, config: Config):
        super().__init__()
        self.image_token_id = config.image_token_id
        self.visual = config.visual.build()
        self.language_model = config.language_model.build()

    def forward(self, input_ids, attention_mask, position_ids, pixel_values, image_token_index, grid_hw):
        """
        Args:
            input_ids: [B, S] tokens with expanded ``<|image_pad|>`` placeholders (left padded).
            attention_mask: [B, S] bool, True for real tokens.
            position_ids: [3, B, S] M-RoPE positions.
            pixel_values: [N * P, C*T*p*p] patches; images in token order.
            image_token_index: [B, S] row of the merged image embedding for each image token.
            grid_hw: shared patch grid.
        Returns:
            backbone_features [B, S, hidden] (pre-final-norm residual stream).
        """
        image_mask = input_ids == self.image_token_id
        text_embeds = self.language_model.embed_tokens(input_ids)
        image_embeds, deepstack = self.visual(pixel_values, grid_hw)
        flat_idx = image_token_index.reshape(-1)

        def scatter(feats: torch.Tensor) -> torch.Tensor:
            return feats.to(text_embeds.dtype)[flat_idx].view(*input_ids.shape, -1)

        inputs_embeds = torch.where(image_mask[..., None], scatter(image_embeds), text_embeds)
        return self.language_model(inputs_embeds, attention_mask, position_ids, [scatter(d) for d in deepstack], image_mask)

    def blocks(self) -> list[Module]:
        return list(self.visual.blocks) + list(self.language_model.layers)
