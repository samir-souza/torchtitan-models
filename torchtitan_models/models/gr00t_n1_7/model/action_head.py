"""GR00T N1.7 flow-matching action head as torchtitan ``Module``s.

Parameter names match the original checkpoint (diffusers ``Attention`` / ``FeedForward``
layouts: ``attn1.to_q``, ``attn1.to_out.0``, ``ff.net.0.proj``, ``ff.net.2`` ...). Numerics
follow ``gr00t/model/modules/dit.py`` and ``gr00t_n1d7.py`` (Isaac-GR00T).

Shape suffixes: B = batch, T = state+action tokens, S = VL tokens, H = action horizon.
"""

from __future__ import annotations

import contextlib
import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from torchtitan.models.base.module import Module, ModuleList
from torchtitan.models.common import Linear
from torchtitan.models.common.embedding import Embedding
from torchtitan.models.common.nn_modules import LayerNorm


def profile_region(name: str):
    """``record_function`` label for profiler traces (skipped inside ``torch.compile`` regions)."""
    if torch.compiler.is_compiling():
        return contextlib.nullcontext()
    return torch.profiler.record_function(name)


def aligned_length(n: int) -> int:
    """Smallest length >= ``n`` that neuronx-cc tiles well: a multiple of 16 up to 128, else of 128.

    Other lengths compile to much slower code (fwd+bwd of a DiT cross-attention block: 59 ms at
    kv=152 vs 8 ms at kv=128; see PROFILING.md).
    """
    return -(-n // 16) * 16 if n <= 128 else -(-n // 128) * 128


def compact_index(select: torch.Tensor, n: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Static-shape ``nonzero`` per row: positions of the True entries of ``select`` [B, L], in order,
    in ``n`` slots -> (index [B, n] long, valid [B, n] bool). Unused slots point at position 0."""
    b, l = select.shape
    dev = select.device
    rank = select.long().cumsum(1) - 1
    slot = torch.where(select, rank, torch.full_like(rank, n))  # unselected -> spill slot n
    pos = torch.arange(l, device=dev).expand(b, l)
    index = torch.zeros(b, n + 1, dtype=torch.long, device=dev).scatter_(1, slot, pos)[:, :n]
    valid = torch.arange(n, device=dev)[None, :] < select.sum(1, keepdim=True)
    return index, valid


def vl_kv_index(image_mask: torch.Tensor, attention_mask: torch.Tensor, num_image_tokens: int):
    """Key/value positions for the alternate-VL cross-attention, at aligned lengths.

    The image blocks attend to the ``num_image_tokens`` image tokens and the text blocks to the
    valid non-image tokens, which is exactly what the original 152-token masks select. Attention
    does not depend on key order, so gathering those keys into compact, aligned sequences is
    exact. Returns ``(image_index, image_valid | None, text_index, text_valid)``. ``image_valid``
    is ``None`` when the image count is already aligned, which gives an unmasked attention.
    """
    valid = attention_mask.bool()
    n_img = aligned_length(num_image_tokens)
    ii, iv = compact_index(image_mask & valid, n_img)
    ti, tv = compact_index(~image_mask & valid, aligned_length(image_mask.shape[1] - num_image_tokens))
    return ii, (None if n_img == num_image_tokens else iv), ti, tv


def _gather_tokens(x: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    """``x[b, index[b]]`` as a one-hot batched matmul: an exact selection whose backward is also a
    matmul (Neuron's eager ``gather`` backward, ``scatter_add_``, takes ~200 ms per call here)."""
    onehot = (index.unsqueeze(-1) == torch.arange(x.shape[1], device=x.device)).to(x.dtype)
    return torch.bmm(onehot, x)


# --------------------------------------------------------------------------------------
# Embodiment-conditioned layers
# --------------------------------------------------------------------------------------


class CategorySpecificLinear(Module):
    """Per-embodiment linear layer: ``y = x @ W[cat] + b[cat]``."""

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        num_categories: int
        input_dim: int
        hidden_dim: int

    def __init__(self, config: Config):
        super().__init__()
        self.W = nn.Parameter(torch.empty(config.num_categories, config.input_dim, config.hidden_dim))
        self.b = nn.Parameter(torch.empty(config.num_categories, config.hidden_dim))

    def forward(self, x: torch.Tensor, cat_ids: torch.Tensor) -> torch.Tensor:
        return torch.bmm(x, self.W[cat_ids]) + self.b[cat_ids].unsqueeze(1)


class CategorySpecificMLP(Module):
    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        layer1: CategorySpecificLinear.Config
        layer2: CategorySpecificLinear.Config

    def __init__(self, config: Config):
        super().__init__()
        self.layer1 = config.layer1.build()
        self.layer2 = config.layer2.build()

    def forward(self, x: torch.Tensor, cat_ids: torch.Tensor) -> torch.Tensor:
        return self.layer2(F.relu(self.layer1(x, cat_ids)), cat_ids)


def sinusoidal_encoding(timesteps: torch.Tensor, dim: int) -> torch.Tensor:
    """[B, T] -> [B, T, dim] (sin | cos), as GR00T ``SinusoidalPositionalEncoding``."""
    half = dim // 2
    exponent = -torch.arange(half, dtype=torch.float32, device=timesteps.device) * (math.log(10000.0) / half)
    freqs = timesteps.float().unsqueeze(-1) * exponent.exp()
    return torch.cat([freqs.sin(), freqs.cos()], dim=-1)


class MultiEmbodimentActionEncoder(Module):
    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        hidden_size: int
        W1: CategorySpecificLinear.Config
        W2: CategorySpecificLinear.Config
        W3: CategorySpecificLinear.Config

    def __init__(self, config: Config):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.W1 = config.W1.build()
        self.W2 = config.W2.build()
        self.W3 = config.W3.build()

    def forward(self, actions: torch.Tensor, timesteps: torch.Tensor, cat_ids: torch.Tensor) -> torch.Tensor:
        t = actions.shape[1]
        a_emb = self.W1(actions, cat_ids)
        tau_emb = sinusoidal_encoding(timesteps.unsqueeze(1).expand(-1, t), self.hidden_size).to(a_emb.dtype)
        x = self.W2(torch.cat([a_emb, tau_emb], dim=-1), cat_ids)
        return self.W3(x * torch.sigmoid(x), cat_ids)  # swish


# --------------------------------------------------------------------------------------
# Transformer building blocks (diffusers-compatible layouts)
# --------------------------------------------------------------------------------------


def timestep_embedding(timesteps: torch.Tensor, dim: int = 256) -> torch.Tensor:
    """diffusers ``Timesteps(dim, flip_sin_to_cos=True, downscale_freq_shift=1)``."""
    half = dim // 2
    exponent = -math.log(10000.0) * torch.arange(half, dtype=torch.float32, device=timesteps.device) / (half - 1)
    emb = timesteps[:, None].float() * exponent.exp()[None, :]
    return torch.cat([emb.cos(), emb.sin()], dim=-1)


class TimestepEmbedder(Module):
    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        linear_1: Linear.Config
        linear_2: Linear.Config

    def __init__(self, config: Config):
        super().__init__()
        self.linear_1 = config.linear_1.build()
        self.linear_2 = config.linear_2.build()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear_2(F.silu(self.linear_1(x)))


class TimestepEncoder(Module):
    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        timestep_embedder: TimestepEmbedder.Config

    def __init__(self, config: Config):
        super().__init__()
        self.timestep_embedder = config.timestep_embedder.build()

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        dtype = self.timestep_embedder.linear_1.weight.dtype
        return self.timestep_embedder(timestep_embedding(timesteps, 256).to(dtype))


class AdaLayerNorm(Module):
    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        linear: Linear.Config
        norm: LayerNorm.Config

    def __init__(self, config: Config):
        super().__init__()
        self.linear = config.linear.build()
        self.norm = config.norm.build()

    def forward(self, x: torch.Tensor, temb: torch.Tensor) -> torch.Tensor:
        scale, shift = self.linear(F.silu(temb)).chunk(2, dim=1)
        return self.norm(x) * (1 + scale[:, None]) + shift[:, None]


class Attention(Module):
    """diffusers ``Attention`` + ``AttnProcessor2_0`` (q/k/v/out biases)."""

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        heads: int
        dropout: float
        to_q: Linear.Config
        to_k: Linear.Config
        to_v: Linear.Config
        to_out: Linear.Config

    def __init__(self, config: Config):
        super().__init__()
        self.heads = config.heads
        self.to_q = config.to_q.build()
        self.to_k = config.to_k.build()
        self.to_v = config.to_v.build()
        self.to_out = ModuleList([config.to_out.build(), nn.Dropout(config.dropout)])

    def forward(self, x, encoder_hidden_states=None, mask=None):
        """``mask``: bool broadcastable to [B, heads, Q, K] (True = attend)."""
        kv = x if encoder_hidden_states is None else encoder_hidden_states
        b = x.shape[0]
        q = self.to_q(x).view(b, -1, self.heads, self.to_q.out_features // self.heads).transpose(1, 2)
        k = self.to_k(kv).view(b, -1, self.heads, q.shape[-1]).transpose(1, 2)
        v = self.to_v(kv).view(b, -1, self.heads, q.shape[-1]).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        out = out.transpose(1, 2).reshape(b, -1, self.heads * q.shape[-1])
        return self.to_out[1](self.to_out[0](out))


class GELUProj(Module):
    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        proj: Linear.Config

    def __init__(self, config: Config):
        super().__init__()
        self.proj = config.proj.build()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.gelu(self.proj(x), approximate="tanh")


class FeedForward(Module):
    """diffusers ``FeedForward(activation_fn="gelu-approximate")``: net = [GELU proj, drop, out, drop?]."""

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        dropout: float
        final_dropout: bool
        proj_in: GELUProj.Config
        proj_out: Linear.Config

    def __init__(self, config: Config):
        super().__init__()
        layers: list[nn.Module] = [config.proj_in.build(), nn.Dropout(config.dropout), config.proj_out.build()]
        if config.final_dropout:
            layers.append(nn.Dropout(config.dropout))
        self.net = ModuleList(layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.net:
            x = layer(x)
        return x


class BasicTransformerBlock(Module):
    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        cross_attention: bool
        dropout: float
        final_dropout: bool
        norm1: AdaLayerNorm.Config | LayerNorm.Config
        attn1: Attention.Config
        norm3: LayerNorm.Config
        ff: FeedForward.Config

    def __init__(self, config: Config):
        super().__init__()
        self.ada_norm = isinstance(config.norm1, AdaLayerNorm.Config)
        self.is_cross = config.cross_attention
        self.norm1 = config.norm1.build()
        self.attn1 = config.attn1.build()
        self.norm3 = config.norm3.build()
        self.ff = config.ff.build()
        self.final_dropout = nn.Dropout(config.dropout) if config.final_dropout else None

    def forward(self, x, temb=None, encoder_hidden_states=None, mask=None):
        h = self.norm1(x, temb) if self.ada_norm else self.norm1(x)
        a = self.attn1(h, encoder_hidden_states, mask)
        if self.final_dropout is not None:
            a = self.final_dropout(a)
        x = x + a
        return x + self.ff(self.norm3(x))


def _mask_tokens(x: torch.Tensor, token_mask: torch.Tensor | None) -> torch.Tensor:
    return x if token_mask is None else x * token_mask.unsqueeze(-1).to(x.dtype)


class DiT(Module):
    """``DiT`` / ``AlternateVLDiT`` (``alternate_vl``): odd blocks self-attend, even blocks
    cross-attend to the VL tokens (alternating text / image every ``attend_text_every_n_blocks``)."""

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        alternate_vl: bool
        attend_text_every_n_blocks: int
        timestep_encoder: TimestepEncoder.Config
        transformer_blocks: list[BasicTransformerBlock.Config]
        norm_out: LayerNorm.Config
        proj_out_1: Linear.Config
        proj_out_2: Linear.Config

    def __init__(self, config: Config):
        super().__init__()
        self.alternate_vl = config.alternate_vl
        self.every = 2 * config.attend_text_every_n_blocks
        self.timestep_encoder = config.timestep_encoder.build()
        self.transformer_blocks = ModuleList([c.build() for c in config.transformer_blocks])
        self.norm_out = config.norm_out.build()
        self.proj_out_1 = config.proj_out_1.build()
        self.proj_out_2 = config.proj_out_2.build()

    def forward(self, hidden_states, encoder_hidden_states, timestep, encoder_attention_mask=None,
                image_mask=None, hidden_attention_mask=None, vl_index=None):
        """``vl_index`` (from ``vl_kv_index``, alternate VL only): cross-attend to gathered image / text
        tokens at aligned lengths instead of the full masked VL sequence (same result)."""
        temb = self.timestep_encoder(timestep)
        x = _mask_tokens(hidden_states, hidden_attention_mask)
        self_mask = None if hidden_attention_mask is None else hidden_attention_mask[:, None, None, :]
        if self.alternate_vl and vl_index is not None:
            ii, iv, ti, tv = vl_index
            img_kv, txt_kv = _gather_tokens(encoder_hidden_states, ii), _gather_tokens(encoder_hidden_states, ti)
            img_mask = None if iv is None else iv[:, None, None, :]
            txt_mask = tv[:, None, None, :]
        elif self.alternate_vl:
            img_kv = txt_kv = encoder_hidden_states
            img_mask = (image_mask & encoder_attention_mask)[:, None, None, :]
            txt_mask = (~image_mask & encoder_attention_mask)[:, None, None, :]
        else:
            vl_mask = None if encoder_attention_mask is None else encoder_attention_mask[:, None, None, :]
        for idx, block in enumerate(self.transformer_blocks):
            if not block.is_cross:
                x = block(x, temb, None, self_mask)
            elif self.alternate_vl:
                text = idx % self.every == 0
                x = block(x, temb, txt_kv if text else img_kv, txt_mask if text else img_mask)
            else:
                x = block(x, temb, encoder_hidden_states, vl_mask)
            x = _mask_tokens(x, hidden_attention_mask)
        shift, scale = self.proj_out_1(F.silu(temb)).chunk(2, dim=1)
        x = _mask_tokens(self.norm_out(x) * (1 + scale[:, None]) + shift[:, None], hidden_attention_mask)
        return _mask_tokens(self.proj_out_2(x), hidden_attention_mask)


class SelfAttentionTransformer(Module):
    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        transformer_blocks: list[BasicTransformerBlock.Config]

    def __init__(self, config: Config):
        super().__init__()
        self.transformer_blocks = ModuleList([c.build() for c in config.transformer_blocks])

    def forward(self, x, attention_mask=None):
        mask = None if attention_mask is None else attention_mask[:, None, None, :]
        for block in self.transformer_blocks:
            x = block(x, None, None, mask)
        return x


# --------------------------------------------------------------------------------------
# Action head
# --------------------------------------------------------------------------------------


class Gr00tActionHead(Module):
    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        action_horizon: int
        max_action_dim: int
        num_inference_timesteps: int = 4
        num_timestep_buckets: int = 1000
        use_alternate_vl_dit: bool = True
        strict_vl_padding_mask: bool = False
        """Mask VL padding inside the VL self-attention (reference default: False)."""
        align_seq_lengths: bool = True
        """Run the head's attentions at compiler-friendly lengths (``aligned_length``), giving the
        same result: DiT tokens 41 -> 48 (pad keys masked), alternate-VL cross-attention on
        gathered image (128) / text (32) tokens, VL self-attention 152 -> 256 (pad keys masked)."""
        model: DiT.Config
        state_encoder: CategorySpecificMLP.Config
        action_encoder: MultiEmbodimentActionEncoder.Config
        action_decoder: CategorySpecificMLP.Config
        vlln: LayerNorm.Config
        vl_self_attention: SelfAttentionTransformer.Config | None
        position_embedding: Embedding.Config | None

    def __init__(self, config: Config):
        super().__init__()
        self.cfg = config
        self.model = config.model.build()
        self.state_encoder = config.state_encoder.build()
        self.action_encoder = config.action_encoder.build()
        self.action_decoder = config.action_decoder.build()
        self.vlln = config.vlln.build()
        self.vl_self_attention = config.vl_self_attention.build() if config.vl_self_attention else None
        self.position_embedding = config.position_embedding.build() if config.position_embedding else None

    @property
    def compute_dtype(self) -> torch.dtype:
        return self.action_decoder.layer1.W.dtype

    def blocks(self) -> list[Module]:
        out = list(self.model.transformer_blocks)
        if self.vl_self_attention is not None:
            out += list(self.vl_self_attention.transformer_blocks)
        return out

    def forward(self, backbone_features, backbone_attention_mask, image_mask, state, embodiment_id,
                noisy_actions, t_discretized, state_dropout=None, vl_index=None):
        """Training forward of the whole head (one compilable region): velocity prediction."""
        with profile_region("gr00t::vl_self_attention"):
            vl = self.encode_vl(backbone_features.to(self.compute_dtype), backbone_attention_mask)
        state_features = self.encode_state(state, embodiment_id, state_dropout)
        with profile_region("gr00t::dit"):
            return self.velocity(vl, backbone_attention_mask, image_mask, state_features, noisy_actions,
                                 t_discretized, embodiment_id, vl_index)

    def encode_vl(self, backbone_features, backbone_attention_mask):
        x = self.vlln(backbone_features)
        if self.vl_self_attention is None:
            return x
        mask = backbone_attention_mask.bool() if self.cfg.strict_vl_padding_mask else None
        b, l = x.shape[:2]
        la = aligned_length(l) if self.cfg.align_seq_lengths else l
        if la == l:
            return self.vl_self_attention(x, attention_mask=mask)
        keep = (torch.arange(la, device=x.device) < l)[None, :].expand(b, la)  # mask only the new pads
        mask = keep if mask is None else keep & F.pad(mask, (0, la - l), value=False)
        return self.vl_self_attention(F.pad(x, (0, 0, 0, la - l)), attention_mask=mask)[:, :l]

    def encode_state(self, state, embodiment_id, state_dropout=None):
        """state [B, history, max_state_dim]; ``state_dropout`` optional [B] in {0, 1}."""
        feats = self.state_encoder(state.reshape(state.shape[0], 1, -1).to(self.compute_dtype), embodiment_id)
        if state_dropout is not None:
            feats = feats * (1 - state_dropout.to(feats.dtype))[:, None, None]
        return feats

    def velocity(self, vl_embeds, backbone_attention_mask, image_mask, state_features, noisy_actions,
                 t_discretized, embodiment_id, vl_index=None):
        """Flow-matching velocity for ``noisy_actions`` [B, H, max_action_dim]."""
        af = self.action_encoder(noisy_actions.to(state_features.dtype), t_discretized, embodiment_id)
        if self.position_embedding is not None:
            af = af + self.position_embedding.weight[: af.shape[1]].unsqueeze(0).to(af.dtype)
        use_mask = self.cfg.use_alternate_vl_dit or self.cfg.strict_vl_padding_mask
        x = torch.cat([state_features, af], dim=1)
        b, n = x.shape[:2]
        na = aligned_length(n) if self.cfg.align_seq_lengths else n
        hidden_mask = None
        if na != n:  # pad tokens at the end: masked as keys, outputs dropped
            x = F.pad(x, (0, 0, 0, na - n))
            hidden_mask = (torch.arange(na, device=x.device) < n)[None, :].expand(b, na)
        out = self.model(x, vl_embeds, t_discretized,
                         encoder_attention_mask=backbone_attention_mask if use_mask else None, image_mask=image_mask,
                         hidden_attention_mask=hidden_mask, vl_index=vl_index)
        out = out[:, n - noisy_actions.shape[1]: n]
        return self.action_decoder(out, embodiment_id)

    @torch.no_grad()
    def sample_actions(self, vl_embeds, backbone_attention_mask, image_mask, state_features, embodiment_id, noise=None,
                       vl_index=None):
        """Euler integration of the flow (inference) -> normalized actions [B, H, max_action_dim]."""
        c = self.cfg
        b = vl_embeds.shape[0]
        actions = noise if noise is not None else torch.randn(b, c.action_horizon, c.max_action_dim, device=vl_embeds.device)
        actions = actions.float()
        n = c.num_inference_timesteps
        for step in range(n):
            ts = torch.full((b,), int(step / float(n) * c.num_timestep_buckets), device=vl_embeds.device, dtype=torch.long)
            v = self.velocity(vl_embeds, backbone_attention_mask, image_mask, state_features, actions, ts, embodiment_id,
                              vl_index)
            actions = actions + (1.0 / n) * v.float()
        return actions
