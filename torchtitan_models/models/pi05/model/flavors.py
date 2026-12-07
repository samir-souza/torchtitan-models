"""π0.5 model flavors.

``pi05`` is openpi's ``Pi0Config(pi05=True)``: PaliGemma = SigLIP So400m/14 (27 layers, 1152 wide,
224 px -> 256 tokens) + linear projector + Gemma 2B (18 layers, 2048 wide, 8 heads, 1 KV head,
head_dim 256, MLP 16384); action expert Gemma 300M (18 layers, 1024 wide, MLP 4096, adaRMS); action
dim 32. ``action_horizon`` is 10 for openpi's ``pi05_libero`` (50 for the base config).
``debugmodel`` is a tiny random-init variant. ``layers=N`` truncates every stack.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import partial

import torch.nn as nn

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.common import Linear
from torchtitan.models.common.embedding import Embedding

from torchtitan_models.models.common import siglip
from torchtitan_models.models.gr00t_n1_7.model import flavors as n17
from torchtitan_models.models.pi05.model import gemma as g
from torchtitan_models.models.pi05.model.model import Pi05Model

__all__ = ["MODEL_FLAVORS", "build_model_config", "Pi05Flavor"]

_lin, _ln, _EMBED_INIT = n17._lin, n17._ln, n17._EMBED_INIT


def _nb(i: int, o: int) -> Linear.Config:
    return _lin(i, o, bias=False)


def _rms(d: int, cond: int | None = None) -> g.GemmaRMSNorm.Config:
    if cond is None:
        return g.GemmaRMSNorm.Config(dim=d, param_init={"weight": nn.init.zeros_})
    zero = {"weight": nn.init.zeros_, "bias": nn.init.zeros_}  # openpi: adaRMS dense starts at zero
    return g.GemmaRMSNorm.Config(dim=d, dense=Linear.Config(in_features=cond, out_features=3 * d, bias=True,
                                                            inplace_wgrad_accum=False, param_init=zero))


@dataclass(frozen=True, kw_only=True)
class GemmaSpec:
    width: int
    depth: int
    mlp_dim: int
    num_heads: int = 8
    num_kv_heads: int = 1
    head_dim: int = 256


@dataclass(frozen=True, kw_only=True)
class Pi05Flavor:
    vision_depth: int = 27
    vision_hidden: int = 1152
    vision_intermediate: int = 4304
    vision_heads: int = 16
    patch_size: int = 14
    image_size: int = 224
    vocab_size: int = 257152
    vlm: GemmaSpec = GemmaSpec(width=2048, depth=18, mlp_dim=16384)
    expert: GemmaSpec = GemmaSpec(width=1024, depth=18, mlp_dim=4096)
    action_dim: int = 32
    action_horizon: int = 10


def _layer(s: GemmaSpec, cond: int | None) -> g.GemmaLayer.Config:
    inner, kv = s.num_heads * s.head_dim, s.num_kv_heads * s.head_dim
    return g.GemmaLayer.Config(
        input_layernorm=_rms(s.width, cond), post_attention_layernorm=_rms(s.width, cond),
        self_attn=g.GemmaAttention.Config(num_heads=s.num_heads, num_kv_heads=s.num_kv_heads, head_dim=s.head_dim,
                                          q_proj=_nb(s.width, inner), k_proj=_nb(s.width, kv),
                                          v_proj=_nb(s.width, kv), o_proj=_nb(inner, s.width)),
        mlp=g.GemmaMLP.Config(gate_proj=_nb(s.width, s.mlp_dim), up_proj=_nb(s.width, s.mlp_dim),
                              down_proj=_nb(s.mlp_dim, s.width)))


def _vision(f: Pi05Flavor) -> siglip.Siglip2VisionModel.Config:
    d, grid = f.vision_hidden, f.image_size // f.patch_size
    layer = siglip.SiglipEncoderLayer.Config(
        layer_norm1=_ln(d, 1e-6), layer_norm2=_ln(d, 1e-6),
        self_attn=siglip.SiglipAttention.Config(num_heads=f.vision_heads, q_proj=_lin(d, d), k_proj=_lin(d, d),
                                               v_proj=_lin(d, d), out_proj=_lin(d, d)),
        mlp=siglip.SiglipMLP.Config(fc1=_lin(d, f.vision_intermediate), fc2=_lin(f.vision_intermediate, d)))
    return siglip.Siglip2VisionModel.Config(
        embeddings=siglip.SiglipEmbeddings.Config(
            num_patches=grid * grid, grid_hw=(grid, grid), patch_embedding=_lin(3 * f.patch_size**2, d),
            position_embedding=Embedding.Config(num_embeddings=grid * grid, embedding_dim=d, param_init=_EMBED_INIT)),
        encoder=siglip.SiglipEncoder.Config(layers=[replace(layer) for _ in range(f.vision_depth)]),
        post_layernorm=_ln(d, 1e-6))


def _pi05() -> Pi05Flavor:
    return Pi05Flavor()


def _debugmodel() -> Pi05Flavor:
    return Pi05Flavor(vision_depth=2, vision_hidden=64, vision_intermediate=128, vision_heads=4, vocab_size=257152,
                      vlm=GemmaSpec(width=128, depth=2, mlp_dim=256, num_heads=4, head_dim=32),
                      expert=GemmaSpec(width=64, depth=2, mlp_dim=128, num_heads=4, head_dim=32))


MODEL_FLAVORS: dict[str, Callable[[], Pi05Flavor]] = {"pi05": _pi05, "debugmodel": _debugmodel}


def build_model_config(flavor: str = "pi05", *, parallelism: ParallelismConfig | None = None, layers: int | None = None,
                       action_horizon: int | None = None, **model_overrides) -> Pi05Model.Config:
    if parallelism is not None:
        for name in ("tensor_parallel_degree", "context_parallel_degree", "pipeline_parallel_degree",
                     "expert_parallel_degree"):
            if getattr(parallelism, name, 1) not in (1, -1):
                raise ValueError(f"π0.5 supports data parallelism only ({name}={getattr(parallelism, name)})")
    if flavor not in MODEL_FLAVORS:
        raise ValueError(f"unknown flavor {flavor!r}; available: {sorted(MODEL_FLAVORS)}")
    f = MODEL_FLAVORS[flavor]()
    if layers is not None:
        f = replace(f, vision_depth=layers, vlm=replace(f.vlm, depth=layers), expert=replace(f.expert, depth=layers))
    if action_horizon is not None:
        f = replace(f, action_horizon=action_horizon)
    if f.vlm.depth != f.expert.depth or f.vlm.head_dim != f.expert.head_dim or f.vlm.num_kv_heads != f.expert.num_kv_heads:
        raise ValueError("the joint attention needs equal depth, head_dim and KV heads in both experts")
    e = f.expert.width
    return Pi05Model.Config(
        vision_tower=_vision(f),
        projector=_lin(f.vision_hidden, f.vlm.width),
        embed_tokens=Embedding.Config(num_embeddings=f.vocab_size, embedding_dim=f.vlm.width,
                                      param_init={"weight": partial(nn.init.normal_, std=0.02)}),
        blocks=[g.Pi05Block.Config(vlm=_layer(f.vlm, None), expert=_layer(f.expert, e)) for _ in range(f.vlm.depth)],
        vlm_norm=_rms(f.vlm.width), expert_norm=_rms(e, e),
        action_in_proj=_lin(f.action_dim, e), action_out_proj=_lin(e, f.action_dim),
        time_mlp_in=_lin(e, e), time_mlp_out=_lin(e, e),
        action_dim=f.action_dim, action_horizon=f.action_horizon, head_dim=f.vlm.head_dim,
        **model_overrides,
    )
