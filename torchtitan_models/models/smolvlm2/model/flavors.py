"""SmolVLM2 model flavors.

``256m`` is ``HuggingFaceTB/SmolVLM2-256M-Video-Instruct``: SigLIP-base/16 at 512 px (12 layers, 768 wide,
12 heads, MLP 3072) + pixel shuffle 4 + Linear(12288 -> 576); SmolLM2-style Llama decoder (30 layers,
576 wide, 9 heads, 3 KV heads, head_dim 64, MLP 1536, RoPE theta 1e5, RMSNorm eps 1e-5), vocab 49280,
untied ``lm_head``. ``debugmodel`` is a tiny random-init variant. ``layers=N`` truncates both stacks.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import partial

import torch.nn as nn

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.common import CosSinRoPE, Linear
from torchtitan.models.common.config_utils import make_ffn_config, make_gqa_config
from torchtitan.models.common.decoder_sharding import (
    lm_head_sharding_config,
    norm_sharding_config,
    pre_lm_head_norm_sharding_config,
)
from torchtitan.models.common.embedding import Embedding
from torchtitan.models.common.param_init import depth_scaled_std
from torchtitan.models.common.vision_encoder_sharding import multimodal_token_embedding_sharding_config
from torchtitan.models.llama3.model import Llama3TransformerBlock

from torchtitan_models.models.common import siglip
from torchtitan_models.models.gr00t_n1_7.model import flavors as n17
from torchtitan_models.models.smolvlm2.model.model import CausalSDPA, LlamaRMSNorm, SmolVLM2Model, SmolVLMVisionEncoder

__all__ = ["MODEL_FLAVORS", "SmolVLM2Flavor", "build_model_config"]

_lin, _ln, _EMBED_INIT = n17._lin, n17._ln, n17._EMBED_INIT
_INIT = {"weight": partial(nn.init.trunc_normal_, std=0.02), "bias": nn.init.zeros_}


@dataclass(frozen=True, kw_only=True)
class SmolVLM2Flavor:
    vision_depth: int = 12
    vision_hidden: int = 768
    vision_intermediate: int = 3072
    vision_heads: int = 12
    image_size: int = 512
    patch_size: int = 16
    scale_factor: int = 4
    text_depth: int = 30
    text_hidden: int = 576
    text_intermediate: int = 1536
    text_heads: int = 9
    text_kv_heads: int = 3
    head_dim: int = 64
    rope_theta: float = 100_000.0
    rms_eps: float = 1e-5
    vocab_size: int = 49280
    image_token_id: int = 49190


def _vision(f: SmolVLM2Flavor) -> SmolVLMVisionEncoder.Config:
    d, grid = f.vision_hidden, f.image_size // f.patch_size
    layer = siglip.SiglipEncoderLayer.Config(
        layer_norm1=_ln(d, 1e-6), layer_norm2=_ln(d, 1e-6),
        # sdpa: 1024 patches per tile -> the fused Neuron flash kernel; ``matmul`` would materialize
        # [tiles, heads, 1024, 1024] fp32 scores (2 GB at 40 tiles)
        self_attn=siglip.SiglipAttention.Config(num_heads=f.vision_heads, q_proj=_lin(d, d), k_proj=_lin(d, d),
                                               v_proj=_lin(d, d), out_proj=_lin(d, d), attn_impl="sdpa"),
        mlp=siglip.SiglipMLP.Config(fc1=_lin(d, f.vision_intermediate), fc2=_lin(f.vision_intermediate, d)))
    return SmolVLMVisionEncoder.Config(
        embeddings=siglip.SiglipEmbeddings.Config(
            num_patches=grid * grid, grid_hw=(grid, grid), patch_embedding=_lin(3 * f.patch_size**2, d),
            position_embedding=Embedding.Config(num_embeddings=grid * grid, embedding_dim=d, param_init=_EMBED_INIT)),
        encoder=siglip.SiglipEncoder.Config(layers=[replace(layer) for _ in range(f.vision_depth)]),
        post_layernorm=_ln(d, 1e-6),
        connector=_lin(d * f.scale_factor**2, f.text_hidden, bias=False),
        scale_factor=f.scale_factor)


def _rms(f: SmolVLM2Flavor, sharding) -> LlamaRMSNorm.Config:
    return LlamaRMSNorm.Config(normalized_shape=f.text_hidden, eps=f.rms_eps, param_init={"weight": nn.init.ones_},
                               sharding_config=sharding)


def _text_layer(f: SmolVLM2Flavor, layer_id: int, seq_len: int) -> Llama3TransformerBlock.Config:
    out_init = {"weight": partial(nn.init.trunc_normal_, std=depth_scaled_std(0.02, layer_id)), "bias": nn.init.zeros_}
    norm = norm_sharding_config(enable_sp=False)
    return Llama3TransformerBlock.Config(
        attention_norm=_rms(f, norm), ffn_norm=_rms(f, norm),
        attention=make_gqa_config(
            dim=f.text_hidden, n_heads=f.text_heads, n_kv_heads=f.text_kv_heads, head_dim=f.head_dim,
            wqkv_param_init=_INIT, wo_param_init=out_init, inner_attention=CausalSDPA.Config(seq_len=seq_len),
            rope=CosSinRoPE.Config(dim=f.head_dim, max_context_length=seq_len, theta=f.rope_theta), enable_sp=False),
        feed_forward=make_ffn_config(dim=f.text_hidden, hidden_dim=f.text_intermediate, w13_param_init=_INIT,
                                     w2_param_init=out_init, enable_sp=False))


def _256m() -> SmolVLM2Flavor:
    return SmolVLM2Flavor()


def _debugmodel() -> SmolVLM2Flavor:
    return SmolVLM2Flavor(vision_depth=2, vision_hidden=64, vision_intermediate=128, vision_heads=4, text_depth=2,
                          text_hidden=64, text_intermediate=128, text_heads=4, text_kv_heads=2, head_dim=16)


MODEL_FLAVORS: dict[str, Callable[[], SmolVLM2Flavor]] = {"256m": _256m, "debugmodel": _debugmodel}


def build_model_config(flavor: str = "256m", *, seq_len: int = 512, parallelism: ParallelismConfig | None = None,
                       layers: int | None = None, **model_overrides) -> SmolVLM2Model.Config:
    """``seq_len``: tokens per row (one sample, right-padded); the fused Neuron attention needs a multiple of 512."""
    if parallelism is not None:
        for name in ("tensor_parallel_degree", "context_parallel_degree", "pipeline_parallel_degree",
                     "expert_parallel_degree"):
            if getattr(parallelism, name, 1) not in (1, -1):
                raise ValueError(f"SmolVLM2 supports data parallelism only ({name}={getattr(parallelism, name)})")
    if flavor not in MODEL_FLAVORS:
        raise ValueError(f"unknown flavor {flavor!r}; available: {sorted(MODEL_FLAVORS)}")
    f = MODEL_FLAVORS[flavor]()
    if layers is not None:
        f = replace(f, vision_depth=layers, text_depth=layers)
    cfg = SmolVLM2Model.Config(
        max_context_length=seq_len, dim=f.text_hidden, vocab_size=f.vocab_size,
        tok_embeddings=Embedding.Config(num_embeddings=f.vocab_size, embedding_dim=f.text_hidden,
                                        param_init=_EMBED_INIT,
                                        sharding_config=multimodal_token_embedding_sharding_config()),
        layers=[_text_layer(f, i, seq_len) for i in range(f.text_depth)],
        norm=_rms(f, pre_lm_head_norm_sharding_config(enable_sp=False)),
        lm_head=Linear.Config(in_features=f.text_hidden, out_features=f.vocab_size, bias=False,
                              param_init=_INIT, sharding_config=lm_head_sharding_config()),
        vision_encoder=_vision(f), image_token_id=f.image_token_id, **model_overrides)
    for _, lin, _, _ in cfg.traverse(Linear.Config):  # in-place weight-grad accumulation breaks compiled regions
        lin.inplace_wgrad_accum = False
    return cfg
