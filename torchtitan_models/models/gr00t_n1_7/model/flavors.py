"""GR00T N1.7 model flavors.

``gr00t-n1.7-3b`` reproduces ``nvidia/GR00T-N1.7-3B`` (``config.json``): Cosmos-Reason2-2B
(= Qwen3-VL-2B architecture) backbone truncated to ``select_layer=16`` LLM layers, a 4-block VL
self-attention and a 32-block AlternateVLDiT action head. ``debugmodel`` is a tiny random-init
variant for unit / integration tests. ``build_model_config(flavor, layers=N)`` truncates every
stack to N blocks (reduced numerics tests; pretrained weights of the kept blocks still load).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import partial

import torch.nn as nn

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.common import Linear
from torchtitan.models.common.embedding import Embedding
from torchtitan.models.common.nn_modules import LayerNorm, RMSNorm

from torchtitan_models.models.gr00t_n1_7.model import action_head as ah
from torchtitan_models.models.gr00t_n1_7.model import backbone as bb
from torchtitan_models.models.gr00t_n1_7.model.model import Gr00tN1d7Model

__all__ = ["MODEL_FLAVORS", "build_model_config", "Gr00tFlavor"]

_LINEAR_INIT = {"weight": partial(nn.init.trunc_normal_, std=0.02), "bias": nn.init.zeros_}
_NORM_INIT = {"weight": nn.init.ones_, "bias": nn.init.zeros_}
_EMBED_INIT = {"weight": partial(nn.init.normal_, std=0.02)}
_CAT_INIT = {"W": partial(nn.init.normal_, std=0.02), "b": nn.init.zeros_}


def _lin(i: int, o: int, bias: bool = True) -> Linear.Config:
    # inplace_wgrad_accum must be off for torch.compile regions.
    return Linear.Config(in_features=i, out_features=o, bias=bias, inplace_wgrad_accum=False, param_init=_LINEAR_INIT)


def _ln(d: int, eps: float = 1e-5, affine: bool = True) -> LayerNorm.Config:
    return LayerNorm.Config(normalized_shape=d, eps=eps, elementwise_affine=affine, param_init=_NORM_INIT if affine else None)


def _rms(d: int, eps: float) -> RMSNorm.Config:
    return RMSNorm.Config(normalized_shape=d, eps=eps, param_init={"weight": nn.init.ones_})


def _cat(n: int, i: int, o: int) -> ah.CategorySpecificLinear.Config:
    return ah.CategorySpecificLinear.Config(num_categories=n, input_dim=i, hidden_dim=o, param_init=_CAT_INIT)


@dataclass(frozen=True, kw_only=True)
class Gr00tFlavor:
    # vision (Qwen3-VL ViT)
    vision_depth: int = 24
    vision_hidden: int = 1024
    vision_intermediate: int = 4096
    vision_heads: int = 16
    vision_out_hidden: int = 2048
    num_position_embeddings: int = 2304
    deepstack_visual_indexes: tuple[int, ...] = (5, 11, 17)
    patch_size: int = 16
    temporal_patch_size: int = 2
    spatial_merge_size: int = 2
    image_grid_hw: tuple[int, int] = (16, 16)  # 256x256 images
    # text (Qwen3 with interleaved M-RoPE), truncated to text_layers
    vocab_size: int = 151936
    text_hidden: int = 2048
    text_intermediate: int = 6144
    text_layers: int = 16
    text_heads: int = 16
    text_kv_heads: int = 8
    head_dim: int = 128
    rms_eps: float = 1e-6
    rope_theta: float = 5_000_000.0
    mrope_section: tuple[int, int, int] = (24, 20, 20)
    image_token_id: int = 151655
    # action head
    hidden_size: int = 1024
    input_embedding_dim: int = 1536
    max_state_dim: int = 132
    max_action_dim: int = 132
    action_horizon: int = 40
    max_num_embodiments: int = 32
    max_seq_len: int = 1024
    dit_layers: int = 32
    dit_heads: int = 32
    dit_head_dim: int = 48
    dit_output_dim: int = 1024
    attend_text_every_n_blocks: int = 2
    vlsa_layers: int = 4
    vlsa_heads: int = 32
    vlsa_head_dim: int = 64
    dropout: float = 0.2


def _vision(f: Gr00tFlavor) -> bb.Qwen3VLVisionModel.Config:
    d, merged = f.vision_hidden, f.vision_hidden * f.spatial_merge_size**2

    def merger(post: bool) -> bb.VisionPatchMerger.Config:
        return bb.VisionPatchMerger.Config(
            merged_hidden_size=merged, use_postshuffle_norm=post, norm=_ln(merged if post else d, 1e-6),
            linear_fc1=_lin(merged, merged), linear_fc2=_lin(merged, f.vision_out_hidden))

    block = bb.VisionBlock.Config(
        norm1=_ln(d, 1e-6), norm2=_ln(d, 1e-6),
        attn=bb.VisionAttention.Config(num_heads=f.vision_heads, qkv=_lin(d, 3 * d), proj=_lin(d, d)),
        mlp=bb.VisionMLP.Config(linear_fc1=_lin(d, f.vision_intermediate), linear_fc2=_lin(f.vision_intermediate, d)))
    deepstack = tuple(i for i in f.deepstack_visual_indexes if i < f.vision_depth)
    return bb.Qwen3VLVisionModel.Config(
        hidden_size=d, num_heads=f.vision_heads, num_position_embeddings=f.num_position_embeddings,
        spatial_merge_size=f.spatial_merge_size, rope_theta=10000.0, grid_hw=f.image_grid_hw,
        in_channels=3, temporal_patch_size=f.temporal_patch_size, patch_size=f.patch_size,
        deepstack_visual_indexes=deepstack,
        patch_embed=bb.VisionPatchEmbed.Config(proj=_lin(3 * f.temporal_patch_size * f.patch_size**2, d)),
        pos_embed=Embedding.Config(num_embeddings=f.num_position_embeddings, embedding_dim=d, param_init=_EMBED_INIT),
        blocks=[replace(block) for _ in range(f.vision_depth)],
        merger=merger(False), deepstack_merger_list=[merger(True) for _ in deepstack])


def _text(f: Gr00tFlavor) -> bb.Qwen3VLTextModel.Config:
    h, hd = f.text_hidden, f.head_dim
    layer = bb.TextDecoderLayer.Config(
        self_attn=bb.TextAttention.Config(
            num_heads=f.text_heads, num_kv_heads=f.text_kv_heads, head_dim=hd,
            q_proj=_lin(h, f.text_heads * hd, False), k_proj=_lin(h, f.text_kv_heads * hd, False),
            v_proj=_lin(h, f.text_kv_heads * hd, False), o_proj=_lin(f.text_heads * hd, h, False),
            q_norm=_rms(hd, f.rms_eps), k_norm=_rms(hd, f.rms_eps)),
        mlp=bb.TextMLP.Config(gate_proj=_lin(h, f.text_intermediate, False), up_proj=_lin(h, f.text_intermediate, False),
                              down_proj=_lin(f.text_intermediate, h, False)),
        input_layernorm=_rms(h, f.rms_eps), post_attention_layernorm=_rms(h, f.rms_eps))
    return bb.Qwen3VLTextModel.Config(
        head_dim=hd, rope_theta=f.rope_theta, mrope_section=f.mrope_section, final_norm=False,
        embed_tokens=Embedding.Config(num_embeddings=f.vocab_size, embedding_dim=h, param_init=_EMBED_INIT),
        layers=[replace(layer) for _ in range(f.text_layers)], norm=_rms(h, f.rms_eps))


def _block(dim: int, heads: int, head_dim: int, dropout: float, *, cross_dim: int | None, ada: bool) -> ah.BasicTransformerBlock.Config:
    inner = heads * head_dim
    kv = cross_dim if cross_dim is not None else dim
    norm1 = (ah.AdaLayerNorm.Config(linear=_lin(dim, 2 * dim), norm=_ln(dim, 1e-5, affine=False)) if ada
             else _ln(dim, 1e-5, affine=True))
    return ah.BasicTransformerBlock.Config(
        cross_attention=cross_dim is not None, dropout=dropout, final_dropout=True, norm1=norm1,
        attn1=ah.Attention.Config(heads=heads, dropout=dropout, to_q=_lin(dim, inner), to_k=_lin(kv, inner),
                                  to_v=_lin(kv, inner), to_out=_lin(inner, dim)),
        norm3=_ln(dim, 1e-5, affine=not ada),
        ff=ah.FeedForward.Config(dropout=dropout, final_dropout=True,
                                 proj_in=ah.GELUProj.Config(proj=_lin(dim, 4 * dim)), proj_out=_lin(4 * dim, dim)))


def _action_head(f: Gr00tFlavor) -> ah.Gr00tActionHead.Config:
    dit_dim = f.dit_heads * f.dit_head_dim
    n, e = f.max_num_embodiments, f.input_embedding_dim
    blocks = [_block(dit_dim, f.dit_heads, f.dit_head_dim, f.dropout,
                     cross_dim=None if idx % 2 == 1 else f.text_hidden, ada=True) for idx in range(f.dit_layers)]
    vlsa_dim = f.vlsa_heads * f.vlsa_head_dim
    vlsa = (ah.SelfAttentionTransformer.Config(transformer_blocks=[
        _block(vlsa_dim, f.vlsa_heads, f.vlsa_head_dim, f.dropout, cross_dim=None, ada=False) for _ in range(f.vlsa_layers)])
        if f.vlsa_layers > 0 else None)
    return ah.Gr00tActionHead.Config(
        action_horizon=f.action_horizon, max_action_dim=f.max_action_dim,
        model=ah.DiT.Config(
            alternate_vl=True, attend_text_every_n_blocks=f.attend_text_every_n_blocks,
            timestep_encoder=ah.TimestepEncoder.Config(timestep_embedder=ah.TimestepEmbedder.Config(
                linear_1=_lin(256, dit_dim), linear_2=_lin(dit_dim, dit_dim))),
            transformer_blocks=blocks, norm_out=_ln(dit_dim, 1e-6, affine=False),
            proj_out_1=_lin(dit_dim, 2 * dit_dim), proj_out_2=_lin(dit_dim, f.dit_output_dim)),
        state_encoder=ah.CategorySpecificMLP.Config(layer1=_cat(n, f.max_state_dim, f.hidden_size),
                                                    layer2=_cat(n, f.hidden_size, e)),
        action_encoder=ah.MultiEmbodimentActionEncoder.Config(
            hidden_size=e, W1=_cat(n, f.max_action_dim, e), W2=_cat(n, 2 * e, e), W3=_cat(n, e, e)),
        action_decoder=ah.CategorySpecificMLP.Config(layer1=_cat(n, f.dit_output_dim, f.hidden_size),
                                                     layer2=_cat(n, f.hidden_size, f.max_action_dim)),
        vlln=_ln(f.text_hidden), vl_self_attention=vlsa,
        position_embedding=Embedding.Config(num_embeddings=f.max_seq_len, embedding_dim=e, param_init=_EMBED_INIT))


def _gr00t_n1_7_3b() -> Gr00tFlavor:
    return Gr00tFlavor()


def _debugmodel() -> Gr00tFlavor:
    return Gr00tFlavor(
        vision_depth=3, vision_hidden=64, vision_intermediate=128, vision_heads=4, vision_out_hidden=128,
        num_position_embeddings=256, deepstack_visual_indexes=(0, 1),
        text_hidden=128, text_intermediate=256, text_layers=3, text_heads=4, text_kv_heads=2, head_dim=32,
        mrope_section=(6, 5, 5), hidden_size=64, input_embedding_dim=96, max_state_dim=16, max_action_dim=16,
        action_horizon=16, max_num_embodiments=4, max_seq_len=64, dit_layers=4, dit_heads=4, dit_head_dim=24,
        dit_output_dim=64, vlsa_layers=2, vlsa_heads=4, vlsa_head_dim=32)


MODEL_FLAVORS: dict[str, Callable[[], Gr00tFlavor]] = {
    "gr00t-n1.7-3b": _gr00t_n1_7_3b,
    "debugmodel": _debugmodel,
}


def build_model_config(
    flavor: str = "gr00t-n1.7-3b",
    *,
    parallelism: ParallelismConfig | None = None,
    layers: int | None = None,
    **model_overrides,
) -> Gr00tN1d7Model.Config:
    """Concrete ``Gr00tN1d7Model.Config`` for ``flavor``.

    Args:
        parallelism: only data parallelism (FSDP / HSDP) is supported; TP / CP / PP / EP
            degrees > 1 raise.
        layers: truncate every block stack (vision, LLM, VL self-attention, DiT) to this many
            blocks (reduced numerics tests).
        model_overrides: ``Gr00tN1d7Model.Config`` fields (e.g. ``tune_llm``, ``compile_mode``).
    """
    if parallelism is not None:
        for name in ("tensor_parallel_degree", "context_parallel_degree", "pipeline_parallel_degree",
                     "expert_parallel_degree"):
            if getattr(parallelism, name, 1) not in (1, -1):
                raise ValueError(f"GR00T N1.7 supports data parallelism only ({name}={getattr(parallelism, name)})")
    if flavor not in MODEL_FLAVORS:
        raise ValueError(f"unknown flavor {flavor!r}; available: {sorted(MODEL_FLAVORS)}")
    f = MODEL_FLAVORS[flavor]()
    if layers is not None:
        f = replace(f, vision_depth=layers, text_layers=layers, dit_layers=layers, vlsa_layers=layers)
    return Gr00tN1d7Model.Config(
        backbone=bb.Qwen3VLBackbone.Config(image_token_id=f.image_token_id, visual=_vision(f), language_model=_text(f)),
        action_head=_action_head(f),
        **model_overrides,
    )
