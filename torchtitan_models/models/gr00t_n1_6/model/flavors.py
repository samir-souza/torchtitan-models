"""GR00T N1.6 model flavors.

``gr00t-n1.6-3b`` reproduces ``nvidia/GR00T-N1.6-3B`` (``config.json``): Eagle-Block2A-2B-v2 =
SigLIP2 (27 layers, 1152 wide, patch 14, 252 px images) + 2x2 pixel-unshuffle MLP projector +
Qwen3-1.7B truncated to ``select_layer=16`` layers; a 32-block AlternateVLDiT action head (as N1.7,
without VL self-attention), 128-dim state / action, horizon 50. ``debugmodel`` is a tiny random-init
variant for unit / integration tests; ``build_model_config(flavor, layers=N)`` truncates every
stack to N blocks (reduced numerics tests; the kept pretrained blocks still load).

The Qwen3 decoder and action-head configs are built with the N1.7 flavor helpers.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, fields, replace
from functools import partial

import torch.nn as nn

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.common.embedding import Embedding

from torchtitan_models.models.gr00t_n1_6.model import eagle
from torchtitan_models.models.gr00t_n1_6.model.action_head import Gr00tN1d6ActionHead
from torchtitan_models.models.gr00t_n1_6.model.model import Gr00tN1d6Model
from torchtitan_models.models.gr00t_n1_7.model import flavors as n17

__all__ = ["MODEL_FLAVORS", "build_model_config", "Gr00tN1d6Flavor"]

_lin, _ln, _EMBED_INIT = n17._lin, n17._ln, n17._EMBED_INIT


@dataclass(frozen=True, kw_only=True)
class Gr00tN1d6Flavor:
    # vision (SigLIP2)
    vision_depth: int = 27
    vision_hidden: int = 1152
    vision_intermediate: int = 4304
    vision_heads: int = 16
    patch_size: int = 14
    num_patches: int = 256  # learned 16 x 16 position table
    image_size: int = 252  # Eagle smart_resize(256, factor 28)
    downsample: int = 2
    # text (Qwen3-1.7B), truncated to text_layers
    vocab_size: int = 151680
    text_hidden: int = 2048
    text_intermediate: int = 6144
    text_layers: int = 16
    text_heads: int = 16
    text_kv_heads: int = 8
    head_dim: int = 128
    rms_eps: float = 1e-6
    rope_theta: float = 1_000_000.0
    image_token_id: int = 151669
    # action head
    hidden_size: int = 1024
    input_embedding_dim: int = 1536
    max_state_dim: int = 128
    max_action_dim: int = 128
    action_horizon: int = 50
    max_num_embodiments: int = 32
    max_seq_len: int = 1024
    dit_layers: int = 32
    dit_heads: int = 32
    dit_head_dim: int = 48
    dit_output_dim: int = 1024
    attend_text_every_n_blocks: int = 2
    dropout: float = 0.2

    @property
    def grid(self) -> int:
        return self.image_size // self.patch_size


def _as_n17(f: Gr00tN1d6Flavor) -> n17.Gr00tFlavor:
    """The N1.7 flavor fields that describe the shared text decoder / action head."""
    return n17.Gr00tFlavor(
        vocab_size=f.vocab_size, text_hidden=f.text_hidden, text_intermediate=f.text_intermediate,
        text_layers=f.text_layers, text_heads=f.text_heads, text_kv_heads=f.text_kv_heads, head_dim=f.head_dim,
        rms_eps=f.rms_eps, rope_theta=f.rope_theta, mrope_section=(f.head_dim // 2, 0, 0),
        image_token_id=f.image_token_id, hidden_size=f.hidden_size, input_embedding_dim=f.input_embedding_dim,
        max_state_dim=f.max_state_dim, max_action_dim=f.max_action_dim, action_horizon=f.action_horizon,
        max_num_embodiments=f.max_num_embodiments, max_seq_len=f.max_seq_len, dit_layers=f.dit_layers,
        dit_heads=f.dit_heads, dit_head_dim=f.dit_head_dim, dit_output_dim=f.dit_output_dim,
        attend_text_every_n_blocks=f.attend_text_every_n_blocks, vlsa_layers=0, dropout=f.dropout)


def _vision(f: Gr00tN1d6Flavor) -> eagle.Siglip2VisionModel.Config:
    d = f.vision_hidden
    layer = eagle.SiglipEncoderLayer.Config(
        layer_norm1=_ln(d, 1e-6), layer_norm2=_ln(d, 1e-6),
        self_attn=eagle.SiglipAttention.Config(num_heads=f.vision_heads, q_proj=_lin(d, d), k_proj=_lin(d, d),
                                               v_proj=_lin(d, d), out_proj=_lin(d, d)),
        mlp=eagle.SiglipMLP.Config(fc1=_lin(d, f.vision_intermediate), fc2=_lin(f.vision_intermediate, d)))
    return eagle.Siglip2VisionModel.Config(
        embeddings=eagle.SiglipEmbeddings.Config(
            num_patches=f.num_patches, grid_hw=(f.grid, f.grid),
            patch_embedding=_lin(3 * f.patch_size**2, d),
            position_embedding=Embedding.Config(num_embeddings=f.num_patches, embedding_dim=d, param_init=_EMBED_INIT)),
        encoder=eagle.SiglipEncoder.Config(layers=[replace(layer) for _ in range(f.vision_depth)]),
        post_layernorm=_ln(d, 1e-6))


def _backbone(f: Gr00tN1d6Flavor) -> eagle.EagleBackbone.Config:
    merged = f.vision_hidden * f.downsample**2
    text = n17._text(_as_n17(f))
    text.final_norm = True  # transformers 4.51 hidden_states[-1] (verified against the reference)
    return eagle.EagleBackbone.Config(
        image_token_id=f.image_token_id, grid_hw=(f.grid, f.grid), vision_model=_vision(f),
        mlp1=eagle.EagleProjector.Config(downsample=f.downsample, norm=_ln(merged, 1e-5),
                                         fc1=_lin(merged, f.text_hidden), fc2=_lin(f.text_hidden, f.text_hidden)),
        language_model=text)


def _action_head(f: Gr00tN1d6Flavor) -> Gr00tN1d6ActionHead.Config:
    base = n17._action_head(_as_n17(f))
    kw = {fl.name: getattr(base, fl.name) for fl in fields(base) if fl.name != "param_init"}
    return Gr00tN1d6ActionHead.Config(**kw, input_embedding_dim=f.input_embedding_dim, use_mask_token=True,
                                      param_init={"mask_token": partial(nn.init.normal_, std=0.02)})


def _gr00t_n1_6_3b() -> Gr00tN1d6Flavor:
    return Gr00tN1d6Flavor()


def _debugmodel() -> Gr00tN1d6Flavor:
    return Gr00tN1d6Flavor(
        vision_depth=2, vision_hidden=64, vision_intermediate=128, vision_heads=4,  # 252 px: the data pipeline's size
        text_hidden=128, text_intermediate=256, text_layers=3, text_heads=4, text_kv_heads=2, head_dim=32,
        hidden_size=64, input_embedding_dim=96, max_state_dim=16, max_action_dim=16, action_horizon=16,
        max_num_embodiments=4, max_seq_len=64, dit_layers=4, dit_heads=4, dit_head_dim=24, dit_output_dim=64)


MODEL_FLAVORS: dict[str, Callable[[], Gr00tN1d6Flavor]] = {
    "gr00t-n1.6-3b": _gr00t_n1_6_3b,
    "debugmodel": _debugmodel,
}


def build_model_config(
    flavor: str = "gr00t-n1.6-3b",
    *,
    parallelism: ParallelismConfig | None = None,
    layers: int | None = None,
    **model_overrides,
) -> Gr00tN1d6Model.Config:
    """Concrete ``Gr00tN1d6Model.Config`` for ``flavor`` (see the N1.7 ``build_model_config``)."""
    if parallelism is not None:
        for name in ("tensor_parallel_degree", "context_parallel_degree", "pipeline_parallel_degree",
                     "expert_parallel_degree"):
            if getattr(parallelism, name, 1) not in (1, -1):
                raise ValueError(f"GR00T N1.6 supports data parallelism only ({name}={getattr(parallelism, name)})")
    if flavor not in MODEL_FLAVORS:
        raise ValueError(f"unknown flavor {flavor!r}; available: {sorted(MODEL_FLAVORS)}")
    f = MODEL_FLAVORS[flavor]()
    if layers is not None:
        f = replace(f, vision_depth=layers, text_layers=layers, dit_layers=layers)
    return Gr00tN1d6Model.Config(backbone=_backbone(f), action_head=_action_head(f), **model_overrides)
