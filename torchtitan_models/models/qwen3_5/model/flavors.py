"""Qwen3.5 flavors for Trainium: torchtitan's own configs with the Neuron / CPU seams swapped in.

The model is torchtitan's ``Qwen35Model`` (``torchtitan.models.qwen3_5``) as ``Qwen35TrnModel`` (``model.py``:
per-block compile, FSDP2 on torch 2.14, row positions). ``build_model_config`` takes torchtitan's flavor config and
replaces, wherever they occur:

* full-attention inner attention (varlen / flex) -> ``CausalSDPA`` per row of ``seq_len`` tokens; with
  ``attn_fused`` the full-attention layers' ``Qwen35Attention`` / pre-norms -> ``RowQwen35Attention`` /
  ``NkiOffsetRMSNorm`` (fused NKI kernels on Neuron, ``model/attention.py``);
* GDN ``InnerGDN`` / ``GDNKernel`` (attn-gym) -> ``RowInnerGDN`` / ``ChunkGDNKernel`` (plain PyTorch);
* MoE ``RoutedExperts`` (grouped GEMM) -> ``StaticRoutedExperts`` (fixed expert capacity);
* vision flex attention over packed images -> ``ImageSDPA`` per image (every image ``image_size`` square);
* the vision patch merger's GELU -> exact, as Qwen3.5 (torchtitan 0.4 uses the tanh approximation there).

``layers`` / ``vision_layers`` keep the first N layers of each stack (``layers=4``: 3 GDN + 1 full attention,
the real repeating pattern). The batch layout is rows of ``seq_len`` tokens, one document per row.
"""

from __future__ import annotations

import dataclasses

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.common import Linear
from torchtitan.models.common.attention.gdn import GDN, InnerGDN
from torchtitan.models.common.moe.moe import RoutedExperts, TokenChoiceTopKRouter
from torchtitan.models.common.nn_modules import GELU
from torchtitan.models.common.vision_encoder import VisionAttention
from torchtitan.models.qwen3_5 import flavors as tt_flavors
from torchtitan.models.qwen3_5.model import Qwen35Attention

from torchtitan_models.models.qwen3_5.model.attention import NkiOffsetRMSNorm, RowQwen35Attention
from torchtitan_models.models.qwen3_5.model.gdn import ChunkGDNKernel, RowGDN, RowInnerGDN
from torchtitan_models.models.qwen3_5.kernels.gdn_nki import NkiGDNKernel
from torchtitan_models.models.qwen3_5.model.model import Qwen35TrnModel
from torchtitan_models.models.qwen3_5.model.moe import StaticRoutedExperts
from torchtitan_models.models.qwen3_5.model.vision import ImageSDPA, RowVisionEncoder
from torchtitan_models.models.smolvlm2.model.model import CausalSDPA

__all__ = ["build_model_config", "FLAVORS"]

FLAVORS = tuple(k for k in tt_flavors.MODEL_FLAVORS)


def _fields(cfg) -> dict:
    return {f.name: getattr(cfg, f.name) for f in dataclasses.fields(cfg)}


def _replace_all(root, cls, make) -> int:
    """Replace every nested config of type ``cls`` (exact type) by ``make(old)``; returns the count."""
    hits = [(parent, name) for _, cfg, parent, name in root.traverse(cls) if type(cfg) is cls and parent is not None]
    for parent, name in hits:
        old = parent[name] if isinstance(parent, list) else getattr(parent, name)
        new = make(old)
        if isinstance(parent, list):
            parent[name] = new
        else:
            setattr(parent, name, new)
    return len(hits)


def build_model_config(flavor: str = "35B-A3B", *, seq_len: int = 4096, parallelism: ParallelismConfig | None = None,
                       layers: int | None = None, vision_layers: int | None = None,
                       capacity_factor: float | None = 2.0, gdn_chunk: int = 64,
                       image_size: int = 448, router_aux_loss: bool = True, compile_mode: str = "blocks",
                       compile_backend: str = "neuron", gdn_kernel: str = "pytorch",
                       ep_ranks_per_token: float | None = None,
                       expert_kernel: str = "pytorch", dispatch_kernel: str = "pytorch",
                       gdn_rows_per_call: int | None = None, ep_chunks: int = 1,
                       gdn_epilogue: bool = False, attn_fused: bool = False) -> Qwen35TrnModel.Config:
    parallelism = parallelism or ParallelismConfig()
    for name in ("tensor_parallel_degree", "context_parallel_degree", "pipeline_parallel_degree"):
        if getattr(parallelism, name, 1) not in (1, -1):
            raise ValueError(f"FSDP + expert parallelism only for now ({name}={getattr(parallelism, name)})")
    cfg = tt_flavors.build_model_config(flavor, parallelism=parallelism, seq_len=seq_len)
    if layers is not None:
        cfg.layers = cfg.layers[:layers]
    if vision_layers is not None and cfg.vision_encoder is not None:
        cfg.vision_encoder.num_layers = vision_layers

    kernels = {"pytorch": ChunkGDNKernel, "nki": NkiGDNKernel}
    if gdn_kernel not in kernels:
        raise ValueError(f"gdn_kernel must be one of {sorted(kernels)}, got {gdn_kernel!r}")
    kernel_cls = kernels[gdn_kernel]
    _replace_all(cfg, GDN.Config, lambda old: RowGDN.Config(**_fields(old), fused_epilogue=gdn_epilogue))
    n_gdn = _replace_all(cfg, InnerGDN.Config, lambda old: RowInnerGDN.Config(
        **{**_fields(old), "kernel": kernel_cls.Config(seq_len=seq_len, chunk_size=gdn_chunk,
                                                       **_fields(old.kernel))}, seq_len=seq_len))
    n_exp = _replace_all(cfg, RoutedExperts.Config, lambda old: StaticRoutedExperts.Config(
        **_fields(old), capacity_factor=capacity_factor, ep_ranks_per_token=ep_ranks_per_token, ep_chunks=ep_chunks,
        expert_kernel=expert_kernel, dispatch_kernel=dispatch_kernel))
    text_attn = [layer.attention for layer in cfg.layers if hasattr(layer.attention, "inner_attention")
                 and not isinstance(layer.attention.inner_attention, RowInnerGDN.Config)]
    for attn in text_attn:
        old = attn.inner_attention
        attn.inner_attention = CausalSDPA.Config(seq_len=seq_len, **{k: v for k, v in _fields(old).items()
                                                                    if k in ("param_init", "sharding_config")})
    if attn_fused:  # full-attention layers: fused NKI attention + NKI pre-norms on Neuron
        for layer in cfg.layers:
            if type(layer.attention) is Qwen35Attention.Config:
                layer.attention = RowQwen35Attention.Config(**_fields(layer.attention))
                layer.attention_norm = NkiOffsetRMSNorm.Config(**_fields(layer.attention_norm))
                layer.ffn_norm = NkiOffsetRMSNorm.Config(**_fields(layer.ffn_norm))
    if not router_aux_loss:  # e.g. parity with Hugging Face's plain next-token loss
        for _, router, _, _ in cfg.traverse(TokenChoiceTopKRouter.Config):
            router.aux_loss = None
    ve = cfg.vision_encoder
    if ve is not None:
        if image_size % (ve.patch_size * ve.spatial_merge_size):
            raise ValueError(f"image_size {image_size} must be a multiple of {ve.patch_size * ve.spatial_merge_size}")
        patches = (image_size // ve.patch_size) ** 2
        cfg.vision_encoder = RowVisionEncoder.Config(**_fields(ve))
        # torchtitan 0.4's PatchMerger defaults to tanh GELU; Qwen3.5's merger (Hugging Face
        # Qwen3_5MoeVisionPatchMerger) uses exact GELU (the vision blocks' MLP uses tanh GELU on both sides).
        cfg.vision_encoder.merger.act_fn = GELU.Config(approximate="none")
        for _, attn, _, _ in cfg.vision_encoder.traverse(VisionAttention.Config):
            attn.inner_attention = ImageSDPA.Config(patches_per_image=patches)
    if n_gdn + len(text_attn) != len(cfg.layers) or n_exp != len(cfg.layers):
        raise RuntimeError(f"seam replacement mismatch: {n_gdn} GDN + {len(text_attn)} attention, {n_exp} MoE "
                           f"for {len(cfg.layers)} layers")
    # torchtitan's local-compile regions (loss, norms, RoPE, ...) are Inductor-compiled; on Trainium whole
    # blocks are compiled with the Neuron backend instead (Qwen35TrnModel.parallelize).
    cfg.local_compile_regions = []
    # torchtitan's in-place weight-gradient accumulation raises under tracing: Dynamo would break the compiled
    # blocks around every Linear (and fall back to eager there).
    for _, lin, _, _ in cfg.traverse(Linear.Config):
        lin.inplace_wgrad_accum = False
    return Qwen35TrnModel.Config(**_fields(cfg), compile_mode=compile_mode, compile_backend=compile_backend,
                                 gdn_rows_per_call=gdn_rows_per_call)
