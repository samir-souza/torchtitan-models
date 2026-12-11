"""``Qwen35TrnModel``: torchtitan's ``Qwen35Model`` with the training-time pieces Trainium needs.

* ``parallelize``: ``torch.compile(backend="neuron")`` per decoder layer and per vision block
  (``compile_mode="blocks"``; activation remat is traced inside each compiled block), then FSDP2 written out for
  torch 2.14 (torchtitan's ``apply_fsdp_to_decoder`` needs torch >= 2.15): the vision encoder as one unit (torchtitan's multimodal policy), one unit per decoder
  layer (stacked expert / gate-up weights shard their leading dims; with expert parallelism the routed experts
  shard over the expert-data-parallel mesh, as torchtitan), embeddings, final norm + head, root.
* ``preprocess_inputs``: one document stream per row of ``max_context_length`` tokens (Megatron-style packing,
  as the GB200 baseline: documents concatenated, positions ``0 .. S-1`` per row, no reset inside a row), unless
  the batch carries multimodal ``mrope_positions``; image tokens take the vision embeddings through static gather
  indices (``build_vision_bank_indices``) instead of host-synchronizing span lookups.
* ``_prepare_multimodal_embeds``: images only; the dummy video pass (an extra vision-encoder run per step that
  keeps unused video paths in the graph) is skipped: there is no video data.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Self

import torch

from torchtitan.config import TORCH_DTYPE_MAP, TrainingConfig
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.activation_remat import ActivationRematConfig
from torchtitan.distributed.parallelism_context import ParallelismContext
from torchtitan.models.common.multimodal import (
    add_zero_vision_dependency,
    build_dummy_vision_inputs,
    build_vision_bank_indices,
    gather_vision_embeds,
)
from torchtitan.models.qwen3_5.model import Qwen35Model

from .moe import StaticRoutedExperts

COMPILE_MODES = ("none", "blocks")


def _annotate_replicated(model: torch.nn.Module, parallelism_context: ParallelismContext) -> None:
    """torchtitan's ``annotate_replicated_parameters`` except the routed experts under expert parallelism (already
    typed per-rank on the EP mesh by ``_parallelize``)."""
    import spmd_types as spmd

    from torchtitan.distributed.spmd_types import set_current_spmd_mesh

    skip = set()
    if parallelism_context.ep_enabled:
        skip = {id(p) for m in model.modules() if isinstance(m, StaticRoutedExperts) for p in m.parameters()}
    with set_current_spmd_mesh(parallelism_context.spmd_dense_mesh()):
        for param in model.parameters():
            if id(param) not in skip:
                spmd.assert_type(param, spmd.R)


class Qwen35TrnModel(Qwen35Model):
    @dataclass(kw_only=True, slots=True)
    class Config(Qwen35Model.Config):
        compile_mode: str = "blocks"
        compile_backend: str = "neuron"
        skip_vision_text_only: bool = False
        """Text-only batches skip the vision encoder entirely (no zero-weight dummy pass): its parameters get no
        gradient. For text-only benchmarks matching a setup whose vision tower is built but never run."""

    def parallelize(self, *, parallelism_context: ParallelismContext, training: TrainingConfig,
                    parallelism: ParallelismConfig, local_compile_regions: list[str],
                    activation_remat: ActivationRematConfig | None, dump_folder: str) -> Self:
        mode = self.config.compile_mode
        if mode not in COMPILE_MODES:
            raise ValueError(f"unknown compile_mode {mode!r}; expected one of {COMPILE_MODES}")
        if mode == "blocks":
            # ``Module.compile`` compiles ``_call_impl``, so it traces whatever ``forward`` is at call time: with
            # activation remat (applied by super() below) that is torch_remat.checkpoint, traced as the checkpoint
            # HOP, so recompute happens inside the compiled graph and torch_remat's retained regions (routing,
            # expert counts, aux-loss metric) keep their semantics. (An eager checkpoint around a compiled forward
            # runs the block eagerly: torch.compile falls back under torch_remat's dispatch mode.)
            # Inside the HOP the block's SPMD mesh context pushes / pops a thread-local stack; dynamo refuses that
            # side effect under checkpoint (it would not be replayed in the recompute) and falls back to eager for
            # the whole block. The push / pop is balanced, so not replaying it is correct.
            torch._dynamo.config.skip_fwd_side_effects_in_bwd_under_checkpoint = True
            blocks = list(self.layers.values())
            if self.vision_encoder is not None:
                blocks += list(self.vision_encoder.layers.values())
            for block in blocks:
                block.compile(backend=self.config.compile_backend, dynamic=False)
        if parallelism_context.ep_enabled:  # resolved once here: no mesh lookups inside the compiled blocks
            ep_group = parallelism_context.get_mesh("ep").get_group()
            for m in self.modules():
                if isinstance(m, StaticRoutedExperts):
                    m.ep_group = ep_group
        return super().parallelize(parallelism_context=parallelism_context, training=training,
                                   parallelism=parallelism, local_compile_regions=local_compile_regions,
                                   activation_remat=activation_remat, dump_folder=dump_folder)

    def _apply_fsdp(self, *, parallelism_context: ParallelismContext, training: TrainingConfig,
                    parallelism: ParallelismConfig) -> None:
        from torch.distributed.fsdp import CPUOffloadPolicy, MixedPrecisionPolicy, fully_shard
        from torch.distributed.fsdp._fully_shard._fsdp_common import ShardPlacementResult
        from torch.distributed.tensor import Shard

        from torchtitan.distributed.fsdp import (
            disable_fsdp_gradient_division,
            get_fsdp_reshard_after_forward_policy,
            linear_param_shard_placements,
            resolve_fsdp_mesh,
            resolve_sparse_fsdp_mesh,
        )

        dp_mesh, dp_mesh_dims = resolve_fsdp_mesh(parallelism_context)
        cfg: dict[str, Any] = {
            "mesh": dp_mesh,
            "mp_policy": MixedPrecisionPolicy(param_dtype=TORCH_DTYPE_MAP[training.mixed_precision_param],
                                              reduce_dtype=TORCH_DTYPE_MAP[training.mixed_precision_reduce]),
            "reshard_after_forward": get_fsdp_reshard_after_forward_policy(parallelism.fsdp_reshard_after_forward,
                                                                           pp_enabled=False),
        }
        if dp_mesh_dims is not None:
            cfg["dp_mesh_dims"] = dp_mesh_dims
        if training.enable_cpu_offload:
            cfg["offload_policy"] = CPUOffloadPolicy()
        _annotate_replicated(self, parallelism_context)
        if self.vision_encoder is not None:
            fully_shard(self.vision_encoder, **cfg)
        expert_mesh_info = None
        if parallelism_context.ep_enabled:  # routed experts shard over the expert-data-parallel mesh
            from torch.distributed.fsdp._fully_shard._fsdp_init import _get_mesh_info

            edp_mesh, edp_mesh_dims = resolve_sparse_fsdp_mesh(parallelism_context)
            expert_mesh_info, dense_mesh_info = _get_mesh_info(edp_mesh, edp_mesh_dims), _get_mesh_info(dp_mesh,
                                                                                                         dp_mesh_dims)
        for layer in self.layers.values():
            stacked = linear_param_shard_placements(layer)
            routed = layer.feed_forward.routed_experts
            experts = {id(p) for p in routed.parameters()}
            if expert_mesh_info is None:
                # torchtitan's policy: routed experts shard the expert dim (``Shard(0)``) while the FSDP degree does
                # not exceed the expert count. (Sharding the stacked gate / up weight on its row dim instead, as the
                # generic stacked-Linear placement does, also breaks the HF load of the fused ``gate_up_proj``: the
                # up half is read from the wrong offset.)
                if dp_mesh.size() > routed.num_experts:
                    raise NotImplementedError(f"FSDP degree {dp_mesh.size()} > {routed.num_experts} experts: use "
                                              "expert parallelism")
                stacked = {**stacked, **{p: Shard(0) for p in routed.parameters()}}
                fully_shard(layer, **cfg, shard_placement_fn=stacked.get)
                continue

            def placement(param, stacked=stacked, experts=experts):
                if id(param) in experts:
                    return ShardPlacementResult(placement=Shard(0), mesh_info=expert_mesh_info)
                return ShardPlacementResult(placement=stacked.get(param, Shard(0)), mesh_info=dense_mesh_info)

            fully_shard(layer, **cfg, shard_placement_fn=placement)
        fully_shard(self.tok_embeddings, **cfg)
        # own unit: the chunked loss applies lm_head after the model's forward (torchtitan's decoder policy)
        fully_shard([self.norm, self.lm_head], **{**cfg, "reshard_after_forward": parallelism.fsdp_reshard_after_forward == "always"})
        fully_shard(self, **cfg)
        disable_fsdp_gradient_division(self)

    def preprocess_inputs(self, input_dict: dict[str, Any], *, parallelism_context: ParallelismContext,
                          parallelism: ParallelismConfig, **kwargs: Any):
        tokens = input_dict["input"]
        s = self.config.max_context_length
        if "mrope_positions" not in input_dict:
            input_dict["positions"] = torch.arange(s, device=tokens.device, dtype=torch.int64).repeat(tokens.shape[0] // s)
        special = input_dict.get("special_tokens")
        if input_dict.get("pixel_values") is not None and special is not None:
            input_dict["image_vision_bank_indices_T"] = build_vision_bank_indices(tokens,
                                                                                  placeholder_id=special["image_id"])
        return super().preprocess_inputs(input_dict, parallelism_context=parallelism_context,
                                         parallelism=parallelism, **kwargs)

    def _prepare_multimodal_embeds(self, tokens: torch.Tensor, *, pixel_values, pixel_values_videos, grid_thw,
                                   grid_thw_videos, special_tokens, image_vision_bank_indices_T,
                                   video_vision_bank_indices_T) -> torch.Tensor:
        del pixel_values_videos, grid_thw_videos, video_vision_bank_indices_T
        embeds = self.tok_embeddings(tokens) if self.tok_embeddings is not None else tokens
        if self.vision_encoder is None:
            return embeds
        if (pixel_values is None or grid_thw is None) and self.config.skip_vision_text_only:
            return embeds
        if pixel_values is None or grid_thw is None:  # text-only batch: keep the vision parameters in the graph
            g = self.vision_encoder.spatial_merge_size
            pv, thw = build_dummy_vision_inputs(patch_dim=self.vision_encoder.patch_embed.in_features,
                                                grid_thw=(1, g, g), device=embeds.device)
            vision, _ = self._get_vision_embeds(pv, grid_thw=thw)
            return add_zero_vision_dependency(embeds, vision)
        vision, _ = self._get_vision_embeds(pixel_values, grid_thw=grid_thw)
        if image_vision_bank_indices_T is None:
            image_vision_bank_indices_T = build_vision_bank_indices(tokens, placeholder_id=special_tokens["image_id"])
        return gather_vision_embeds(embeds, vision_bank_VD=vision, vision_bank_indices_T=image_vision_bank_indices_T)
