"""GR00T N1.6 torchtitan model: Eagle-Block2A-2B-v2 backbone + flow-matching action head.

Same lifecycle and training data flow as N1.7 (``Gr00tN1d7Model``, which this class extends):
built on the meta device -> ``parallelize`` (compile regions, FSDP2) -> ``to_empty`` ->
``init_states`` -> pretrained weights through ``Gr00tN1d6StateDictAdapter``. Flow-matching noise,
time and state dropout are drawn on the host in ``preprocess_inputs``.

Differences from N1.7:

* backbone: SigLIP2 + ``mlp1`` + Qwen3-1.7B (``model/eagle.py``), 1-D RoPE (no position ids in the
  batch), features after the final RMSNorm;
* trainability: NVIDIA's fine-tune keeps the VLM frozen except the top ``tune_top_llm_layers=4``
  LLM layers (trained in fp32, like ``backbone_trainable_params_fp32``). The frozen part is stored
  in ``backbone_dtype`` and replicated (not sharded); the trainable LLM layers are FSDP units;
* state dropout replaces state features by a learned ``mask_token``;
* no VL self-attention.

Batch contract (see ``torchtitan_models.models.gr00t_n1_6.data.collator``)::

    input_ids          [B, S]        int    prompt with expanded <IMG_CONTEXT> tokens (left padded)
    attention_mask     [B, S]        bool   True for real tokens
    pixel_values       [B*V*P, 588]  float  14x14x3 patches, (py, px, c) order, P = 18 * 18
    image_token_index  [B, S]        int    row of the merged image embedding per image token
    state              [B, 1, Ds]    float  normalized + zero-padded state
    labels (action)    [B, H, Da]    float  normalized + zero-padded action chunk
    action_mask        [B, H, Da]    float  1 for valid (step, dim)
    embodiment_id      [B]           int    projector index (libero_panda = 2)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Self

import torch
from torch import nn

from torchtitan.config import TORCH_DTYPE_MAP, TrainingConfig
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.activation_remat import ActivationRematConfig
from torchtitan.distributed.local_compile import apply_local_compile
from torchtitan.distributed.parallelism_context import ParallelismContext
from torchtitan.distributed.spmd_types import annotate_replicated_parameters
from torchtitan.models.base import BaseModel

from torchtitan_models.models.gr00t_n1_6.model.action_head import Gr00tN1d6ActionHead
from torchtitan_models.models.gr00t_n1_6.model.eagle import EagleBackbone
from torchtitan_models.models.gr00t_n1_6.model.state_dict_adapter import Gr00tN1d6StateDictAdapter
from torchtitan_models.models.gr00t_n1_7.model.action_head import vl_kv_index
from torchtitan_models.models.gr00t_n1_7.model.model import Gr00tN1d7Model

MODEL_INPUT_KEYS = ("input_ids", "attention_mask", "pixel_values", "image_token_index", "state", "embodiment_id")
COMPILE_MODES = ("auto", "none", "blocks", "head_blocks")
logger = logging.getLogger(__name__)


class Gr00tN1d6Model(Gr00tN1d7Model):
    state_dict_adapter_cls = Gr00tN1d6StateDictAdapter
    model_input_keys = MODEL_INPUT_KEYS

    @dataclass(kw_only=True, slots=True)
    class Config(Gr00tN1d7Model.Config):
        backbone: EagleBackbone.Config
        action_head: Gr00tN1d6ActionHead.Config
        state_dropout_prob: float = 0.0
        """Probability of replacing the state features by ``mask_token`` (training only). The base
        checkpoint's config has 0.0; NVIDIA's LIBERO-10 fine-tune uses 0.8."""
        tune_top_llm_layers: int = 4
        """Trainable LLM layers at the top of the (otherwise frozen) LLM (N1.6 config.json: 4)."""
        compile_mode: str = "auto"
        """``torch.compile`` regions: ``auto`` (= ``head_blocks`` when the vision tower is frozen,
        else ``none``) | ``none`` | ``blocks`` (every transformer block) | ``head_blocks`` (the
        frozen backbone prefix as one graph + each trainable LLM layer + each action-head block)."""
        flops_prompt_len: int = 200
        flops_num_images: int = 2

        def get_nparams_and_flops(self, model: nn.Module, seq_len: int) -> tuple[int, int]:
            """(parameter count, training FLOPs per *sample*; one sample = one "token")."""
            del seq_len
            n_total = sum(p.numel() for p in model.parameters())
            bb, ah = model.backbone, model.action_head
            n_vis = sum(p.numel() for p in bb.vision_model.parameters()) + sum(p.numel() for p in bb.mlp1.parameters())
            layers = list(bb.language_model.layers)
            k = bb.cfg.trainable_top_layers
            n_frozen = sum(p.numel() for layer in layers[: len(layers) - k] for p in layer.parameters())
            n_train = sum(p.numel() for layer in layers[len(layers) - k:] for p in layer.parameters())
            n_dit = sum(p.numel() for p in ah.model.parameters())
            gh, gw = self.backbone.grid_hw
            vis_tok = self.flops_num_images * gh * gw
            vis_mult = 6 if self.tune_visual else 2
            flops = vis_mult * n_vis * vis_tok + 2 * n_frozen * self.flops_prompt_len
            flops += 6 * n_train * self.flops_prompt_len + 6 * n_dit * (1 + self.action_head.action_horizon)
            return n_total, int(flops)

    def __init__(self, config: Config):
        BaseModel.__init__(self)
        config.backbone.trainable_top_layers = self._trainable_top_layers(config)
        self.config = config
        self.backbone = config.backbone.build()
        self.action_head = config.action_head.build()
        self.apply_trainability()
        dtype = TORCH_DTYPE_MAP[config.backbone_dtype]
        for m in self.frozen_backbone_modules():
            m.to(dtype)

    # ------------------------------------------------------------------ trainability
    @staticmethod
    def _trainable_top_layers(c: Config) -> int:
        n = len(c.backbone.language_model.layers)
        return n if c.tune_llm or c.tune_visual else min(max(c.tune_top_llm_layers, 0), n)

    @property
    def backbone_frozen(self) -> bool:
        return not any(p.requires_grad for p in self.backbone.parameters())

    def frozen_backbone_modules(self) -> list[nn.Module]:
        """Backbone leaves without trainable parameters (stored in ``backbone_dtype``)."""
        bb = self.backbone
        mods = [bb.vision_model, bb.mlp1, bb.language_model.embed_tokens, bb.language_model.norm,
                *bb.language_model.layers]
        return [m for m in mods if not any(p.requires_grad for p in m.parameters())]

    def apply_trainability(self) -> None:
        """Isaac-GR00T n1d6 ``EagleBackbone.set_trainable_parameters`` + ``Gr00tN1d6ActionHead``."""
        c, ah, bb = self.config, self.action_head, self.backbone
        self.requires_grad_(True)
        bb.language_model.requires_grad_(c.tune_llm)
        bb.vision_model.requires_grad_(c.tune_visual)
        bb.mlp1.requires_grad_(c.tune_visual)
        if c.tune_top_llm_layers > 0:
            for layer in bb.language_model.layers[-c.tune_top_llm_layers:]:
                layer.requires_grad_(True)
        if not c.tune_projector:
            for m in (ah.state_encoder, ah.action_encoder, ah.action_decoder, ah.position_embedding):
                if m is not None:
                    m.requires_grad_(False)
            if ah.mask_token is not None:
                ah.mask_token.requires_grad_(False)
        if not c.tune_diffusion_model:
            ah.model.requires_grad_(False)
        if not c.tune_vlln:
            ah.vlln.requires_grad_(False)

    def set_frozen_modules_to_eval(self) -> None:
        if not self.training:
            return
        c, bb, ah = self.config, self.backbone, self.action_head
        if not c.tune_llm:
            bb.language_model.eval()
        if not c.tune_visual:
            bb.vision_model.eval()
            bb.mlp1.eval()
        if not c.tune_projector:
            for m in (ah.state_encoder, ah.action_encoder, ah.action_decoder):
                m.eval()
        if not c.tune_diffusion_model:
            ah.model.eval()

    # ------------------------------------------------------------------ parallelism
    def resolved_compile_mode(self) -> str:
        mode = self.config.compile_mode
        if mode not in COMPILE_MODES:
            raise ValueError(f"unknown compile_mode {mode!r}; expected one of {COMPILE_MODES}")
        if mode == "auto":
            return "none" if self.config.tune_visual else "head_blocks"
        return mode

    def parallelize(
        self,
        *,
        parallelism_context: ParallelismContext,
        training: TrainingConfig,
        parallelism: ParallelismConfig,
        local_compile_regions: list[str],
        activation_remat: ActivationRematConfig | None,
        dump_folder: str,
    ) -> Self:
        del dump_folder
        apply_local_compile(local_compile_regions)
        mode, backend = self.resolved_compile_mode(), self.config.compile_backend
        bb = self.backbone
        if mode == "blocks":
            for block in self.action_head.blocks() + bb.blocks():
                block.compile(backend=backend, dynamic=False)
        if mode == "head_blocks":
            if self.config.tune_visual:
                raise ValueError("compile_mode=head_blocks needs a frozen vision tower")
            bb.forward_frozen = torch.compile(bb.forward_frozen, backend=backend, dynamic=False)
            for block in bb.trainable_blocks() + self.action_head.blocks():
                block.compile(backend=backend, dynamic=False)
        with parallelism_context.activate_spmd():
            self._parallelize(parallelism_context)
            if activation_remat is not None:
                raise NotImplementedError("activation remat is not wired for GR00T N1.6")
            annotate_replicated_parameters(self, parallelism_context)
            self._apply_fsdp(parallelism_context=parallelism_context, training=training, parallelism=parallelism)
        return self

    def _apply_fsdp(self, *, parallelism_context: ParallelismContext, training: TrainingConfig,
                    parallelism: ParallelismConfig) -> None:
        from torch.distributed.fsdp import CPUOffloadPolicy, MixedPrecisionPolicy, fully_shard

        from torchtitan.distributed.fsdp import (
            disable_fsdp_gradient_division,
            get_fsdp_reshard_after_forward_policy,
            resolve_fsdp_mesh,
        )

        dp_mesh, dp_mesh_dims = resolve_fsdp_mesh(parallelism_context)
        cfg: dict[str, Any] = {
            "mesh": dp_mesh,
            "mp_policy": MixedPrecisionPolicy(
                param_dtype=TORCH_DTYPE_MAP[training.mixed_precision_param],
                reduce_dtype=TORCH_DTYPE_MAP[training.mixed_precision_reduce],
            ),
            "reshard_after_forward": get_fsdp_reshard_after_forward_policy(
                parallelism.fsdp_reshard_after_forward, pp_enabled=False
            ),
        }
        if dp_mesh_dims is not None:
            cfg["dp_mesh_dims"] = dp_mesh_dims
        if training.enable_cpu_offload:
            cfg["offload_policy"] = CPUOffloadPolicy()
        # Frozen backbone parameters stay replicated (no gradients, nothing to shard or reduce).
        ignored = {p for p in self.backbone.parameters() if not p.requires_grad}
        for block in self.backbone.blocks():
            if any(p.requires_grad for p in block.parameters()):
                fully_shard(block, **cfg)
        ah = self.action_head
        stack = list(ah.model.transformer_blocks)
        n = self.config.fsdp_blocks_per_group or len(stack)
        for i in range(0, len(stack), n):
            group = stack[i: i + n]
            fully_shard(group if len(group) > 1 else group[0], **cfg)
        for mod in (ah.state_encoder, ah.action_encoder, ah.action_decoder):  # see N1.7 _apply_fsdp
            fully_shard(mod, **cfg)
        fully_shard(self, **cfg, ignored_params=ignored or None)
        disable_fsdp_gradient_division(self)

    # ------------------------------------------------------------------ forward pieces
    def backbone_features(self, batch: dict) -> torch.Tensor:
        args = (batch["input_ids"], batch["attention_mask"], batch["pixel_values"], batch["image_token_index"])
        if self.backbone_frozen:
            with torch.no_grad():
                return self.backbone(*args)
        return self.backbone(*args, frozen_prefix=not (self.config.tune_llm or self.config.tune_visual))

    def vl_index(self, batch: dict):
        ah = self.action_head.cfg
        if not (ah.align_seq_lengths and ah.use_alternate_vl_dit):
            return None
        r = self.config.backbone.mlp1.downsample
        n_img = batch["pixel_values"].shape[0] // (r * r) // batch["input_ids"].shape[0]
        return vl_kv_index(self.image_mask(batch), batch["attention_mask"], n_img)

    @torch.no_grad()
    def get_action(self, batch: dict, noise: torch.Tensor | None = None, *, drop_state: bool = False) -> torch.Tensor:
        """Inference (see N1.7). ``drop_state=True`` feeds ``mask_token`` instead of the state, as for the
        state-dropped training samples."""
        ah = self.action_head
        feats = self.backbone_features(batch)
        vl = ah.encode_vl(feats.to(ah.compute_dtype), batch["attention_mask"])
        b = batch["state"].shape[0]
        drop = torch.ones(b, device=batch["state"].device) if drop_state else None
        sf = ah.encode_state(batch["state"], batch["embodiment_id"], drop)
        return ah.sample_actions(vl, batch["attention_mask"], self.image_mask(batch), sf, batch["embodiment_id"], noise,
                                 self.vl_index(batch))

