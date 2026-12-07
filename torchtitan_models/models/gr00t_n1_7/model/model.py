"""GR00T N1.7 torchtitan model: Qwen3-VL backbone + flow-matching action head.

Lifecycle (driven by the torchtitan training engine): built on the meta device from
``Gr00tN1d7Model.Config`` -> ``parallelize`` (compile regions, declarative module protocol,
FSDP2) -> ``to_empty`` -> ``init_states`` (``param_init`` on every sub-config, device buffers
via ``_init_self_buffers``) -> pretrained weights loaded by ``CheckpointManager`` through
``Gr00tStateDictAdapter`` (HF format).

Batch contract (see ``torchtitan_models.models.gr00t_n1_7.data.collator``)::

    input_ids          [B, S]        int    prompt with expanded <|image_pad|> tokens (left padded)
    attention_mask     [B, S]        bool   True for real tokens
    position_ids       [3, B, S]     int    M-RoPE positions
    pixel_values       [B*V*P, 1536] float  flattened 2x16x16x3 patches (Qwen2-VL processor order)
    image_token_index  [B, S]        int    row of merged image embedding per image token
    grid_hw            (gh, gw)      tuple  shared patch grid of every image
    state              [B, 1, Ds]    float  normalized + zero-padded state
    labels (action)    [B, H, Da]    float  normalized + zero-padded action chunk
    action_mask        [B, H, Da]    float  1 for valid (step, dim)
    embodiment_id      [B]           int    projector index (libero_sim = 2)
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
from torchtitan.models.base.module import Module

from torchtitan_models.models.gr00t_n1_7.model.action_head import Gr00tActionHead, profile_region, vl_kv_index
from torchtitan_models.models.gr00t_n1_7.model.backbone import Qwen3VLBackbone
from torchtitan_models.models.gr00t_n1_7.model.state_dict_adapter import Gr00tStateDictAdapter

MODEL_INPUT_KEYS = (
    "input_ids", "attention_mask", "position_ids", "pixel_values", "image_token_index", "grid_hw",
    "state", "embodiment_id",
)
logger = logging.getLogger(__name__)
COMPILE_MODES = ("auto", "none", "blocks", "backbone", "head_blocks", "head", "regions")


class Gr00tN1d7Model(BaseModel):
    supports_pipeline_parallel = False
    state_dict_adapter_cls = Gr00tStateDictAdapter
    model_input_keys = MODEL_INPUT_KEYS

    @dataclass(kw_only=True, slots=True)
    class Config(BaseModel.Config):
        backbone: Qwen3VLBackbone.Config
        action_head: Gr00tActionHead.Config
        # Flow-matching training distribution (GR00T: t = (1 - Beta(1.5, 1)) * 0.999).
        noise_beta_alpha: float = 1.5
        noise_beta_beta: float = 1.0
        noise_s: float = 0.999
        state_dropout_prob: float = 0.2
        """Model-level state-feature dropout (training only), as in GR00T's config.json."""
        # Trainability (NVIDIA's LIBERO fine-tune: frozen VLM, trainable action head).
        tune_llm: bool = False
        tune_visual: bool = False
        tune_projector: bool = True
        tune_diffusion_model: bool = True
        tune_vlln: bool = True
        backbone_dtype: str = "bfloat16"
        """Storage dtype of a frozen backbone (trained parts follow ``training.dtype``)."""
        compile_mode: str = "auto"
        """``torch.compile`` regions (``compile_backend``, static shapes): ``auto`` (frozen backbone:
        ``head_blocks`` with ``action_head.align_seq_lengths``, else ``backbone``; trainable: ``none``) | ``none`` | ``blocks`` (every transformer block)
        | ``backbone`` (frozen backbone = one graph) | ``head_blocks`` (backbone = one graph + each
        action-head block; needs ``action_head.align_seq_lengths``) | ``head`` (action head = one
        graph) | ``regions`` (backbone + head)."""
        compile_backend: str = "neuron"
        fsdp_per_block: bool | None = None
        """FSDP-wrap each DiT / VL-self-attention block (default) or only the root. ``None`` =
        auto: root-only when the head is one compile region (FSDP hooks would split it)."""
        fsdp_blocks_per_group: int = 1
        """Consecutive head blocks per FSDP group, in execution order (VL self-attention blocks, then
        DiT blocks; groups never span the two). Larger groups mean fewer, larger all-gather /
        reduce-scatter collectives at the cost of a larger unsharded working set. ``0`` = one
        group per stack."""
        flops_prompt_len: int = 152
        """Prompt length used only for the FLOPs estimate (MFU logging)."""
        flops_num_images: int = 2

        def get_nparams_and_flops(self, model: nn.Module, seq_len: int) -> tuple[int, int]:
            """(parameter count, training FLOPs per *sample*; one sample = one "token")."""
            del seq_len
            n_total = sum(p.numel() for p in model.parameters())
            bb, ah = model.backbone, model.action_head
            n_vis = sum(p.numel() for p in bb.visual.parameters())
            n_txt = sum(p.numel() for n, p in bb.language_model.named_parameters() if "embed_tokens" not in n)
            n_dit = sum(p.numel() for p in ah.model.parameters())
            n_vlsa = sum(p.numel() for p in ah.vl_self_attention.parameters()) if ah.vl_self_attention else 0
            gh, gw = self.backbone.visual.grid_hw
            vis_tok = self.flops_num_images * gh * gw
            sa_tok = 1 + self.action_head.action_horizon
            bb_mult = 6 if (self.tune_llm or self.tune_visual) else 2
            flops = bb_mult * (n_vis * vis_tok + n_txt * self.flops_prompt_len)
            flops += 6 * (n_dit * sa_tok + n_vlsa * self.flops_prompt_len)
            return n_total, int(flops)

    def __init__(self, config: Config):
        super().__init__()
        self.config = config
        self.backbone = config.backbone.build()
        self.action_head = config.action_head.build()
        self.apply_trainability()
        if self.backbone_frozen:
            self.backbone.to(TORCH_DTYPE_MAP[config.backbone_dtype])

    # ------------------------------------------------------------------ trainability
    @property
    def backbone_frozen(self) -> bool:
        return not (self.config.tune_llm or self.config.tune_visual)

    def apply_trainability(self) -> None:
        c, ah = self.config, self.action_head
        self.requires_grad_(True)
        self.backbone.language_model.requires_grad_(c.tune_llm)
        self.backbone.visual.requires_grad_(c.tune_visual)
        if not c.tune_projector:
            for m in (ah.state_encoder, ah.action_encoder, ah.action_decoder, ah.position_embedding):
                if m is not None:
                    m.requires_grad_(False)
        if not c.tune_diffusion_model:
            ah.model.requires_grad_(False)
        if not c.tune_vlln:
            ah.vlln.requires_grad_(False)
            if ah.vl_self_attention is not None:
                ah.vl_self_attention.requires_grad_(False)

    def set_frozen_modules_to_eval(self) -> None:
        """As GR00T: frozen sub-modules always run in eval mode (no dropout)."""
        if not self.training:
            return
        c, ah = self.config, self.action_head
        if not c.tune_llm:
            self.backbone.language_model.eval()
        if not c.tune_visual:
            self.backbone.visual.eval()
        if not c.tune_diffusion_model:
            ah.model.eval()
        if not c.tune_vlln:
            ah.vlln.eval()
            if ah.vl_self_attention is not None:
                ah.vl_self_attention.eval()

    # ------------------------------------------------------------------ parallelism
    def resolved_compile_mode(self) -> str:
        mode = self.config.compile_mode
        if mode not in COMPILE_MODES:
            raise ValueError(f"unknown compile_mode {mode!r}; expected one of {COMPILE_MODES}")
        if mode == "auto":  # PROFILING.md §6: per-block head graphs need the aligned lengths
            if not self.backbone_frozen:
                return "none"
            return "head_blocks" if self.action_head.cfg.align_seq_lengths else "backbone"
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
        """BaseModel lifecycle + GR00T compile regions (applied before FSDP wrapping)."""
        del dump_folder
        apply_local_compile(local_compile_regions)
        mode, backend = self.resolved_compile_mode(), self.config.compile_backend
        if mode in ("head", "regions") and self.action_head.cfg.align_seq_lengths:
            # neuronx-cc 2.28 fails on the padded head as ONE graph (NCC_ILPR902 in a LayerNorm reduce);
            # per-block graphs (``head_blocks``) compile fine. Keep the original lengths here.
            logger.warning("compile_mode=%s: disabling action_head.align_seq_lengths (use head_blocks)", mode)
            self.action_head.cfg.align_seq_lengths = False
        if mode == "blocks":
            for block in self.action_head.blocks() + self.backbone.blocks():
                block.compile(backend=backend, dynamic=False)
        if mode in ("backbone", "head_blocks", "regions"):
            self.backbone.compile(backend=backend, dynamic=False)
        if mode == "head_blocks":
            for block in self.action_head.blocks():
                block.compile(backend=backend, dynamic=False)
        if mode in ("head", "regions"):
            self.action_head.compile(backend=backend, dynamic=False)
        with parallelism_context.activate_spmd():
            self._parallelize(parallelism_context)
            if activation_remat is not None:
                import torch_remat as remat

                for i, block in enumerate(self.action_head.blocks()):
                    assert isinstance(block, Module)
                    block.configure_remat_regions([])
                    block.forward = remat.checkpoint(region_name=f"action_head.{i}", preserve_rng_state=True)(
                        block.forward
                    )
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
        ignored: set[nn.Parameter] = set()
        if self.backbone_frozen:
            ignored = set(self.backbone.parameters())  # frozen backbone stays replicated
        else:
            for block in self.backbone.blocks():
                fully_shard(block, **cfg)
        per_block = self.config.fsdp_per_block
        if per_block is None:
            per_block = self.resolved_compile_mode() not in ("head", "regions")
        if per_block:
            ah = self.action_head
            stacks = [list(ah.vl_self_attention.transformer_blocks)] if ah.vl_self_attention is not None else []
            stacks.append(list(ah.model.transformer_blocks))
            for stack in stacks:
                n = self.config.fsdp_blocks_per_group or len(stack)
                for i in range(0, len(stack), n):
                    group = stack[i: i + n]
                    fully_shard(group if len(group) > 1 else group[0], **cfg)
            # The 32-embodiment CategorySpecific MLPs hold ~326M of the root group's ~336M parameters.
            # Separate groups keep every collective buffer < 1 GB: at 64 ranks one 2.6 GB fp32
            # reduce-scatter buffer failed to find contiguous HBM despite ~12 GB free (fragmentation).
            for mod in (ah.state_encoder, ah.action_encoder, ah.action_decoder):
                fully_shard(mod, **cfg)
        fully_shard(self, **cfg, ignored_params=ignored or None)
        disable_fsdp_gradient_division(self)

    # ------------------------------------------------------------------ forward pieces
    def image_mask(self, batch: dict) -> torch.Tensor:
        return batch["input_ids"] == self.backbone.image_token_id

    def backbone_features(self, batch: dict) -> torch.Tensor:
        ctx = torch.no_grad() if self.backbone_frozen else torch.enable_grad()
        with ctx:
            return self.backbone(batch["input_ids"], batch["attention_mask"], batch["position_ids"],
                                 batch["pixel_values"], batch["image_token_index"], tuple(batch["grid_hw"]))

    def vl_index(self, batch: dict):
        """Image / text key positions for the DiT cross-attention (``align_seq_lengths``), else None."""
        ah = self.action_head.cfg
        if not (ah.align_seq_lengths and ah.use_alternate_vl_dit):
            return None
        merge = self.config.backbone.visual.spatial_merge_size
        n_img = batch["pixel_values"].shape[0] // (merge * merge) // batch["input_ids"].shape[0]
        return vl_kv_index(self.image_mask(batch), batch["attention_mask"], n_img)

    def predict_velocity(self, batch: dict, noisy_actions: torch.Tensor, t_discretized: torch.Tensor,
                         state_dropout: torch.Tensor | None = None) -> torch.Tensor:
        self.set_frozen_modules_to_eval()
        with profile_region("gr00t::backbone"):
            feats = self.backbone_features(batch)
        with profile_region("gr00t::action_head"):
            return self.action_head(feats, batch["attention_mask"], self.image_mask(batch), batch["state"],
                                    batch["embodiment_id"], noisy_actions, t_discretized, state_dropout,
                                    self.vl_index(batch))

    @torch.no_grad()
    def get_action(self, batch: dict, noise: torch.Tensor | None = None) -> torch.Tensor:
        """Inference: normalized, padded actions [B, action_horizon, max_action_dim]."""
        ah = self.action_head
        feats = self.backbone_features(batch)
        vl = ah.encode_vl(feats.to(ah.compute_dtype), batch["attention_mask"])
        sf = ah.encode_state(batch["state"], batch["embodiment_id"])
        return ah.sample_actions(vl, batch["attention_mask"], self.image_mask(batch), sf, batch["embodiment_id"], noise,
                                 self.vl_index(batch))

    # ------------------------------------------------------------------ training data flow
    def preprocess_inputs(self, input_dict: dict[str, Any], *, parallelism_context: ParallelismContext,
                          parallelism: ParallelismConfig, max_num_documents: int | None = None,
                          max_context_length: int | None = None, **kwargs: Any):
        """Draw flow-matching noise / time / state dropout on the host (per-DP-rank seeded RNG)."""
        del parallelism_context, parallelism, max_num_documents, max_context_length, kwargs
        input_dict.pop("loss_kwargs", None)
        actions = input_dict.pop("labels").float()
        action_mask = input_dict.pop("action_mask").float()
        device, b, c = actions.device, actions.shape[0], self.config
        with torch.no_grad():
            noise = torch.randn(actions.shape, dtype=torch.float32)
            beta = torch.distributions.Beta(torch.tensor(float(c.noise_beta_alpha)), torch.tensor(float(c.noise_beta_beta)))
            t = (1.0 - beta.sample((b,))) * c.noise_s
            drop = (torch.rand(b) < c.state_dropout_prob).float() if (self.training and c.state_dropout_prob > 0) else None
            noise, tt = noise.to(device), t.to(device)[:, None, None]
            noisy = (1 - tt) * noise + tt * actions
            target = actions - noise
            t_disc = (t * self.action_head.cfg.num_timestep_buckets).long().to(device)
        model_kwargs = {k: input_dict[k] for k in self.model_input_keys}
        model_kwargs["t_discretized"] = t_disc
        model_kwargs["state_dropout"] = None if drop is None else drop.to(device)
        return noisy, target, model_kwargs, {"action_mask": action_mask}

    def forward(self, noisy_actions: torch.Tensor, *, t_discretized: torch.Tensor,
                state_dropout: torch.Tensor | None = None, **batch: Any) -> torch.Tensor:
        return self.predict_velocity(batch, noisy_actions, t_discretized, state_dropout)
