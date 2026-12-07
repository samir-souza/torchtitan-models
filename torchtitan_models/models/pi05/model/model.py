"""π0.5 (openpi ``pi05``) torchtitan model: PaliGemma (SigLIP So400m/14 + Gemma 2B) + Gemma 300M action expert.

Numerics follow openpi's ``PI0Pytorch`` with ``pi05=True`` (``openpi/models_pytorch/pi0_pytorch.py``):

* prefix: SigLIP image tokens (256 per camera, linear projector, unscaled) then the prompt's token
  embeddings times ``sqrt(2048)``; bidirectional attention among valid prefix tokens;
* suffix: ``action_in_proj`` of the noisy action chunk (no state token, no time concatenation for
  π0.5); the suffix is one block that attends to every valid prefix token and to itself;
* time: ``sincos(t, 1024, min_period 4e-3, max_period 4)`` -> Linear -> swish -> Linear -> swish = the
  adaRMS conditioning of every action-expert norm;
* positions: ``cumsum(valid) - 1`` over ``[prefix; suffix]`` (padding does not advance positions);
* flow matching: ``x_t = t * noise + (1 - t) * actions``, target ``u_t = noise - actions``,
  ``t = Beta(1.5, 1) * 0.999 + 0.001``; inference integrates from t = 1 to 0 in 10 Euler steps with a
  prefix k / v cache. The loss is the MSE over every (step, dim), including zero-padded dims.

Exact restructurings: cameras whose image mask is False (openpi's third, all-zero LIBERO camera)
and prompt padding contribute nothing (masked as keys, positions unchanged), so the batch carries only
real cameras and the prompt is padded to the dataset's longest prompt instead of 200 tokens. The
prefix part of the last layer after attention is skipped (its output is unused).

Batch contract (``torchtitan_models.models.pi05.data``)::

    pixel_values   [B*V*256, 588]  float  14x14x3 patches in (py, px, c) order, images in [-1, 1]
    image_mask     [B, V]          bool   camera present
    tokens         [B, T]          int    BOS + prompt + "\\n", right-padded
    token_mask     [B, T]          bool
    labels         [B, H, 32]      float  normalized, zero-padded action chunk
"""

from __future__ import annotations

import logging
import math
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
from torchtitan.models.base.module import ModuleList
from torchtitan.models.common import Linear
from torchtitan.models.common.embedding import Embedding

from torchtitan_models.models.common.siglip import Siglip2VisionModel
from torchtitan_models.models.pi05.model.gemma import GemmaRMSNorm, Pi05Block, rope_cos_sin
from torchtitan_models.models.pi05.model.state_dict_adapter import Pi05StateDictAdapter

MODEL_INPUT_KEYS = ("pixel_values", "image_mask", "tokens", "token_mask")
COMPILE_MODES = ("none", "blocks")
logger = logging.getLogger(__name__)


def time_embedding(t: torch.Tensor, dim: int, min_period: float, max_period: float) -> torch.Tensor:
    """openpi ``create_sinusoidal_pos_embedding`` (float64 math, as the reference on CPU) -> float32 [B, dim]."""
    fraction = torch.linspace(0.0, 1.0, dim // 2, dtype=torch.float64)
    period = min_period * (max_period / min_period) ** fraction
    x = (1.0 / period * 2 * math.pi)[None, :] * t.double().cpu()[:, None]
    return torch.cat([torch.sin(x), torch.cos(x)], dim=1).float()


def euler_times(num_steps: int) -> list[torch.Tensor]:
    """The reference's fp32 time grid: ``t = 1; while t >= -dt / 2: ...; t += dt`` with ``dt = -1 / n``."""
    dt = torch.tensor(-1.0 / num_steps, dtype=torch.float32)
    t = torch.tensor(1.0, dtype=torch.float32)
    out = []
    while t >= -dt / 2:
        out.append(t.clone())
        t = t + dt
    return out


class Pi05Model(BaseModel):
    supports_pipeline_parallel = False
    state_dict_adapter_cls = Pi05StateDictAdapter

    @dataclass(kw_only=True, slots=True)
    class Config(BaseModel.Config):
        vision_tower: Siglip2VisionModel.Config
        projector: Linear.Config
        embed_tokens: Embedding.Config
        blocks: list[Pi05Block.Config]
        vlm_norm: GemmaRMSNorm.Config
        expert_norm: GemmaRMSNorm.Config
        action_in_proj: Linear.Config
        action_out_proj: Linear.Config
        time_mlp_in: Linear.Config
        time_mlp_out: Linear.Config
        action_dim: int = 32
        action_horizon: int = 10
        head_dim: int = 256
        rope_theta: float = 10_000.0
        time_min_period: float = 4e-3
        time_max_period: float = 4.0
        num_inference_steps: int = 10
        noise_beta_alpha: float = 1.5
        noise_beta_beta: float = 1.0
        tune_vision: bool = True
        tune_llm: bool = True
        """openpi's pi05_libero fine-tunes every parameter (``freeze_filter=nnx.Nothing``)."""
        compile_mode: str = "blocks"
        """``none`` | ``blocks`` (every SigLIP layer and every joint Gemma block is one graph)."""
        compile_backend: str = "neuron"
        flops_prompt_len: int = 48
        flops_num_images: int = 2

        def get_nparams_and_flops(self, model: nn.Module, seq_len: int) -> tuple[int, int]:
            del seq_len
            n_total = sum(p.numel() for p in model.parameters())
            n_vis = sum(p.numel() for p in model.vision_tower.parameters())
            n_vlm = sum(p.numel() for b in model.blocks for p in b.vlm.parameters())
            n_exp = sum(p.numel() for b in model.blocks for p in b.expert.parameters())
            prefix = self.flops_num_images * 256 + self.flops_prompt_len
            flops = 6 * (n_vis * self.flops_num_images * 256 + n_vlm * prefix + n_exp * self.action_horizon)
            return n_total, int(flops)

    def __init__(self, config: Config):
        super().__init__()
        self.config = config
        self.vision_tower = config.vision_tower.build()
        self.projector = config.projector.build()
        self.embed_tokens = config.embed_tokens.build()
        self.blocks = ModuleList([c.build() for c in config.blocks])
        self.vlm_norm = config.vlm_norm.build()
        self.expert_norm = config.expert_norm.build()
        self.action_in_proj = config.action_in_proj.build()
        self.action_out_proj = config.action_out_proj.build()
        self.time_mlp_in = config.time_mlp_in.build()
        self.time_mlp_out = config.time_mlp_out.build()
        self.vision_tower.requires_grad_(config.tune_vision)
        self.projector.requires_grad_(config.tune_vision)
        if not config.tune_llm:
            self.embed_tokens.requires_grad_(False)
            for b in self.blocks:
                b.vlm.requires_grad_(False)
            self.vlm_norm.requires_grad_(False)

    # ------------------------------------------------------------------ parallelism
    def parallelize(self, *, parallelism_context: ParallelismContext, training: TrainingConfig,
                    parallelism: ParallelismConfig, local_compile_regions: list[str],
                    activation_remat: ActivationRematConfig | None, dump_folder: str) -> Self:
        del dump_folder
        apply_local_compile(local_compile_regions)
        mode = self.config.compile_mode
        if mode not in COMPILE_MODES:
            raise ValueError(f"unknown compile_mode {mode!r}; expected one of {COMPILE_MODES}")
        if mode == "blocks":
            for block in list(self.vision_tower.encoder.layers) + list(self.blocks):
                block.compile(backend=self.config.compile_backend, dynamic=False)
        with parallelism_context.activate_spmd():
            self._parallelize(parallelism_context)
            if activation_remat is not None:
                raise NotImplementedError("activation remat is not wired for π0.5")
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
            "mp_policy": MixedPrecisionPolicy(param_dtype=TORCH_DTYPE_MAP[training.mixed_precision_param],
                                              reduce_dtype=TORCH_DTYPE_MAP[training.mixed_precision_reduce]),
            "reshard_after_forward": get_fsdp_reshard_after_forward_policy(parallelism.fsdp_reshard_after_forward,
                                                                           pp_enabled=False),
        }
        if dp_mesh_dims is not None:
            cfg["dp_mesh_dims"] = dp_mesh_dims
        if training.enable_cpu_offload:
            cfg["offload_policy"] = CPUOffloadPolicy()
        frozen = {p for p in self.parameters() if not p.requires_grad}
        for block in list(self.vision_tower.encoder.layers) + list(self.blocks):
            if any(p.requires_grad for p in block.parameters()):
                fully_shard(block, **cfg)
        if self.embed_tokens.weight.requires_grad:
            fully_shard(self.embed_tokens, **cfg)  # 527M parameters: its own collectives
        fully_shard(self, **cfg, ignored_params=frozen or None)
        disable_fsdp_gradient_division(self)

    # ------------------------------------------------------------------ forward pieces
    def embed_prefix(self, batch: dict) -> tuple[torch.Tensor, torch.Tensor]:
        """-> prefix embeddings [B, V*256 + T, 2048], valid mask [B, V*256 + T]."""
        tokens, image_mask = batch["tokens"], batch["image_mask"].bool()
        b, v = image_mask.shape
        n = self.config.vision_tower.embeddings.num_patches
        img = self.projector(self.vision_tower(batch["pixel_values"], n))  # [B*V, 256, 2048]
        img = img.reshape(b, v * n, -1)
        txt = self.embed_tokens(tokens)
        txt = txt * math.sqrt(txt.shape[-1])
        pad = torch.cat([image_mask.repeat_interleave(n, dim=1), batch["token_mask"].bool()], dim=1)
        return torch.cat([img, txt.to(img.dtype)], dim=1), pad

    def time_cond(self, time_emb: torch.Tensor) -> torch.Tensor:
        x = self.time_mlp_in(time_emb.to(self.time_mlp_in.weight.dtype))
        return torch.nn.functional.silu(self.time_mlp_out(torch.nn.functional.silu(x)))

    def velocity(self, prefix: torch.Tensor, pad: torch.Tensor, noisy_actions: torch.Tensor,
                 time_emb: torch.Tensor) -> torch.Tensor:
        """Training-mode joint forward -> velocity [B, H, action_dim] (fp32)."""
        cond = self.time_cond(time_emb)
        suffix = self.action_in_proj(noisy_actions.to(self.action_in_proj.weight.dtype))
        b, lp = pad.shape
        h = suffix.shape[1]
        valid = torch.cat([pad, torch.ones(b, h, dtype=torch.bool, device=pad.device)], dim=1)
        pos = valid.long().cumsum(1) - 1
        is_suffix = torch.arange(lp + h, device=pad.device) >= lp
        # prefix queries see valid prefix keys; suffix queries see every valid key (make_att_2d_masks)
        mask = (is_suffix[None, :, None] | ~is_suffix[None, None, :]) & valid[:, :, None] & valid[:, None, :]
        cos, sin = rope_cos_sin(pos, self.config.head_dim, self.config.rope_theta, prefix.dtype)
        mask = mask[:, None]
        n = len(self.blocks)
        for i, block in enumerate(self.blocks):
            prefix, suffix = block(prefix, suffix, cos, sin, mask, cond, prefix_out=i < n - 1)
        out, _ = self.expert_norm(suffix, cond)
        return self.action_out_proj(out.to(self.action_out_proj.weight.dtype)).float()

    def predict_velocity(self, batch: dict, noisy_actions: torch.Tensor, time_emb: torch.Tensor) -> torch.Tensor:
        prefix, pad = self.embed_prefix(batch)
        return self.velocity(prefix, pad, noisy_actions, time_emb)

    @torch.no_grad()
    def sample_actions(self, batch: dict, noise: torch.Tensor | None = None, num_steps: int | None = None) -> torch.Tensor:
        """Inference (prefix k / v cache + Euler from t = 1 to 0) -> normalized actions [B, H, action_dim]."""
        c = self.config
        prefix, pad = self.embed_prefix(batch)
        b, lp = pad.shape
        dev = prefix.device
        if noise is None:
            noise = torch.randn(b, c.action_horizon, c.action_dim, device=dev)
        pos = pad.long().cumsum(1) - 1
        cos, sin = rope_cos_sin(pos, c.head_dim, c.rope_theta, prefix.dtype)
        pmask = (pad[:, :, None] & pad[:, None, :])[:, None]
        cache = []
        n = len(self.blocks)
        for i, block in enumerate(self.blocks):
            prefix, k, v = block.prefix_kv(prefix, cos, sin, pmask, prefix_out=i < n - 1)
            cache.append((k, v))
        h = c.action_horizon
        spos = pad.long().sum(1, keepdim=True) + torch.arange(h, device=dev)[None]
        scos, ssin = rope_cos_sin(spos, c.head_dim, c.rope_theta, prefix.dtype)
        smask = torch.cat([pad[:, None, :].expand(b, h, lp), torch.ones(b, h, h, dtype=torch.bool, device=dev)], 2)[:, None]
        times = euler_times(num_steps or c.num_inference_steps)
        dt = torch.tensor(-1.0 / len(times), dtype=torch.float32)
        x = noise.float()
        for t in times:
            cond = self.time_cond(time_embedding(t.expand(b), c.action_in_proj.out_features, c.time_min_period,
                                                 c.time_max_period).to(dev))
            s = self.action_in_proj(x.to(self.action_in_proj.weight.dtype))
            for block, (k, v) in zip(self.blocks, cache):
                s = block.suffix_step(s, k, v, scos, ssin, smask, cond)
            out, _ = self.expert_norm(s, cond)
            vel = self.action_out_proj(out.to(self.action_out_proj.weight.dtype)).float()
            x = x + dt.to(dev) * vel
        return x

    # ------------------------------------------------------------------ training data flow
    def preprocess_inputs(self, input_dict: dict[str, Any], *, parallelism_context: ParallelismContext,
                          parallelism: ParallelismConfig, max_num_documents: int | None = None,
                          max_context_length: int | None = None, **kwargs: Any):
        """Flow-matching noise / time on the host (per-DP-rank RNG; see Gr00tTrainer)."""
        del parallelism_context, parallelism, max_num_documents, max_context_length, kwargs
        input_dict.pop("loss_kwargs", None)
        actions = input_dict.pop("labels").float()
        action_mask = input_dict.pop("action_mask").float()
        c, device, b = self.config, actions.device, actions.shape[0]
        with torch.no_grad():
            noise = torch.randn(actions.shape, dtype=torch.float32)
            beta = torch.distributions.Beta(torch.tensor(float(c.noise_beta_alpha)), torch.tensor(float(c.noise_beta_beta)))
            t = beta.sample((b,)) * 0.999 + 0.001
            noise, tt = noise.to(device), t.to(device)[:, None, None]
            noisy = tt * noise + (1 - tt) * actions
            target = noise - actions
            temb = time_embedding(t, c.action_in_proj.out_features, c.time_min_period, c.time_max_period).to(device)
        model_kwargs = {k: input_dict[k] for k in MODEL_INPUT_KEYS}
        model_kwargs["time_emb"] = temb
        return noisy, target, model_kwargs, {"action_mask": action_mask}

    def forward(self, noisy_actions: torch.Tensor, *, time_emb: torch.Tensor, **batch: Any) -> torch.Tensor:
        return self.predict_velocity(batch, noisy_actions, time_emb)

