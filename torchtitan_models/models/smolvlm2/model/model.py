"""SmolVLM2 (Hugging Face ``SmolVLMForConditionalGeneration``) as a native torchtitan multimodal decoder.

* vision: SigLIP (``models/common/siglip``) over 512 px tiles (16 px patches, 32 x 32 grid), then the
  Idefics3 connector: pixel shuffle with scale 4 (``[1024, 768] -> [64, 12288]``) and a bias-free Linear
  to the text width -> 64 tokens per tile;
* text: a Llama decoder built from torchtitan's ``Llama3TransformerBlock`` (GQA, rotate-half RoPE,
  SwiGLU), RMSNorm with Hugging Face's fp32 math (``LlamaRMSNorm``), untied ``lm_head``;
* merge: every ``<image>`` placeholder takes the next tile embedding in order
  (``build_vision_bank_indices`` / ``gather_vision_embeds``: static shapes, no host sync).

Batch layout (``torchtitan_models.models.smolvlm2.components.data``): a micro-batch is ``B`` rows of exactly
``seq_len`` tokens, flattened to ``[T = B * seq_len]`` (torchtitan's token layout); one sample per row,
right-padded. ``CausalSDPA`` views the tokens back as ``[B, seq_len]`` and runs causal SDPA per row, which
is exact: padding only follows the real tokens and its labels are ignored.

    input          [T]                  int    token ids
    labels         [T]                  int    next-token targets, -100 outside the answers
    positions      [T]                  int    0 .. seq_len - 1 per row
    pixel_values   [B * tiles * 1024, 768]     16 x 16 x 3 patches in (py, px, c) order, in [-1, 1]
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Self

import torch
import torch.nn.functional as F

from torchtitan.config import TORCH_DTYPE_MAP, TrainingConfig
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.activation_remat import ActivationRematConfig
from torchtitan.distributed.parallelism_context import ParallelismContext
from torchtitan.distributed.spmd_types import (
    annotate_input_spmd_types,
    annotate_replicated_parameters,
    spmd_local_context,
)
from torchtitan.models.common import Linear
from torchtitan.models.common.attention import InnerAttention
from torchtitan.models.common.decoder import Decoder
from torchtitan.models.common.decoder_sharding import decoder_input_sharding, token_id_placement
from torchtitan.models.common.multimodal import MultimodalModel, build_vision_bank_indices, gather_vision_embeds
from torchtitan.models.common.nn_modules import RMSNorm
from torchtitan.models.common.vision_encoder_sharding import multimodal_input_sharding

from torchtitan_models.models.common.siglip import Siglip2VisionModel
from torchtitan_models.models.smolvlm2.model.state_dict_adapter import SmolVLM2StateDictAdapter

COMPILE_MODES = ("none", "blocks")


class LlamaRMSNorm(RMSNorm):
    """Hugging Face ``LlamaRMSNorm``: normalize in fp32, cast back, then scale (plain ops, no fused kernel)."""

    @dataclass(kw_only=True, slots=True)
    class Config(RMSNorm.Config):
        pass

    def forward(self, input: torch.Tensor) -> torch.Tensor:  # noqa: A002 (torchtitan's argument name)
        x = input.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * x.to(input.dtype)


class CausalSDPA(InnerAttention):
    """Causal ``scaled_dot_product_attention`` per fixed-length row of the flattened token batch."""

    @dataclass(kw_only=True, slots=True)
    class Config(InnerAttention.Config):
        seq_len: int

        @property
        def is_full_attention(self) -> bool:
            return True

    def __init__(self, config: Config):
        super().__init__()
        self.seq_len = config.seq_len

    def forward(self, q_THK: torch.Tensor, k_THK: torch.Tensor, v_THV: torch.Tensor, *, attention_metadata=None,
                scale: float | None = None, enable_gqa: bool = False, **kwargs) -> torch.Tensor:
        del attention_metadata, kwargs
        t, h, _ = q_THK.shape
        s = self.seq_len

        def rows(x: torch.Tensor) -> torch.Tensor:  # [T, H, K] -> [B, H, S, K]
            return x.view(t // s, s, x.shape[1], x.shape[2]).transpose(1, 2)

        q, k, v = rows(q_THK), rows(k_THK), rows(v_THV)
        if enable_gqa:  # explicit KV-head expansion (the fused Neuron kernel takes equal head counts)
            k, v = (x.repeat_interleave(h // x.shape[1], dim=1) for x in (k, v))
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=scale)
        return out.transpose(1, 2).reshape(t, h, -1)


def pixel_shuffle(x: torch.Tensor, scale: int) -> torch.Tensor:
    """Idefics3 / SmolVLM ``Connector.pixel_shuffle``: ``[N, side^2, D] -> [N, side^2 / s^2, D * s^2]``."""
    n, seq, d = x.shape
    side = int(seq**0.5)
    x = x.view(n, side, side // scale, d * scale).permute(0, 2, 1, 3)
    x = x.reshape(n, side // scale, side // scale, d * scale * scale).permute(0, 2, 1, 3)
    return x.reshape(n, seq // (scale * scale), d * scale * scale)


class SmolVLMVisionEncoder(Siglip2VisionModel):
    """SigLIP tower + connector: ``[N * P, 768]`` tile patches -> ``[N * P / s^2, text_dim]`` image tokens."""

    @dataclass(kw_only=True, slots=True)
    class Config(Siglip2VisionModel.Config):
        connector: Linear.Config
        scale_factor: int = 4

    def __init__(self, config: Config):
        super().__init__(config)
        self.connector = config.connector.build()
        self.scale_factor = config.scale_factor
        self.patches_per_tile = config.embeddings.num_patches

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:  # pyrefly: ignore [bad-override]
        x = super().forward(pixel_values, self.patches_per_tile)
        return self.connector(pixel_shuffle(x, self.scale_factor)).flatten(0, 1)


class SmolVLM2Model(MultimodalModel):
    multimodal_encoder_fqns = ("vision_encoder",)
    state_dict_adapter_cls = SmolVLM2StateDictAdapter
    supports_pipeline_parallel = False

    @dataclass(kw_only=True, slots=True)
    class Config(Decoder.Config):
        vision_encoder: SmolVLMVisionEncoder.Config
        image_token_id: int = 49190
        tiles_per_sample: int = 5
        """Image tiles per sample (2 x 2 split + the global view); used for the FLOP estimate only."""
        compile_mode: str = "blocks"
        """``none`` | ``blocks`` (every SigLIP layer and every decoder layer is one compiled graph)."""
        compile_backend: str = "neuron"

        def get_nparams_and_flops(self, model: torch.nn.Module, seq_len: int) -> tuple[int, int]:
            """6 x params x tokens + attention, for one sample (text row + its tiles), per text token."""
            n_total = sum(p.numel() for p in model.parameters())
            n_vis = sum(p.numel() for p in model.vision_encoder.parameters())
            n_text = n_total - n_vis - model.tok_embeddings.weight.numel()
            ve, attn = self.vision_encoder, self.layers[0].attention
            p = ve.embeddings.num_patches
            patches = self.tiles_per_sample * p
            text = 6 * n_text * seq_len + 6 * len(self.layers) * attn.n_heads * attn.head_dim * seq_len**2  # causal
            vis = 6 * n_vis * patches + 12 * len(ve.encoder.layers) * ve.embeddings.patch_embedding.out_features * p * patches
            return n_total, int((text + vis) / seq_len)

    def __init__(self, config: Config):
        super().__init__(config)
        self.vision_encoder = config.vision_encoder.build()

    # ------------------------------------------------------------------ parallelism
    def parallelize(self, *, parallelism_context: ParallelismContext, training: TrainingConfig,
                    parallelism: ParallelismConfig, local_compile_regions: list[str],
                    activation_remat: ActivationRematConfig | None, dump_folder: str) -> Self:
        for name in ("tp", "cp", "pp", "ep"):
            if getattr(parallelism_context, f"{name}_enabled", False):
                raise NotImplementedError(f"SmolVLM2 supports data parallelism (FSDP / HSDP) only ({name} enabled)")
        mode = self.config.compile_mode
        if mode not in COMPILE_MODES:
            raise ValueError(f"unknown compile_mode {mode!r}; expected one of {COMPILE_MODES}")
        if mode == "blocks":
            for block in list(self.vision_encoder.encoder.layers) + list(self.layers.values()):
                block.compile(backend=self.config.compile_backend, dynamic=False)
        return super().parallelize(parallelism_context=parallelism_context, training=training,
                                   parallelism=parallelism, local_compile_regions=local_compile_regions,
                                   activation_remat=activation_remat, dump_folder=dump_folder)

    def _apply_fsdp(self, *, parallelism_context: ParallelismContext, training: TrainingConfig,
                    parallelism: ParallelismConfig) -> None:
        """torchtitan's multimodal policy (vision encoder as one unit, then per decoder layer, embeddings, root),
        written out because ``apply_fsdp_to_decoder`` needs torch >= 2.15 (``param_dtype_override_fn``)."""
        from torch.distributed.fsdp import CPUOffloadPolicy, MixedPrecisionPolicy, fully_shard

        from torchtitan.distributed.fsdp import (
            disable_fsdp_gradient_division,
            get_fsdp_reshard_after_forward_policy,
            linear_param_shard_placements,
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
        annotate_replicated_parameters(self, parallelism_context)  # the SigLIP modules carry no sharding config
        fully_shard(self.vision_encoder, **cfg)
        for layer in self.layers.values():  # stacked w13: shard matrix rows, keeping W1 / W3 on every rank
            fully_shard(layer, **cfg, shard_placement_fn=linear_param_shard_placements(layer).get)
        fully_shard(self.tok_embeddings, **cfg)
        fully_shard(self, **cfg)
        disable_fsdp_gradient_division(self)

    # ------------------------------------------------------------------ forward
    def embed(self, tokens: torch.Tensor, pixel_values: torch.Tensor,
              vision_bank_indices: torch.Tensor | None = None) -> torch.Tensor:
        """Token embeddings with every ``<image>`` placeholder replaced by its tile embedding -> ``[T, D]``."""
        if vision_bank_indices is None:
            vision_bank_indices = build_vision_bank_indices(tokens, placeholder_id=self.config.image_token_id)
        return gather_vision_embeds(self.tok_embeddings(tokens), vision_bank_VD=self.vision_encoder(pixel_values),
                                    vision_bank_indices_T=vision_bank_indices)

    def decode(self, h: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        for layer in self.layers.values():
            h = layer(h, None, positions)
        h = self.norm(h)
        return h if self._skip_lm_head else self.lm_head(h)

    def forward(self, tokens: torch.Tensor, positions: torch.Tensor | None = None,  # pyrefly: ignore [bad-override]
                attention_metadata=None, *, pixel_values: torch.Tensor, vision_bank_indices: torch.Tensor | None = None,
                padding_mask: torch.Tensor | None = None, aux_loss_denominators: torch.Tensor | None = None) -> torch.Tensor:
        del attention_metadata, padding_mask, aux_loss_denominators
        if positions is None:
            s = self.config.max_context_length
            positions = torch.arange(s, device=tokens.device).repeat(tokens.shape[0] // s)
        with spmd_local_context("dp"):
            h = self.embed(tokens, pixel_values, vision_bank_indices)
        return self.decode(h, positions)

    def preprocess_inputs(self, input_dict: dict[str, Any], *, parallelism_context: ParallelismContext,
                          parallelism: ParallelismConfig, **kwargs: Any):
        del parallelism, kwargs
        input_dict.pop("loss_kwargs", None)
        input_dict["vision_bank_indices"] = build_vision_bank_indices(input_dict["input"],
                                                                      placeholder_id=self.config.image_token_id)
        shardings = {**decoder_input_sharding(), **multimodal_input_sharding(),
                     "vision_bank_indices": token_id_placement()}
        input_dict = annotate_input_spmd_types(parallelism_context, input_dict, shardings)
        return input_dict.pop("input"), input_dict.pop("labels"), input_dict, {}

    # ------------------------------------------------------------------ inference
    @torch.no_grad()
    def generate(self, tokens: torch.Tensor, lengths: torch.Tensor, pixel_values: torch.Tensor, *,
                 max_new_tokens: int, stop_token_id: int) -> list[list[int]]:
        """Greedy decoding at a fixed shape: ``tokens`` ``[B * seq_len]`` holds right-padded prompts of
        ``lengths`` tokens; each step re-runs the decoder over every row (the tile embeddings once).
        -> generated ids per row (up to and excluding the stop token)."""
        s = self.config.max_context_length
        b = tokens.shape[0] // s
        tokens, lengths = tokens.clone(), lengths.clone()
        idx = build_vision_bank_indices(tokens, placeholder_id=self.config.image_token_id)
        bank = self.vision_encoder(pixel_values)
        positions = torch.arange(s, device=tokens.device).repeat(b)
        rows = torch.arange(b, device=tokens.device) * s
        out: list[list[int]] = [[] for _ in range(b)]
        done = torch.zeros(b, dtype=torch.bool)
        for _ in range(max_new_tokens):
            h = gather_vision_embeds(self.tok_embeddings(tokens), vision_bank_VD=bank, vision_bank_indices_T=idx)
            logits = self.decode(h, positions)
            nxt = logits[rows + lengths - 1].argmax(-1)
            for i, t in enumerate(nxt.tolist()):
                if done[i]:
                    continue
                if t == stop_token_id or int(lengths[i]) >= s:
                    done[i] = True
                    continue
                out[i].append(t)
            if bool(done.all()):
                break
            write = (~done).to(lengths.device) & (lengths < s)
            tokens[(rows + lengths)[write]] = nxt[write]
            lengths = lengths + write.long()
        return out

