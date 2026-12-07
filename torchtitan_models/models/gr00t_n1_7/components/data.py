"""GR00T N1.7 torchtitan data components: sample processor + static-shape collator.

The raw-sample source is ``torchtitan_models.datasets.lerobot.LeRobotSource``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

from torchtitan.components.data import Collator
from torchtitan.components.data.dataset import SampleProcessor
from torchtitan.components.data.types import DatasetBuildContext, TrainingMicrobatch

from torchtitan_models.models.gr00t_n1_7.data.collator import collate_samples
from torchtitan_models.datasets.lerobot.embodiment import build_embodiment
from torchtitan_models.models.gr00t_n1_7.data.processor import Gr00tSampleProcessor, ImageAugConfig, ProcessorConfig


class Gr00tProcessor(SampleProcessor):
    """Grain row processor wrapping ``Gr00tSampleProcessor`` (train-mode augmentation)."""

    @dataclass(kw_only=True, slots=True)
    class Config(SampleProcessor.Config):
        tokenizer_dir: str
        statistics_path: str
        embodiment: str = "libero_sim"
        modality_json: str | None = None
        action_horizon: int | None = None
        max_state_dim: int = 132
        max_action_dim: int = 132
        max_action_horizon: int = 40
        use_percentiles: bool = True
        state_dropout_prob: float = 0.2
        image_size: int = 256
        crop_fraction: float = 0.95
        color_jitter: dict[str, float] | None = field(
            default_factory=lambda: {"brightness": 0.3, "contrast": 0.4, "saturation": 0.5, "hue": 0.08}
        )
        augment: bool = True
        image_token_id: int = 151655
        spatial_merge_size: int = 2

    def __init__(self, config: Config, *, context: DatasetBuildContext | None = None):
        del context
        emb = build_embodiment(config.embodiment, config.modality_json, config.action_horizon)
        pcfg = ProcessorConfig(
            max_state_dim=config.max_state_dim,
            max_action_dim=config.max_action_dim,
            max_action_horizon=config.max_action_horizon,
            use_percentiles=config.use_percentiles,
            state_dropout_prob=config.state_dropout_prob,
            image=ImageAugConfig(
                target_size=config.image_size, crop_fraction=config.crop_fraction, color_jitter=config.color_jitter
            ),
        )
        stats = Gr00tSampleProcessor.load_statistics(config.statistics_path)
        self.proc = Gr00tSampleProcessor(pcfg, emb, stats, config.tokenizer_dir, config.image_token_id,
                                         config.spatial_merge_size)
        self.augment = config.augment

    def __call__(self, sample: dict, rng: np.random.Generator) -> dict:
        return self.proc(
            frames=sample["frames"],
            state=sample["state"],
            action=sample["action"],
            language=sample["language"],
            rng=rng if self.augment else None,
        )


@dataclass(kw_only=True, slots=True)
class Gr00tMicrobatch(TrainingMicrobatch):
    labels: torch.Tensor  # normalized action chunk [B, H, Da]
    action_mask: torch.Tensor
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    position_ids: torch.Tensor
    pixel_values: torch.Tensor
    image_token_index: torch.Tensor
    grid_hw: tuple[int, int]
    state: torch.Tensor
    embodiment_id: torch.Tensor
    loss_token_counts: torch.Tensor
    routing_token_counts: torch.Tensor

    def as_input_dict(self) -> dict[str, Any]:
        return {
            "labels": self.labels,
            "action_mask": self.action_mask,
            "input_ids": self.input_ids,
            "attention_mask": self.attention_mask,
            "position_ids": self.position_ids,
            "pixel_values": self.pixel_values,
            "image_token_index": self.image_token_index,
            "grid_hw": self.grid_hw,
            "state": self.state,
            "embodiment_id": self.embodiment_id,
        }


class Gr00tCollator(Collator):
    """Batches ``batch_size`` processed rows into one fixed-shape microbatch.

    The number of rows per microbatch is ``training.num_tokens_per_microbatch_per_dp_rank
    // training.max_context_length`` (use ``max_context_length=1`` so that "tokens" are
    samples), unless ``batch_size`` is set explicitly.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(Collator.Config):
        seq_len: int
        """Fixed (left-padded) prompt length; see ``recipes.prompt_seq_len``."""
        pad_token_id: int = 151643
        image_token_id: int = 151655
        batch_size: int | None = None
        index_dtype: str = "int32"
        """dtype of token / index tensors (int32 avoids int64 emulation on Neuron)."""
        pixel_dtype: str = "bfloat16"

    def __init__(self, config: Config, *, context: DatasetBuildContext):
        self.cfg = config
        if config.batch_size is not None:
            self.bs = config.batch_size
        else:
            self.bs, rem = divmod(context.num_tokens_per_microbatch, context.max_context_length)
            if rem or self.bs == 0:
                raise ValueError("num_tokens_per_microbatch must be a positive multiple of max_context_length")
        self.idx_dtype = getattr(torch, config.index_dtype)
        self.pix_dtype = getattr(torch, config.pixel_dtype)

    def num_rows_per_microbatch(self) -> int:
        return self.bs

    def __call__(self, rows: Sequence[dict]) -> Gr00tMicrobatch:
        b = collate_samples(
            rows,
            seq_len=self.cfg.seq_len,
            pad_token_id=self.cfg.pad_token_id,
            image_token_id=self.cfg.image_token_id,
            pixel_dtype=self.pix_dtype,
        )
        mask = b["action_mask"]
        n = mask.sum()
        return Gr00tMicrobatch(
            labels=b["action"],
            action_mask=mask,
            input_ids=b["input_ids"].to(self.idx_dtype),
            attention_mask=b["attention_mask"],
            position_ids=b["position_ids"].to(self.idx_dtype),
            pixel_values=b["pixel_values"],
            image_token_index=b["image_token_index"].to(self.idx_dtype),
            grid_hw=b["grid_hw"],
            state=b["state"],
            embodiment_id=b["embodiment_id"].to(self.idx_dtype),
            loss_token_counts=n,
            routing_token_counts=n.reshape(1),
        )
