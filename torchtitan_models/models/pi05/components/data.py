"""π0.5 torchtitan data components: sample processor + static-shape collator.

The raw-sample source is ``torchtitan_models.datasets.lerobot.LeRobotSource`` (shared with GR00T), with
``pad_action_chunks=True`` (openpi's LeRobot loader samples every frame).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from torchtitan.components.data import Collator
from torchtitan.components.data.dataset import SampleProcessor
from torchtitan.components.data.types import DatasetBuildContext, TrainingMicrobatch

from torchtitan_models.datasets.lerobot.embodiment import build_embodiment
from torchtitan_models.models.pi05.data.collator import collate_samples
from torchtitan_models.models.pi05.data.processor import Pi05SampleProcessor, ProcessorConfig, load_norm_stats


class Pi05Processor(SampleProcessor):
    """Grain row processor wrapping ``Pi05SampleProcessor`` (augmax augmentation in training)."""

    @dataclass(kw_only=True, slots=True)
    class Config(SampleProcessor.Config):
        tokenizer_path: str
        norm_stats_path: str
        embodiment: str = "libero_sim"
        modality_json: str | None = None
        action_horizon: int | None = None
        action_dim: int = 32
        image_size: int = 224
        augment: bool = True

    def __init__(self, config: Config, *, context: DatasetBuildContext | None = None):
        del context
        emb = build_embodiment(config.embodiment, config.modality_json, config.action_horizon)
        pcfg = ProcessorConfig(image_size=config.image_size, action_dim=config.action_dim, augment=config.augment)
        self.proc = Pi05SampleProcessor(pcfg, emb, load_norm_stats(config.norm_stats_path), config.tokenizer_path)

    def __call__(self, sample: dict, rng: np.random.Generator) -> dict:
        return self.proc(frames=sample["frames"], state=sample["state"], action=sample["action"],
                         language=sample["language"], rng=rng)


@dataclass(kw_only=True, slots=True)
class Pi05Microbatch(TrainingMicrobatch):
    labels: torch.Tensor  # normalized, zero-padded action chunk [B, H, 32]
    action_mask: torch.Tensor  # all ones: openpi's loss averages over every (step, dim)
    pixel_values: torch.Tensor
    image_mask: torch.Tensor
    tokens: torch.Tensor
    token_mask: torch.Tensor
    loss_token_counts: torch.Tensor
    routing_token_counts: torch.Tensor

    def as_input_dict(self) -> dict[str, Any]:
        return {"labels": self.labels, "action_mask": self.action_mask, "pixel_values": self.pixel_values,
                "image_mask": self.image_mask, "tokens": self.tokens, "token_mask": self.token_mask}


class Pi05Collator(Collator):
    @dataclass(kw_only=True, slots=True)
    class Config(Collator.Config):
        seq_len: int
        """Fixed (right-padded) prompt length; see ``recipes.prompt_seq_len``."""
        batch_size: int | None = None
        index_dtype: str = "int32"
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

    def __call__(self, rows: Sequence[dict]) -> Pi05Microbatch:
        b = collate_samples(rows, seq_len=self.cfg.seq_len, pixel_dtype=self.pix_dtype)
        mask = b["action_mask"]
        n = mask.sum()
        return Pi05Microbatch(labels=b["action"], action_mask=mask, pixel_values=b["pixel_values"],
                              image_mask=b["image_mask"], tokens=b["tokens"].to(self.idx_dtype),
                              token_mask=b["token_mask"], loss_token_counts=n, routing_token_counts=n.reshape(1))
