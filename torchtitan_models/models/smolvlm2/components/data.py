"""SmolVLM2 torchtitan data components: sample processor + fixed-shape collator.

The raw-row source is ``torchtitan_models.datasets.cauldron.CauldronSource``. The collator lays a micro-batch
out as ``B = num_tokens_per_microbatch / seq_len`` rows of exactly ``seq_len`` tokens (one sample per row,
right-padded, positions restarting per row), which ``CausalSDPA`` relies on, and stacks every row's tiles.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch

from torchtitan.components.data import Collator
from torchtitan.components.data.dataset import SampleProcessor
from torchtitan.components.data.types import DatasetBuildContext, TokenizedTrainingMicrobatch

from torchtitan_models.models.smolvlm2.data.processor import IGNORE_INDEX, ProcessorConfig, SmolVLM2SampleProcessor


class SmolVLM2Processor(SampleProcessor):
    """Grain row processor wrapping ``SmolVLM2SampleProcessor``."""

    @dataclass(kw_only=True, slots=True)
    class Config(SampleProcessor.Config):
        processor_dir: str
        """Hugging Face checkpoint dir holding the processor / tokenizer files."""
        seq_len: int = 512
        image_size: int = 1024

    def __init__(self, config: Config, *, context: DatasetBuildContext | None = None):
        del context
        self.proc = SmolVLM2SampleProcessor(ProcessorConfig(seq_len=config.seq_len, image_size=config.image_size),
                                            config.processor_dir)

    def __call__(self, sample: dict, rng: np.random.Generator) -> dict:
        del rng
        return self.proc(sample["image"], sample["turns"])


def collate_rows(rows: Sequence[dict], seq_len: int, pad_id: int, pixel_dtype: torch.dtype) -> dict[str, torch.Tensor]:
    """Rows of ``input_ids`` / ``labels`` (``<= seq_len``) + patches -> flat ``[B * seq_len]`` tensors."""
    b = len(rows)
    ids = torch.full((b, seq_len), pad_id, dtype=torch.int64)
    labels = torch.full((b, seq_len), IGNORE_INDEX, dtype=torch.int64)
    pad = torch.ones(b, seq_len, dtype=torch.bool)
    for i, r in enumerate(rows):
        n = len(r["input_ids"])
        ids[i, :n] = torch.as_tensor(r["input_ids"])
        labels[i, :n] = torch.as_tensor(r["labels"])
        pad[i, :n] = False
    pixels = torch.as_tensor(np.concatenate([r["pixel_values"] for r in rows])).to(pixel_dtype)
    return {"input": ids.flatten(), "labels": labels.flatten(), "padding_mask": pad.flatten(),
            "positions": torch.arange(seq_len).repeat(b), "pixel_values": pixels}


class SmolVLM2Collator(Collator):
    @dataclass(kw_only=True, slots=True)
    class Config(Collator.Config):
        pad_id: int = 2
        """``<|im_end|>``, the tokenizer's pad token."""
        pixel_dtype: str = "bfloat16"

    def __init__(self, config: Config, *, context: DatasetBuildContext):
        self.cfg = config
        self.seq_len = context.max_context_length
        self.bs, rem = divmod(context.num_tokens_per_microbatch, self.seq_len)
        if rem or self.bs == 0:
            raise ValueError("num_tokens_per_microbatch must be a positive multiple of max_context_length")
        self.pix_dtype = getattr(torch, config.pixel_dtype)

    def num_rows_per_microbatch(self) -> int:
        return self.bs

    def __call__(self, rows: Sequence[dict]) -> TokenizedTrainingMicrobatch:
        b = collate_rows(rows, self.seq_len, self.cfg.pad_id, self.pix_dtype)
        n = (b["labels"] != IGNORE_INDEX).sum()
        return TokenizedTrainingMicrobatch(
            input=b["input"], labels=b["labels"], positions=b["positions"], padding_mask=b["padding_mask"],
            loss_token_counts=n, routing_token_counts=(~b["padding_mask"]).sum().reshape(1),
            model_kwargs={"pixel_values": b["pixel_values"]})
