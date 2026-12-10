"""Test-only torchtitan configs for Qwen3.5 (bring-up, profiling, integration tests).

    NPROC=8 MODULE=torchtitan_models.models.qwen3_5.tests.recipes CONFIG=<name> bash torchtitan_models/scripts/train.sh
"""

from __future__ import annotations

import os

from torchtitan.trainer import Trainer

from torchtitan_models.models.qwen3_5.recipes import text_cpt_recipe


def _defaults(**kv: str) -> None:
    for k, v in kv.items():
        os.environ.setdefault(k, v)


def qwen35_minified_text() -> Trainer.Config:
    """35B-A3B truncated to 4 text layers (3 GDN + 1 attention) and 4 vision blocks, real weights, FineWeb rows of 4096."""
    _defaults(QWEN35_LAYERS="4", QWEN35_VISION_LAYERS="4", QWEN35_STEPS="20", QWEN35_WARMUP="2")
    return text_cpt_recipe()


def qwen35_debugmodel_text() -> Trainer.Config:
    """torchtitan's tiny random-init debugmodel_moe with the Trainium seams: the training loop quickly."""
    _defaults(QWEN35_PRETRAINED="0", QWEN35_STEPS="10", QWEN35_WARMUP="2", QWEN35_SEQ_LEN="512")
    return text_cpt_recipe("debugmodel_moe")
