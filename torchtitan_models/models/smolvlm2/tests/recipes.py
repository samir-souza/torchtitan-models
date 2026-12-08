"""Test-only torchtitan configs for SmolVLM2 (integration tests / bring-up).

    MODULE=torchtitan_models.models.smolvlm2.tests.recipes CONFIG=<name> bash torchtitan_models/scripts/train.sh
"""

from __future__ import annotations

import os

from torchtitan.trainer import Trainer

from torchtitan_models.models.smolvlm2.recipes import cauldron_recipe


def _defaults(**kv: str) -> None:
    for k, v in kv.items():
        os.environ.setdefault(k, v)


def _small() -> None:
    _defaults(SMOLVLM2_MAX_ROWS="512", SMOLVLM2_VAL_ROWS="16", SMOLVLM2_STEPS="10", SMOLVLM2_BATCH="2",
              SMOLVLM2_LOG_FREQ="1", SMOLVLM2_WARMUP="2", SMOLVLM2_VAL_FREQ="5", SMOLVLM2_VAL_STEPS="2",
              SMOLVLM2_TRACKIO="0")


def smolvlm2_debugmodel() -> Trainer.Config:
    """Tiny random-init model (no pretrained weights): the training loop, validation and FSDP quickly."""
    _small()
    return cauldron_recipe("debugmodel", pretrained=False)


def smolvlm2_2layer_pretrained() -> Trainer.Config:
    """2 layers per stack with the pretrained weights of the kept layers: HF load / export through the adapter."""
    _small()
    return cauldron_recipe("256m", pretrained=True, layers=2)
