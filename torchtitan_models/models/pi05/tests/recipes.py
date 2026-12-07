"""Test-only torchtitan configs for π0.5 (integration tests / bring-up).

    MODULE=torchtitan_models.models.pi05.tests.recipes CONFIG=<name> bash torchtitan_models/scripts/train.sh
"""

from __future__ import annotations

import os

from torchtitan_models.models.pi05.components.trainer import Pi05Trainer
from torchtitan_models.models.pi05.recipes import libero_recipe


def _defaults(**kv: str) -> None:
    for k, v in kv.items():
        os.environ.setdefault(k, v)


def pi05_debugmodel() -> Pi05Trainer.Config:
    """Tiny random-init model (no pretrained weights): the training loop, EMA and FSDP quickly."""
    _defaults(PI05_EPISODES="2", PI05_STEPS="10", PI05_BATCH="2", PI05_LOG_FREQ="1", PI05_WARMUP="2")
    return libero_recipe("debugmodel", pretrained=False)


def pi05_2layer_pretrained() -> Pi05Trainer.Config:
    """2 layers per stack with the pretrained weights of the kept layers: HF load / export through the adapter."""
    _defaults(PI05_EPISODES="2", PI05_STEPS="10", PI05_BATCH="2", PI05_LOG_FREQ="1", PI05_WARMUP="2")
    return libero_recipe("pi05", pretrained=True, layers=2)
