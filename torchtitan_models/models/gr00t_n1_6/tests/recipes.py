"""Test-only torchtitan configs for GR00T N1.6 (integration tests / bring-up).

    MODULE=torchtitan_models.models.gr00t_n1_6.tests.recipes CONFIG=<name> bash torchtitan_models/scripts/train.sh
"""

from __future__ import annotations

import os

from torchtitan_models.models.gr00t_n1_6.recipes import libero_recipe
from torchtitan_models.models.gr00t_n1_7.components.trainer import Gr00tTrainer


def _defaults(**kv: str) -> None:
    for k, v in kv.items():
        os.environ.setdefault(k, v)


def gr00t_n1_6_debugmodel() -> Gr00tTrainer.Config:
    """Tiny random-init model (no pretrained weights): validates the training loop quickly."""
    _defaults(GR00T_EPISODES="2", GR00T_STEPS="10", GR00T_BATCH="2", GR00T_LOG_FREQ="1")
    return libero_recipe("debugmodel", pretrained=False)


def gr00t_n1_6_2layer_pretrained() -> Gr00tTrainer.Config:
    """2-block-per-stack model with the pretrained weights of the kept blocks (top LLM layer trainable):
    HF load through the adapter (incl. the missing ``mask_token``), FSDP, HF export."""
    _defaults(GR00T_EPISODES="2", GR00T_STEPS="10", GR00T_BATCH="2", GR00T_LOG_FREQ="1", GR00T_TUNE_TOP_LLM="1")
    return libero_recipe("gr00t-n1.6-3b", pretrained=True, layers=2)


def gr00t_n1_6_libero10_debug() -> Gr00tTrainer.Config:
    """Full 3B model, short run (4 episodes, 20 steps)."""
    _defaults(GR00T_EPISODES="4", GR00T_STEPS="20", GR00T_BATCH="2", GR00T_LOG_FREQ="1")
    return libero_recipe("gr00t-n1.6-3b", pretrained=True)
