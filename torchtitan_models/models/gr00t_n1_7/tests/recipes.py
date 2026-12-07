"""Test-only torchtitan configs (integration tests / bring-up), kept out of ``torchtitan_models.models.gr00t_n1_7.recipes``.

    torchrun ... -m torchtitan_models.train --module torchtitan_models.models.gr00t_n1_7.tests.recipes --config <name>
"""

from __future__ import annotations

import os

from torchtitan_models.models.gr00t_n1_7.components.trainer import Gr00tTrainer
from torchtitan_models.models.gr00t_n1_7.recipes import libero_recipe


def _defaults(**kv: str) -> None:
    for k, v in kv.items():
        os.environ.setdefault(k, v)


def gr00t_n1_7_debugmodel() -> Gr00tTrainer.Config:
    """Tiny random-init model (no pretrained weights): validates the training loop quickly."""
    _defaults(GR00T_EPISODES="2", GR00T_STEPS="10", GR00T_BATCH="2", GR00T_LOG_FREQ="1")
    return libero_recipe("debugmodel", pretrained=False)


def gr00t_n1_7_2layer_pretrained() -> Gr00tTrainer.Config:
    """2-block-per-stack model with the pretrained weights of the kept blocks: exercises the HF
    checkpoint load through the state-dict adapter + FSDP quickly."""
    _defaults(GR00T_EPISODES="2", GR00T_STEPS="10", GR00T_BATCH="2", GR00T_LOG_FREQ="1")
    return libero_recipe("gr00t-n1.7-3b", pretrained=True, layers=2)


def gr00t_n1_7_libero10_debug() -> Gr00tTrainer.Config:
    """Full 3.1B model, short run (4 episodes, 20 steps)."""
    _defaults(GR00T_EPISODES="4", GR00T_STEPS="20", GR00T_BATCH="2", GR00T_LOG_FREQ="1")
    return libero_recipe("gr00t-n1.7-3b", pretrained=True)
