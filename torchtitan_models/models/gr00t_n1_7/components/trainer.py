"""GR00T trainer: torchtitan ``Trainer`` with per-DP-rank RNG streams.

Pretrained weights are loaded by torchtitan's ``CheckpointManager`` from the GR00T HF checkpoint
(``initial_load_in_hf``) through ``Gr00tStateDictAdapter``; see ``recipes.py``.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import torch

from torchtitan.distributed import utils as dist_utils
from torchtitan.trainer import Trainer


class Gr00tTrainer(Trainer):
    @dataclass(kw_only=True, slots=True)
    class Config(Trainer.Config):
        pass

    def __init__(self, config: Config):
        super().__init__(config)
        # Noise / flow time / state dropout are sampled per step on the host: DP ranks need distinct
        # streams (dataset augmentation uses Grain's own per-sample RNG), as in FluxTrainer.
        dist_utils.set_determinism(
            self.engine.parallelism_context,
            self.engine.device,
            config.debug,
            distinct_seed_mesh_axes=["cp", "dp_shard", "dp_replicate"],
        )
        rank = int(os.environ.get("RANK", "0"))
        torch.manual_seed((config.debug.seed if config.debug.seed is not None else 0) * 1000 + rank)
