"""π0.5 trainer: the GR00T trainer (per-DP-rank RNG for host-side noise / time) + EMA export.

openpi keeps an EMA of the weights (decay 0.999) and its released checkpoints are the EMA weights.
torchtitan's ``EMA`` (``Optim.Config.ema``) tracks it and checkpoints it with the training state
(intermediate DCP checkpoints resume with it). With ``export_ema``, the EMA weights replace the
live parameters after the final step, just before the final (HF) checkpoint is written.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import torch

from torchtitan.distributed.utils import get_local_tensor

from torchtitan_models.models.gr00t_n1_7.components.trainer import Gr00tTrainer

logger = logging.getLogger(__name__)


class Pi05Trainer(Gr00tTrainer):
    @dataclass(kw_only=True, slots=True)
    class Config(Gr00tTrainer.Config):
        export_ema: bool = True
        """Write the EMA weights (first configured decay) as the final checkpoint."""

    def train_step(self, data_iterator):
        super().train_step(data_iterator)
        if self.config.export_ema and self.engine.num_completed_steps == self.config.training.steps:
            self.swap_in_ema()

    @torch.no_grad()
    def swap_in_ema(self) -> None:
        ema = self.engine.optim.ema
        if ema is None:
            logger.warning("export_ema: no EMA configured (optim.ema); exporting the live weights")
            return
        key = ema.ema_keys[0]
        n = 0
        for opt in ema._param_optimizers:
            for group in opt.param_groups:
                for p in group["params"]:
                    get_local_tensor(p).copy_(get_local_tensor(opt.state[p]["ema_params"][key]).to(get_local_tensor(p).device))
                    n += 1
        logger.info("export_ema: copied EMA %s into %d parameters for the final checkpoint", key, n)
