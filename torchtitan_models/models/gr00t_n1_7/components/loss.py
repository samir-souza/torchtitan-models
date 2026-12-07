"""Masked flow-matching MSE: sum((v_pred - v_target)^2 * mask) / global #valid elements.

Equivalent to GR00T's per-batch ``(mse * action_mask).sum() / action_mask.sum()`` but
normalized by the valid-element count over the whole global batch (all DP ranks and
gradient-accumulation microbatches), which is torchtitan's convention.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import spmd_types as spmd
import torch

from torchtitan.components.loss import BaseLoss
from torchtitan.distributed.spmd_types import current_spmd_mesh


class Gr00tFlowMatchingLoss(BaseLoss):
    @dataclass(kw_only=True, slots=True)
    class Config(BaseLoss.Config):
        pass

    def __init__(self, config: Config):
        del config
        self.fn = None

    def __call__(
        self,
        pred: torch.Tensor,
        labels: torch.Tensor,
        global_loss_token_counts: torch.Tensor | None = None,
        action_mask: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        del kwargs
        err = (pred.float() - labels.float().detach()) ** 2
        if action_mask is not None:
            err = err * action_mask.float()
        loss = err.sum()
        if current_spmd_mesh() is not None:
            spmd.assert_type(loss, {"dp": spmd.P, "cp": spmd.P})
            if global_loss_token_counts is not None:
                spmd.assert_type(global_loss_token_counts, {"dp": spmd.R, "cp": spmd.R, "tp": spmd.I})
        if global_loss_token_counts is not None:
            loss = loss / global_loss_token_counts
        return loss, {}
