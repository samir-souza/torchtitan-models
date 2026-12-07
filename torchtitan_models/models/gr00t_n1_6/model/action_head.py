"""GR00T N1.6 action head: the N1.7 flow-matching head (``Gr00tActionHead``) with N1.6's state dropout.

Same modules and parameter names as N1.7 (32-block AlternateVLDiT, embodiment-conditioned
encoders / decoder, ``vlln``, action position embedding); N1.6 has no VL self-attention. N1.6
replaces dropped state features by a learned ``mask_token`` (``Gr00tN1d6ActionHead`` in
Isaac-GR00T n1d6) where N1.7 zeroes them.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from torchtitan_models.models.gr00t_n1_7.model.action_head import Gr00tActionHead


class Gr00tN1d6ActionHead(Gr00tActionHead):
    @dataclass(kw_only=True, slots=True)
    class Config(Gr00tActionHead.Config):
        input_embedding_dim: int
        use_mask_token: bool = True
        """Learned ``mask_token`` [1, 1, input_embedding_dim] (the reference creates it when
        ``state_dropout_prob > 0``; the released base checkpoint has none, so it starts from
        ``param_init``: N(0, 0.02), as Isaac-GR00T's ``_create_model``)."""

    def __init__(self, config: Config):
        super().__init__(config)
        self.mask_token = nn.Parameter(torch.empty(1, 1, config.input_embedding_dim)) if config.use_mask_token else None

    def encode_state(self, state, embodiment_id, state_dropout=None):
        """state [B, 1, max_state_dim]; ``state_dropout`` optional [B] in {0, 1} (1 = use ``mask_token``)."""
        feats = self.state_encoder(state.reshape(state.shape[0], 1, -1).to(self.compute_dtype), embodiment_id)
        if state_dropout is not None:
            if self.mask_token is None:
                raise ValueError("state dropout needs use_mask_token=True")
            d = state_dropout.to(feats.dtype)[:, None, None]
            feats = feats * (1 - d) + self.mask_token.to(feats.dtype) * d
        return feats
