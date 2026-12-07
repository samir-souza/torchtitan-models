"""Static-shape batching of processed π0.5 samples (framework-agnostic)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch


def collate_samples(samples: Sequence[dict], *, seq_len: int, pixel_dtype: torch.dtype = torch.float32) -> dict:
    """Right-pad prompts to ``seq_len`` with id 0 (openpi pads with ``False`` -> 0) and stack the rest."""
    b = len(samples)
    tokens = np.zeros((b, seq_len), np.int64)
    mask = np.zeros((b, seq_len), bool)
    for i, s in enumerate(samples):
        n = len(s["tokens"])
        if n > seq_len:
            raise ValueError(f"prompt has {n} tokens > seq_len={seq_len}")
        tokens[i, :n] = s["tokens"]
        mask[i, :n] = True
    out = {
        "tokens": torch.from_numpy(tokens),
        "token_mask": torch.from_numpy(mask),
        "pixel_values": torch.from_numpy(np.concatenate([s["pixel_values"] for s in samples])).to(pixel_dtype),
        "image_mask": torch.from_numpy(np.stack([s["image_mask"] for s in samples])),
        "state": torch.from_numpy(np.stack([s["state"] for s in samples])),
    }
    if "action" in samples[0]:
        out["action"] = torch.from_numpy(np.stack([s["action"] for s in samples]))
        out["action_mask"] = torch.from_numpy(np.stack([s["action_mask"] for s in samples]))
    return out
