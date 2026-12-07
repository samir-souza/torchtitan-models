"""Static-shape batching of processed GR00T samples (framework-agnostic)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch


def collate_samples(
    samples: Sequence[dict],
    *,
    seq_len: int,
    pad_token_id: int,
    image_token_id: int,
    pixel_dtype: torch.dtype = torch.float32,
    spatial_merge_size: int = 2,
) -> dict:
    """Left-pad prompts to a fixed ``seq_len`` and stack everything else.

    Fixed shapes (``seq_len``, number of views, image grid) mean that accelerator
    graphs compile once. Padded M-RoPE positions are 1 (as in HF ``get_rope_index``).
    """
    b = len(samples)
    grid = samples[0]["grid_hw"]
    if any(s["grid_hw"] != grid for s in samples):
        raise ValueError("all images in a batch must share one patch grid")
    input_ids = np.full((b, seq_len), pad_token_id, np.int64)
    attn = np.zeros((b, seq_len), bool)
    pos = np.ones((3, b, seq_len), np.int64)
    for i, s in enumerate(samples):
        n = len(s["input_ids"])
        if n > seq_len:
            raise ValueError(f"prompt has {n} tokens > seq_len={seq_len}; increase seq_len")
        input_ids[i, seq_len - n :] = s["input_ids"]
        attn[i, seq_len - n :] = True
        pos[:, i, seq_len - n :] = s["position_ids"]
    image_mask = input_ids == image_token_id
    flat = image_mask.reshape(-1)
    idx = np.where(flat, np.cumsum(flat) - 1, 0).reshape(b, seq_len)
    out = {
        "input_ids": torch.from_numpy(input_ids),
        "attention_mask": torch.from_numpy(attn),
        "position_ids": torch.from_numpy(pos),
        "image_token_index": torch.from_numpy(idx.astype(np.int64)),
        "pixel_values": torch.from_numpy(np.concatenate([s["pixel_values"] for s in samples])).to(pixel_dtype),
        "grid_hw": tuple(int(g) for g in grid),
        "state": torch.from_numpy(np.stack([s["state"] for s in samples])),
        "embodiment_id": torch.tensor([int(s["embodiment_id"]) for s in samples], dtype=torch.long),
    }
    n_img_tokens = int(flat.sum())
    expected = out["pixel_values"].shape[0] // spatial_merge_size**2
    if n_img_tokens != expected:
        raise ValueError(f"{n_img_tokens} image tokens but {expected} merged image patches")
    if "action" in samples[0]:
        out["action"] = torch.from_numpy(np.stack([s["action"] for s in samples]))
        out["action_mask"] = torch.from_numpy(np.stack([s["action_mask"] for s in samples]))
    return out
