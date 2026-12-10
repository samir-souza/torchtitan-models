"""Static-shape batching of processed GR00T N1.6 samples (framework-agnostic)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch


def collate_samples(samples: Sequence[dict], *, seq_len: int, pad_token_id: int, image_token_id: int,
                    tokens_per_image: int, pixel_dtype: torch.dtype = torch.float32) -> dict:
    """Left-pad prompts to a fixed ``seq_len`` (as the reference's left-padding tokenizer) and stack.

    ``image_token_index`` maps every ``<IMG_CONTEXT>`` token to its row of the merged image
    embeddings (images in batch order), which is how Eagle assigns ``vit_embeds``.
    """
    b = len(samples)
    hw = samples[0]["image_hw"]
    if any(s["image_hw"] != hw for s in samples):
        raise ValueError("all images in a batch must share one size")
    input_ids = np.full((b, seq_len), pad_token_id, np.int64)
    attn = np.zeros((b, seq_len), bool)
    for i, s in enumerate(samples):
        n = len(s["input_ids"])
        if n > seq_len:
            raise ValueError(f"prompt has {n} tokens > seq_len={seq_len}; increase seq_len")
        input_ids[i, seq_len - n:] = s["input_ids"]
        attn[i, seq_len - n:] = True
    flat = (input_ids == image_token_id).reshape(-1)
    idx = np.where(flat, np.cumsum(flat) - 1, 0).reshape(b, seq_len)
    n_images = sum(int(s["num_images"]) for s in samples)
    if int(flat.sum()) != n_images * tokens_per_image:
        raise ValueError(f"{int(flat.sum())} image tokens but {n_images} images x {tokens_per_image}")
    out = {
        "input_ids": torch.from_numpy(input_ids),
        "attention_mask": torch.from_numpy(attn),
        "image_token_index": torch.from_numpy(idx.astype(np.int64)),
        "pixel_values": torch.from_numpy(np.concatenate([s["pixel_values"] for s in samples])).to(pixel_dtype),
        "state": torch.from_numpy(np.stack([s["state"] for s in samples])),
        "embodiment_id": torch.tensor([int(s["embodiment_id"]) for s in samples], dtype=torch.long),
    }
    if "action" in samples[0]:
        out["action"] = torch.from_numpy(np.stack([s["action"] for s in samples]))
        out["action_mask"] = torch.from_numpy(np.stack([s["action_mask"] for s in samples]))
    return out
