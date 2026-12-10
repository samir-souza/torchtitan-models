"""Load Hugging Face Qwen3.5 checkpoints through torchtitan's ``Qwen35StateDictAdapter``.

Only the tensors the (possibly truncated) model holds are read: text layers ``< len(layers)``, vision blocks
``< vision num_layers``, and no MTP head (``mtp.*``; not used).
"""

from __future__ import annotations

import json
import os
import re
from collections import defaultdict

import torch

from torchtitan.models.qwen3_5.state_dict_adapter import Qwen35StateDictAdapter

_TEXT = re.compile(r"^model\.language_model\.layers\.(\d+)\.")
_VISION = re.compile(r"^model\.visual\.blocks\.(\d+)\.")


def wanted_hf_keys(keys, num_layers: int, num_vision_layers: int | None) -> list[str]:
    out = []
    for k in keys:
        if k.startswith("mtp."):
            continue
        m = _TEXT.match(k)
        if m and int(m.group(1)) >= num_layers:
            continue
        m = _VISION.match(k)
        if m and (num_vision_layers is None or int(m.group(1)) >= num_vision_layers):
            continue
        if k.startswith("model.visual.") and num_vision_layers is None:
            continue
        out.append(k)
    return out


def load_pretrained(model: torch.nn.Module, ckpt_dir: str, *, strict: bool = True) -> list[str]:
    """Load a Hugging Face checkpoint into an unsharded ``Qwen35Model``. Returns the missing native keys."""
    from safetensors import safe_open

    cfg = model.config
    n_vis = cfg.vision_encoder.num_layers if cfg.vision_encoder is not None else None
    with open(os.path.join(ckpt_dir, "model.safetensors.index.json")) as f:
        weight_map = json.load(f)["weight_map"]
    by_file = defaultdict(list)
    for k in wanted_hf_keys(weight_map, len(cfg.layers), n_vis):
        by_file[weight_map[k]].append(k)
    hf = {}
    for fname, keys in by_file.items():
        with safe_open(os.path.join(ckpt_dir, fname), framework="pt", device="cpu") as f:
            for k in keys:
                hf[k] = f.get_tensor(k)
    native = Qwen35StateDictAdapter(cfg, ckpt_dir).from_hf(hf)
    sd = model.state_dict()
    unexpected = sorted(set(native) - set(sd))
    if unexpected:
        raise KeyError(f"adapter produced keys the model lacks: {unexpected[:8]}")
    for k, v in native.items():
        if tuple(v.shape) != tuple(sd[k].shape):
            raise ValueError(f"{k}: checkpoint {tuple(v.shape)} vs model {tuple(sd[k].shape)}")
    missing = sorted(set(sd) - set(native))
    if strict and missing:
        raise KeyError(f"missing keys: {missing[:10]} ({len(missing)} total)")
    model.load_state_dict({k: v.to(sd[k].dtype) for k, v in native.items()}, strict=False)
    return missing
