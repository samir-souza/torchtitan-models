"""State-dict adapter between ``Gr00tN1d6Model`` and the GR00T N1.6 HF checkpoint.

HF (Isaac-GR00T n1d6 ``Gr00tN1d6``)                        native (torchtitan)
  backbone.model.vision_model.vision_model.*                backbone.vision_model.*
  backbone.model.vision_model.vision_model.head.*           (SigLIP pooling head, unused: dropped)
  backbone.model.mlp1.{0,1,3}.*                             backbone.mlp1.{norm,fc1,fc2}.*
  backbone.model.language_model.model.*                     backbone.language_model.*
  backbone.model.language_model.lm_head.weight              (unused: dropped)
  action_head.*                                             action_head.*  (identical)

``action_head.mask_token`` is optional on load: the released base checkpoint has none (its config
has ``state_dropout_prob=0``), and Isaac-GR00T then initializes it randomly. torchtitan's HF load
reads every key ``to_hf`` returns, so ``get_hf_storage_reader`` (called between ``to_hf`` and the
read) removes optional keys that the source checkpoint lacks; they keep their ``param_init`` values
(``ModelWrapper.load_state_dict`` is non-strict). Saves always include them.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any

import torch

from torchtitan.models.base.state_dict_adapter import StateDictAdapter

HF_VISION = "backbone.model.vision_model.vision_model."
HF_MLP1 = "backbone.model.mlp1."
HF_TEXT = "backbone.model.language_model.model."
NATIVE_VISION = "backbone.vision_model."
NATIVE_MLP1 = "backbone.mlp1."
NATIVE_TEXT = "backbone.language_model."
MLP1_NAMES = {"0": "norm", "1": "fc1", "3": "fc2"}
MLP1_INDEX = {v: k for k, v in MLP1_NAMES.items()}
OPTIONAL_KEYS = ("action_head.mask_token",)


def hf_to_native_key(key: str) -> str | None:
    if key.startswith(HF_VISION):
        rest = key[len(HF_VISION):]
        return None if rest.startswith("head.") else NATIVE_VISION + rest
    if key.startswith(HF_MLP1):
        idx, _, rest = key[len(HF_MLP1):].partition(".")
        return NATIVE_MLP1 + MLP1_NAMES[idx] + "." + rest if idx in MLP1_NAMES else None
    if key.startswith(HF_TEXT):
        return NATIVE_TEXT + key[len(HF_TEXT):]
    if key.startswith("action_head."):
        return key
    return None


def native_to_hf_key(key: str) -> str:
    if key.startswith(NATIVE_VISION):
        return HF_VISION + key[len(NATIVE_VISION):]
    if key.startswith(NATIVE_MLP1):
        name, _, rest = key[len(NATIVE_MLP1):].partition(".")
        return HF_MLP1 + MLP1_INDEX[name] + "." + rest
    if key.startswith(NATIVE_TEXT):
        return HF_TEXT + key[len(NATIVE_TEXT):]
    return key


def checkpoint_keys(path: str) -> set[str] | None:
    """Tensor names of an HF checkpoint directory (index or single file), or None if unreadable."""
    index = os.path.join(path, "model.safetensors.index.json")
    if os.path.exists(index):
        with open(index) as f:
            return set(json.load(f)["weight_map"])
    files = [os.path.join(path, f) for f in os.listdir(path) if f.endswith(".safetensors")] if os.path.isdir(path) else []
    if not files:
        return None
    from safetensors import safe_open

    keys: set[str] = set()
    for fn in files:
        with safe_open(fn, framework="pt") as f:
            keys |= set(f.keys())
    return keys


class Gr00tN1d6StateDictAdapter(StateDictAdapter):
    def __init__(self, model_config, hf_assets_path: str | None):
        super().__init__(model_config, hf_assets_path)
        self._base_fqn_to_index = dict(self.fqn_to_index_mapping) if self.fqn_to_index_mapping else None
        self._last_hf: dict[str, Any] | None = None
        bb = model_config.backbone
        self.num_text_layers = len(bb.language_model.layers)
        self.num_vision_layers = len(bb.vision_model.encoder.layers)
        self.num_dit_blocks = len(model_config.action_head.model.transformer_blocks)

    def to_hf(self, state_dict: dict[str, Any], *, to_quantized_layout: bool = False) -> dict[str, Any]:
        if to_quantized_layout:
            raise ValueError(f"{type(self).__name__} does not support quantized HF checkpoints.")
        out = {native_to_hf_key(k): v for k, v in state_dict.items()}
        base = self._base_fqn_to_index
        if base is not None and set(out) - set(OPTIONAL_KEYS) <= set(base):
            # Write only the files of the tensors we produce (see the N1.7 adapter); optional keys go
            # into the file of the other action-head tensors.
            fallback = base.get("action_head.vlln.weight", max(base.values()))
            self.fqn_to_index_mapping = {k: base.get(k, fallback) for k in out}
        self._last_hf = out
        return out

    def get_hf_storage_reader(self, path: str, from_quantized: bool = False, *, thread_count: int | None = None):
        keys = checkpoint_keys(path)
        if keys is not None and self._last_hf is not None:
            for k in OPTIONAL_KEYS:
                if k not in keys:
                    self._last_hf.pop(k, None)  # the dict torchtitan is about to load into
        return super().get_hf_storage_reader(path, from_quantized, thread_count=thread_count)

    def from_hf(self, hf_state_dict: dict[str, Any], *, is_quantized_layout: bool = False) -> dict[str, Any]:
        if is_quantized_layout:
            raise ValueError(f"{type(self).__name__} does not support quantized HF checkpoints.")
        out = {}
        for key, value in hf_state_dict.items():
            nk = hf_to_native_key(key)
            if nk is not None and self._kept(nk):
                out[nk] = value
        return out

    def _kept(self, native_key: str) -> bool:
        """Drop checkpoint tensors of blocks a reduced flavor does not have."""
        for pattern, n in (
            (r"language_model\.layers\.(\d+)\.", self.num_text_layers),
            (r"vision_model\.encoder\.layers\.(\d+)\.", self.num_vision_layers),
            (r"action_head\.model\.transformer_blocks\.(\d+)\.", self.num_dit_blocks),
        ):
            m = re.search(pattern, native_key)
            if m and int(m.group(1)) >= n:
                return False
        return True

    # ---------------------------------------------------------------- offline helpers
    @staticmethod
    def hf_weight_files(ckpt_dir: str) -> list[str]:
        index = os.path.join(ckpt_dir, "model.safetensors.index.json")
        if os.path.exists(index):
            with open(index) as f:
                return sorted({os.path.join(ckpt_dir, v) for v in json.load(f)["weight_map"].values()})
        single = os.path.join(ckpt_dir, "model.safetensors")
        if os.path.exists(single):
            return [single]
        raise FileNotFoundError(f"No safetensors weights found in {ckpt_dir}")

    def load_hf_native(self, ckpt_dir: str, expected: dict[str, torch.Tensor] | None = None) -> dict[str, torch.Tensor]:
        """Read an HF checkpoint from disk into native keys (CPU; cast to ``expected`` dtypes)."""
        from safetensors import safe_open

        out: dict[str, torch.Tensor] = {}
        for path in self.hf_weight_files(ckpt_dir):
            with safe_open(path, framework="pt", device="cpu") as f:
                part = self.from_hf({k: f.get_tensor(k) for k in f.keys()})
            for k, v in part.items():
                if expected is not None:
                    if k not in expected:
                        continue
                    if tuple(v.shape) != tuple(expected[k].shape):
                        raise ValueError(f"{k}: checkpoint {tuple(v.shape)} vs model {tuple(expected[k].shape)}")
                    v = v.to(expected[k].dtype)
                out[k] = v
        return out


def load_pretrained(model: torch.nn.Module, ckpt_dir: str, strict: bool = True) -> list[str]:
    """Load a GR00T N1.6 HF checkpoint into an unsharded model (tests / inference). Returns missing keys.

    Optional keys (``mask_token``) missing from the checkpoint keep their current values.
    """
    adapter = Gr00tN1d6StateDictAdapter(model.config, None)
    sd = model.state_dict()
    loaded = adapter.load_hf_native(ckpt_dir, expected=sd)
    missing = sorted(set(sd) - set(loaded))
    hard = [k for k in missing if k not in OPTIONAL_KEYS]
    if strict and hard:
        raise KeyError(f"missing keys in checkpoint: {hard[:10]} ... ({len(hard)} total)")
    model.load_state_dict(loaded, strict=False)
    return missing
