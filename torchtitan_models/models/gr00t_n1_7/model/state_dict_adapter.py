"""State-dict adapter between ``Gr00tN1d7Model`` and the GR00T N1.7 HF checkpoint.

HF (Isaac-GR00T ``Gr00tN1d7``)                        native (torchtitan)
  backbone.model.model.visual.*                       backbone.visual.*
  backbone.model.model.visual.patch_embed.proj.weight backbone.visual.patch_embed.proj.weight
      Conv3d [D, C, T, P, P]                              Linear [D, C*T*P*P]
  backbone.model.model.language_model.*               backbone.language_model.*
  backbone.model.lm_head.weight                       (not used by GR00T; dropped on load)
  action_head.*                                       action_head.*  (identical)

Used by ``CheckpointManager`` (``initial_load_in_hf`` / ``last_save_in_hf``) with possibly
FSDP-sharded DTensors, and by offline conversion with plain CPU tensors.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any

import torch

from torchtitan.models.base.state_dict_adapter import StateDictAdapter

HF_VISUAL = "backbone.model.model.visual."
HF_TEXT = "backbone.model.model.language_model."
NATIVE_VISUAL = "backbone.visual."
NATIVE_TEXT = "backbone.language_model."
PATCH_EMBED = "visual.patch_embed.proj.weight"
_LAYER_RE = re.compile(r"language_model\.layers\.(\d+)\.")


def hf_to_native_key(key: str) -> str | None:
    if key.startswith(HF_VISUAL):
        return NATIVE_VISUAL + key[len(HF_VISUAL):]
    if key.startswith(HF_TEXT):
        return NATIVE_TEXT + key[len(HF_TEXT):]
    if key.startswith("action_head."):
        return key
    return None  # lm_head and anything unknown


def native_to_hf_key(key: str) -> str:
    if key.startswith(NATIVE_VISUAL):
        return HF_VISUAL + key[len(NATIVE_VISUAL):]
    if key.startswith(NATIVE_TEXT):
        return HF_TEXT + key[len(NATIVE_TEXT):]
    return key


class Gr00tStateDictAdapter(StateDictAdapter):
    def __init__(self, model_config, hf_assets_path: str | None):
        super().__init__(model_config, hf_assets_path)
        self._base_fqn_to_index = dict(self.fqn_to_index_mapping) if self.fqn_to_index_mapping else None
        b = model_config.backbone.visual
        self.patch_shape = (b.patch_embed.proj.out_features, b.in_channels, b.temporal_patch_size,
                            b.patch_size, b.patch_size)
        self.num_text_layers = len(model_config.backbone.language_model.layers)
        self.num_vision_blocks = len(b.blocks)
        self.num_dit_blocks = len(model_config.action_head.model.transformer_blocks)
        vlsa = model_config.action_head.vl_self_attention
        self.num_vlsa_blocks = len(vlsa.transformer_blocks) if vlsa is not None else 0

    def to_hf(self, state_dict: dict[str, Any], *, to_quantized_layout: bool = False) -> dict[str, Any]:
        if to_quantized_layout:
            raise ValueError(f"{type(self).__name__} does not support quantized HF checkpoints.")
        out = {}
        for key, value in state_dict.items():
            hf_key = native_to_hf_key(key)
            if key.endswith(PATCH_EMBED) and value.dim() == 2:
                value = value.view(*self.patch_shape)
            out[hf_key] = value
        # The HF writer consolidates files from ``fqn_to_index_mapping`` (read right after this
        # call). The base checkpoint index also lists tensors this model does not produce
        # (``lm_head``, blocks dropped by a reduced flavor); keeping them yields malformed files.
        if self._base_fqn_to_index is not None and set(out) <= set(self._base_fqn_to_index):
            self.fqn_to_index_mapping = {k: self._base_fqn_to_index[k] for k in out}
        return out

    def from_hf(self, hf_state_dict: dict[str, Any], *, is_quantized_layout: bool = False) -> dict[str, Any]:
        if is_quantized_layout:
            raise ValueError(f"{type(self).__name__} does not support quantized HF checkpoints.")
        out = {}
        for key, value in hf_state_dict.items():
            nk = hf_to_native_key(key)
            if nk is None or not self._kept(nk):
                continue
            if nk.endswith(PATCH_EMBED) and value.dim() == 5:
                value = value.reshape(value.shape[0], -1)
            out[nk] = value
        return out

    def _kept(self, native_key: str) -> bool:
        """Drop checkpoint tensors of blocks a reduced flavor does not have."""
        for pattern, n in (
            (r"language_model\.layers\.(\d+)\.", self.num_text_layers),
            (r"visual\.blocks\.(\d+)\.", self.num_vision_blocks),
            (r"action_head\.model\.transformer_blocks\.(\d+)\.", self.num_dit_blocks),
            (r"vl_self_attention\.transformer_blocks\.(\d+)\.", self.num_vlsa_blocks),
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
    """Load a GR00T HF checkpoint into an unsharded model (tests / inference). Returns missing keys."""
    adapter = Gr00tStateDictAdapter(model.config, None)
    sd = model.state_dict()
    loaded = adapter.load_hf_native(ckpt_dir, expected=sd)
    missing = sorted(set(sd) - set(loaded))
    if strict and missing:
        raise KeyError(f"missing keys in checkpoint: {missing[:10]} ... ({len(missing)} total)")
    model.load_state_dict(loaded, strict=False)
    return missing
