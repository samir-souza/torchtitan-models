"""State-dict adapter between ``Pi05Model`` and openpi's PyTorch π0.5 checkpoints.

The checkpoint layout is openpi's ``PI0Pytorch`` state dict (written by
``examples/convert_jax_model_to_pytorch.py``); the Hugging Face uploads ``lerobot/pi05_base`` and
``lerobot/pi05_libero`` use it too, and are bit-identical to openpi's converted
``gs://openpi-assets/checkpoints/pi05_{base,libero}`` (except the unused expert ``lm_head``).

  P = paligemma_with_expert.paligemma.model., E = paligemma_with_expert.gemma_expert.model.
  HF                                                          native
  P vision_tower.vision_model.embeddings.patch_embedding.*    vision_tower.embeddings.patch_embedding.*
      weight Conv2d [D, C, 14, 14]                              Linear [D, 14 * 14 * C] in (py, px, c) order
  P vision_tower.vision_model.{embeddings.position_embedding, encoder.layers.N, post_layernorm}.*
                                                              vision_tower.{...}.*
  P multi_modal_projector.linear.*                            projector.*
  paligemma_with_expert.paligemma.lm_head.weight              embed_tokens.weight  (tied; the checkpoint
                                                              stores the embedding under lm_head)
  P language_model.layers.N.*                                 blocks.N.vlm.*
  P language_model.norm.weight                                vlm_norm.weight
  E layers.N.*                                                blocks.N.expert.*
  E norm.dense.*                                              expert_norm.dense.*
  action_in_proj / action_out_proj / time_mlp_in / time_mlp_out    (identical)
  paligemma_with_expert.gemma_expert.lm_head.weight           (unused, never trained: dropped)
"""

from __future__ import annotations

import os
import re
from typing import Any

import torch

from torchtitan.models.base.state_dict_adapter import StateDictAdapter

P = "paligemma_with_expert.paligemma.model."
E = "paligemma_with_expert.gemma_expert.model."
EMBED_HF = "paligemma_with_expert.paligemma.lm_head.weight"
EMBED_ALIAS = P + "language_model.embed_tokens.weight"  # the tied name (module tree / safetensors metadata)
PATCH = "vision_tower.embeddings.patch_embedding.weight"
_PAIRS = (  # (HF prefix, native prefix), longest first where they overlap
    (P + "vision_tower.vision_model.", "vision_tower."),
    (P + "multi_modal_projector.linear.", "projector."),
    (P + "language_model.norm.", "vlm_norm."),
    (E + "norm.", "expert_norm."),
)
_LAYER_HF = re.compile(r"^(" + re.escape(P + "language_model.layers.") + "|" + re.escape(E + "layers.") + r")(\d+)\.(.*)$")
_LAYER_NATIVE = re.compile(r"^blocks\.(\d+)\.(vlm|expert)\.(.*)$")
_OWN = ("action_in_proj.", "action_out_proj.", "time_mlp_in.", "time_mlp_out.")


def hf_to_native_key(key: str) -> str | None:
    if key in (EMBED_HF, EMBED_ALIAS):
        return "embed_tokens.weight"
    m = _LAYER_HF.match(key)
    if m:
        return f"blocks.{m.group(2)}.{'vlm' if m.group(1).startswith(P) else 'expert'}.{m.group(3)}"
    for hf, native in _PAIRS:
        if key.startswith(hf):
            return native + key[len(hf):]
    if key.startswith(_OWN):
        return key
    return None  # expert lm_head, aliases


def native_to_hf_key(key: str) -> str:
    if key == "embed_tokens.weight":
        return EMBED_HF
    m = _LAYER_NATIVE.match(key)
    if m:
        base = P + "language_model.layers." if m.group(2) == "vlm" else E + "layers."
        return f"{base}{m.group(1)}.{m.group(3)}"
    for hf, native in _PAIRS:
        if key.startswith(native):
            return hf + key[len(native):]
    return key


class Pi05StateDictAdapter(StateDictAdapter):
    def __init__(self, model_config, hf_assets_path: str | None):
        super().__init__(model_config, hf_assets_path)
        self.fqn_to_index_mapping = None  # single-file checkpoints
        self.num_blocks = len(model_config.blocks)
        self.num_vision_layers = len(model_config.vision_tower.encoder.layers)
        pe = model_config.vision_tower.embeddings.patch_embedding
        self.patch = int(round((pe.in_features // 3) ** 0.5))

    def to_hf(self, state_dict: dict[str, Any], *, to_quantized_layout: bool = False) -> dict[str, Any]:
        if to_quantized_layout:
            raise ValueError(f"{type(self).__name__} does not support quantized HF checkpoints.")
        out = {}
        for k, v in state_dict.items():
            if k == PATCH and v.dim() == 2:  # (py, px, c) -> Conv2d [D, C, p, p]
                v = v.view(v.shape[0], self.patch, self.patch, 3).permute(0, 3, 1, 2).contiguous()
            out[native_to_hf_key(k)] = v
        return out

    def from_hf(self, hf_state_dict: dict[str, Any], *, is_quantized_layout: bool = False) -> dict[str, Any]:
        if is_quantized_layout:
            raise ValueError(f"{type(self).__name__} does not support quantized HF checkpoints.")
        out = {}
        for k, v in hf_state_dict.items():
            nk = hf_to_native_key(k)
            if nk is None or not self._kept(nk):
                continue
            if nk == PATCH and v.dim() == 4:
                v = v.permute(0, 2, 3, 1).reshape(v.shape[0], -1)
            out[nk] = v
        return out

    def _kept(self, native_key: str) -> bool:
        for pattern, n in ((r"^blocks\.(\d+)\.", self.num_blocks), (r"vision_tower\.encoder\.layers\.(\d+)\.", self.num_vision_layers)):
            m = re.search(pattern, native_key)
            if m and int(m.group(1)) >= n:
                return False
        return True

    @staticmethod
    def weight_file(ckpt_dir: str) -> str:
        """The checkpoint's single safetensors file (``model.safetensors`` or a torchtitan HF export)."""
        path = os.path.join(ckpt_dir, "model.safetensors")
        if os.path.exists(path):
            return path
        files = sorted(f for f in os.listdir(ckpt_dir) if f.endswith(".safetensors"))
        if len(files) != 1:
            raise FileNotFoundError(f"expected one .safetensors file in {ckpt_dir}, found {files}")
        return os.path.join(ckpt_dir, files[0])

    def load_hf_native(self, ckpt_dir: str, expected: dict[str, torch.Tensor] | None = None) -> dict[str, torch.Tensor]:
        from safetensors import safe_open

        out: dict[str, torch.Tensor] = {}
        with safe_open(self.weight_file(ckpt_dir), framework="pt", device="cpu") as f:
            for key in f.keys():
                nk = hf_to_native_key(key)
                if nk is None or not self._kept(nk) or (expected is not None and nk not in expected):
                    continue
                v = self.from_hf({key: f.get_tensor(key)})[nk]
                if expected is not None:
                    if tuple(v.shape) != tuple(expected[nk].shape):
                        raise ValueError(f"{nk}: checkpoint {tuple(v.shape)} vs model {tuple(expected[nk].shape)}")
                    v = v.to(expected[nk].dtype)
                out[nk] = v
        return out


def load_pretrained(model: torch.nn.Module, ckpt_dir: str, strict: bool = True) -> list[str]:
    """Load an openpi PyTorch π0.5 checkpoint into an unsharded model. Returns missing keys."""
    adapter = Pi05StateDictAdapter(model.config, None)
    sd = model.state_dict()
    loaded = adapter.load_hf_native(ckpt_dir, expected=sd)
    missing = sorted(set(sd) - set(loaded))
    if strict and missing:
        raise KeyError(f"missing keys in checkpoint: {missing[:10]} ... ({len(missing)} total)")
    model.load_state_dict(loaded, strict=False)
    return missing
