"""State-dict adapter between ``SmolVLM2Model`` and Hugging Face ``SmolVLMForConditionalGeneration`` checkpoints.

  HF                                                       native
  model.text_model.embed_tokens.weight                     tok_embeddings.weight
  model.text_model.layers.N.self_attn.{q,k,v}_proj.weight  layers.N.attention.qkv_linear.wqkv.weight (fused)
  model.text_model.layers.N.self_attn.o_proj.weight        layers.N.attention.wo.weight
  model.text_model.layers.N.mlp.{gate,up}_proj.weight      layers.N.feed_forward.w13.weight (fused)
  model.text_model.layers.N.mlp.down_proj.weight           layers.N.feed_forward.w2.weight
  model.text_model.layers.N.{input,post_attention}_layernorm.weight   layers.N.{attention,ffn}_norm.weight
  model.text_model.norm.weight                             norm.weight
  lm_head.weight                                           lm_head.weight (untied)
  model.vision_model.embeddings.patch_embedding.*          vision_encoder.embeddings.patch_embedding.*
      weight Conv2d [D, C, 16, 16]                           Linear [D, 16 * 16 * C] in (py, px, c) order
  model.vision_model.{embeddings.position_embedding, encoder.layers.N, post_layernorm}.*
                                                           vision_encoder.{...}.*
  model.connector.modality_projection.proj.weight          vision_encoder.connector.weight

The decoder uses rotate-half RoPE (``CosSinRoPE``) like Hugging Face Llama, so q / k need no permutation.
"""

from __future__ import annotations

import re
from typing import Any

import torch

from torchtitan.models.base.state_dict_adapter import StateDictAdapter

PATCH = "vision_encoder.embeddings.patch_embedding.weight"
_TEXT_LAYER = {
    "self_attn.q_proj.weight": "attention.qkv_linear.wq.weight",
    "self_attn.k_proj.weight": "attention.qkv_linear.wk.weight",
    "self_attn.v_proj.weight": "attention.qkv_linear.wv.weight",
    "self_attn.o_proj.weight": "attention.wo.weight",
    "mlp.gate_proj.weight": "feed_forward.w1.weight",
    "mlp.up_proj.weight": "feed_forward.w3.weight",
    "mlp.down_proj.weight": "feed_forward.w2.weight",
    "input_layernorm.weight": "attention_norm.weight",
    "post_attention_layernorm.weight": "ffn_norm.weight",
}
_TEXT_LAYER_INV = {v: k for k, v in _TEXT_LAYER.items()}
_FIXED = {
    "model.text_model.embed_tokens.weight": "tok_embeddings.weight",
    "model.text_model.norm.weight": "norm.weight",
    "lm_head.weight": "lm_head.weight",
    "model.connector.modality_projection.proj.weight": "vision_encoder.connector.weight",
}
_FIXED_INV = {v: k for k, v in _FIXED.items()}
_HF_TEXT = re.compile(r"^model\.text_model\.layers\.(\d+)\.(.+)$")
_NATIVE_TEXT = re.compile(r"^layers\.(\d+)\.(.+)$")
_HF_VISION, _NATIVE_VISION = "model.vision_model.", "vision_encoder."


def hf_to_native_key(key: str) -> str | None:
    """Logical native key (unfused ``wq`` / ``w1`` names), or None for keys the model does not hold."""
    if key in _FIXED:
        return _FIXED[key]
    m = _HF_TEXT.match(key)
    if m:
        name = _TEXT_LAYER.get(m.group(2))
        return None if name is None else f"layers.{m.group(1)}.{name}"
    if key.startswith(_HF_VISION):
        return _NATIVE_VISION + key[len(_HF_VISION):]
    return None


def native_to_hf_key(key: str) -> str | None:
    if key in _FIXED_INV:
        return _FIXED_INV[key]
    m = _NATIVE_TEXT.match(key)
    if m:
        name = _TEXT_LAYER_INV.get(m.group(2))
        return None if name is None else f"model.text_model.layers.{m.group(1)}.{name}"
    if key.startswith(_NATIVE_VISION):
        return _HF_VISION + key[len(_NATIVE_VISION):]
    return None


class SmolVLM2StateDictAdapter(StateDictAdapter):
    def __init__(self, model_config, hf_assets_path: str | None):
        super().__init__(model_config, hf_assets_path)
        self.num_layers = len(model_config.layers)
        self.num_vision_layers = len(model_config.vision_encoder.encoder.layers)
        pe = model_config.vision_encoder.embeddings.patch_embedding
        self.patch = int(round((pe.in_features // 3) ** 0.5))

    def to_hf(self, state_dict: dict[str, Any], *, to_quantized_layout: bool = False) -> dict[str, Any]:
        if to_quantized_layout:
            raise ValueError(f"{type(self).__name__} does not support quantized HF checkpoints.")
        out = {}
        for k, v in self._native_fused_linears_to_hf(state_dict).items():
            hk = native_to_hf_key(k)
            if hk is None:
                continue
            if k == PATCH and v.dim() == 2:  # (py, px, c) -> Conv2d [D, C, p, p]
                v = v.view(v.shape[0], self.patch, self.patch, 3).permute(0, 3, 1, 2).contiguous()
            out[hk] = v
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
        return self._native_fused_linears_from_hf(out)

    def _kept(self, native_key: str) -> bool:
        """Drop layers beyond the configured depth (truncated test models)."""
        for pattern, n in ((r"^layers\.(\d+)\.", self.num_layers),
                           (r"^vision_encoder\.encoder\.layers\.(\d+)\.", self.num_vision_layers)):
            m = re.search(pattern, native_key)
            if m and int(m.group(1)) >= n:
                return False
        return True


def load_pretrained(model: torch.nn.Module, ckpt_dir: str, strict: bool = True) -> list[str]:
    """Load a Hugging Face SmolVLM2 checkpoint (``*.safetensors``) into an unsharded model. Returns missing keys."""
    import glob
    import os

    from safetensors.torch import load_file

    hf: dict[str, torch.Tensor] = {}
    for f in sorted(glob.glob(os.path.join(ckpt_dir, "*.safetensors"))):
        hf.update(load_file(f))
    sd = model.state_dict()
    loaded = SmolVLM2StateDictAdapter(model.config, None).from_hf(hf)
    for k, v in loaded.items():
        if k in sd and tuple(v.shape) != tuple(sd[k].shape):
            raise ValueError(f"{k}: checkpoint {tuple(v.shape)} vs model {tuple(sd[k].shape)}")
    missing = sorted(set(sd) - set(loaded))
    if strict and missing:
        raise KeyError(f"missing keys in checkpoint: {missing[:10]} ... ({len(missing)} total)")
    model.load_state_dict({k: v.to(sd[k].dtype) for k, v in loaded.items() if k in sd}, strict=False)
    return missing
