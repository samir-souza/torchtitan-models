"""CPU unit tests for π0.5 (tiny ``debugmodel`` + adapter / data helpers)."""

from __future__ import annotations

import os

import numpy as np
import pytest
import torch


def _model():
    from torchtitan_models.models.pi05.model import build_model_config

    torch.manual_seed(0)
    with torch.device("meta"):
        m = build_model_config("debugmodel", compile_mode="none").build()
    m.to_empty(device="cpu")
    m.init_states()
    with torch.no_grad():  # non-zero adaRMS modulation so the suffix depends on the prefix
        for mod in m.modules():
            if getattr(mod, "dense", None) is not None:
                mod.dense.weight.normal_(0, 0.02)
                mod.dense.bias.normal_(0, 0.02)
    return m.float().eval()


def _batch(b: int = 2, v: int = 2, t: int = 12, n_valid=(8, 12)):
    tm = torch.arange(t)[None].expand(b, t) < torch.tensor(n_valid)[:, None]
    return {"pixel_values": torch.randn(b * v * 256, 588), "image_mask": torch.ones(b, v, dtype=torch.bool),
            "tokens": torch.randint(1, 1000, (b, t)) * tm, "token_mask": tm}


def test_kv_cache_inference_equals_joint_forward():
    from torchtitan_models.models.pi05.model.model import time_embedding

    m, b = _model(), _batch()
    noise = torch.randn(2, 10, 32)
    with torch.no_grad():
        v = m.predict_velocity(b, noise, time_embedding(torch.ones(2), 64, 4e-3, 4.0))
        a = m.sample_actions(b, noise=noise, num_steps=1)
    torch.testing.assert_close(a, noise - v, rtol=1e-5, atol=1e-5)


def test_masked_camera_and_prompt_padding_are_exact():
    """openpi's masked third camera and long prompt padding do not change the output."""
    from torchtitan_models.models.pi05.model.model import time_embedding

    m, b = _model(), _batch()
    noise, temb = torch.randn(2, 10, 32), time_embedding(torch.tensor([0.3, 0.8]), 64, 4e-3, 4.0)
    b3 = dict(b)
    px = b["pixel_values"].view(2, 2, 256, -1)
    b3["pixel_values"] = torch.cat([px, torch.zeros(2, 1, 256, px.shape[-1])], 1).reshape(-1, px.shape[-1])
    b3["image_mask"] = torch.tensor([[True, True, False]] * 2)
    b3["tokens"] = torch.nn.functional.pad(b["tokens"], (0, 20))
    b3["token_mask"] = torch.nn.functional.pad(b["token_mask"], (0, 20))
    with torch.no_grad():
        torch.testing.assert_close(m.predict_velocity(b, noise, temb), m.predict_velocity(b3, noise, temb),
                                   rtol=1e-5, atol=1e-5)


def test_train_step_and_trainability():
    m, b = _model(), _batch()
    m.train()
    labels = torch.randn(2, 10, 32)
    noisy, target, kw, extra = m.preprocess_inputs({"labels": labels, "action_mask": torch.ones_like(labels), **b},
                                                   parallelism_context=None, parallelism=None)
    ((m(noisy, **kw) - target) ** 2).mean().backward()
    assert m.embed_tokens.weight.grad.abs().sum() > 0 and m.vision_tower.encoder.layers[0].mlp.fc1.weight.grad is not None
    assert m.vlm_norm.weight.grad is None  # the prefix output is unused (as in openpi)
    t = kw["time_emb"]
    assert t.shape == (2, 64)


def test_adapter_roundtrip_and_patch_layout():
    from torchtitan_models.models.pi05.model.state_dict_adapter import Pi05StateDictAdapter, hf_to_native_key, native_to_hf_key

    m = _model()
    for k in m.state_dict():
        assert hf_to_native_key(native_to_hf_key(k)) == k, k
    ad = Pi05StateDictAdapter(m.config, None)
    w = m.state_dict()["vision_tower.embeddings.patch_embedding.weight"]
    conv = ad.to_hf({"vision_tower.embeddings.patch_embedding.weight": w})[
        "paligemma_with_expert.paligemma.model.vision_tower.vision_model.embeddings.patch_embedding.weight"]
    x = torch.randn(1, 3, 14, 14)
    from torchtitan_models.models.common.siglip import patchify

    lin = torch.from_numpy(patchify(x[0].numpy())) @ w.T
    torch.testing.assert_close(lin, torch.nn.functional.conv2d(x, conv).flatten(1), rtol=1e-5, atol=1e-5)
    assert hf_to_native_key("paligemma_with_expert.gemma_expert.lm_head.weight") is None


def test_checkpoint_keys_cover_model():
    from torchtitan_models.models.pi05.model import build_model_config
    from torchtitan_models.models.pi05.model.state_dict_adapter import native_to_hf_key
    from torchtitan_models.models.pi05.tests.conftest import PATHS

    path = os.path.join(PATHS["base_ckpt"], "model.safetensors")
    if not os.path.exists(path):
        pytest.skip("pi05_base not present")
    from safetensors import safe_open

    with safe_open(path, "pt") as f:
        keys = set(f.keys())
    with torch.device("meta"):
        m = build_model_config("pi05").build()
    assert [k for k in m.state_dict() if native_to_hf_key(k) not in keys] == []


def test_resize_with_pad_and_tokenizer(tokenizer_path=None):
    from torchtitan_models.models.pi05.data.processor import resize_with_pad

    img = np.random.default_rng(0).integers(0, 256, (256, 256, 3), dtype=np.uint8)
    assert resize_with_pad(img, 224, 224).shape == (224, 224, 3)
    wide = resize_with_pad(img[:128], 224, 224)  # 2:1 -> 112 rows centred, zero padding above / below
    assert wide.shape == (224, 224, 3) and wide[:56].max() == 0 and wide[-56:].max() == 0
