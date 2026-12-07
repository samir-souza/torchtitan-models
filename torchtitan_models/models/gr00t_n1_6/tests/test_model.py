"""CPU unit tests for GR00T N1.6 (tiny ``debugmodel`` + the adapter / data helpers)."""

from __future__ import annotations

import json
import os

import numpy as np
import pytest
import torch
import torch.nn.functional as F


def _debug_model(**kw):
    from torchtitan_models.models.gr00t_n1_6.model import build_model_config

    torch.manual_seed(0)
    with torch.device("meta"):
        m = build_model_config("debugmodel", compile_mode="none", **kw).build()
    m.to_empty(device="cpu")
    m.init_states()
    return m.float()


def _batch(m, b: int = 2, s: int | None = None, views: int = 2, pad: int = 3):
    gh, gw = m.backbone.grid_hw
    n_img = (gh // 2) * (gw // 2)
    s = s or views * n_img + 20
    ids = torch.randint(0, 90, (b, s))
    tok = 99
    m.backbone.image_token_id = tok
    ids[:, 5: 5 + views * n_img] = tok
    am = torch.ones(b, s, dtype=torch.bool)
    am[-1, :pad] = False
    flat = (ids == tok).reshape(-1)
    idx = torch.where(flat, flat.long().cumsum(0) - 1, 0).reshape(b, s)
    return {"input_ids": ids, "attention_mask": am, "pixel_values": torch.randn(b * views * gh * gw, 588),
            "image_token_index": idx, "state": torch.randn(b, 1, 16), "embodiment_id": torch.tensor([1, 2])}


def test_trainability_top_llm_layers():
    m = _debug_model(tune_top_llm_layers=2)
    lm = m.backbone.language_model
    assert m.backbone.cfg.trainable_top_layers == 2
    assert [any(p.requires_grad for p in layer.parameters()) for layer in lm.layers] == [False, True, True]
    assert not any(p.requires_grad for p in m.backbone.vision_model.parameters())
    assert not lm.embed_tokens.weight.requires_grad and not lm.norm.weight.requires_grad
    assert m.action_head.mask_token.requires_grad
    m0 = _debug_model(tune_top_llm_layers=0)
    assert m0.backbone_frozen


def test_forward_backward_and_state_dropout():
    m = _debug_model(tune_top_llm_layers=2).train()
    b = _batch(m)
    noisy = torch.randn(2, 16, 16)
    t = torch.tensor([10, 900])
    v = m(noisy, t_discretized=t, state_dropout=torch.tensor([1.0, 0.0]), **b)
    assert v.shape == (2, 16, 16) and torch.isfinite(v).all()
    v.pow(2).mean().backward()
    lm = m.backbone.language_model
    assert lm.layers[-1].mlp.up_proj.weight.grad is not None and lm.layers[0].mlp.up_proj.weight.grad is None
    assert m.action_head.mask_token.grad.abs().sum() > 0
    # dropped samples see mask_token instead of their state
    ah = m.action_head
    f = ah.encode_state(b["state"], b["embodiment_id"], torch.tensor([1.0, 0.0]))
    torch.testing.assert_close(f[0], ah.mask_token[0].expand_as(f[0]))
    torch.testing.assert_close(f[1], ah.encode_state(b["state"], b["embodiment_id"])[1])


def test_left_padding_invariance():
    """Valid-token features do not depend on how much left padding precedes them (relative RoPE)."""
    m = _debug_model().eval()
    b = _batch(m, b=1, pad=0)
    with torch.no_grad():
        f0 = m.backbone_features(b)
        p = 4
        b2 = dict(b)
        b2["input_ids"] = F.pad(b["input_ids"], (p, 0), value=0)
        b2["attention_mask"] = F.pad(b["attention_mask"], (p, 0), value=False)
        flat = (b2["input_ids"] == m.backbone.image_token_id).reshape(-1)
        b2["image_token_index"] = torch.where(flat, flat.long().cumsum(0) - 1, 0).reshape(b2["input_ids"].shape)
        f1 = m.backbone_features(b2)[:, p:]
    torch.testing.assert_close(f0, f1, rtol=1e-4, atol=1e-4)


def test_aligned_head_matches_unaligned():
    m = _debug_model().eval()
    b = _batch(m)
    noisy, t = torch.randn(2, 16, 16), torch.tensor([3, 600])
    with torch.no_grad():
        m.action_head.cfg.align_seq_lengths = False
        v0 = m.predict_velocity(b, noisy, t)
        m.action_head.cfg.align_seq_lengths = True
        v1 = m.predict_velocity(b, noisy, t)
    torch.testing.assert_close(v0, v1, rtol=1e-4, atol=1e-5)


def test_position_resize_matrix_matches_interpolate():
    from torchtitan_models.models.gr00t_n1_6.model.eagle import position_resize_matrix

    table = torch.randn(256, 32)
    ref = F.interpolate(table.T.reshape(1, 32, 16, 16), size=(18, 18), mode="bilinear", align_corners=False,
                        antialias=True).reshape(32, -1).T
    torch.testing.assert_close(position_resize_matrix(256, (18, 18)) @ table, ref, rtol=1e-5, atol=1e-5)


def test_projector_pixel_unshuffle_order():
    """Patch (2y + dy, 2x + dx), channel c -> merged token (y, x), channel 4c + 2dy + dx (Eagle), then mlp1."""
    from torchtitan_models.models.gr00t_n1_6.model.eagle import EagleProjector

    m = _debug_model()
    proj: EagleProjector = m.backbone.mlp1
    c, g = m.config.backbone.vision_model.embeddings.patch_embedding.out_features, 4
    x = torch.randn(1, g * g, c)
    merged = torch.empty(g // 2, g // 2, 4 * c)
    for y in range(2):
        for xx in range(2):
            for dy in range(2):
                for dx in range(2):
                    merged[y, xx, torch.arange(c) * 4 + 2 * dy + dx] = x[0, (2 * y + dy) * g + 2 * xx + dx]
    expect = proj.fc2(F.gelu(proj.fc1(proj.norm(merged.reshape(-1, 4 * c)))))
    torch.testing.assert_close(proj(x, (g, g)), expect)


def test_state_dict_adapter_roundtrip():
    from torchtitan_models.models.gr00t_n1_6.model.state_dict_adapter import hf_to_native_key, native_to_hf_key

    m = _debug_model()
    for k in m.state_dict():
        assert hf_to_native_key(native_to_hf_key(k)) == k, k
    assert hf_to_native_key("backbone.model.mlp1.3.weight") == "backbone.mlp1.fc2.weight"
    assert hf_to_native_key("backbone.model.vision_model.vision_model.head.probe") is None
    assert hf_to_native_key("backbone.model.language_model.lm_head.weight") is None


def test_checkpoint_keys_cover_model():
    """Every native tensor of the full flavor exists in the released checkpoint (except mask_token)."""
    from torchtitan_models.models.gr00t_n1_6.model import build_model_config
    from torchtitan_models.models.gr00t_n1_6.model.state_dict_adapter import native_to_hf_key
    from torchtitan_models.models.gr00t_n1_6.tests.conftest import PATHS

    index = os.path.join(PATHS["ckpt"], "model.safetensors.index.json")
    if not os.path.exists(index):
        pytest.skip("GR00T-N1.6-3B checkpoint not present")
    keys = set(json.load(open(index))["weight_map"])
    with torch.device("meta"):
        m = build_model_config("gr00t-n1.6-3b").build()
    missing = [k for k in m.state_dict() if native_to_hf_key(k) not in keys]
    assert missing == ["action_head.mask_token"], missing[:5]


def test_smart_resize_and_patchify():
    from torchtitan_models.models.gr00t_n1_6.data.processor import eagle_pixels, patchify, smart_resize

    assert smart_resize(256, 256) == (252, 252)
    assert smart_resize(224, 224) == (224, 224)
    img = np.random.default_rng(0).integers(0, 256, (256, 256, 3), dtype=np.uint8)
    x = eagle_pixels(img)
    assert x.shape == (3, 252, 252) and x.min() >= -1 and x.max() <= 1
    p = patchify(x)
    assert p.shape == (324, 588)
    # first patch, first pixel row: (px, c) interleaved
    np.testing.assert_array_equal(p[0, :3], x[:, 0, 0])
    np.testing.assert_array_equal(p[1, :3], x[:, 0, 14])
