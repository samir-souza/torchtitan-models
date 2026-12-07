"""Unit tests: flavors, parameter init, state-dict adapter, CPU forward / backward / sampling."""

from __future__ import annotations

import json
import os

import numpy as np
import pytest
import torch

from torchtitan_models.models.gr00t_n1_7.model import MODEL_FLAVORS, Gr00tStateDictAdapter, build_model_config


def _meta(flavor: str, **kw):
    cfg = build_model_config(flavor, **kw)
    with torch.device("meta"):
        return cfg, cfg.build()


@pytest.mark.parametrize("flavor", sorted(MODEL_FLAVORS))
def test_flavor_builds(flavor):
    cfg, m = _meta(flavor)
    n, flops = cfg.get_nparams_and_flops(m, 1)
    assert n == sum(p.numel() for p in m.parameters()) and flops > 0


def test_3b_matches_published_size():
    cfg, m = _meta("gr00t-n1.7-3b")
    total = sum(p.numel() for p in m.parameters())
    trainable = sum(p.numel() for p in m.parameters() if p.requires_grad)
    assert total == 3_144_016_000, total
    assert trainable == sum(p.numel() for p in m.action_head.parameters()) == 1_620_515_968, trainable
    assert all(not p.requires_grad for p in m.backbone.parameters())
    assert all(p.dtype == torch.bfloat16 for p in m.backbone.parameters())


def test_3b_flavor_matches_checkpoint_config(ckpt_dir):
    g = json.load(open(os.path.join(ckpt_dir, "config.json")))
    cfg = build_model_config("gr00t-n1.7-3b")
    ah = cfg.action_head
    assert len(cfg.backbone.language_model.layers) == g["select_layer"]
    assert len(ah.model.transformer_blocks) == g["diffusion_model_cfg"]["num_layers"]
    assert ah.action_horizon == g["action_horizon"] and ah.max_action_dim == g["max_action_dim"]
    assert len(ah.vl_self_attention.transformer_blocks) == g["vl_self_attention_cfg"]["num_layers"]
    assert ah.state_encoder.layer1.input_dim == g["max_state_dim"]
    assert ah.position_embedding.num_embeddings == g["max_seq_len"]


def test_adapter_covers_checkpoint(ckpt_dir):
    cfg, m = _meta("gr00t-n1.7-3b")
    idx = json.load(open(os.path.join(ckpt_dir, "model.safetensors.index.json")))["weight_map"]
    hf = Gr00tStateDictAdapter(cfg, ckpt_dir).to_hf(m.state_dict())
    assert set(hf) <= set(idx), sorted(set(hf) - set(idx))[:5]
    assert set(idx) - set(hf) == {"backbone.model.lm_head.weight"}  # unused by GR00T


def test_adapter_roundtrip():
    cfg = build_model_config("debugmodel")
    m = cfg.build()
    m.init_weights()
    sd = {k: v.clone() for k, v in m.state_dict().items()}
    a = Gr00tStateDictAdapter(cfg, None)
    hf = a.to_hf(dict(sd))
    patch = [k for k in hf if k.endswith("patch_embed.proj.weight")]
    assert patch and hf[patch[0]].dim() == 5  # HF Conv3d layout
    back = a.from_hf(hf)
    assert set(back) == set(sd) and all(torch.equal(back[k], sd[k]) for k in sd)


def test_param_init_runs_on_meta_then_device():
    cfg, m = _meta("debugmodel")
    m.to_empty(device="cpu")
    with torch.no_grad():
        m.init_weights(buffer_device=torch.device("cpu"))
    for name, p in m.named_parameters():
        assert torch.isfinite(p).all(), name
    assert m.backbone.visual.pos_idx.device.type == "cpu" and torch.isfinite(m.backbone.visual.rope_cos).all()


def _tiny_batch(m, b: int = 3, seq: int = 160, seed: int = 0):
    """Synthetic but layout-correct batch for the debugmodel (2 views of the configured grid)."""
    from torchtitan_models.models.gr00t_n1_7.data.collator import collate_samples
    from torchtitan_models.models.gr00t_n1_7.data.processor import mrope_positions

    g = torch.Generator().manual_seed(seed)
    vis = m.config.backbone.visual
    gh, gw = vis.grid_hw
    tok = gh * gw // vis.spatial_merge_size**2
    ah = m.config.action_head
    rows = []
    for i in range(b):
        pre, lang = [151644, 872, 198], list(range(1000, 1000 + 5 + i))
        ids = list(pre)
        for _ in range(2):
            ids += [151652] + [m.backbone.image_token_id] * tok + [151653]
        ids = np.asarray(ids + lang + [151645, 198], np.int64)
        act = np.zeros((ah.action_horizon, ah.max_action_dim), np.float32)
        mask = np.zeros_like(act)
        act[:16, :7] = torch.rand(16, 7, generator=g).numpy() * 2 - 1
        mask[:16, :7] = 1
        rows.append({
            "input_ids": ids, "position_ids": mrope_positions(ids, [(1, gh, gw)] * 2, m.backbone.image_token_id, 2),
            "pixel_values": torch.randn(2 * gh * gw, 1536, generator=g).numpy(), "grid_hw": (gh, gw),
            "state": np.zeros((1, ah.state_encoder.layer1.input_dim), np.float32), "embodiment_id": 2,
            "action": act, "action_mask": mask,
        })
    return collate_samples(rows, seq_len=seq, pad_token_id=151643, image_token_id=m.backbone.image_token_id)


def test_cpu_forward_backward_and_sampling():
    torch.manual_seed(0)
    cfg = build_model_config("debugmodel")
    m = cfg.build()
    m.init_weights()
    m.train()
    b = _tiny_batch(m)
    act, mask = b["action"], b["action_mask"]
    noise = torch.randn_like(act)
    t = torch.rand(act.shape[0])
    noisy = (1 - t[:, None, None]) * noise + t[:, None, None] * act
    pred = m.predict_velocity(b, noisy, (t * 1000).long())
    loss = (((pred - (act - noise)) ** 2) * mask).sum() / mask.sum()
    loss.backward()
    trainable = [p for p in m.parameters() if p.requires_grad]
    assert torch.isfinite(loss) and all(p.grad is not None for p in trainable)
    assert all(p.grad is None for p in m.backbone.parameters())
    m.eval()
    a = m.get_action(b)
    assert a.shape == act.shape and torch.isfinite(a).all()


def test_padding_does_not_change_valid_outputs_of_backbone():
    """Left padding only adds pad tokens: features of real tokens are unchanged (causal mask)."""
    cfg = build_model_config("debugmodel")
    m = cfg.build()
    m.init_weights()
    m.float().eval()
    b1, b2 = _tiny_batch(m, b=1, seq=160), _tiny_batch(m, b=1, seq=176)
    with torch.no_grad():
        f1, f2 = m.backbone_features(b1), m.backbone_features(b2)
    v1, v2 = f1[b1["attention_mask"]], f2[b2["attention_mask"]]
    torch.testing.assert_close(v1, v2, rtol=1e-4, atol=1e-4)


def test_adapter_restricts_hf_index_to_saved_tensors(ckpt_dir):
    """The HF export index must only reference tensors that are written (no lm_head / dropped blocks)."""
    cfg, m = _meta("gr00t-n1.7-3b", layers=2)
    a = Gr00tStateDictAdapter(cfg, ckpt_dir)
    hf = a.to_hf(m.state_dict())
    assert set(a.fqn_to_index_mapping) == set(hf)
    assert not any("lm_head" in k for k in a.fqn_to_index_mapping)


def test_vl_kv_index_matches_masks():
    from torchtitan_models.models.gr00t_n1_7.model.action_head import compact_index

    sel = torch.tensor([[0, 1, 1, 0, 1], [1, 0, 0, 0, 0]], dtype=torch.bool)
    idx, valid = compact_index(sel, 4)
    assert idx.tolist() == [[1, 2, 4, 0], [0, 0, 0, 0]] and valid.tolist() == [[1, 1, 1, 0], [1, 0, 0, 0]]
    cfg = build_model_config("debugmodel")
    m = cfg.build()
    b = _tiny_batch(m)
    ii, iv, ti, tv = m.vl_index(b)
    img, att = m.image_mask(b), b["attention_mask"].bool()
    for r in range(img.shape[0]):
        got_img = set(ii[r][iv[r]].tolist()) if iv is not None else set(ii[r].tolist())
        assert got_img == set(torch.nonzero(img[r] & att[r]).flatten().tolist())
        assert set(ti[r][tv[r]].tolist()) == set(torch.nonzero(~img[r] & att[r]).flatten().tolist())


def test_aligned_seq_lengths_match_original():
    """``align_seq_lengths`` (padded / gathered attention) is numerically the original model."""
    torch.manual_seed(0)
    cfg = build_model_config("debugmodel")
    m = cfg.build()
    m.init_weights()
    m.float().eval()  # dropout off: the padded shapes would draw different dropout masks
    b = _tiny_batch(m)
    act = b["action"]
    noise = torch.randn_like(act)
    t = torch.rand(act.shape[0])
    noisy = (1 - t[:, None, None]) * noise + t[:, None, None] * act
    outs, grads = [], []
    for align in (False, True):
        m.action_head.cfg.align_seq_lengths = align
        m.zero_grad(set_to_none=True)
        pred = m.predict_velocity(b, noisy, (t * 1000).long())
        (pred * torch.linspace(-1, 1, pred.numel()).view_as(pred)).sum().backward()
        outs.append((pred.detach(), m.get_action(b, noise=noise)))
        grads.append({n: p.grad.clone() for n, p in m.named_parameters() if p.grad is not None})
    m.action_head.cfg.align_seq_lengths = True
    torch.testing.assert_close(outs[1][0], outs[0][0], rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(outs[1][1], outs[0][1], rtol=1e-5, atol=1e-5)
    assert grads[0].keys() == grads[1].keys()
    for n in grads[0]:
        torch.testing.assert_close(grads[1][n], grads[0][n], rtol=1e-4, atol=1e-6, msg=n)
