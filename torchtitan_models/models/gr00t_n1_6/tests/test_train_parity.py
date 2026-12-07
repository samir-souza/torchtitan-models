"""Training-mode parity of the N1.6 action head vs Isaac-GR00T n1d6 ``Gr00tN1d6ActionHead`` (CPU fp32).

The head only needs diffusers (no Eagle / transformers 4.51), so the reference head runs in-process,
loaded by path from the n1d6 checkout (``reference.py``). ``test_reference_fixtures.py`` covers the
full model with dropout off; this file covers what only happens in training:

1. ``test_dropout_sites_match_reference``: every dropout of one train-mode forward (``F.dropout`` and
   SDPA ``dropout_p``), in call order, with probability and shape;
2. ``test_train_step_matches_reference``: train mode with identity dropout, the reference's RNG order
   (state dropout -> noise -> flow time), loss / ``action_loss`` / all head gradients, for the
   original and the aligned sequence lengths;
3. ``test_state_dropout_rate``: ``preprocess_inputs`` drops state at the configured rate (0.8).

    PYTHONPATH=<repo> python -m pytest torchtitan_models/models/gr00t_n1_6/tests/test_train_parity.py -m slow -s
"""

from __future__ import annotations

import json
import os

import pytest
import torch

from torchtitan_models.models.gr00t_n1_7.tests.test_train_parity import record_dropout

pytestmark = pytest.mark.slow
P_DROP = 0.8


def _ckpt_tensors(ckpt_dir: str, prefix: str) -> dict[str, torch.Tensor]:
    from safetensors import safe_open

    idx = json.load(open(os.path.join(ckpt_dir, "model.safetensors.index.json")))["weight_map"]
    out = {}
    for f in sorted({v for k, v in idx.items() if k.startswith(prefix)}):
        with safe_open(os.path.join(ckpt_dir, f), "pt") as h:
            out.update({k[len(prefix):]: h.get_tensor(k).float() for k in h.keys() if k.startswith(prefix)})
    return out


@pytest.fixture(scope="module")
def setup(ckpt_dir, ref_src):
    from torchtitan_models.models.gr00t_n1_6.model import build_model_config
    from torchtitan_models.models.gr00t_n1_6.tests.reference import load_reference_head

    Cfg, RefHead = load_reference_head(ref_src)
    g = json.load(open(os.path.join(ckpt_dir, "config.json")))
    rcfg = Cfg(**{k: v for k, v in g.items() if k not in ("architectures", "model_type")})
    rcfg.state_dropout_prob = P_DROP
    rcfg.tune_projector = rcfg.tune_diffusion_model = rcfg.tune_vlln = True
    torch.manual_seed(0)
    ref = RefHead(rcfg).float()
    sd = _ckpt_tensors(ckpt_dir, "action_head.")
    missing, unexpected = ref.load_state_dict(sd, strict=False)
    assert missing == ["mask_token"] and not unexpected, (missing, unexpected)
    model_cfg = build_model_config("gr00t-n1.6-3b", compile_mode="none", state_dropout_prob=P_DROP)
    ours = model_cfg.action_head.build().float()
    missing, unexpected = ours.load_state_dict(sd, strict=False)
    assert missing == ["mask_token"] and not unexpected, (missing, unexpected)
    with torch.no_grad():
        ours.mask_token.copy_(ref.mask_token)
    # a batch with the training layout: 4 samples, left padding, 2 x 81 image tokens
    b, s, n_img = 4, 208, 162
    gen = torch.Generator().manual_seed(3)
    attn = torch.ones(b, s, dtype=torch.bool)
    for i, pad in enumerate((0, 5, 11, 17)):
        attn[i, :pad] = False
    image = torch.zeros(b, s, dtype=torch.bool)
    image[:, 30:30 + n_img] = True
    feats = torch.randn(b, s, 2048, generator=gen)
    state = torch.zeros(b, 1, 128)
    state[..., :8] = torch.rand(b, 1, 8, generator=gen) * 2 - 1
    action = torch.randn(b, 50, 128, generator=gen) * 0.1
    mask = torch.zeros(b, 50, 128)
    mask[:, :16, :7] = 1
    action[:, :16, :7] = torch.rand(b, 16, 7, generator=gen) * 2 - 1
    emb = torch.full((b,), 2, dtype=torch.long)
    return {"ref": ref, "ours": ours, "rcfg": rcfg, "feats": feats, "attn": attn, "image": image, "state": state,
            "action": action, "mask": mask, "emb": emb, "n_img": n_img, "model_cfg": model_cfg}


def _ref_step(s, seed: int, identity: bool):
    from transformers.feature_extraction_utils import BatchFeature

    ref = s["ref"]
    ref.train()
    ref.zero_grad(set_to_none=True)
    torch.manual_seed(seed)
    with record_dropout(identity) as calls:
        out = ref(BatchFeature(data={"backbone_features": s["feats"].clone(), "backbone_attention_mask": s["attn"],
                                     "image_mask": s["image"]}),
                  BatchFeature(data={"state": s["state"].clone(), "action": s["action"].clone(), "embodiment_id": s["emb"],
                                     "action_mask": s["mask"]}))
    out["loss"].backward()
    grads = {n: p.grad.detach().clone() for n, p in ref.named_parameters() if p.grad is not None}
    return out, grads, calls


def _our_step(s, seed: int, identity: bool, align: bool):
    from torchtitan_models.models.gr00t_n1_7.model.action_head import vl_kv_index

    ah, rcfg = s["ours"], s["rcfg"]
    ah.cfg.align_seq_lengths = align
    ah.train()
    ah.zero_grad(set_to_none=True)
    bsz = s["action"].shape[0]
    torch.manual_seed(seed)  # the reference's RNG order: state dropout, noise, flow time
    drop = (torch.rand(bsz) < rcfg.state_dropout_prob).float()
    noise = torch.randn(s["action"].shape)
    t = (1 - torch.distributions.Beta(torch.tensor(1.5), torch.tensor(1.0)).sample([bsz])) * rcfg.noise_s
    noisy = (1 - t[:, None, None]) * noise + t[:, None, None] * s["action"]
    target = s["action"] - noise
    vl_index = vl_kv_index(s["image"], s["attn"], s["n_img"]) if align else None
    with record_dropout(identity) as calls:
        pred = ah(s["feats"].clone(), s["attn"], s["image"], s["state"], s["emb"], noisy,
                  (t * ah.cfg.num_timestep_buckets).long(), drop, vl_index)
    action_loss = (pred - target) ** 2 * s["mask"]
    loss = action_loss.sum() / (s["mask"].sum() + 1e-6)
    loss.backward()
    ah.cfg.align_seq_lengths = True
    grads = {n: p.grad.detach().clone() for n, p in ah.named_parameters() if p.grad is not None}
    return loss.detach(), action_loss.detach(), grads, calls


def test_dropout_sites_match_reference(setup):
    _, _, ref_calls = _ref_step(setup, seed=11, identity=True)
    *_, our_calls = _our_step(setup, seed=11, identity=True, align=False)
    print(f"\nreference: {len(ref_calls)} dropout sites; ours: {len(our_calls)}")
    for i, (a, r) in enumerate(zip(our_calls, ref_calls)):
        if a != r:
            pytest.fail(f"dropout site {i} differs: ours {a} vs reference {r}")
    assert len(our_calls) == len(ref_calls)


@pytest.mark.parametrize("align", [False, True], ids=["original_lengths", "aligned_lengths"])
def test_train_step_matches_reference(setup, align):
    out, ref_grads, _ = _ref_step(setup, seed=21, identity=True)
    loss, action_loss, grads, _ = _our_step(setup, seed=21, identity=True, align=align)
    print(f"\nloss: ours {loss.item():.8f} reference {out['loss'].item():.8f}")
    torch.testing.assert_close(loss, out["loss"].detach(), rtol=1e-5, atol=1e-7)
    torch.testing.assert_close(action_loss, out["action_loss"].detach(), rtol=1e-4, atol=1e-6)
    assert set(grads) == set(ref_grads), sorted(set(grads) ^ set(ref_grads))[:10]
    scale = max(g.norm().item() for g in ref_grads.values())
    worst = max(((n, ((grads[n] - g).norm() / max(g.norm().item(), 1e-3 * scale)).item()) for n, g in ref_grads.items()),
                key=lambda x: x[1])
    print(f"{len(grads)} parameter gradients (incl. mask_token); worst relative difference {worst[1]:.2e} ({worst[0]})")
    assert worst[1] < 1e-3, worst


def test_state_dropout_rate(setup):
    """``preprocess_inputs`` (inherited from N1.7) drops state at ``state_dropout_prob``, in training only."""
    from torchtitan_models.models.gr00t_n1_6.model.model import MODEL_INPUT_KEYS

    with torch.device("meta"):
        model = setup["model_cfg"].build()
    n = 20000
    labels = torch.zeros(n, 50, 7)
    inputs = {"labels": labels, "action_mask": torch.ones_like(labels), **{k: None for k in MODEL_INPUT_KEYS}}
    torch.manual_seed(0)
    model.train()
    _, _, kw, _ = model.preprocess_inputs(dict(inputs), parallelism_context=None, parallelism=None)
    rate = kw["state_dropout"].mean().item()
    model.eval()
    _, _, kw_eval, _ = model.preprocess_inputs(dict(inputs), parallelism_context=None, parallelism=None)
    print(f"\nstate dropout rate {rate:.4f} (p = {P_DROP}); eval: {kw_eval['state_dropout']}")
    assert abs(rate - P_DROP) < 0.015 and kw_eval["state_dropout"] is None
