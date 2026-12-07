"""Training-mode parity of the action head vs Isaac-GR00T's ``Gr00tN1d7ActionHead`` (CPU fp32).

``test_numerics_hf.py`` compares the two implementations in eval mode. This file covers what only
happens in training, on a real LIBERO-10 batch at the training shapes (``block_battery.real_batch``)
with the pretrained weights loaded into both:

1. ``test_dropout_sites_match_reference``: every dropout applied in one train-mode forward
   (``F.dropout`` and the ``dropout_p`` of every ``scaled_dot_product_attention`` call), in call order,
   with its probability and tensor shape, against the reference.
2. ``test_train_step_matches_reference``: train mode with dropout made deterministic (identity,
   while still recorded), the reference's own RNG order for state dropout -> noise -> flow time,
   then loss, ``action_loss`` and every parameter gradient vs the reference. Run for both the
   original sequence lengths and ``align_seq_lengths`` (the training default).
3. ``test_loss_normalization_matches_reference``: torchtitan's ``Gr00tFlowMatchingLoss`` with the
   collator's ``loss_token_counts`` equals the reference's per-batch masked mean.
4. ``test_flow_time_distribution``: our host-side sampling in ``preprocess_inputs`` (noise, Beta flow
   time, state dropout) has the reference's distribution (moments, bucket range, dropout rate).

    PYTHONPATH=<repo> python -m pytest torchtitan_models/models/gr00t_n1_7/tests/test_train_parity.py -m slow -s
"""

from __future__ import annotations

import contextlib
import json
import os

import pytest
import torch
import torch.nn.functional as F

from torchtitan_models.models.gr00t_n1_7.tests import block_battery as bb

pytestmark = pytest.mark.slow


@contextlib.contextmanager
def record_dropout(identity: bool):
    """Record every dropout (F.dropout and SDPA dropout_p); optionally make them identity."""
    calls: list[tuple] = []
    orig_drop, orig_sdpa = F.dropout, F.scaled_dot_product_attention

    def drop(input, p=0.5, training=True, inplace=False):
        calls.append(("dropout", round(float(p), 6), bool(training), tuple(input.shape)))
        return input if (identity or not training or p == 0) else orig_drop(input, p, training, inplace)

    def sdpa(*args, **kwargs):
        p = kwargs.get("dropout_p", args[4] if len(args) > 4 else 0.0)
        calls.append(("sdpa", round(float(p), 6), None, tuple(args[0].shape)))
        if identity:
            kwargs["dropout_p"] = 0.0
            args = args[:4]
        return orig_sdpa(*args, **kwargs)

    F.dropout, F.scaled_dot_product_attention = drop, sdpa
    try:
        yield calls
    finally:
        F.dropout, F.scaled_dot_product_attention = orig_drop, orig_sdpa


@pytest.fixture(scope="module")
def setup(ckpt_dir, tokenizer_dir, data_dir, ref_src):
    from torchtitan_models.models.gr00t_n1_7.tests.reference import load_reference_modules
    from torchtitan_models.models.gr00t_n1_7.tests.test_numerics_hf import _ckpt_state_dict

    torch.manual_seed(0)
    batch = bb.real_batch(4)
    model = bb.load_model(torch.float32)
    with torch.no_grad():
        feats = model.backbone_features(batch)
    Gr00tN1d7Config, RefHead = load_reference_modules()
    g = json.load(open(os.path.join(ckpt_dir, "config.json")))
    rcfg = Gr00tN1d7Config(**{k: v for k, v in g.items() if k not in ("architectures", "model_type")})
    # The LIBERO fine-tune trains the projector / DiT / VL layers and freezes the backbone
    # (experiment_cfg of the released LIBERO checkpoint); the reference head itself has no backbone.
    rcfg.tune_projector = rcfg.tune_diffusion_model = rcfg.tune_vlln = True
    ref = RefHead(rcfg).float()
    missing, unexpected = ref.load_state_dict(_ckpt_state_dict(ckpt_dir, "action_head."), strict=False)
    assert not missing and not unexpected, (missing, unexpected)
    g = torch.Generator().manual_seed(5)
    act = batch["action"].clone()
    act = torch.where(batch["action_mask"] > 0, act, torch.randn(act.shape, generator=g) * 0.1)  # padded entries non-zero
    return {"batch": batch, "model": model, "feats": feats, "ref": ref, "rcfg": rcfg, "action": act}


def _ref_step(s, seed: int, identity: bool):
    from transformers.feature_extraction_utils import BatchFeature

    ref, b = s["ref"], s["batch"]
    ref.train()
    ref.zero_grad(set_to_none=True)
    torch.manual_seed(seed)
    with record_dropout(identity) as calls:
        out = ref(BatchFeature(data={"backbone_features": s["feats"].clone(), "backbone_attention_mask": b["attention_mask"],
                                     "image_mask": b["input_ids"] == 151655}),
                  BatchFeature(data={"state": b["state"].clone(), "action": s["action"].clone(),
                                     "embodiment_id": b["embodiment_id"].long(), "action_mask": b["action_mask"]}))
    out["loss"].backward()
    grads = {f"action_head.{n}": p.grad.detach().clone() for n, p in ref.named_parameters() if p.grad is not None}
    return out, grads, calls


def _our_step(s, seed: int, identity: bool, align: bool):
    model, b, rcfg = s["model"], s["batch"], s["rcfg"]
    ah = model.action_head
    ah.cfg.align_seq_lengths = align
    model.train()
    model.set_frozen_modules_to_eval()
    model.zero_grad(set_to_none=True)
    bsz = s["action"].shape[0]
    torch.manual_seed(seed)  # the reference's RNG order: state dropout, noise, flow time
    drop = (torch.rand(bsz) < rcfg.state_dropout_prob).float()
    noise = torch.randn(s["action"].shape)
    t = (1 - torch.distributions.Beta(torch.tensor(1.5), torch.tensor(1.0)).sample([bsz])) * rcfg.noise_s
    noisy = (1 - t[:, None, None]) * noise + t[:, None, None] * s["action"]
    target = s["action"] - noise
    with record_dropout(identity) as calls:
        pred = ah(s["feats"].clone(), b["attention_mask"], model.image_mask(b), b["state"], b["embodiment_id"],
                  noisy, (t * ah.cfg.num_timestep_buckets).long(), drop, model.vl_index(b))
    mask = b["action_mask"]
    action_loss = (pred - target) ** 2 * mask
    loss = action_loss.sum() / (mask.sum() + 1e-6)
    loss.backward()
    ah.cfg.align_seq_lengths = True
    grads = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}
    return loss.detach(), action_loss.detach(), grads, calls, pred.detach(), target, mask


def test_dropout_sites_match_reference(setup):
    _, _, ref_calls = _ref_step(setup, seed=11, identity=True)
    *_, our_calls, _, _, _ = _our_step(setup, seed=11, identity=True, align=False)
    ref_sig = [(k, p, tr, sh) for k, p, tr, sh in ref_calls]
    our_sig = [(k, p, tr, sh) for k, p, tr, sh in our_calls]
    print(f"\nreference: {len(ref_sig)} dropout sites "
          f"({sum(1 for c in ref_sig if c[0] == 'dropout')} F.dropout, {sum(1 for c in ref_sig if c[0] == 'sdpa')} SDPA); "
          f"ours: {len(our_sig)}")
    from collections import Counter
    print("reference:", Counter((k, p, tr) for k, p, tr, _ in ref_sig))
    print("ours:     ", Counter((k, p, tr) for k, p, tr, _ in our_sig))
    for i, (a, r) in enumerate(zip(our_sig, ref_sig)):
        if a != r:
            pytest.fail(f"dropout site {i} differs: ours {a} vs reference {r}")
    assert len(our_sig) == len(ref_sig), (len(our_sig), len(ref_sig))


@pytest.mark.parametrize("align", [False, True], ids=["original_lengths", "aligned_lengths"])
def test_train_step_matches_reference(setup, align):
    out, ref_grads, _ = _ref_step(setup, seed=21, identity=True)
    loss, action_loss, grads, *_ = _our_step(setup, seed=21, identity=True, align=align)
    print(f"\nloss: ours {loss.item():.8f} reference {out['loss'].item():.8f}")
    torch.testing.assert_close(loss, out["loss"].detach(), rtol=1e-5, atol=1e-7)
    torch.testing.assert_close(action_loss, out["action_loss"].detach(), rtol=1e-4, atol=1e-6)
    ours = {n: g for n, g in grads.items() if n.startswith("action_head.")}
    assert set(ours) == set(ref_grads), (sorted(set(ours) ^ set(ref_grads))[:10])
    scale = max(g.norm().item() for g in ref_grads.values())
    worst = max(((n, ((ours[n] - g).norm() / max(g.norm().item(), 1e-3 * scale)).item()) for n, g in ref_grads.items()),
                key=lambda x: x[1])
    print(f"{len(ours)} parameter gradients; worst relative difference {worst[1]:.2e} ({worst[0]})")
    assert worst[1] < 1e-3, worst


def test_loss_normalization_matches_reference(setup):
    from torchtitan_models.models.gr00t_n1_7.components.loss import Gr00tFlowMatchingLoss

    out, _, _ = _ref_step(setup, seed=31, identity=True)
    _, _, _, _, pred, target, mask = _our_step(setup, seed=31, identity=True, align=True)
    loss, _ = Gr00tFlowMatchingLoss(Gr00tFlowMatchingLoss.Config())(pred, target, global_loss_token_counts=mask.sum(),
                                                                   action_mask=mask)
    torch.testing.assert_close(loss, out["loss"].detach(), rtol=1e-5, atol=1e-7)


def test_flow_time_distribution(setup):
    """Our host-side sampling (Gr00tN1d7Model.preprocess_inputs) has the reference's distribution."""
    model, rcfg = setup["model"], setup["rcfg"]
    model.train()
    n = 20000
    labels = torch.zeros(n, rcfg.action_horizon, 7)
    torch.manual_seed(0)
    from torchtitan_models.models.gr00t_n1_7.model.model import MODEL_INPUT_KEYS

    inputs = {"labels": labels, "action_mask": torch.ones_like(labels), **{k: None for k in MODEL_INPUT_KEYS}}
    noisy, target, kw, _ = model.preprocess_inputs(inputs, parallelism_context=None, parallelism=None)
    t_disc, drop = kw["t_discretized"].double(), kw["state_dropout"]
    torch.manual_seed(1)
    ref_t = setup["ref"].sample_time(n, "cpu", torch.float32).double()
    ref_disc = (ref_t * rcfg.num_timestep_buckets).long().double()
    print(f"\nt_disc mean {t_disc.mean():.2f} vs ref {ref_disc.mean():.2f}; std {t_disc.std():.2f} vs {ref_disc.std():.2f}; "
          f"range [{int(t_disc.min())}, {int(t_disc.max())}] vs [{int(ref_disc.min())}, {int(ref_disc.max())}]; "
          f"state dropout rate {drop.mean():.4f} (p={rcfg.state_dropout_prob})")
    assert abs(t_disc.mean() - ref_disc.mean()) < 8 and abs(t_disc.std() - ref_disc.std()) < 8
    assert t_disc.min() >= 0 and t_disc.max() <= rcfg.noise_s * rcfg.num_timestep_buckets
    assert abs(drop.mean().item() - rcfg.state_dropout_prob) < 0.015
    # With action = 0: noisy = (1 - t) * noise and target = -noise, and t_disc = floor(1000 t).
    approx = -(1 - t_disc[:, None, None].float() / rcfg.num_timestep_buckets) * target
    assert ((noisy - approx).abs() <= target.abs() / rcfg.num_timestep_buckets + 1e-6).all()
