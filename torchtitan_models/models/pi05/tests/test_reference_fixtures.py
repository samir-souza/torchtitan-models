"""π0.5 parity vs openpi (``PI0Pytorch`` + the ``pi05_libero`` transforms), CPU fp32.

openpi's PyTorch model needs transformers 4.53.2 with openpi's patches, so the reference runs in its
own venv (``tests/reference/``) on the same raw LIBERO-10 steps (``make_fixtures.py``; cached under
``outputs/fixtures/pi05``). Weights: ``pi05_libero`` (openpi's checkpoint; the ``lerobot/pi05_libero``
upload is bit-identical). Compared here:

1. data: prompt tokens / mask, images after ``resize_with_pad`` + scaling, normalized state / actions;
2. training augmentation: our augmax pipeline vs openpi's on the same JAX keys (augmax / jax versions
   differ between the venvs);
3. model: SigLIP + projector image tokens; per-element flow-matching loss and gradients of the
   training forward (openpi's 3-camera / 200-token layout, and ours without the masked camera and
   with short prompt padding: both exact); ``sample_actions`` (10 Euler steps, prefix KV cache).

    PYTHONPATH=<repo> python -m pytest torchtitan_models/models/pi05/tests/test_reference_fixtures.py -m slow -s
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess

import numpy as np
import pytest
import torch

from torchtitan_models.models.pi05.tests.conftest import PATHS

pytestmark = pytest.mark.slow
K = 4


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.detach().float(), b.detach().float()
    return float((a - b).norm() / b.norm().clamp_min(1e-12))


@pytest.fixture(scope="module")
def env(ckpt_dir, tokenizer_path, norm_stats_path, data_dir, ref_python):
    from torchtitan_models.datasets.lerobot.dataset import LeRobotDataset
    from torchtitan_models.datasets.lerobot.embodiment import libero_embodiment
    from torchtitan_models.models.pi05.data.processor import Pi05SampleProcessor, ProcessorConfig, load_norm_stats

    emb = libero_embodiment()
    emb.action_horizon = 10
    ds = LeRobotDataset(data_dir, emb, max_episodes=None)
    rng = np.random.default_rng(0)
    by_task: dict[str, int] = {}
    for i in rng.permutation(ds.num_steps):
        s = ds[int(i)]
        by_task.setdefault(s["language"], int(i))
        if len(by_task) == K:
            break
    steps = [ds[i] for i in by_task.values()]
    g = torch.Generator().manual_seed(1)
    inputs = {
        "frames": np.stack([s["frames"] for s in steps]),
        "state": np.stack([np.asarray(s["state"], np.float32) for s in steps]),
        "action": np.stack([np.asarray(s["action"], np.float32) for s in steps]),
        "noise": torch.randn(K, 10, 32, generator=g).numpy(),
        "t": np.asarray([0.05, 0.4, 0.75, 0.999], np.float32),
        "init_noise": torch.randn(K, 10, 32, generator=g).numpy(),
    }
    meta = {"languages": [s["language"] for s in steps]}
    script = os.path.join(os.path.dirname(__file__), "reference", "make_fixtures.py")
    digest = hashlib.sha1(json.dumps(meta).encode() + inputs["frames"].tobytes()[:4096] + open(script, "rb").read()
                          + open(norm_stats_path, "rb").read()).hexdigest()[:12]
    folder = PATHS["fixtures"]
    os.makedirs(folder, exist_ok=True)
    out = os.path.join(folder, f"reference_{digest}.pt")
    if not os.path.exists(out):
        npz = os.path.join(folder, f"inputs_{digest}.npz")
        np.savez(npz, meta=json.dumps(meta), **inputs)
        e = dict(os.environ, HF_HUB_OFFLINE="1", JAX_PLATFORMS="cpu", OPENPI_DATA_HOME=PATHS["ref_cache"])
        e.pop("PYTHONPATH", None)
        subprocess.run([ref_python, script, "--ckpt", ckpt_dir, "--norm-stats", norm_stats_path, "--inputs", npz,
                        "--out", out], check=True, env=e, cwd=os.path.dirname(script))
    ref = torch.load(out, weights_only=False)
    ours = Pi05SampleProcessor(ProcessorConfig(), emb, load_norm_stats(norm_stats_path), tokenizer_path)
    ours.training = False
    return {"ref": ref, "inputs": inputs, "steps": steps, "ours": ours}


# ----------------------------------------------------------------------------- data
def test_data_matches_reference(env):
    r, ours = env["ref"]["data"], env["ours"]
    for k, s in enumerate(env["steps"]):
        row = ours(frames=s["frames"], state=s["state"], action=s["action"], language=s["language"], rng=None)
        n = len(row["tokens"])
        assert row["tokens"].tolist() == r["tokens"][k, :n].tolist(), f"tokens differ (sample {k})"
        assert r["token_mask"][k, :n].all() and not r["token_mask"][k, n:].any() and (r["tokens"][k, n:] == 0).all()
        ims = ours.images(s["frames"], None)
        for im, key in zip(ims, ("base_0_rgb", "left_wrist_0_rgb")):
            np.testing.assert_allclose(im, r["images_float"][key][k].numpy(), rtol=0, atol=1e-6)
        torch.testing.assert_close(torch.from_numpy(row["state"]), r["state"][k], rtol=0, atol=1e-6)
        torch.testing.assert_close(torch.from_numpy(row["action"]), r["actions"][k], rtol=0, atol=1e-6)
    assert not r["image_mask"]["right_wrist_0_rgb"].any() and (r["images_uint8"]["right_wrist_0_rgb"] == 0).all()
    print(f"\nprompt lengths: {[int(m.sum()) for m in r['token_mask']]} of {r['tokens'].shape[1]}")


def test_augmentation_matches_reference(env):
    import jax

    from torchtitan_models.models.pi05.data.processor import Augmenter

    a = env["ref"]["augment"]
    aug = Augmenter(224)
    keys = jax.random.wrap_key_data(a["keys"].numpy())
    img = a["input"].numpy()
    diffs = {"base": [], "wrist": []}
    for i in range(keys.shape[0]):
        base = np.asarray(aug.base(keys[i], img))
        wrist = np.asarray(aug.wrist(keys[i], img))
        diffs["base"].append(np.abs(base - a["base"][i].numpy()).max())
        diffs["wrist"].append(np.abs(wrist - a["wrist"][i].numpy()).max())
    changed = float(np.mean([np.abs(a["wrist"][i].numpy() - img).max() > 1e-6 for i in range(len(diffs["wrist"]))]))
    print(f"\naugmax (ours jax {jax.__version__}) vs openpi: max |diff| base {max(diffs['base']):.2e}, "
          f"wrist {max(diffs['wrist']):.2e}; colour jitter applied to {changed:.2f} of draws (augmax p = 0.5)")
    assert max(diffs["base"]) < 1e-4 and max(diffs["wrist"]) < 1e-4


# ----------------------------------------------------------------------------- model
@pytest.fixture(scope="module")
def model(ckpt_dir):
    from torchtitan_models.models.pi05.model import build_model_config, load_pretrained

    m = build_model_config("pi05", compile_mode="none").build().float()
    assert load_pretrained(m, ckpt_dir) == []
    return m.eval()


def _batch(env, *, openpi_layout: bool) -> dict:
    from torchtitan_models.models.common.siglip import patchify

    r = env["ref"]["data"]
    keys = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb") if openpi_layout else ("base_0_rgb", "left_wrist_0_rgb")
    ims = torch.stack([r["images_float"][k] for k in keys], dim=1)  # [B, V, 3, 224, 224]
    px = np.concatenate([patchify(x.numpy()) for x in ims.reshape(-1, *ims.shape[2:])])
    mask = torch.stack([r["image_mask"][k].bool() for k in keys], dim=1)
    tokens, tmask = r["tokens"], r["token_mask"].bool()
    if not openpi_layout:  # pad prompts only to the longest prompt in the batch
        t = int(tmask.sum(1).max())
        tokens, tmask = tokens[:, :t], tmask[:, :t]
    return {"pixel_values": torch.from_numpy(px), "image_mask": mask, "tokens": tokens, "token_mask": tmask}


def test_image_tokens_match_reference(env, model):
    b = _batch(env, openpi_layout=False)
    with torch.no_grad():
        n = len(b["image_mask"])
        img = model.projector(model.vision_tower(b["pixel_values"], 256)).reshape(n, 2, 256, -1)[:, 0]
    e = _rel(img, env["ref"]["prefix_tokens"])
    print(f"\nimage tokens (base camera) rel err {e:.2e}")
    assert e < 1e-4


@pytest.mark.parametrize("openpi_layout", [True, False], ids=["openpi_3cams_200tok", "2cams_short_prompt"])
def test_train_step_matches_reference(env, model, openpi_layout):
    from torchtitan_models.models.pi05.model.model import time_embedding
    from torchtitan_models.models.pi05.model.state_dict_adapter import Pi05StateDictAdapter, hf_to_native_key

    ref, inp = env["ref"], env["inputs"]
    b = _batch(env, openpi_layout=openpi_layout)
    actions = ref["data"]["actions"]
    noise, t = torch.from_numpy(inp["noise"]), torch.from_numpy(inp["t"])
    tt = t[:, None, None]
    model.zero_grad(set_to_none=True)
    v = model.predict_velocity(b, tt * noise + (1 - tt) * actions, time_embedding(t, 1024, 4e-3, 4.0))
    loss = (noise - actions - v) ** 2
    loss.mean().backward()
    e = _rel(loss, ref["loss_elements"])
    print(f"\nlayout={'openpi' if openpi_layout else 'short'}: loss ours {loss.mean().item():.6f} "
          f"ref {ref['loss_elements'].mean().item():.6f}; per-element rel err {e:.2e}")
    assert e < 1e-4
    adapter = Pi05StateDictAdapter(model.config, None)
    params = dict(model.named_parameters())
    for hf_key, g in ref["grads"].items():
        nk = hf_to_native_key(hf_key)
        ours = next(iter(adapter.to_hf({nk: params[nk].grad}).values()))
        err = _rel(ours, g)
        print(f"  grad {hf_key}: rel err {err:.2e}")
        assert err < 2e-3, hf_key
    ref_norms = {hf_to_native_key(k): v for k, v in ref["grad_norms"].items() if hf_to_native_key(k) is not None}
    scale = max(ref_norms.values())
    worst = max((abs(params[n].grad.norm().item() - v) / max(v, 1e-3 * scale), n) for n, v in ref_norms.items()
                if params[n].grad is not None)
    missing = [n for n in ref_norms if params[n].grad is None]
    print(f"  grad norms of {len(ref_norms)} params: worst rel diff {worst[0]:.2e} ({worst[1]}); no grad: {missing}")
    assert worst[0] < 2e-3
    assert all(ref_norms[n] == 0 for n in missing), missing  # only parameters the reference gives zero gradient
    model.zero_grad(set_to_none=True)


@pytest.mark.parametrize("openpi_layout", [True, False], ids=["openpi_3cams_200tok", "2cams_short_prompt"])
def test_sample_actions_matches_reference(env, model, openpi_layout):
    b = _batch(env, openpi_layout=openpi_layout)
    a = model.sample_actions(b, noise=torch.from_numpy(env["inputs"]["init_noise"]), num_steps=10)
    e = _rel(a, env["ref"]["actions_pred"])
    print(f"\nsample_actions rel err {e:.2e}")
    assert e < 1e-4
