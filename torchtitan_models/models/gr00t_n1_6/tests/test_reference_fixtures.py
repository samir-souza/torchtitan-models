"""GR00T N1.6 parity vs Isaac-GR00T n1d6 (``Gr00tN1d6`` + ``Gr00tN1d6Processor``), CPU fp32.

The reference needs transformers 4.51, so it runs in its own venv (``tests/reference/``) on the
same raw LIBERO-10 steps and writes its outputs (``make_fixtures.py``; cached under
``outputs/fixtures/gr00t_n1_6``). Compared here:

1. data (eval mode): prompt tokens of every sample, the left-padded batch (ids, mask), pixels,
   normalized state / action chunk, action mask, embodiment id;
2. train-mode augmentation: per-seed albumentations draws (crop window, colour-jitter factors and
   order) and the augmented images;
3. backbone: merged image embeddings (SigLIP2 + mlp1) and ``backbone_features`` on valid tokens;
4. training step (dropout off): flow-matching loss, per-element ``action_loss``, gradients of
   selected parameters and the gradient norm of every trainable parameter (reference's own
   forward with our noise / time / state-dropout draws), with and without ``align_seq_lengths``;
5. inference: 4-step Euler ``get_action`` from the same initial noise.

    PYTHONPATH=<repo> python -m pytest torchtitan_models/models/gr00t_n1_6/tests/test_reference_fixtures.py -m slow -s
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess

import numpy as np
import pytest
import torch

from torchtitan_models.models.gr00t_n1_6.tests.conftest import PATHS

pytestmark = pytest.mark.slow
K = 4  # samples
VIEWS = ("image", "wrist_image")


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.detach().float(), b.detach().float()
    return float((a - b).norm() / b.norm().clamp_min(1e-12))


@pytest.fixture(scope="module")
def env(ckpt_dir, tokenizer_dir, data_dir, ref_src, ref_python):
    from torchtitan_models.datasets.lerobot.dataset import LeRobotDataset
    from torchtitan_models.datasets.lerobot.embodiment import libero_embodiment
    from torchtitan_models.models.gr00t_n1_6.data.processor import (
        Gr00tN1d6SampleProcessor,
        ProcessorConfig,
        select_statistics,
    )

    emb = libero_embodiment("libero_panda")
    emb.action_horizon = 16
    ds = LeRobotDataset(data_dir, emb, max_episodes=None)
    stats_all = Gr00tN1d6SampleProcessor.load_statistics(os.path.join(data_dir, "meta", "gr00t_statistics.json"))
    stats = select_statistics(stats_all, emb.tag)
    # samples from different tasks (different prompt lengths -> left padding)
    rng = np.random.default_rng(0)
    by_task: dict[str, int] = {}
    for i in rng.permutation(ds.num_steps):
        s = ds[int(i)]
        if s["language"] not in by_task and len(s["action"]) == emb.action_horizon:
            by_task[s["language"]] = int(i)
        if len(by_task) == K:
            break
    steps = [ds[i] for i in by_task.values()]
    g = torch.Generator().manual_seed(1)
    inputs = {
        "frames": np.stack([s["frames"] for s in steps]),
        "state": np.stack([np.asarray(s["state"], np.float32) for s in steps]),
        "action": np.stack([np.asarray(s["action"], np.float32) for s in steps]),
        "noise": torch.randn(K, 50, 128, generator=g).numpy(),
        "t": np.asarray([0.05, 0.4, 0.75, 0.97], np.float32),
        "dropout_u": np.asarray([0.1, 0.9, 0.5, 0.95], np.float32),  # p = 0.8 -> drop samples 0 and 2
        "init_noise": torch.randn(K, 50, 128, generator=g).numpy(),
    }
    meta = {"tag": emb.tag, "views": list(VIEWS), "languages": [s["language"] for s in steps], "statistics": stats,
            "state_groups": {k: [v.start, v.end] for k, v in emb.state_groups.items()},
            "action_groups": {k: [v.start, v.end] for k, v in emb.action_groups.items()}}
    digest = hashlib.sha1(json.dumps(meta, sort_keys=True).encode() + inputs["frames"].tobytes()[:4096]
                          + open(os.path.join(os.path.dirname(__file__), "reference", "make_fixtures.py"), "rb").read()
                          ).hexdigest()[:12]
    folder = PATHS["fixtures"]
    os.makedirs(folder, exist_ok=True)
    out = os.path.join(folder, f"reference_{digest}.pt")
    if not os.path.exists(out):
        npz = os.path.join(folder, f"inputs_{digest}.npz")
        np.savez(npz, meta=json.dumps(meta), **inputs)
        e = dict(os.environ, HF_HUB_OFFLINE="1", NO_ALBUMENTATIONS_UPDATE="1",
                 HF_MODULES_CACHE=os.path.join(os.path.dirname(PATHS["ref_python"]), "..", "..", ".hf_modules"))
        e.pop("PYTHONPATH", None)
        script = os.path.join(os.path.dirname(__file__), "reference", "make_fixtures.py")
        subprocess.run([ref_python, script, "--src", ref_src, "--ckpt", ckpt_dir, "--inputs", npz, "--out", out],
                       check=True, env=e)
    ref = torch.load(out, weights_only=False)
    pcfg = ProcessorConfig()
    ours = Gr00tN1d6SampleProcessor(pcfg, emb, stats_all, tokenizer_dir)
    ours.training = False
    return {"ref": ref, "inputs": inputs, "steps": steps, "ours": ours, "emb": emb}


def _our_rows(env):
    return [env["ours"](frames=s["frames"], state=s["state"], action=s["action"], language=s["language"], rng=None)
            for s in env["steps"]]


def _patchify_ref(pixel_values: torch.Tensor) -> np.ndarray:
    from torchtitan_models.models.gr00t_n1_6.data.processor import patchify

    return np.concatenate([patchify(x.numpy()) for x in pixel_values])


# ----------------------------------------------------------------------------- data
def test_data_eval_matches_reference(env):
    from torchtitan_models.models.gr00t_n1_6.data.collator import collate_samples

    r = env["ref"]["data"]
    rows = _our_rows(env)
    for k, row in enumerate(rows):
        assert row["input_ids"].tolist() == r["input_ids_single"][k].tolist(), f"prompt tokens differ (sample {k})"
        torch.testing.assert_close(torch.from_numpy(row["state"]), r["state"][k], rtol=0, atol=1e-6)
        torch.testing.assert_close(torch.from_numpy(row["action"]), r["action"][k], rtol=0, atol=1e-6)
        assert torch.equal(torch.from_numpy(row["action_mask"]), r["action_mask"][k])
        assert int(row["embodiment_id"]) == int(r["embodiment_id"][k])
    s = r["input_ids"].shape[1]
    b = collate_samples(rows, seq_len=s, pad_token_id=env["ours"].pad_id, image_token_id=env["ours"].image_token_id,
                        tokens_per_image=81)
    assert torch.equal(b["input_ids"], r["input_ids"]) and torch.equal(b["attention_mask"], r["attention_mask"].bool())
    ref_px = _patchify_ref(r["pixel_values"])
    diff = np.abs(b["pixel_values"].numpy() - ref_px)
    print(f"\npixels: max |diff| {diff.max():.3g}, mean {diff.mean():.3g}, frac > 1e-6: {(diff > 1e-6).mean():.4f}")
    np.testing.assert_allclose(b["pixel_values"].numpy(), ref_px, rtol=0, atol=1e-6)


def test_train_augmentation_matches_reference(env):
    """NVIDIA's train transforms (albumentations 1.4.18) vs ours (2.0.8).

    The two versions draw random numbers differently, so per draw we (a) re-apply our ops with the
    reference's recorded parameters (crop window, colour-jitter factors and order) and compare the
    augmented images, and (b) compare the parameter distributions over all draws.
    """
    import albumentations as A
    import cv2

    from torchtitan_models.models.gr00t_n1_7.data.processor import build_image_transforms

    img = np.ascontiguousarray(env["inputs"]["frames"][0, 0])
    cfg = env["ours"].cfg.image
    resize = A.SmallestMaxSize(max_size=cfg.target_size, interpolation=cv2.INTER_AREA, p=1.0)
    jitter = A.ColorJitter(brightness=cfg.color_jitter["brightness"], contrast=cfg.color_jitter["contrast"],
                           saturation=cfg.color_jitter["saturation"], hue=cfg.color_jitter["hue"], p=1.0)
    diffs, ref_params = [], []
    for d in env["ref"]["augment"]:
        names = [o["name"] for o in d["ops"]]
        assert names == ["SmallestMaxSize", "FractionalRandomCrop", "SmallestMaxSize", "ColorJitter"], names
        x1, y1, x2, y2 = map(int, d["ops"][1]["params"]["crop_coords"])
        cj = d["ops"][3]["params"]
        x = resize(image=img)["image"][y1:y2, x1:x2]
        x = resize(image=x)["image"]
        x = jitter.apply(x, brightness=cj["brightness"], contrast=cj["contrast"], saturation=cj["saturation"],
                         hue=cj["hue"], order=[int(o) for o in cj["order"]])
        diffs.append(np.abs(x.astype(np.int16) - d["image"].numpy().astype(np.int16)))
        ref_params.append([x1, y1, cj["brightness"], cj["contrast"], cj["saturation"], cj["hue"]])
    diff = np.stack(diffs)
    print(f"\naugmented pixels with the reference's parameters: max |diff| {diff.max()}, "
          f"frac != 0: {(diff > 0).mean():.4f} ({len(diffs)} draws)")
    assert diff.max() <= 1, "augmentation ops differ from the reference beyond uint8 rounding"
    # parameter distributions: ours over many seeds vs the reference's draws
    tf, _ = build_image_transforms(cfg, *img.shape[:2])
    ours = []
    for seed in range(2000):
        tf.set_random_seed(seed)
        rep = tf(image=img)["replay"]["transforms"]
        c = next(t["params"]["crop_coords"] for t in rep if "Crop" in t["__class_fullname__"])
        j = next(t["params"] for t in rep if t["__class_fullname__"].endswith("ColorJitter"))
        ours.append([c[0], c[1], j["brightness"], j["contrast"], j["saturation"], j["hue"]])
    r, o = np.asarray(ref_params, float), np.asarray(ours, float)
    cj, s0 = cfg.color_jitter, cfg.target_size
    span = s0 - int(s0 * cfg.crop_fraction)  # crop offsets in the resized (square) frame
    bounds = {"crop_x": (0, span), "crop_y": (0, span), "hue": (-cj["hue"], cj["hue"]),
              **{k: (1 - cj[k], 1 + cj[k]) for k in ("brightness", "contrast", "saturation")}}
    print("param   ref mean/min/max            ours mean/min/max")
    for k, name in enumerate(("crop_x", "crop_y", "brightness", "contrast", "saturation", "hue")):
        print(f"{name:10s} {r[:, k].mean():7.3f} {r[:, k].min():7.3f} {r[:, k].max():7.3f}   "
              f"{o[:, k].mean():7.3f} {o[:, k].min():7.3f} {o[:, k].max():7.3f}")
        lo, hi = bounds[name]
        assert lo - 1e-6 <= r[:, k].min() and r[:, k].max() <= hi + 1e-6, name
        assert lo - 1e-6 <= o[:, k].min() and o[:, k].max() <= hi + 1e-6, name
        assert abs(r[:, k].mean() - o[:, k].mean()) < 4 * o[:, k].std() / np.sqrt(len(r)) + 1e-6, name


# ----------------------------------------------------------------------------- model
@pytest.fixture(scope="module")
def model(env, ckpt_dir):
    from torchtitan_models.models.gr00t_n1_6.model import build_model_config, load_pretrained

    m = build_model_config("gr00t-n1.6-3b", compile_mode="none", backbone_dtype="float32",
                           state_dropout_prob=0.8).build().float()
    missing = load_pretrained(m, ckpt_dir)
    assert missing == ["action_head.mask_token"], missing
    with torch.no_grad():
        m.action_head.mask_token.copy_(env["ref"]["mask_token"])
    return m.eval()


def _batch(env) -> dict:
    r = env["ref"]["data"]
    ids = r["input_ids"]
    flat = (ids == 151669).reshape(-1)
    idx = torch.where(flat, flat.long().cumsum(0) - 1, 0).reshape(ids.shape)
    return {"input_ids": ids, "attention_mask": r["attention_mask"].bool(), "image_token_index": idx,
            "pixel_values": torch.from_numpy(_patchify_ref(r["pixel_values"])), "state": r["state"],
            "embodiment_id": r["embodiment_id"]}


def test_backbone_matches_reference(env, model):
    ref = env["ref"]
    b = _batch(env)
    with torch.no_grad():
        img = model.backbone.image_embeddings(b["pixel_values"])
        feats = model.backbone_features(b)
    e_img = _rel(img, ref["vit_embeds"])
    valid = b["attention_mask"]
    e_feat = _rel(feats[valid], ref["backbone_features"][valid])
    print(f"\nimage embeddings rel err {e_img:.2e}; backbone_features (valid tokens) rel err {e_feat:.2e}")
    assert e_img < 1e-4 and e_feat < 1e-4


@pytest.mark.parametrize("align", [False, True])
def test_train_step_matches_reference(env, model, align):
    from torchtitan_models.models.gr00t_n1_6.model.state_dict_adapter import hf_to_native_key

    ref, inp = env["ref"], env["inputs"]
    b = _batch(env)
    r = ref["data"]
    model.action_head.cfg.align_seq_lengths = align
    model.zero_grad(set_to_none=True)
    noise, t = torch.from_numpy(inp["noise"]), torch.from_numpy(inp["t"])
    act, mask = r["action"], r["action_mask"]
    tt = t[:, None, None]
    noisy, target = (1 - tt) * noise + tt * act, act - noise
    t_disc = (t * 1000).long()
    drop = (torch.from_numpy(inp["dropout_u"]) < 0.8).float()
    pred = model.predict_velocity(b, noisy, t_disc, drop)
    action_loss = torch.nn.functional.mse_loss(pred, target, reduction="none") * mask
    loss = action_loss.sum() / (mask.sum() + 1e-6)
    loss.backward()
    e_al = _rel(action_loss, ref["action_loss"])
    print(f"\nalign={align}: loss ours {loss.item():.6f} ref {ref['loss'].item():.6f}; action_loss rel err {e_al:.2e}")
    assert abs(loss.item() - ref["loss"].item()) < 1e-4 * abs(ref["loss"].item()) and e_al < 1e-4
    params = dict(model.named_parameters())
    for hf_key, g in ref["grads"].items():
        e = _rel(params[hf_to_native_key(hf_key)].grad, g)
        print(f"  grad {hf_key}: rel err {e:.2e}")
        assert e < 1e-3, hf_key
    worst = 0.0
    trainable = {n for n, p in params.items() if p.requires_grad}
    ref_norms = {hf_to_native_key(k): v for k, v in ref["grad_norms"].items()}
    assert set(ref_norms) == trainable, (sorted(set(ref_norms) ^ trainable))[:5]
    for n, v in ref_norms.items():
        ours = params[n].grad.norm().item()
        worst = max(worst, abs(ours - v) / max(v, 1e-3 * max(ref_norms.values())))
    print(f"  grad norms of {len(ref_norms)} params: worst rel diff {worst:.2e}")
    assert worst < 1e-3
    model.zero_grad(set_to_none=True)


def test_get_action_matches_reference(env, model):
    ref = env["ref"]
    b = _batch(env)
    model.action_head.cfg.align_seq_lengths = True
    a = model.get_action(b, noise=torch.from_numpy(env["inputs"]["init_noise"]))
    e = _rel(a, ref["action_pred"])
    print(f"\nget_action rel err {e:.2e}")
    assert e < 1e-4
