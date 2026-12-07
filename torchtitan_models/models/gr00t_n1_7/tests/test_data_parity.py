"""Data pipeline parity vs Isaac-GR00T's ``Gr00tN1d7Processor`` + ``Gr00tN1d7DataCollator`` (CPU).

The reference processor is built with ``from_pretrained`` from NVIDIA's released LIBERO-10
checkpoint (its ``processor_config.json`` / ``statistics.json``: the exact training-time
settings), and fed the same raw LeRobot steps as our ``Gr00tSampleProcessor``.

Not covered: NVIDIA's processor loads the HF processor of ``nvidia/Cosmos-Reason2-2B`` (gated on
the Hub); both sides here use the local ``Qwen3-VL-2B-Instruct`` processor files that this port
uses, so tokenizer / chat-template files of Cosmos-Reason2 are not compared.

    PYTHONPATH=<repo> python -m pytest torchtitan_models/models/gr00t_n1_7/tests/test_data_parity.py -m slow -s
"""

from __future__ import annotations

import os

import numpy as np
import pytest
import torch

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def env(ckpt_dir, tokenizer_dir, data_dir, ref_src):
    from torchtitan_models.datasets.lerobot.embodiment import libero_embodiment
    from torchtitan_models.datasets.lerobot.dataset import LeRobotDataset
    from torchtitan_models.models.gr00t_n1_7.data.processor import Gr00tSampleProcessor, ProcessorConfig
    from torchtitan_models.models.gr00t_n1_7.tests.reference import load_reference_processor_class

    root = os.path.dirname(ckpt_dir)
    nvidia = os.path.join(root, "GR00T-N1.7-LIBERO", "libero_10")
    if not os.path.isdir(nvidia):
        pytest.skip("NVIDIA GR00T-N1.7-LIBERO/libero_10 checkpoint not present")
    P, types, tags = load_reference_processor_class()
    ref = P.from_pretrained(nvidia, model_name=tokenizer_dir)
    emb = libero_embodiment()
    ds = LeRobotDataset(data_dir, emb, max_episodes=None)
    stats = Gr00tSampleProcessor.load_statistics(os.path.join(data_dir, "meta", "gr00t_statistics.json"))
    ours = Gr00tSampleProcessor(ProcessorConfig(), emb, stats, tokenizer_dir)
    rng = np.random.default_rng(0)
    steps = [ds[int(i)] for i in rng.choice(ds.num_steps, size=6, replace=False)]
    return {"ref": ref, "types": types, "tag": tags.EmbodimentTag("libero_sim"), "ours": ours, "emb": emb, "steps": steps}


def _ref_inputs(env, step):
    emb, T = env["emb"], env["types"]
    views = list(emb.video_keys)
    st, ac = np.asarray(step["state"], np.float32), np.asarray(step["action"], np.float32)
    content = T.VLAStepData(
        images={v: [np.ascontiguousarray(step["frames"][i])] for i, v in enumerate(views)},
        states={k: st[None, s.start:s.end] for k, s in emb.state_groups.items()},
        actions={k: ac[:, s.start:s.end] for k, s in emb.action_groups.items()},
        text=step["language"], embodiment=env["tag"])
    out = env["ref"]([{"content": content}])
    return env["ref"].collator([out])["inputs"]


def _ours(env, step, rng):
    o = env["ours"](frames=step["frames"], state=step["state"], action=step["action"], language=step["language"], rng=rng)
    return o


def _compare(r, o, *, images: bool):
    assert torch.equal(r["input_ids"][0], torch.from_numpy(o["input_ids"])), "prompt tokens differ"
    assert r["image_grid_thw"][:, 1:].unique(dim=0).tolist() == [list(o["grid_hw"])]
    torch.testing.assert_close(r["state"][0].float(), torch.from_numpy(o["state"]), rtol=0, atol=1e-6)
    torch.testing.assert_close(r["action"][0].float(), torch.from_numpy(o["action"]), rtol=0, atol=1e-6)
    assert torch.equal(r["action_mask"][0].float(), torch.from_numpy(o["action_mask"]))
    assert int(r["embodiment_id"][0]) == int(o["embodiment_id"])
    if images:
        torch.testing.assert_close(r["pixel_values"].float(), torch.from_numpy(o["pixel_values"]), rtol=0, atol=1e-5)


def test_eval_sample_matches_reference(env):
    """Eval mode (deterministic transforms): tokens, pixels, state, action chunk, mask, embodiment id."""
    env["ref"].eval()
    env["ours"].training = False
    for step in env["steps"]:
        _compare(_ref_inputs(env, step), _ours(env, step, None), images=True)


def test_train_sample_matches_reference_except_augmentation(env):
    """Training mode with state dropout off: everything except the (random) image augmentation."""
    ref, ours = env["ref"], env["ours"]
    ref.train()
    ours.training = True
    p_ref, p_ours = ref.state_dropout_prob, ours.cfg.state_dropout_prob
    ref.state_dropout_prob, ours.cfg.state_dropout_prob = 0.0, 0.0
    try:
        for i, step in enumerate(env["steps"]):
            _compare(_ref_inputs(env, step), _ours(env, step, np.random.default_rng(i)), images=False)
    finally:
        ref.state_dropout_prob, ours.cfg.state_dropout_prob = p_ref, p_ours
        ours.training = False


def test_train_augmentation_matches_reference(env):
    """Same seed -> identical colour-jitter draws; crop window: same size, same position distribution."""
    from torchtitan_models.models.gr00t_n1_7.data.processor import build_image_transforms

    img = np.ascontiguousarray(env["steps"][0]["frames"][0])
    ours_tf, _ = build_image_transforms(env["ours"].cfg.image, *img.shape[:2])
    ref_tf = env["ref"].train_image_transform
    crops = {"ref": [], "ours": []}
    for seed in range(3000):
        draws = {}
        for name, tf in (("ref", ref_tf), ("ours", ours_tf)):
            tf.set_random_seed(seed)
            rep = tf(image=img)["replay"]["transforms"]
            names = [t["__class_fullname__"].split(".")[-1] for t in rep]
            crop = next(t["params"]["crop_coords"] for t in rep if "Crop" in t["__class_fullname__"])
            jit = next(t["params"] for t in rep if t["__class_fullname__"].endswith("ColorJitter"))
            draws[name] = (names, crop, jit)
            crops[name].append(crop)
        (rn, rc, rj), (on, oc, oj) = draws["ref"], draws["ours"]
        assert [n.replace("FractionalRandomCrop", "Crop") for n in rn] == [n.replace("RandomCrop", "Crop") for n in on]
        assert (rc[2] - rc[0], rc[3] - rc[1]) == (oc[2] - oc[0], oc[3] - oc[1]), "crop size differs"
        for k in ("brightness", "contrast", "saturation", "hue"):
            assert rj[k] == oj[k], (seed, k, rj[k], oj[k])
        assert list(rj["order"]) == list(oj["order"])
    r, o = np.asarray(crops["ref"], float), np.asarray(crops["ours"], float)
    print(f"\ncrop x1/y1 mean ref {r[:, 0].mean():.2f}/{r[:, 1].mean():.2f} ours {o[:, 0].mean():.2f}/{o[:, 1].mean():.2f}; "
          f"range ref [{r[:, :2].min():.0f}, {r[:, :2].max():.0f}] ours [{o[:, :2].min():.0f}, {o[:, :2].max():.0f}]")
    assert r[:, :2].min() == o[:, :2].min() and r[:, :2].max() == o[:, :2].max()
    assert np.allclose(r[:, :2].mean(0), o[:, :2].mean(0), atol=0.4) and np.allclose(r[:, :2].std(0), o[:, :2].std(0), atol=0.4)


def test_processor_state_dropout_rate_matches_reference(env):
    """Processor-level state dropout (zeroed normalized state) at the reference's rate."""
    import random

    ref, ours = env["ref"], env["ours"]
    step = env["steps"][0]
    ref.train()
    ours.training = True
    n = 400
    random.seed(0)
    ref_zero = sum(bool((_ref_inputs(env, step)["state"][0] == 0).all()) for _ in range(n)) / n
    ours_zero = sum(bool((_ours(env, step, np.random.default_rng(s))["state"] == 0).all()) for s in range(n)) / n
    ours.training = False
    print(f"\nprocessor state-dropout rate: reference {ref_zero:.3f}, ours {ours_zero:.3f} (p = {ref.state_dropout_prob})")
    assert abs(ref_zero - ref.state_dropout_prob) < 0.06 and abs(ours_zero - ref.state_dropout_prob) < 0.06
