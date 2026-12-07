"""Unit tests for the data pipeline (LeRobot source, GR00T processor, static-shape collator)."""

from __future__ import annotations

import os

import numpy as np
import pytest
import torch

from torchtitan_models.models.gr00t_n1_7.data.collator import collate_samples
from torchtitan_models.datasets.lerobot.embodiment import libero_embodiment
from torchtitan_models.datasets.lerobot.dataset import LeRobotDataset
from torchtitan_models.models.gr00t_n1_7.data.processor import Gr00tSampleProcessor, MinMaxNormalizer, ProcessorConfig, mrope_positions


@pytest.fixture(scope="module")
def dataset(data_dir):
    return LeRobotDataset(data_dir, libero_embodiment(), max_episodes=2)


@pytest.fixture(scope="module")
def processor(data_dir, tokenizer_dir):
    stats = Gr00tSampleProcessor.load_statistics(os.path.join(data_dir, "meta", "gr00t_statistics.json"))
    return Gr00tSampleProcessor(ProcessorConfig(), libero_embodiment(), stats, tokenizer_dir)


def test_minmax_normalizer_matches_gr00t_semantics():
    n = MinMaxNormalizer(low=np.array([0.0, 1.0, 2.0]), high=np.array([2.0, 1.0, 4.0]))
    out = n(np.array([[1.0, 5.0, 10.0]], np.float32))
    np.testing.assert_allclose(out, [[0.0, 0.0, 1.0]])  # midpoint -> 0, degenerate -> 0, clipped
    np.testing.assert_allclose(n.inverse(np.array([[1.0, 0.0, -1.0]])), [[2.0, 1.0, 2.0]])


def test_step_indexing_follows_gr00t(dataset):
    e = dataset.episodes[0]
    assert dataset.num_steps == sum(ep.length - 15 for ep in dataset.episodes)  # steps 0..len-16
    s = dataset[0]
    assert s["frames"].shape == (2, 256, 256, 3) and s["frames"].dtype == np.uint8
    assert s["action"].shape == (16, 7) and s["state"].shape == (8,)
    np.testing.assert_array_equal(s["action"], e.action[:16])


def test_statistics_match_nvidia(data_dir):
    nv = os.path.join(os.path.dirname(data_dir.rstrip("/")), "..", "hf", "GR00T-N1.7-LIBERO", "libero_10", "statistics.json")
    if not os.path.exists(nv):
        pytest.skip("NVIDIA LIBERO statistics not downloaded")
    ours = Gr00tSampleProcessor.load_statistics(os.path.join(data_dir, "meta", "gr00t_statistics.json"))["libero_sim"]
    ref = Gr00tSampleProcessor.load_statistics(nv)["libero_sim"]
    for mod in ("state", "action"):
        for g in ours[mod]:
            for k in ("q01", "q99", "min", "max", "mean"):
                np.testing.assert_allclose(ours[mod][g][k], ref[mod][g][k], atol=1e-4, err_msg=f"{mod}.{g}.{k}")


def test_processor_outputs(dataset, processor):
    processor.training = False
    s = processor(**{k: dataset[0][k] for k in ("frames", "state", "action", "language")}, rng=None)
    assert s["grid_hw"] == (16, 16) and s["pixel_values"].shape == (2 * 256, 1536)
    ids = s["input_ids"]
    assert (ids == 151655).sum() == 2 * 64  # 64 merged tokens per 256x256 view
    assert s["position_ids"].shape == (3, len(ids))
    assert np.abs(s["action"]).max() <= 1.0 and s["action_mask"].sum() == 16 * 7
    assert s["state"].shape == (1, 132) and s["embodiment_id"] == 2


def test_augmentation_is_replayed_across_views(dataset, processor):
    frames = np.stack([dataset[0]["frames"][0]] * 2)  # same image in both views
    out = processor.transform_images(frames, np.random.default_rng(3))
    np.testing.assert_array_equal(out[0], out[1])  # same crop + jitter on every view
    out2 = processor.transform_images(frames, np.random.default_rng(4))
    assert not np.array_equal(out[0], out2[0])  # different draw -> different augmentation
    ev = processor.transform_images(frames, None)
    np.testing.assert_array_equal(ev[0], processor.transform_images(frames, None)[0])  # eval deterministic


def test_mrope_positions_layout():
    img = 151655
    ids = np.array([1, 2, 151652] + [img] * 4 + [151653, 7, 8])
    pos = mrope_positions(ids, [(1, 4, 4)], img, 2)  # 4x4 patches -> 2x2 merged tokens
    np.testing.assert_array_equal(pos[:, :3], [[0, 1, 2]] * 3)
    np.testing.assert_array_equal(pos[:, 3:7], [[3, 3, 3, 3], [3, 3, 4, 4], [3, 4, 3, 4]])
    np.testing.assert_array_equal(pos[:, 7:], [[5, 6, 7]] * 3)


def test_collator_static_shapes(dataset, processor):
    processor.training = False
    rows = [processor(**{k: dataset[i][k] for k in ("frames", "state", "action", "language")}, rng=None)
            for i in (0, 50)]
    b = collate_samples(rows, seq_len=160, pad_token_id=processor.pad_id, image_token_id=151655)
    assert b["input_ids"].shape == (2, 160) and b["position_ids"].shape == (3, 2, 160)
    for i, r in enumerate(rows):  # left padding
        n = len(r["input_ids"])
        assert b["attention_mask"][i].sum() == n and not b["attention_mask"][i, : 160 - n].any()
    flat = b["image_token_index"][b["input_ids"] == 151655]
    torch.testing.assert_close(flat, torch.arange(flat.numel()))  # row-major gather into image embeds
    with pytest.raises(ValueError):
        collate_samples(rows, seq_len=10, pad_token_id=processor.pad_id, image_token_id=151655)


def test_augmentation_is_deterministic_and_thread_safe(dataset, processor):
    """Same per-sample RNG -> same augmentation, also when samples are processed concurrently."""
    from concurrent.futures import ThreadPoolExecutor

    frames = dataset[0]["frames"]
    seeds = list(range(32))
    serial = [processor.transform_images(frames, np.random.default_rng(s))[0] for s in seeds]
    with ThreadPoolExecutor(8) as ex:
        threaded = list(ex.map(lambda s: processor.transform_images(frames, np.random.default_rng(s))[0], seeds))
    for a, b in zip(serial, threaded):
        np.testing.assert_array_equal(a, b)
