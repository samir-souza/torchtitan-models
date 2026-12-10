"""Isaac-GR00T's sharded batch order (``datasets/lerobot/gr00t_shards.py``): properties + parity with n1d6's code."""

from __future__ import annotations

import os
import subprocess

import numpy as np
import pytest

from torchtitan_models.datasets.lerobot.gr00t_shards import _schedule, gr00t_global_order, gr00t_shards, rank_major


def test_layout_and_coverage():
    lengths = np.random.default_rng(0).integers(150, 400, size=60)
    steps, ranks, b = 200, 64, 10
    order = gr00t_global_order(lengths, steps=steps)
    assert order.shape == (steps * 640,)
    # every global batch is 8 GPU micro-batches; rank slices reassemble each global batch
    idx = rank_major(order, steps=steps, ranks=ranks, per_rank_batch=b)
    per_rank = idx.reshape(ranks, steps, b)
    for k in (0, 7, steps - 1):
        np.testing.assert_array_equal(per_rank[:, k].reshape(-1), order[k * 640:(k + 1) * 640])
    # each GPU micro-batch draws from (almost always) one shard
    shard_of = np.empty(int(lengths.sum()), np.int64)
    for i, s in enumerate(gr00t_shards(lengths, shard_size=1024, sampling_rate=0.1, seed=42)):
        shard_of[s] = i
    assert np.mean([len(np.unique(shard_of[c])) for c in order.reshape(-1, 80)]) < 1.2


@pytest.mark.slow
def test_matches_isaac_gr00t(ref_python, ref_src, data_dir, tmp_path):
    """Shard contents, shard schedule and the per-(GPU, worker) split equal n1d6's own functions."""
    import json

    with open(os.path.join(data_dir, "meta", "episodes.jsonl")) as f:
        raw = np.asarray([json.loads(line)["length"] for line in f])
    np.save(tmp_path / "lengths.npy", raw)
    script = os.path.join(os.path.dirname(__file__), "reference", "shard_reference.py")
    subprocess.run([ref_python, script, "--isaac", ref_src, "--lengths", str(tmp_path / "lengths.npy"),
                    "--out", str(tmp_path / "ref.npz"), "--num-shards-per-epoch", "2000"], check=True)
    ref = np.load(tmp_path / "ref.npz")
    valid = np.maximum(0, raw - 16 + 1)
    offsets = np.concatenate([[0], np.cumsum(valid)[:-1]])
    ours = gr00t_shards(valid, shard_size=1024, sampling_rate=0.1, seed=42)
    np.testing.assert_array_equal([len(s) for s in ours], ref["shard_lengths"])
    flat_ref, pos = [], 0
    for shard_idx, ep, n in ref["assignment"]:
        flat_ref.append((shard_idx, offsets[ep] + ref["steps"][pos:pos + n]))
        pos += n
    for i, s in enumerate(ours):
        np.testing.assert_array_equal(s, np.concatenate([x for j, x in flat_ref if j == i]))
    sched = _schedule(len(ours), seed=42, epoch=0, num_shards_per_epoch=2000)
    np.testing.assert_array_equal(sched, ref["schedule"])
    for g in range(8):
        for w in range(4):
            np.testing.assert_array_equal(sched[g * 4 + w::32], ref[f"worker_{g}_{w}"])
