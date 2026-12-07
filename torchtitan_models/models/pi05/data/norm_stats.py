"""openpi-style normalization statistics (``scripts/compute_norm_stats.py`` + ``shared/normalize.py``).

openpi computes mean / std and histogram-based q01 / q99 (5000 bins per dimension, re-binned when the
running min / max grows) over the training dataset in loader order: every frame, ``state`` [8] and the
``actions`` chunk [horizon, 7] (chunks past an episode's end repeat the last action), in unshuffled
batches of ``batch_size`` (the last partial batch is dropped). ``RunningStats`` below is that
algorithm; ``tests/test_norm_stats.py`` checks it against openpi's implementation.

    PYTHONPATH=. python -m torchtitan_models.models.pi05.data.norm_stats --data <lerobot_root> --out <norm_stats.json>
"""

from __future__ import annotations

import argparse
import json

import numpy as np


class RunningStats:
    """openpi ``normalize.RunningStats``."""

    def __init__(self, num_quantile_bins: int = 5000):
        self._count = 0
        self._mean = self._mean_of_squares = self._min = self._max = None
        self._histograms: list[np.ndarray] | None = None
        self._bin_edges: list[np.ndarray] | None = None
        self._bins = num_quantile_bins

    def update(self, batch: np.ndarray) -> None:
        batch = batch.reshape(-1, batch.shape[-1])
        n, d = batch.shape
        if self._count == 0:
            self._mean = np.mean(batch, axis=0)
            self._mean_of_squares = np.mean(batch**2, axis=0)
            self._min, self._max = np.min(batch, axis=0), np.max(batch, axis=0)
            self._histograms = [np.zeros(self._bins) for _ in range(d)]
            self._bin_edges = [np.linspace(self._min[i] - 1e-10, self._max[i] + 1e-10, self._bins + 1) for i in range(d)]
        else:
            new_max, new_min = np.max(batch, axis=0), np.min(batch, axis=0)
            changed = np.any(new_max > self._max) or np.any(new_min < self._min)
            self._max, self._min = np.maximum(self._max, new_max), np.minimum(self._min, new_min)
            if changed:
                for i in range(d):
                    new_edges = np.linspace(self._min[i], self._max[i], self._bins + 1)
                    self._histograms[i], _ = np.histogram(self._bin_edges[i][:-1], bins=new_edges, weights=self._histograms[i])
                    self._bin_edges[i] = new_edges
        self._count += n
        self._mean += (np.mean(batch, axis=0) - self._mean) * (n / self._count)
        self._mean_of_squares += (np.mean(batch**2, axis=0) - self._mean_of_squares) * (n / self._count)
        for i in range(d):
            hist, _ = np.histogram(batch[:, i], bins=self._bin_edges[i])
            self._histograms[i] += hist

    def get_statistics(self) -> dict[str, list[float]]:
        if self._count < 2:
            raise ValueError("Cannot compute statistics for less than 2 vectors.")
        std = np.sqrt(np.maximum(0, self._mean_of_squares - self._mean**2))
        q = []
        for frac in (0.01, 0.99):
            vals = []
            for hist, edges in zip(self._histograms, self._bin_edges, strict=True):
                vals.append(edges[np.searchsorted(np.cumsum(hist), frac * self._count)])
            q.append(np.asarray(vals))
        return {"mean": self._mean.tolist(), "std": std.tolist(), "q01": q[0].tolist(), "q99": q[1].tolist()}


def dataset_stats(ds, batch_size: int = 256) -> dict:
    """openpi order over a ``LeRobotDataset`` built with ``pad_action_chunks=True`` (no video decoding)."""
    stats = {"state": RunningStats(), "actions": RunningStats()}
    emb = ds.emb
    si, ai = emb.state_indices(), emb.action_indices()
    h = emb.action_horizon
    states, actions = [], []
    for i, t in ds.steps:
        e = ds.episodes[int(i)]
        states.append(e.state[int(t)][si])
        actions.append(e.action[np.minimum(np.arange(t, t + h), e.length - 1)][:, ai])
    states, actions = np.asarray(states, np.float32), np.asarray(actions, np.float32)
    for s in range(0, (len(states) // batch_size) * batch_size, batch_size):
        stats["state"].update(states[s: s + batch_size])
        stats["actions"].update(actions[s: s + batch_size])
    return {"norm_stats": {k: v.get_statistics() for k, v in stats.items()}}


def main() -> None:
    from torchtitan_models.datasets.lerobot.dataset import LeRobotDataset
    from torchtitan_models.datasets.lerobot.embodiment import libero_embodiment

    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--horizon", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=256)
    a = p.parse_args()
    emb = libero_embodiment()
    emb.action_horizon = a.horizon
    ds = LeRobotDataset(a.data, emb, pad_action_chunks=True)
    out = dataset_stats(ds, a.batch_size)
    with open(a.out, "w") as f:
        json.dump(out, f, indent=2)
    print("wrote", a.out, "from", len(ds.steps), "frames")


if __name__ == "__main__":
    main()
