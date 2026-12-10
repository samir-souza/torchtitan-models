"""Isaac-GR00T n1d6's sharded sample order, laid out for torchtitan's rank slices.

Isaac-GR00T does not draw training samples i.i.d. (``gr00t/data/dataset/sharded_single_step_dataset.py``,
``sharded_mixture_dataset.py``):

1. **Shards.** Episodes are permuted; each episode's valid steps are shuffled and split into
   ``1 / episode_sampling_rate`` strided subsets, each assigned greedily to the currently smallest of
   ``ceil(total / shard_size)`` shards (``rng = default_rng(seed)``).
2. **Schedule.** Per epoch (``rng = default_rng(seed + epoch)``): a dataset draw per shard slot (one
   dataset here), then shard permutations concatenated to ``num_shards_per_epoch`` entries.
3. **Streams.** Stream ``(gpu, worker)`` takes every ``gpus * workers``-th schedule entry; for each shard it
   yields the shard's samples (in assignment order) permuted by its own ``default_rng(seed + epoch)``.
4. **Batches.** GPU ``g``'s ``k``-th micro-batch is the next ``per_gpu_batch`` samples of worker
   ``k % workers`` (the DataLoader's round-robin); the global batch is the GPUs' micro-batches in order.

``gr00t_global_order`` reproduces that global sample order; ``rank_major`` re-lays it so that torchtitan's
contiguous per-rank slices (``shuffle=False``) give every training step the same global batch: rank ``q``
of ``W`` takes positions ``[q * B, (q + 1) * B)`` of each global batch of ``W * B`` samples.
"""

from __future__ import annotations

import numpy as np


def gr00t_shards(lengths: np.ndarray, *, shard_size: int, sampling_rate: float, seed: int) -> list[np.ndarray]:
    """``lengths``: valid steps per episode -> per shard, flat sample ids (episode offset + step), in order."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(lengths))
    splits = int(1 / sampling_rate)
    total = int(lengths.sum())
    n = int(np.ceil(total / shard_size))
    offsets = np.concatenate([[0], np.cumsum(lengths)[:-1]])
    shards: list[list[np.ndarray]] = [[] for _ in range(n)]
    sizes = np.zeros(n, dtype=np.int64)
    for ep in order:
        steps = np.arange(int(lengths[ep]))
        rng.shuffle(steps)
        for i in range(splits):
            part = steps[i::splits]
            j = int(np.argmin(sizes))
            shards[j].append(offsets[ep] + part)
            sizes[j] += len(part)
    return [np.concatenate(s) if s else np.zeros(0, np.int64) for s in shards]


def _schedule(n_shards: int, *, seed: int, epoch: int, num_shards_per_epoch: int) -> np.ndarray:
    rng = np.random.default_rng(seed + epoch)
    rng.choice(1, size=num_shards_per_epoch, p=[1.0])  # the dataset draw (single dataset), as the reference
    out, pool = [], []
    for _ in range(num_shards_per_epoch):
        if not pool:
            pool = list(range(n_shards))
            rng.shuffle(pool)
        out.append(pool.pop(0))
    return np.asarray(out, dtype=np.int64)


def gr00t_global_order(lengths: np.ndarray, *, steps: int, gpus: int = 8, workers: int = 4, per_gpu_batch: int = 80,
                       shard_size: int = 1024, sampling_rate: float = 0.1, num_shards_per_epoch: int = 100_000,
                       seed: int = 42) -> np.ndarray:
    """Flat sample ids in Isaac-GR00T's global order: ``steps`` global batches of ``gpus * per_gpu_batch``."""
    shards = gr00t_shards(np.asarray(lengths), shard_size=shard_size, sampling_rate=sampling_rate, seed=seed)
    sched = _schedule(len(shards), seed=seed, epoch=0, num_shards_per_epoch=num_shards_per_epoch)
    streams = gpus * workers
    need = -(-steps // workers) * per_gpu_batch  # samples per worker stream
    stream_data = {}
    for g in range(gpus):
        for w in range(workers):
            sid = g * workers + w
            rng = np.random.default_rng(seed)  # each worker's within-shard rng (seed + epoch 0)
            out, got, i = [], 0, sid
            while got < need:
                if i >= len(sched):
                    raise ValueError("schedule exhausted (raise num_shards_per_epoch)")
                s = shards[sched[i]]
                perm = np.arange(len(s))
                rng.shuffle(perm)
                out.append(s[perm])
                got += len(s)
                i += streams
            stream_data[(g, w)] = np.concatenate(out)
    order = np.empty((steps, gpus, per_gpu_batch), dtype=np.int64)
    for k in range(steps):
        c = (k // workers) * per_gpu_batch
        for g in range(gpus):
            order[k, g] = stream_data[(g, k % workers)][c:c + per_gpu_batch]
    return order.reshape(-1)


def rank_major(global_order: np.ndarray, *, steps: int, ranks: int, per_rank_batch: int) -> np.ndarray:
    """Global order (step-major) -> rank-major, for torchtitan's contiguous per-rank slices."""
    return global_order.reshape(steps, ranks, per_rank_batch).transpose(1, 0, 2).reshape(-1)
