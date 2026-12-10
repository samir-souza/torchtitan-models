"""Isaac-GR00T n1d6's own shard construction / schedule / per-worker split on given episode lengths (reference venv).

Runs ``ShardedSingleStepDataset.shard_dataset``, ``ShardedMixtureDataset.generate_shard_sampling_schedule`` and
``filter_shard_sample_schedule`` unchanged, on stub objects holding only the attributes they read.

    <ref venv>/bin/python shard_reference.py --lengths lengths.npy --out ref.npz [--gpus 8 --workers 4]
"""

import argparse
import sys
from types import SimpleNamespace

import numpy as np


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--isaac", required=True, help="Isaac-GR00T n1d6 checkout")
    p.add_argument("--lengths", required=True, help=".npy of raw episode lengths")
    p.add_argument("--out", required=True)
    p.add_argument("--horizon", type=int, default=16)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--gpus", type=int, default=8)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--num-shards-per-epoch", type=int, default=100_000)
    a = p.parse_args()
    sys.path.insert(0, a.isaac)
    from gr00t.data.dataset.sharded_mixture_dataset import ShardedMixtureDataset
    from gr00t.data.dataset.sharded_single_step_dataset import ShardedSingleStepDataset

    raw = np.load(a.lengths)
    ds = SimpleNamespace(rng=np.random.default_rng(a.seed), episode_sampling_rate=0.1, shard_size=1024,
                         action_horizon=a.horizon, dataset_path="stub",
                         episode_loader=SimpleNamespace(episode_lengths=list(raw), get_episode_length=lambda i: int(raw[i])))
    ds.get_effective_episode_length = lambda i: ShardedSingleStepDataset.get_effective_episode_length(ds, i)
    ShardedSingleStepDataset.shard_dataset(ds)

    class _Dataset(SimpleNamespace):  # what the mixture reads: len() and get_shard_length()
        def __len__(self):
            return len(ds.shard_lengths)

    one = _Dataset(get_shard_length=lambda i: int(ds.shard_lengths[i]))
    mix = SimpleNamespace(training=True, seed=a.seed, epoch=0, datasets=[one], weights=[1.0],
                          num_shards_per_epoch=a.num_shards_per_epoch)
    schedule = ShardedMixtureDataset.generate_shard_sampling_schedule(mix)
    mix.shard_sampling_schedule = schedule
    out = {"shard_lengths": np.asarray(ds.shard_lengths), "schedule": np.asarray([s for _, s in schedule])}
    out["assignment"] = np.asarray([[i, ep, len(steps)] for i, shard in enumerate(ds.sharded_episodes)
                                    for ep, steps in shard])
    out["steps"] = np.concatenate([steps for shard in ds.sharded_episodes for _, steps in shard])
    import gr00t.data.dataset.sharded_mixture_dataset as smd

    # filter_shard_sample_schedule reads the DataLoader worker id via get_worker_info(): set it per worker
    for g in range(a.gpus):
        for w in range(a.workers):
            m = SimpleNamespace(**vars(mix), rank=g, world_size=a.gpus, worker_id=None, num_workers=None)
            smd.get_worker_info = lambda w=w: SimpleNamespace(id=w, num_workers=a.workers)
            out[f"worker_{g}_{w}"] = np.asarray([s for _, s in ShardedMixtureDataset.filter_shard_sample_schedule(m)])
    np.savez(a.out, **out)
    print(f"{len(ds.shard_lengths)} shards, schedule {len(schedule)}")


if __name__ == "__main__":
    main()
