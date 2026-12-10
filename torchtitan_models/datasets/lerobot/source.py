"""torchtitan map-style source of raw single-step LeRobot samples (``SingleDatasetConfig.source``)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from torchtitan.config import Configurable

from torchtitan_models.datasets.lerobot.dataset import LeRobotDataset
from torchtitan_models.datasets.lerobot.embodiment import build_embodiment


class LeRobotSource(Configurable):
    """Map-style source of raw single-step LeRobot samples."""

    @dataclass(kw_only=True, slots=True)
    class Config(Configurable.Config):
        root: str
        embodiment: str = "libero_sim"
        modality_json: str | None = None
        action_horizon: int | None = None
        cache_dir: str | None = None
        max_episodes: int | None = None
        episodes: tuple[int, ...] | None = None
        repeat_factor: int = 1000
        pad_action_chunks: bool = False
        """Also sample the last steps of episodes, repeating the final action (openpi / LeRobot)."""
        sampler: str = "uniform"
        """``uniform`` (the loader shuffles) | ``gr00t_shards``: Isaac-GR00T n1d6's sharded order
        (``gr00t_shards.py``); use with ``GrainDataLoader.Config(shuffle=False)`` and the layout below."""
        shard_layout: tuple[int, int, int] | None = None
        """``gr00t_shards``: (steps, dp ranks, per-rank micro-batch); dp ranks x micro-batch = the reference's
        global batch (8 GPUs x 80)."""
        shard_seed: int = 42

    def __init__(self, config: Config):
        emb = build_embodiment(config.embodiment, config.modality_json, config.action_horizon)
        self.ds = LeRobotDataset(
            config.root,
            emb,
            cache_dir=config.cache_dir,
            episodes=list(config.episodes) if config.episodes is not None else None,
            max_episodes=config.max_episodes,
            repeat_factor=config.repeat_factor,
            pad_action_chunks=config.pad_action_chunks,
        )
        self.index = None
        if config.sampler == "gr00t_shards":
            from torchtitan_models.datasets.lerobot.gr00t_shards import gr00t_global_order, rank_major

            if config.shard_layout is None or config.pad_action_chunks:
                raise ValueError("gr00t_shards needs shard_layout and pad_action_chunks=False (valid steps only)")
            steps, ranks, b = config.shard_layout
            lengths = np.bincount(self.ds.steps[:, 0], minlength=len(self.ds.episodes))
            order = gr00t_global_order(lengths, steps=steps, per_gpu_batch=ranks * b // 8, seed=config.shard_seed)
            self.index = rank_major(order, steps=steps, ranks=ranks, per_rank_batch=b)
        elif config.sampler != "uniform":
            raise ValueError(f"unknown sampler {config.sampler!r}")

    def __len__(self) -> int:
        return len(self.ds) if self.index is None else len(self.index)

    def __getitem__(self, index: int) -> dict:
        return self.ds[index if self.index is None else int(self.index[index])]
