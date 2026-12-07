"""torchtitan map-style source of raw single-step LeRobot samples (``SingleDatasetConfig.source``)."""

from __future__ import annotations

from dataclasses import dataclass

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

    def __len__(self) -> int:
        return len(self.ds)

    def __getitem__(self, index: int) -> dict:
        return self.ds[index]
