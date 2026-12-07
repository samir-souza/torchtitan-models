"""Random-access LeRobot v2.x dataset for single-step GR00T training samples.

* Low-dim data (state / action / task index) is read from the per-episode parquet files
  and kept in memory.
* Video frames are decoded once with PyAV into ``<cache_dir>/<video_key>/episode_XXXXXX.npy``
  (uint8 [T, H, W, 3]) and then memory-mapped. ``scripts/prepare_libero.py`` pre-builds the
  cache; missing episodes are decoded lazily (atomic write, safe across ranks).
* Step sampling follows GR00T's ``ShardedSingleStepDataset``: steps
  ``0 .. len - action_horizon`` of every episode (no index padding).
"""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass

import numpy as np

from torchtitan_models.datasets.lerobot.embodiment import EmbodimentConfig
from torchtitan_models.datasets.lerobot.video import decode_video


def read_jsonl(path: str) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


@dataclass
class EpisodeData:
    index: int
    length: int
    state: np.ndarray  # [T, Ds_raw]
    action: np.ndarray  # [T, Da_raw]
    task_index: np.ndarray  # [T]


class LeRobotDataset:
    def __init__(
        self,
        root: str,
        embodiment: EmbodimentConfig,
        cache_dir: str | None = None,
        episodes: list[int] | None = None,
        max_episodes: int | None = None,
        repeat_factor: int = 1,
        pad_action_chunks: bool = False,
    ):
        """
        Args:
            root: LeRobot dataset folder (``meta/``, ``data/``, ``videos/``).
            embodiment: modality description (which columns / views / horizon).
            cache_dir: decoded-frame cache (default ``<root>/.frame_cache``).
            episodes: explicit episode indices to use; else the first ``max_episodes``.
            repeat_factor: virtual repetitions of the step index. Torchtitan's grain
                pipeline derives per-sample RNG from the index, so repeating the index
                (instead of re-iterating epochs) gives fresh augmentations per pass.
            pad_action_chunks: sample every step of an episode and complete action chunks
                that run past its end with the last action (LeRobot ``delta_timestamps``
                clamping, used by openpi). Default: only steps with a full chunk (GR00T).
        """
        import pandas as pd

        self.root = root
        self.emb = embodiment
        self.cache_dir = cache_dir or os.path.join(root, ".frame_cache")
        self.info = json.load(open(os.path.join(root, "meta", "info.json")))
        self.tasks = {t["task_index"]: t["task"] for t in read_jsonl(os.path.join(root, "meta", "tasks.jsonl"))}
        meta_eps = read_jsonl(os.path.join(root, "meta", "episodes.jsonl"))
        if episodes is None:
            episodes = [e["episode_index"] for e in meta_eps]
            if max_episodes is not None:
                episodes = episodes[:max_episodes]
        self.episode_ids = list(episodes)
        chunks = int(self.info.get("chunks_size", 1000))
        self._data_path = self.info["data_path"]
        self._video_path = self.info["video_path"]
        self.episodes: list[EpisodeData] = []
        for ep in self.episode_ids:
            path = os.path.join(root, self._data_path.format(episode_chunk=ep // chunks, episode_index=ep))
            df = pd.read_parquet(path, columns=[embodiment.state_column, embodiment.action_column, embodiment.language_column])
            self.episodes.append(
                EpisodeData(
                    index=ep,
                    length=len(df),
                    state=np.stack(df[embodiment.state_column].to_numpy()).astype(np.float32),
                    action=np.stack(df[embodiment.action_column].to_numpy()).astype(np.float32),
                    task_index=df[embodiment.language_column].to_numpy().astype(np.int64),
                )
            )
        self._chunks = chunks
        horizon = embodiment.action_horizon
        self.pad_action_chunks = pad_action_chunks
        last = (lambda e: e.length) if pad_action_chunks else (lambda e: max(0, e.length - horizon + 1))
        steps = [(i, t) for i, e in enumerate(self.episodes) for t in range(last(e))]
        self.steps = np.asarray(steps, dtype=np.int64).reshape(-1, 2)
        self.repeat_factor = max(1, int(repeat_factor))
        self._frames: dict[tuple[str, int], np.ndarray] = {}

    # ---- frames ---------------------------------------------------------------------
    def frame_cache_path(self, video_key: str, ep: int) -> str:
        return os.path.join(self.cache_dir, video_key, f"episode_{ep:06d}.npy")

    def video_path(self, video_key: str, ep: int) -> str:
        return os.path.join(
            self.root, self._video_path.format(episode_chunk=ep // self._chunks, video_key=video_key, episode_index=ep)
        )

    def ensure_decoded(self, video_key: str, ep: int) -> str:
        path = self.frame_cache_path(video_key, ep)
        if not os.path.exists(path):
            os.makedirs(os.path.dirname(path), exist_ok=True)
            frames = decode_video(self.video_path(video_key, ep))
            fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), suffix=".npy.tmp")
            with os.fdopen(fd, "wb") as f:
                np.save(f, frames)
            os.replace(tmp, path)
        return path

    def frames(self, video_key: str, ep: int) -> np.ndarray:
        key = (video_key, ep)
        if key not in self._frames:
            self._frames[key] = np.load(self.ensure_decoded(video_key, ep), mmap_mode="r")
        return self._frames[key]

    # ---- random access --------------------------------------------------------------
    @property
    def num_steps(self) -> int:
        return len(self.steps)

    def __len__(self) -> int:
        return len(self.steps) * self.repeat_factor

    def __getitem__(self, index: int) -> dict:
        i, t = self.steps[int(index) % len(self.steps)]
        e = self.episodes[int(i)]
        t = int(t)
        frames = []
        for vk in self.emb.video_keys.values():
            f = self.frames(vk, e.index)
            frames.append(np.asarray(f[min(t, len(f) - 1)]))
        h = self.emb.action_horizon
        return {
            "frames": np.stack(frames),
            "state": e.state[t],
            "action": e.action[np.minimum(np.arange(t, t + h), e.length - 1)] if self.pad_action_chunks else e.action[t : t + h],
            "language": self.tasks[int(e.task_index[t])],
            "episode_index": e.index,
            "step_index": t,
        }

    # ---- statistics -----------------------------------------------------------------
    def compute_statistics(self) -> dict:
        """GR00T-format statistics ``{tag: {state: {group: stats}, action: {...}}}``."""
        from torchtitan_models.models.gr00t_n1_7.data.processor import compute_statistics

        state = np.concatenate([e.state for e in self.episodes])
        action = np.concatenate([e.action for e in self.episodes])
        out = {"state": {}, "action": {}}
        for g, s in self.emb.state_groups.items():
            out["state"][g] = compute_statistics(state[:, s.start : s.end])
        for g, s in self.emb.action_groups.items():
            out["action"][g] = compute_statistics(action[:, s.start : s.end])
        return {self.emb.tag: out}
