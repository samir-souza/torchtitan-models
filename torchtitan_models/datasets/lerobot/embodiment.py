"""Embodiment / modality description (subset of GR00T's ``ModalityConfig``).

An embodiment says which LeRobot columns feed the model, how raw vectors are split
into named joint groups (``meta/modality.json``), the action horizon (``delta_indices``)
and which embodiment projector index of the pretrained action head to use.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field


@dataclass(kw_only=True, slots=True)
class Slice:
    start: int
    end: int


@dataclass(kw_only=True, slots=True)
class EmbodimentConfig:
    tag: str
    projector_index: int
    # model view name -> LeRobot video key
    video_keys: dict[str, str]
    state_column: str = "observation.state"
    action_column: str = "action"
    state_groups: dict[str, Slice] = field(default_factory=dict)
    action_groups: dict[str, Slice] = field(default_factory=dict)
    action_horizon: int = 16
    language_column: str = "task_index"

    @property
    def view_names(self) -> list[str]:
        return list(self.video_keys)

    def state_indices(self) -> list[int]:
        return [i for s in self.state_groups.values() for i in range(s.start, s.end)]

    def action_indices(self) -> list[int]:
        return [i for s in self.action_groups.values() for i in range(s.start, s.end)]


def _groups(d: dict) -> dict[str, Slice]:
    return {k: Slice(start=int(v["start"]), end=int(v["end"])) for k, v in d.items()}


def from_modality_json(
    path: str, *, tag: str, projector_index: int, action_horizon: int, views: list[str] | None = None
) -> EmbodimentConfig:
    with open(path) as f:
        m = json.load(f)
    video = {k: v.get("original_key", k) for k, v in m["video"].items()}
    if views is not None:
        video = {k: video[k] for k in views}
    return EmbodimentConfig(
        tag=tag,
        projector_index=projector_index,
        video_keys=video,
        state_groups=_groups(m["state"]),
        action_groups=_groups(m["action"]),
        action_horizon=action_horizon,
    )


# GR00T LIBERO setup (examples/LIBERO/modality.json). Embodiment tag: ``libero_sim`` (N1.7) or
# ``libero_panda`` (tag of other Isaac-GR00T releases); both use projector index 2.
LIBERO_TAGS = ("libero_sim", "libero_panda")
LIBERO_MODALITY = {
    "state": {
        "x": {"start": 0, "end": 1},
        "y": {"start": 1, "end": 2},
        "z": {"start": 2, "end": 3},
        "roll": {"start": 3, "end": 4},
        "pitch": {"start": 4, "end": 5},
        "yaw": {"start": 5, "end": 6},
        "gripper": {"start": 6, "end": 8},
    },
    "action": {
        "x": {"start": 0, "end": 1},
        "y": {"start": 1, "end": 2},
        "z": {"start": 2, "end": 3},
        "roll": {"start": 3, "end": 4},
        "pitch": {"start": 4, "end": 5},
        "yaw": {"start": 5, "end": 6},
        "gripper": {"start": 6, "end": 7},
    },
    "video": {
        "image": {"original_key": "observation.images.image"},
        "wrist_image": {"original_key": "observation.images.wrist_image"},
    },
}


def libero_embodiment(tag: str = "libero_sim") -> EmbodimentConfig:
    if tag not in LIBERO_TAGS:
        raise ValueError(f"LIBERO embodiment tag must be one of {LIBERO_TAGS}, got {tag!r}")
    m = LIBERO_MODALITY
    return EmbodimentConfig(
        tag=tag,
        projector_index=2,
        video_keys={k: v["original_key"] for k, v in m["video"].items()},
        state_groups=_groups(m["state"]),
        action_groups=_groups(m["action"]),
        action_horizon=16,
    )


def write_modality_json(cfg: EmbodimentConfig, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    out = {
        "state": {k: {"start": s.start, "end": s.end} for k, s in cfg.state_groups.items()},
        "action": {k: {"start": s.start, "end": s.end} for k, s in cfg.action_groups.items()},
        "video": {k: {"original_key": v} for k, v in cfg.video_keys.items()},
    }
    with open(path, "w") as f:
        json.dump(out, f, indent=2)


def build_embodiment(name: str, modality_json: str | None, action_horizon: int | None) -> EmbodimentConfig:
    if name in LIBERO_TAGS and modality_json is None:
        emb = libero_embodiment(name)
    elif modality_json is not None:
        raise_if = action_horizon is None
        if raise_if:
            raise ValueError("action_horizon is required with a custom modality_json")
        return from_modality_json(modality_json, tag=name, projector_index=10, action_horizon=action_horizon)
    else:
        raise ValueError(f"unknown embodiment {name!r}; pass modality_json")
    if action_horizon is not None:
        emb.action_horizon = action_horizon
    return emb
