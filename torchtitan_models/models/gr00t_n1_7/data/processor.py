"""GR00T N1.7 single-step sample processing.

Mirrors Isaac-GR00T's ``Gr00tN1d7Processor`` using the same libraries it uses:

* images: albumentations / OpenCV transforms with GR00T's recipe (``SmallestMaxSize``,
  fractional crop, ``SmallestMaxSize``, ``ColorJitter``), replayed on every view
  (``ReplayCompose``); eval uses a center crop;
* prompt + tokenization + image patchification: ``transformers.Qwen3VLProcessor``
  (Qwen3-VL chat template, ``<|image_pad|>`` expansion, Qwen2-VL patches);
* state / action: q01/q99 min-max normalization to [-1, 1] + clipping, zero padding to
  ``max_state_dim`` / ``max_action_dim`` / ``max_action_horizon`` (GR00T
  ``StateActionProcessor`` semantics).

Model-side inputs that depend only on token layout (M-RoPE position ids) are computed here
on the host so device graphs keep static shapes.
"""

from __future__ import annotations

import json
import re
import threading
from dataclasses import dataclass, field

import albumentations as A
import cv2
import numpy as np

from torchtitan_models.datasets.lerobot.embodiment import EmbodimentConfig


# --------------------------------------------------------------------------------------
# Statistics / normalization (GR00T StateActionProcessor semantics)
# --------------------------------------------------------------------------------------


def compute_statistics(values: np.ndarray) -> dict[str, list[float]]:
    v = np.asarray(values, dtype=np.float32)
    return {
        "mean": v.mean(0).tolist(),
        "std": v.std(0).tolist(),
        "min": v.min(0).tolist(),
        "max": v.max(0).tolist(),
        "q01": np.quantile(v, 0.01, axis=0).tolist(),
        "q99": np.quantile(v, 0.99, axis=0).tolist(),
    }


@dataclass
class MinMaxNormalizer:
    low: np.ndarray
    high: np.ndarray
    clip: bool = True

    @classmethod
    def from_group_stats(
        cls, stats: dict[str, dict], groups: list[str], use_percentiles: bool = True, clip: bool = True
    ) -> "MinMaxNormalizer":
        lo_key, hi_key = ("q01", "q99") if use_percentiles else ("min", "max")
        low = np.concatenate([np.asarray(stats[g][lo_key], np.float32) for g in groups])
        high = np.concatenate([np.asarray(stats[g][hi_key], np.float32) for g in groups])
        return cls(low=low, high=high, clip=clip)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        out = np.zeros_like(x, dtype=np.float32)
        ok = ~np.isclose(self.high, self.low)
        out[..., ok] = 2.0 * (x[..., ok] - self.low[ok]) / (self.high[ok] - self.low[ok]) - 1.0
        return np.clip(out, -1.0, 1.0) if self.clip else out

    def inverse(self, y: np.ndarray) -> np.ndarray:
        y = np.clip(y, -1.0, 1.0)
        return (y + 1.0) / 2.0 * (self.high - self.low) + self.low


# --------------------------------------------------------------------------------------
# Image transforms (albumentations, GR00T N1.7 recipe)
# --------------------------------------------------------------------------------------


@dataclass
class ImageAugConfig:
    target_size: int = 256  # shortest_image_edge
    crop_fraction: float = 0.95
    color_jitter: dict[str, float] | None = field(
        default_factory=lambda: {"brightness": 0.3, "contrast": 0.4, "saturation": 0.5, "hue": 0.08}
    )


def build_image_transforms(cfg: ImageAugConfig, height: int, width: int) -> tuple[A.ReplayCompose, A.Compose]:
    """GR00T ``build_image_transformations_albumentations`` for ``height x width`` inputs.

    GR00T's ``FractionalRandomCrop`` / ``FractionalCenterCrop`` crop ``int(side * fraction)``
    pixels of the image *after* the first resize; with a known input size this is exactly
    ``RandomCrop`` / ``CenterCrop`` of that size.
    """
    s = cfg.target_size
    rh, rw = (s, round(width * s / height)) if height <= width else (round(height * s / width), s)
    ch, cw = max(1, int(rh * cfg.crop_fraction)), max(1, int(rw * cfg.crop_fraction))
    train = [
        A.SmallestMaxSize(max_size=s, interpolation=cv2.INTER_AREA),
        A.RandomCrop(height=ch, width=cw),
        A.SmallestMaxSize(max_size=s, interpolation=cv2.INTER_AREA),
    ]
    if cfg.color_jitter:
        cj = cfg.color_jitter
        train.append(
            A.ColorJitter(
                brightness=cj.get("brightness", 0.0),
                contrast=cj.get("contrast", 0.0),
                saturation=cj.get("saturation", 0.0),
                hue=cj.get("hue", 0.0),
                p=1.0,
            )
        )
    evaluation = A.Compose(
        [
            A.SmallestMaxSize(max_size=s, interpolation=cv2.INTER_AREA),
            A.CenterCrop(height=ch, width=cw),
            A.SmallestMaxSize(max_size=s, interpolation=cv2.INTER_AREA),
        ]
    )
    return A.ReplayCompose(train, p=1.0), evaluation


def formalize_language(text: str) -> str:
    return re.sub(r"[^\w\s]", "", text.lower())


# --------------------------------------------------------------------------------------
# M-RoPE positions (host side; mirrors Qwen3VLModel.get_rope_index for images)
# --------------------------------------------------------------------------------------


def mrope_positions(
    input_ids: np.ndarray, grids: list[tuple[int, int, int]], image_token_id: int, merge: int
) -> np.ndarray:
    """Qwen3-VL ``get_rope_index`` for one *unpadded* sequence (images only) -> [3, S]."""
    ids = list(map(int, input_ids))
    out: list[np.ndarray] = []
    st = 0
    nxt = 0
    for t, h, w in grids:
        ed = ids.index(image_token_id, st)
        lt, lh, lw = t, h // merge, w // merge
        text_len = ed - st
        out.append(np.broadcast_to(np.arange(text_len) + nxt, (3, text_len)))
        base = nxt + text_len
        ti = np.repeat(np.arange(lt), lh * lw)
        hi = np.tile(np.repeat(np.arange(lh), lw), lt)
        wi = np.tile(np.arange(lw), lt * lh)
        block = np.stack([ti, hi, wi]) + base
        out.append(block)
        nxt = int(block.max()) + 1
        st = ed + lt * lh * lw
    if st < len(ids):
        n = len(ids) - st
        out.append(np.broadcast_to(np.arange(n) + nxt, (3, n)))
    return np.concatenate(out, axis=1).astype(np.int64)


# --------------------------------------------------------------------------------------
# Full sample processor
# --------------------------------------------------------------------------------------


@dataclass
class ProcessorConfig:
    max_state_dim: int = 132
    max_action_dim: int = 132
    max_action_horizon: int = 40
    use_percentiles: bool = True
    clip_outliers: bool = True
    formalize_language: bool = True
    state_dropout_prob: float = 0.2
    image: ImageAugConfig = field(default_factory=ImageAugConfig)


def load_qwen_processor(tokenizer_dir: str):
    from transformers import AutoProcessor

    proc = AutoProcessor.from_pretrained(tokenizer_dir)
    proc.tokenizer.padding_side = "left"
    return proc


class Gr00tSampleProcessor:
    """Turns one raw LeRobot step into model-ready (unbatched) arrays."""

    def __init__(
        self,
        cfg: ProcessorConfig,
        embodiment: EmbodimentConfig,
        statistics: dict,
        tokenizer_dir: str,
        image_token_id: int = 151655,
        spatial_merge_size: int = 2,
    ):
        self.cfg = cfg
        self.emb = embodiment
        self.image_token_id = image_token_id
        self.spatial_merge_size = spatial_merge_size
        stats = statistics[embodiment.tag] if embodiment.tag in statistics else statistics
        self.state_norm = MinMaxNormalizer.from_group_stats(
            stats["state"], list(embodiment.state_groups), cfg.use_percentiles, cfg.clip_outliers
        )
        self.action_norm = MinMaxNormalizer.from_group_stats(
            stats["action"], list(embodiment.action_groups), cfg.use_percentiles, cfg.clip_outliers
        )
        self.qwen = load_qwen_processor(tokenizer_dir)
        self.pad_id = self.qwen.tokenizer.convert_tokens_to_ids("<|endoftext|>")
        assert self.qwen.tokenizer.convert_tokens_to_ids("<|image_pad|>") == image_token_id
        # albumentations pipelines carry their own RNG; keep one per thread (grain processes
        # samples on several threads) and seed it per sample -> deterministic and thread-safe.
        self._local = threading.local()
        self.training = True

    @staticmethod
    def load_statistics(path: str) -> dict:
        with open(path) as f:
            return json.load(f)

    # ---- images ---------------------------------------------------------------------
    def transform_images(self, frames: np.ndarray, rng: np.random.Generator | None) -> list[np.ndarray]:
        """uint8 [V, H, W, 3] -> list of transformed uint8 HWC images (one replayed draw)."""
        h, w = frames.shape[1:3]
        cache = getattr(self._local, "transforms", None)
        if cache is None:
            cache = self._local.transforms = {}
        if (h, w) not in cache:
            cache[(h, w)] = build_image_transforms(self.cfg.image, h, w)
        train_tf, eval_tf = cache[(h, w)]
        if rng is None:
            return [eval_tf(image=np.ascontiguousarray(f))["image"] for f in frames]
        train_tf.set_random_seed(int(rng.integers(0, 2**31 - 1)))  # per-sample, from Grain's RNG
        first = train_tf(image=np.ascontiguousarray(frames[0]))
        out = [first["image"]]
        for f in frames[1:]:
            out.append(A.ReplayCompose.replay(first["replay"], image=np.ascontiguousarray(f))["image"])
        return out

    # ---- prompt ---------------------------------------------------------------------
    def _language(self, language: str) -> str:
        return formalize_language(language) if self.cfg.formalize_language else language

    def chat_text(self, num_images: int, language: str) -> str:
        conversation = [
            {
                "role": "user",
                "content": [*[{"type": "image"} for _ in range(num_images)],
                            {"type": "text", "text": self._language(language)}],
            }
        ]
        return self.qwen.apply_chat_template(conversation, tokenize=False, add_generation_prompt=False)

    def prompt_length(self, language: str, num_views: int, h: int, w: int) -> int:
        dummy = [np.zeros((h, w, 3), np.uint8)] * num_views
        imgs = self.transform_images(np.stack(dummy), None)
        enc = self.qwen(text=[self.chat_text(num_views, language)], images=imgs, return_tensors="pt")
        return int(enc["input_ids"].shape[1])

    # ---- inference --------------------------------------------------------------------
    def decode_action(self, normalized: np.ndarray) -> np.ndarray:
        """Model output -> raw robot actions (GR00T ``decode_action`` for absolute actions).

        normalized: [..., max_action_horizon, max_action_dim] (normalized, padded)
        returns:    [..., action_horizon, action_dim] in the dataset's action space, columns ordered
                    as the embodiment's action groups (e.g. LIBERO: x, y, z, roll, pitch, yaw, gripper).
        """
        horizon, dim = self.emb.action_horizon, len(self.emb.action_indices())
        return self.action_norm.inverse(np.asarray(normalized, np.float32)[..., :horizon, :dim])

    # ---- sample ---------------------------------------------------------------------
    def __call__(
        self,
        *,
        frames: np.ndarray,
        state: np.ndarray,
        action: np.ndarray | None,
        language: str,
        rng: np.random.Generator | None,
    ) -> dict:
        """
        frames: uint8 [V, H, W, 3] (views in embodiment order, current timestep)
        state:  float [D_state_raw] raw state vector (full column)
        action: float [horizon, D_action_raw] raw action chunk (full column) or None
        """
        cfg, emb = self.cfg, self.emb
        training = self.training and rng is not None
        # ---- state
        s = self.state_norm(np.asarray(state, np.float32)[emb.state_indices()][None])  # [1, Ds]
        if training and cfg.state_dropout_prob > 0 and rng.random() < cfg.state_dropout_prob:
            s = np.zeros_like(s)
        state_out = np.zeros((1, cfg.max_state_dim), np.float32)
        state_out[:, : s.shape[1]] = s
        out = {"state": state_out, "embodiment_id": emb.projector_index}
        # ---- action
        if action is not None:
            a = self.action_norm(np.asarray(action, np.float32)[:, emb.action_indices()])
            hzn, dim = a.shape
            assert hzn <= cfg.max_action_horizon and dim <= cfg.max_action_dim
            act = np.zeros((cfg.max_action_horizon, cfg.max_action_dim), np.float32)
            mask = np.zeros_like(act)
            act[:hzn, :dim] = a
            mask[:hzn, :dim] = 1.0
            out["action"], out["action_mask"] = act, mask
        # ---- images + prompt via the HF Qwen3-VL processor
        imgs = self.transform_images(frames, rng if training else None)
        enc = self.qwen(text=[self.chat_text(len(imgs), language)], images=imgs, return_tensors="pt")
        grid = enc["image_grid_thw"].numpy()
        assert (grid[:, 0] == 1).all() and (grid == grid[0]).all(), "all views must share one patch grid"
        gh, gw = int(grid[0, 1]), int(grid[0, 2])
        ids = enc["input_ids"][0].numpy().astype(np.int64)
        pos = mrope_positions(ids, [(1, gh, gw)] * len(imgs), self.image_token_id, self.spatial_merge_size)
        out.update(
            input_ids=ids,
            position_ids=pos,
            pixel_values=enc["pixel_values"].float().numpy(),
            grid_hw=(gh, gw),
            num_images=len(imgs),
        )
        return out
