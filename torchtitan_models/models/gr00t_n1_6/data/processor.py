"""GR00T N1.6 single-step sample processing.

Mirrors Isaac-GR00T n1d6 ``Gr00tN1d6Processor`` + the vendored ``Eagle3_VLProcessor``:

* state / action: min-max normalization to [-1, 1] with the dataset's **min / max**
  (``use_percentiles=False`` in the released processor config), clipping, zero padding
  (shared with N1.7: ``MinMaxNormalizer``). No processor-level state dropout (N1.6 drops state
  features in the model, with ``mask_token``);
* images: the N1.7 albumentations recipe (``SmallestMaxSize`` 256, 0.95 crop, ``ColorJitter``;
  identical ``image_augmentations.py``), then Eagle's ``fetch_image``: ``smart_resize`` to a
  multiple of 28 (256 -> 252) with PIL's default (bicubic) resampling, rescale 1/255 and
  normalize with mean = std = 0.5 (fused as ``(x - 127.5) / 127.5``, as the fast image processor);
* prompt: the Eagle chat template (``chat_template.json``) on ``[text, image, image]``, whose
  ``<image-i>`` placeholders become ``<image i><img><IMG_CONTEXT> x n</img>`` with
  ``n = h * w / 28^2`` (81), tokenized with the vendored Qwen3 tokenizer.

The vendored Eagle processor itself needs transformers 4.51 (it imports ``VideoInput`` from
``transformers.image_utils``); these steps are small and checked against it token-for-token and
pixel-for-pixel (``tests/test_reference_fixtures.py``).

Patchification for SigLIP2 (``convert_images_to_patches``: (py, px, c) order) happens here too, so
the device graph receives ``[V * P, 588]`` patches.
"""

from __future__ import annotations

import json
import math
import os
import re
import threading
from dataclasses import dataclass, field

import albumentations as A
import numpy as np
from PIL import Image

from torchtitan_models.datasets.lerobot.embodiment import EmbodimentConfig
from torchtitan_models.models.common.siglip import patchify  # noqa: F401  (re-exported)
from torchtitan_models.models.gr00t_n1_7.data.processor import (
    ImageAugConfig,
    MinMaxNormalizer,
    build_image_transforms,
    formalize_language,
)

IMAGE_FACTOR = 28  # Eagle: patch 14 x pixel-unshuffle 2
PIXELS_PER_TOKEN = 28 * 28
IMAGE_TOKEN = "<IMG_CONTEXT>"
IMAGE_START, IMAGE_END = "<img>", "</img>"
_PLACEHOLDER = re.compile(r"<(image|video)-(\d+)>")


def smart_resize(height: int, width: int, factor: int = IMAGE_FACTOR, min_pixels: int = 4 * 28 * 28,
                 max_pixels: int = 4096 * 28 * 28) -> tuple[int, int]:
    """Eagle ``smart_resize`` (``processing_eagle3_vl.py``) for still images."""
    def adjust(x: float, how) -> int:
        return int(how(x / factor) * factor)

    h, w = max(factor, adjust(height, round)), max(factor, adjust(width, round))
    if h * w > max_pixels:
        beta = math.sqrt(h * w / max_pixels)
        h, w = adjust(h / beta, math.floor), adjust(w / beta, math.floor)
    elif h * w < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h, w = adjust(height * beta, math.ceil), adjust(width * beta, math.ceil)
    return h, w


def eagle_pixels(image: np.ndarray) -> np.ndarray:
    """uint8 HWC -> float32 CHW in [-1, 1] at the Eagle resolution (``fetch_image`` + image processor)."""
    h, w = image.shape[:2]
    rh, rw = smart_resize(h, w)
    pil = Image.fromarray(np.ascontiguousarray(image)).convert("RGB")
    if (rh, rw) != (h, w):
        pil = pil.resize((rw, rh))  # PIL default resample (bicubic), as the reference
    x = np.asarray(pil, dtype=np.float32).transpose(2, 0, 1)
    return (x - np.float32(127.5)) / np.float32(127.5)


@dataclass
class ProcessorConfig:
    max_state_dim: int = 128
    max_action_dim: int = 128
    max_action_horizon: int = 50
    use_percentiles: bool = False
    clip_outliers: bool = True
    formalize_language: bool = True
    patch_size: int = 14
    image: ImageAugConfig = field(default_factory=ImageAugConfig)


def load_eagle_tokenizer(tokenizer_dir: str):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(tokenizer_dir)
    tok.padding_side = "left"
    with open(os.path.join(tokenizer_dir, "chat_template.json")) as f:
        template = json.load(f)["chat_template"]
    return tok, template


def select_statistics(statistics: dict, tag: str) -> dict:
    """``{tag: {state, action}}`` -> the embodiment's stats (a single-embodiment file is used as is)."""
    if tag in statistics:
        return statistics[tag]
    if "state" in statistics and "action" in statistics:
        return statistics
    if len(statistics) == 1:
        return next(iter(statistics.values()))
    raise KeyError(f"no statistics for embodiment {tag!r} (have {sorted(statistics)})")


class Gr00tN1d6SampleProcessor:
    """Turns one raw LeRobot step into model-ready (unbatched) arrays."""

    def __init__(self, cfg: ProcessorConfig, embodiment: EmbodimentConfig, statistics: dict, tokenizer_dir: str):
        self.cfg = cfg
        self.emb = embodiment
        stats = select_statistics(statistics, embodiment.tag)
        self.state_norm = MinMaxNormalizer.from_group_stats(
            stats["state"], list(embodiment.state_groups), cfg.use_percentiles, cfg.clip_outliers)
        self.action_norm = MinMaxNormalizer.from_group_stats(
            stats["action"], list(embodiment.action_groups), cfg.use_percentiles, cfg.clip_outliers)
        self.tok, self.chat_template = load_eagle_tokenizer(tokenizer_dir)
        self.image_token_id = self.tok.convert_tokens_to_ids(IMAGE_TOKEN)
        self.pad_id = self.tok.pad_token_id
        self._local = threading.local()  # per-thread albumentations pipelines (see N1.7)
        self.training = True

    @staticmethod
    def load_statistics(path: str) -> dict:
        with open(path) as f:
            return json.load(f)

    # ---- images ---------------------------------------------------------------------
    def transform_images(self, frames: np.ndarray, rng: np.random.Generator | None) -> list[np.ndarray]:
        """uint8 [V, H, W, 3] -> list of augmented uint8 HWC images (one replayed draw, as N1.7)."""
        h, w = frames.shape[1:3]
        cache = getattr(self._local, "transforms", None)
        if cache is None:
            cache = self._local.transforms = {}
        if (h, w) not in cache:
            cache[(h, w)] = build_image_transforms(self.cfg.image, h, w)
        train_tf, eval_tf = cache[(h, w)]
        if rng is None:
            return [eval_tf(image=np.ascontiguousarray(f))["image"] for f in frames]
        train_tf.set_random_seed(int(rng.integers(0, 2**31 - 1)))
        first = train_tf(image=np.ascontiguousarray(frames[0]))
        out = [first["image"]]
        for f in frames[1:]:
            out.append(A.ReplayCompose.replay(first["replay"], image=np.ascontiguousarray(f))["image"])
        return out

    # ---- prompt ---------------------------------------------------------------------
    def prompt_text(self, image_hw: list[tuple[int, int]], language: str) -> str:
        lang = formalize_language(language) if self.cfg.formalize_language else language
        conversation = [{"role": "user", "content": [{"type": "text", "text": lang},
                                                     *[{"type": "image"} for _ in image_hw]]}]
        text = self.tok.apply_chat_template(conversation, chat_template=self.chat_template, tokenize=False,
                                            add_generation_prompt=False)

        def repl(m: re.Match) -> str:
            if m.group(1) != "image":
                raise ValueError("videos are not supported")
            i = int(m.group(2))
            h, w = image_hw[i - 1]
            return f"<image {i}>{IMAGE_START}{IMAGE_TOKEN * (h * w // PIXELS_PER_TOKEN)}{IMAGE_END}"

        return _PLACEHOLDER.sub(repl, text)

    def prompt_length(self, language: str, num_views: int, h: int, w: int) -> int:
        hw = smart_resize(h, w)
        return len(self.tok(self.prompt_text([hw] * num_views, language))["input_ids"])

    # ---- inference --------------------------------------------------------------------
    def decode_action(self, normalized: np.ndarray) -> np.ndarray:
        """Model output [..., max_horizon, max_dim] -> raw actions [..., action_horizon, action_dim]."""
        horizon, dim = self.emb.action_horizon, len(self.emb.action_indices())
        return self.action_norm.inverse(np.asarray(normalized, np.float32)[..., :horizon, :dim])

    # ---- sample ---------------------------------------------------------------------
    def __call__(self, *, frames: np.ndarray, state: np.ndarray, action: np.ndarray | None, language: str,
                 rng: np.random.Generator | None) -> dict:
        """
        frames: uint8 [V, H, W, 3] (views in embodiment order, current timestep)
        state:  float [D_state_raw] raw state vector
        action: float [horizon, D_action_raw] raw action chunk, or None
        """
        cfg, emb = self.cfg, self.emb
        training = self.training and rng is not None
        s = self.state_norm(np.asarray(state, np.float32)[emb.state_indices()][None])  # [1, Ds]
        state_out = np.zeros((1, cfg.max_state_dim), np.float32)
        state_out[:, : s.shape[1]] = s
        out = {"state": state_out, "embodiment_id": emb.projector_index}
        if action is not None:
            a = self.action_norm(np.asarray(action, np.float32)[:, emb.action_indices()])
            hzn, dim = a.shape
            assert hzn <= cfg.max_action_horizon and dim <= cfg.max_action_dim
            act = np.zeros((cfg.max_action_horizon, cfg.max_action_dim), np.float32)
            mask = np.zeros_like(act)
            act[:hzn, :dim] = a
            mask[:hzn, :dim] = 1.0
            out["action"], out["action_mask"] = act, mask
        imgs = [eagle_pixels(im) for im in self.transform_images(frames, rng if training else None)]
        hw = [im.shape[1:] for im in imgs]
        if any(x != hw[0] for x in hw):
            raise ValueError("all views must share one image size")
        ids = self.tok(self.prompt_text(hw, language))["input_ids"]
        out.update(
            input_ids=np.asarray(ids, np.int64),
            pixel_values=np.concatenate([patchify(im, cfg.patch_size) for im in imgs]),
            image_hw=tuple(int(x) for x in hw[0]),
            num_images=len(imgs),
        )
        return out
