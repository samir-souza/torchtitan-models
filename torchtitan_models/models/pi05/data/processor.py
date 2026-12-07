"""π0.5 single-step sample processing: openpi's ``pi05_libero`` input pipeline.

Mirrors openpi (``training/config.py`` ``LeRobotLiberoDataConfig`` + ``ModelTransformFactory`` for PI05,
``models/model.py`` ``preprocess_observation``):

* cameras: agent view -> ``base_0_rgb``, wrist -> ``left_wrist_0_rgb``; openpi's third camera
  (``right_wrist_0_rgb``, zeros, mask False) is dropped: it is masked out of attention and does not
  advance positions, so leaving it out is exact (``model/model.py``);
* images: ``resize_with_pad`` to 224 (PIL bilinear, zero padding; openpi_client ``image_tools``),
  uint8 -> ``x / 255 * 2 - 1``; training augmentation with **augmax**, the library openpi trains with
  (per sample, one key for all cameras: non-wrist cameras ``RandomCrop(95%) -> Resize -> Rotate(+-5 deg)
  -> ColorJitter``, wrist ``ColorJitter``; augmax ``ColorJitter`` defaults: p = 0.5, hue 0.1);
* state / actions: quantile normalization ``(x - q01) / (q99 - q01 + 1e-6) * 2 - 1`` (no clipping),
  zero-padded to ``action_dim`` (32). π0.5 LIBERO does not feed the state to the model
  (``discrete_state_input=False``); it is produced for completeness only;
* prompt: PaliGemma SentencePiece: ``[BOS] + encode(text) + encode("\\n")`` with
  ``text = prompt.strip()`` and ``_`` / newlines replaced by spaces (``models/tokenizer.py``).

Patchification for SigLIP (``(py, px, c)``, ``models/common/siglip.patchify``) is done here.
"""

from __future__ import annotations

import json
import os
import threading
from dataclasses import dataclass

import numpy as np
from PIL import Image

from torchtitan_models.datasets.lerobot.embodiment import EmbodimentConfig
from torchtitan_models.models.common.siglip import patchify

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")


def resize_with_pad(image: np.ndarray, height: int, width: int) -> np.ndarray:
    """openpi_client ``image_tools.resize_with_pad`` for one uint8 HWC image (PIL bilinear, zero padding)."""
    h, w = image.shape[:2]
    if (h, w) == (height, width):
        return image
    ratio = max(w / width, h / height)
    rh, rw = int(h / ratio), int(w / ratio)
    resized = Image.fromarray(image).resize((rw, rh), resample=Image.BILINEAR)
    canvas = Image.new(resized.mode, (width, height), 0)
    canvas.paste(resized, (max(0, int((width - rw) / 2)), max(0, int((height - rh) / 2))))
    return np.asarray(canvas)


def load_norm_stats(path: str) -> dict[str, dict[str, np.ndarray]]:
    """openpi ``norm_stats.json`` -> {"state": {...}, "actions": {...}} of float32 arrays."""
    with open(path) as f:
        d = json.load(f)
    d = d.get("norm_stats", d)
    return {k: {s: np.asarray(v, np.float32) for s, v in st.items() if v is not None} for k, st in d.items()}


def quantile_normalize(x: np.ndarray, st: dict[str, np.ndarray]) -> np.ndarray:
    q01, q99 = st["q01"][..., : x.shape[-1]], st["q99"][..., : x.shape[-1]]
    return (x - q01) / (q99 - q01 + 1e-6) * 2.0 - 1.0


def quantile_unnormalize(y: np.ndarray, st: dict[str, np.ndarray]) -> np.ndarray:
    q01, q99 = st["q01"], st["q99"]
    d = q01.shape[-1]
    return (y[..., :d] + 1.0) / 2.0 * (q99 - q01 + 1e-6) + q01


class Augmenter:
    """openpi's training augmentation (``models/model.py`` ``preprocess_observation``), with augmax."""

    def __init__(self, size: int = 224):
        import augmax
        import jax

        self.jax = jax
        jitter = augmax.ColorJitter(brightness=0.3, contrast=0.4, saturation=0.5)
        crop = int(size * 0.95)
        self.base = jax.jit(augmax.Chain(augmax.RandomCrop(crop, crop), augmax.Resize(size, size),
                                         augmax.Rotate((-5, 5)), jitter))
        self.wrist = jax.jit(augmax.Chain(jitter))

    def __call__(self, images01: list[np.ndarray], wrist: list[bool], seed: int) -> list[np.ndarray]:
        """float32 [0, 1] HWC images of one sample -> augmented (one key for all cameras, as openpi)."""
        key = self.jax.random.key(seed)
        return [np.asarray((self.wrist if w else self.base)(key, im)) for im, w in zip(images01, wrist)]


@dataclass
class ProcessorConfig:
    image_size: int = 224
    action_dim: int = 32
    patch_size: int = 14
    augment: bool = True


class Pi05SampleProcessor:
    """One raw LeRobot step -> model-ready (unbatched) arrays."""

    def __init__(self, cfg: ProcessorConfig, embodiment: EmbodimentConfig, norm_stats: dict, tokenizer_path: str):
        import sentencepiece

        self.cfg = cfg
        self.emb = embodiment
        self.norm = norm_stats
        with open(tokenizer_path, "rb") as f:
            self.sp = sentencepiece.SentencePieceProcessor(model_proto=f.read())
        self.wrist = ["wrist" in v for v in embodiment.video_keys]
        self._local = threading.local()
        self.training = True

    def augmenter(self) -> Augmenter:
        aug = getattr(self._local, "aug", None)
        if aug is None:
            aug = self._local.aug = Augmenter(self.cfg.image_size)
        return aug

    def tokenize(self, prompt: str) -> np.ndarray:
        text = prompt.strip().replace("_", " ").replace("\n", " ")
        return np.asarray(self.sp.encode(text, add_bos=True) + self.sp.encode("\n"), np.int64)

    def images(self, frames: np.ndarray, rng: np.random.Generator | None) -> list[np.ndarray]:
        """uint8 [V, H, W, 3] -> list of float32 CHW images in [-1, 1] at ``image_size``."""
        s = self.cfg.image_size
        ims = [resize_with_pad(np.ascontiguousarray(f), s, s) for f in frames]
        if rng is None or not self.cfg.augment:
            out = [im.astype(np.float32) / 255.0 * 2.0 - 1.0 for im in ims]
        else:
            x01 = [(im.astype(np.float32) / 255.0 * 2.0 - 1.0) / 2.0 + 0.5 for im in ims]  # openpi: image / 2 + 0.5
            out = [a * 2.0 - 1.0 for a in self.augmenter()(x01, self.wrist, int(rng.integers(0, 2**31 - 1)))]
        return [np.ascontiguousarray(im.transpose(2, 0, 1)) for im in out]

    def decode_action(self, normalized: np.ndarray) -> np.ndarray:
        """[..., H, action_dim] model output -> raw actions [..., H, D_action] (first D_action dims)."""
        d = len(self.emb.action_indices())
        return quantile_unnormalize(np.asarray(normalized, np.float32), self.norm["actions"])[..., :d]

    def __call__(self, *, frames: np.ndarray, state: np.ndarray, action: np.ndarray | None, language: str,
                 rng: np.random.Generator | None) -> dict:
        cfg, emb = self.cfg, self.emb
        training = self.training and rng is not None
        st = quantile_normalize(np.asarray(state, np.float32)[emb.state_indices()], self.norm["state"])
        state_out = np.zeros(cfg.action_dim, np.float32)
        state_out[: st.shape[-1]] = st
        out = {"state": state_out}
        if action is not None:
            a = quantile_normalize(np.asarray(action, np.float32)[:, emb.action_indices()], self.norm["actions"])
            act = np.zeros((a.shape[0], cfg.action_dim), np.float32)
            act[:, : a.shape[1]] = a
            out["action"] = act
            out["action_mask"] = np.ones_like(act)  # openpi's loss covers every (step, dim), padded dims included
        ims = self.images(frames, rng if training else None)
        out["pixel_values"] = np.concatenate([patchify(im, cfg.patch_size) for im in ims])
        out["image_mask"] = np.ones(len(ims), bool)
        out["tokens"] = self.tokenize(language)
        return out
