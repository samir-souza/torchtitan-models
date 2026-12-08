"""SmolVLM2 single-sample processing with the Hugging Face ``SmolVLMProcessor`` (chat template, image tiling).

* image: resized (Lanczos, as the processor's ``resample``) to ``image_size`` x ``image_size`` (1024), so the
  processor's split is always 2 x 2 tiles of 512 px + the 512 px global view = 5 tiles x 64 tokens, all full
  (no padded tiles); pixels rescaled to [-1, 1] by the processor, then patchified here for the SigLIP
  ``Linear`` patch embedding (16 x 16 x 3, (py, px, c) order) -> ``[5 * 1024, 768]``;
* text: the model's chat template, ``<|im_start|>User:<image>{q}<end_of_utterance>\\nAssistant: {a}<end_of_utterance>\\n``
  per turn (the image in the first user turn), with as many of the row's question / answer turns as fit in
  ``seq_len + 1`` tokens;
* labels: next-token targets on the answers only (from after each ``Assistant:`` through its
  ``<end_of_utterance>``), ``-100`` elsewhere.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image

from torchtitan_models.models.common.siglip import patchify

IGNORE_INDEX = -100
END_OF_UTTERANCE = "<end_of_utterance>"


@dataclass
class ProcessorConfig:
    seq_len: int = 512
    image_size: int = 1024
    """Square resize before the processor's tiling: 1024 -> 2 x 2 + 1 tiles."""
    patch_size: int = 16
    max_turns: int | None = None


class SmolVLM2SampleProcessor:
    def __init__(self, cfg: ProcessorConfig, processor_dir: str):
        from transformers import AutoProcessor

        self.cfg = cfg
        self.hf = AutoProcessor.from_pretrained(processor_dir)
        self.tok = self.hf.tokenizer
        self.eou_id = self.tok.convert_tokens_to_ids(END_OF_UTTERANCE)
        self.assistant_ids = self.tok("Assistant:", add_special_tokens=False)["input_ids"]
        self.pad_id = self.tok.pad_token_id
        probe = Image.new("RGB", (cfg.image_size, cfg.image_size))
        ids, pixels = self.encode(probe, [("q", "a")])
        self.tiles = pixels.shape[0]
        self.image_extra_tokens = len(ids) - len(self.tok(self.hf.apply_chat_template(self.conversation([("q", "a")])))["input_ids"])

    @staticmethod
    def conversation(turns: list[tuple[str, str]], *, generation_prompt: bool = False) -> list[dict]:
        """Chat messages; with ``generation_prompt`` the last answer is left out (for generation)."""
        msgs = []
        for i, (q, a) in enumerate(turns):
            content = ([{"type": "image"}] if i == 0 else []) + [{"type": "text", "text": q}]
            msgs.append({"role": "user", "content": content})
            if not (generation_prompt and i == len(turns) - 1):
                msgs.append({"role": "assistant", "content": [{"type": "text", "text": a}]})
        return msgs

    def encode(self, image: Image.Image, turns: list[tuple[str, str]], *, generation_prompt: bool = False):
        """-> (token ids [L], pixel values [tiles, 3, 512, 512] float32)."""
        s = self.cfg.image_size
        image = image.convert("RGB").resize((s, s), Image.LANCZOS)
        text = self.hf.apply_chat_template(self.conversation(turns, generation_prompt=generation_prompt),
                                           add_generation_prompt=generation_prompt)
        out = self.hf(text=text, images=[[image]], size={"longest_edge": s}, return_tensors="np")
        return out["input_ids"][0].astype(np.int64), out["pixel_values"][0].astype(np.float32)

    def answer_mask(self, ids: np.ndarray) -> np.ndarray:
        """True on answer tokens: after each ``Assistant:`` through the next ``<end_of_utterance>``."""
        mask = np.zeros(len(ids), bool)
        a, n = self.assistant_ids, len(self.assistant_ids)
        inside = False
        for i in range(len(ids)):
            if inside:
                mask[i] = True
                inside = ids[i] != self.eou_id
            elif i >= n and list(ids[i - n:i]) == a:
                mask[i] = True
                inside = ids[i] != self.eou_id
        return mask

    def patches(self, pixels: np.ndarray) -> np.ndarray:
        return np.concatenate([patchify(t, self.cfg.patch_size) for t in pixels])

    def __call__(self, image: Image.Image, turns: list[tuple[str, str]]) -> dict:
        """One training sample: ids / labels of length ``<= seq_len`` (unshifted inputs, shifted targets)."""
        cfg = self.cfg
        turns = turns[: cfg.max_turns] if cfg.max_turns else turns
        k = 1
        for n in range(2, len(turns) + 1):  # as many turns as fit (text length + the fixed image expansion)
            text = self.hf.apply_chat_template(self.conversation(turns[:n]))
            if len(self.tok(text)["input_ids"]) + self.image_extra_tokens > cfg.seq_len + 1:
                break
            k = n
        ids, pixels = self.encode(image, turns[:k])
        ids = ids[: cfg.seq_len + 1]  # a single over-long turn: truncate its answer (images come first)
        mask = self.answer_mask(ids)
        labels = np.where(mask[1:], ids[1:], IGNORE_INDEX)
        return {"input_ids": ids[:-1], "labels": labels, "pixel_values": self.patches(pixels)}
