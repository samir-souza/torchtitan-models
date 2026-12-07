"""Tokenizer component: the Qwen3-VL tokenizer, loaded from its own folder.

torchtitan builds ``Trainer.Config.tokenizer`` with ``tokenizer_path=hf_assets_path``. For GR00T
``hf_assets_path`` is the GR00T checkpoint (weights + ``model.safetensors.index.json`` for the
state-dict adapter), which has no tokenizer files, so the tokenizer path is configured here.
The data pipeline itself tokenizes through ``transformers.Qwen3VLProcessor``.
"""

from __future__ import annotations

from dataclasses import dataclass

from torchtitan.components.tokenizer import BaseTokenizer


class Gr00tTokenizer(BaseTokenizer):
    @dataclass(kw_only=True, slots=True)
    class Config(BaseTokenizer.Config):
        path: str

    def __init__(self, config: Config, *, tokenizer_path: str | None = None):
        del tokenizer_path
        super().__init__()
        from transformers import AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(config.path)

    def encode(self, text: str, *args, **kwargs) -> list[int]:
        return self.tok.encode(text, add_special_tokens=False)

    def decode(self, ids: list[int], *args, **kwargs) -> str:
        return self.tok.decode(ids)

    def get_vocab_size(self) -> int:
        return len(self.tok)
