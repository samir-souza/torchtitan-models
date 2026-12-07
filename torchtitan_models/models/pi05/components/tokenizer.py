"""Tokenizer component: the PaliGemma SentencePiece model (the data pipeline tokenizes with it too)."""

from __future__ import annotations

from dataclasses import dataclass

from torchtitan.components.tokenizer import BaseTokenizer


class Pi05Tokenizer(BaseTokenizer):
    @dataclass(kw_only=True, slots=True)
    class Config(BaseTokenizer.Config):
        path: str
        """``paligemma_tokenizer.model``."""

    def __init__(self, config: Config, *, tokenizer_path: str | None = None):
        del tokenizer_path
        super().__init__()
        import sentencepiece

        with open(config.path, "rb") as f:
            self.sp = sentencepiece.SentencePieceProcessor(model_proto=f.read())

    def encode(self, text: str, *args, **kwargs) -> list[int]:
        return self.sp.encode(text)

    def decode(self, ids: list[int], *args, **kwargs) -> str:
        return self.sp.decode(ids)

    def get_vocab_size(self) -> int:
        return self.sp.get_piece_size()
