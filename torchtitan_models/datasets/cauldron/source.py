"""torchtitan map-style source over local subsets of The Cauldron, with a fixed held-out split.

Every Cauldron subset has one ``train`` split; rows are ``{"images": [PIL], "texts": [{"user", "assistant",
"source"}, ...]}`` (one image and several question / answer turns about it). The source reads the
downloaded parquet shards through Hugging Face ``datasets`` (converted once to a memory-mapped Arrow
cache next to them) and holds out ``val_rows`` random rows per subset (``seed``) as the validation split.

    python -m torchtitan_models.datasets.cauldron.source --root assets/data/the_cauldron   # download + convert
"""

from __future__ import annotations

import argparse
import glob
import os
from dataclasses import dataclass

import numpy as np

from torchtitan.config import Configurable

SUBSETS = ("cocoqa", "tallyqa")


def load_subset(root: str, subset: str):
    """The subset's parquet shards as a memory-mapped ``datasets.Dataset`` (Arrow cache in ``<root>/.arrow``)."""
    import datasets

    files = sorted(glob.glob(os.path.join(root, subset, "*.parquet")))
    if not files:
        raise FileNotFoundError(f"no parquet shards in {os.path.join(root, subset)} (run this module to download)")
    return datasets.load_dataset("parquet", data_files=files, split="train", cache_dir=os.path.join(root, ".arrow"))


def split_rows(n: int, val_rows: int, seed: int, split: str) -> np.ndarray:
    perm = np.random.default_rng(seed).permutation(n)
    if split == "val":
        return np.sort(perm[:val_rows])
    if split == "train":
        return np.sort(perm[val_rows:])
    raise ValueError(f"split must be 'train' or 'val', got {split!r}")


class CauldronSource(Configurable):
    """Raw rows ``{"image": PIL.Image, "turns": [(question, answer), ...], "subset": str}``."""

    @dataclass(kw_only=True, slots=True)
    class Config(Configurable.Config):
        root: str
        subsets: tuple[str, ...] = SUBSETS
        split: str = "train"
        val_rows: int = 500
        """Rows per subset held out for validation."""
        seed: int = 0
        max_rows: int | None = None
        """Truncate the split (smoke tests)."""

    def __init__(self, config: Config):
        self.cfg = config
        self.subsets = [load_subset(config.root, s) for s in config.subsets]
        index = [np.stack([np.full(len(r), i), r], 1)
                 for i, ds in enumerate(self.subsets)
                 for r in [split_rows(len(ds), config.val_rows, config.seed, config.split)]]
        self.index = np.concatenate(index)
        if config.max_rows is not None:
            self.index = self.index[: config.max_rows]

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, i: int) -> dict:
        s, r = (int(x) for x in self.index[i])
        row = self.subsets[s][r]
        return {"image": row["images"][0], "turns": [(t["user"], t["assistant"]) for t in row["texts"]],
                "subset": self.cfg.subsets[s]}


def main() -> None:
    p = argparse.ArgumentParser(description="Download Cauldron subsets and build the Arrow cache")
    p.add_argument("--root", required=True)
    p.add_argument("--subsets", nargs="+", default=list(SUBSETS))
    a = p.parse_args()
    from huggingface_hub import snapshot_download

    snapshot_download("HuggingFaceM4/the_cauldron", repo_type="dataset", local_dir=a.root,
                      allow_patterns=[f"{s}/*.parquet" for s in a.subsets])
    for s in a.subsets:
        print(s, len(load_subset(a.root, s)), "rows")


if __name__ == "__main__":
    main()
