"""Held-out evaluation of a SmolVLM2 checkpoint on the Cauldron validation split.

* ``loss``: answer-token cross entropy of the training-format samples (every turn that fits), the same
  quantity as the trainer's validation loss;
* ``accuracy``: exact match of the greedy answer to the first question of each row (lower-cased, surrounding
  whitespace and a final period stripped), per subset.

Works with the Hugging Face release and with this repo's HF exports (``checkpoint/step-N``).

    PYTHONPATH=. python -m torchtitan_models.models.smolvlm2.eval.vqa --ckpt assets/hf/SmolVLM2-256M-Video-Instruct \\
        [--weights outputs/<run>/checkpoint/step-600] [--device cpu|neuron] [--shard k/n] --out outputs/<eval>.json
    PYTHONPATH=. python -m torchtitan_models.models.smolvlm2.eval.vqa --merge <shard jsons> --out <eval>.json
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import defaultdict

import torch
import torch.nn.functional as F

from torchtitan_models.paths import ASSETS


def normalize(answer: str) -> str:
    return answer.strip().lower().rstrip(".").strip()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default=os.path.join(ASSETS, "hf", "SmolVLM2-256M-Video-Instruct"),
                   help="processor / tokenizer dir (and weights unless --weights)")
    p.add_argument("--weights", default="", help="weights dir (HF safetensors); default: --ckpt")
    p.add_argument("--data", default=os.path.join(ASSETS, "data", "the_cauldron"))
    p.add_argument("--subsets", default="cocoqa,tallyqa")
    p.add_argument("--val-rows", type=int, default=500, help="held-out rows per subset (as in training)")
    p.add_argument("--rows", type=int, default=-1, help="evaluate the first N validation rows (-1 = all)")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--max-new-tokens", type=int, default=16)
    p.add_argument("--device", default="cpu")
    p.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
    p.add_argument("--out", default="")
    p.add_argument("--shard", default="0/1", help="k/n: evaluate rows k, k + n, ... (merge with --merge)")
    p.add_argument("--merge", nargs="*", default=None, help="merge shard result files into --out")
    a = p.parse_args()
    if a.merge is not None:
        return merge(a.merge, a.out)

    from torchtitan_models.datasets.cauldron.source import CauldronSource
    from torchtitan_models.models.smolvlm2.components.data import collate_rows
    from torchtitan_models.models.smolvlm2.data.processor import IGNORE_INDEX, ProcessorConfig, SmolVLM2SampleProcessor
    from torchtitan_models.models.smolvlm2.model import build_model_config, load_pretrained

    dev, dtype, s = torch.device(a.device), getattr(torch, a.dtype), a.seq_len
    subsets = tuple(a.subsets.split(","))
    src = CauldronSource(CauldronSource.Config(root=a.data, subsets=subsets, split="val", val_rows=a.val_rows))
    proc = SmolVLM2SampleProcessor(ProcessorConfig(seq_len=s), a.ckpt)
    model = build_model_config("256m", seq_len=s, compile_mode="none").build()
    load_pretrained(model, a.weights or a.ckpt)
    model = model.to(device=dev, dtype=dtype).eval()

    k, num = (int(x) for x in a.shard.split("/"))
    total = len(src) if a.rows < 0 else min(a.rows, len(src))
    order = list(range(k, total, num))
    n = len(order)
    loss_sum, loss_tokens = 0.0, 0
    hits: dict[str, list[int]] = defaultdict(list)
    examples = []
    t0 = time.time()
    for start in range(0, n, a.batch):
        rows = [src[i] for i in order[start:start + a.batch]]
        pad = a.batch - len(rows)
        with torch.no_grad():
            train = [proc(r["image"], r["turns"]) for r in rows] + [proc(rows[0]["image"], rows[0]["turns"])] * pad
            b = collate_rows(train, s, proc.pad_id, dtype)
            logits = model(b["input"].to(dev), pixel_values=b["pixel_values"].to(dev)).float()
            lab = b["labels"].to(dev)
            lab[len(rows) * s:] = IGNORE_INDEX  # padding rows
            loss_sum += float(F.cross_entropy(logits, lab, ignore_index=IGNORE_INDEX, reduction="sum"))
            loss_tokens += int((lab != IGNORE_INDEX).sum())
            prompts = []
            for r in rows + rows[:1] * pad:
                ids, pixels = proc.encode(r["image"], r["turns"][:1], generation_prompt=True)
                prompts.append({"input_ids": ids, "labels": ids, "pixel_values": proc.patches(pixels)})
            g = collate_rows(prompts, s, proc.pad_id, dtype)
            lengths = torch.tensor([len(x["input_ids"]) for x in prompts])
            out = model.generate(g["input"].to(dev), lengths.to(dev), g["pixel_values"].to(dev),
                                 max_new_tokens=a.max_new_tokens, stop_token_id=proc.eou_id)
        for r, ids in zip(rows, out):
            pred, ref = proc.tok.decode(ids), r["turns"][0][1]
            hits[r["subset"]].append(int(normalize(pred) == normalize(ref)))
            if len(examples) < 20:
                examples.append({"question": r["turns"][0][0], "answer": ref, "prediction": pred})
        done = min(n, start + a.batch)
        print(f"{done}/{n} rows, loss {loss_sum / max(1, loss_tokens):.4f}, "
              f"acc {sum(map(sum, hits.values())) / done:.4f}, {time.time() - t0:.0f}s", flush=True)
    result = {
        "weights": a.weights or a.ckpt, "rows": n, "loss": loss_sum / loss_tokens, "loss_tokens": loss_tokens,
        "accuracy": sum(map(sum, hits.values())) / n,
        "accuracy_per_subset": {k: sum(v) / len(v) for k, v in hits.items()},
        "rows_per_subset": {k: len(v) for k, v in hits.items()}, "device": a.device, "dtype": a.dtype,
        "loss_sum": loss_sum, "hits": dict(hits), "examples": examples,
    }
    _write(result, a.out)


def _write(result: dict, out: str) -> None:
    print(json.dumps({k: v for k, v in result.items() if k not in ("examples", "hits")}, indent=1))
    if out:
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        with open(out, "w") as f:
            json.dump(result, f, indent=1)


def merge(files: list[str], out: str) -> None:
    parts = [json.load(open(f)) for f in files]
    hits: dict[str, list[int]] = defaultdict(list)
    for r in parts:
        for k, v in r["hits"].items():
            hits[k] += v
    n, tokens, loss_sum = sum(r["rows"] for r in parts), sum(r["loss_tokens"] for r in parts), sum(r["loss_sum"] for r in parts)
    _write({"weights": parts[0]["weights"], "rows": n, "loss": loss_sum / tokens, "loss_tokens": tokens,
            "accuracy": sum(map(sum, hits.values())) / n,
            "accuracy_per_subset": {k: sum(v) / len(v) for k, v in hits.items()},
            "rows_per_subset": {k: len(v) for k, v in hits.items()}, "device": parts[0]["device"],
            "dtype": parts[0]["dtype"], "loss_sum": loss_sum, "hits": dict(hits),
            "examples": [e for r in parts for e in r["examples"]][:20]}, out)


if __name__ == "__main__":
    main()
