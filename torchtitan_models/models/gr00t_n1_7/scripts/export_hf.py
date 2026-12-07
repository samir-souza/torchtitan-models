"""Offline conversion of a torchtitan (DCP) GR00T checkpoint to the GR00T HF layout.

Final checkpoints are written in HF format by the trainer itself (``CheckpointManager``
``last_save_in_hf`` through ``Gr00tStateDictAdapter``). Use this script for intermediate DCP
checkpoints (``step-N`` folders):

    python -m torchtitan_models.models.gr00t_n1_7.scripts.export_hf --dcp outputs/run/checkpoint/step-300 \
        --base assets/hf/GR00T-N1.7-3B --out exports/run_step300 [--dtype bfloat16]

Tensors absent from the DCP checkpoint (e.g. ``backbone.model.lm_head.weight``) are copied from
``--base`` so the result loads with Isaac-GR00T's ``Gr00tN1d7.from_pretrained`` as well.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil

import torch


def load_dcp_model(path: str) -> dict[str, torch.Tensor]:
    """Model tensors (``backbone.*`` / ``action_head.*``) of a DCP checkpoint, single process."""
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.metadata import TensorStorageMetadata

    reader = dcp.FileSystemReader(path)
    md = reader.read_metadata()
    sd = {k: torch.empty(v.size, dtype=v.properties.dtype) for k, v in md.state_dict_metadata.items()
          if isinstance(v, TensorStorageMetadata) and k.split(".")[0] in ("backbone", "action_head")}
    dcp.load(sd, storage_reader=reader, no_dist=True)
    return sd


def main() -> None:
    from safetensors import safe_open
    from safetensors.torch import save_file

    from torchtitan_models.models.gr00t_n1_7.model import Gr00tStateDictAdapter, build_model_config

    p = argparse.ArgumentParser()
    p.add_argument("--dcp", required=True)
    p.add_argument("--base", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--flavor", default="gr00t-n1.7-3b")
    a = p.parse_args()
    dtype = getattr(torch, a.dtype)
    adapter = Gr00tStateDictAdapter(build_model_config(a.flavor), a.base)
    hf_new = adapter.to_hf(load_dcp_model(a.dcp))
    out: dict[str, torch.Tensor] = {}
    for path in adapter.hf_weight_files(a.base):
        with safe_open(path, framework="pt", device="cpu") as f:
            for key in f.keys():
                out[key] = (hf_new[key] if key in hf_new else f.get_tensor(key)).to(dtype).contiguous()
    os.makedirs(a.out, exist_ok=True)
    save_file(out, os.path.join(a.out, "model.safetensors"), metadata={"format": "pt"})
    for fname in os.listdir(a.base):
        if fname.endswith((".json", ".md")) and fname != "model.safetensors.index.json":
            shutil.copy(os.path.join(a.base, fname), os.path.join(a.out, fname))
    print(json.dumps({"tensors": len(out), "from_finetune": len(hf_new), "out": a.out}))


if __name__ == "__main__":
    main()
