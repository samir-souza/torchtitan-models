"""Run Isaac-GR00T n1d6 *reference* blocks on given inputs (forward + backward), for the block battery.

Runs in the reference venv (transformers 4.51; see ``setup_reference_env.sh``). Generic: the input file
maps block name -> ``{"path": submodule of Gr00tN1d6, "args", "kwargs", "select", "grad_out"}``; the
battery (``tests/block_battery.py``) builds it from the inputs our blocks receive, translated to the
reference's calling convention. For each block: call the submodule (fp32, eval), pick the output
(``select``), backpropagate ``grad_out``, save output, input gradients (floating tensors in args /
kwargs, flattening order) and parameter gradients. CPU stand-ins for flash-attention as in
``make_fixtures.py``.

    assets/ref/venv-gr00t-n1d6/bin/python block_reference.py --src ... --ckpt ... --inputs ref_inputs.pt --out ref_outputs.pt
"""

from __future__ import annotations

import argparse
import os
import sys

import torch
from torch.utils._pytree import tree_flatten, tree_unflatten

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_fixtures import packed_attention  # noqa: E402


def select(out, how: str) -> torch.Tensor:
    if how == "tensor":
        return out
    if how.startswith("tuple"):
        return out[int(how[5:])]
    if how.startswith("attr:"):
        return getattr(out, how[5:])
    if how.startswith("key:"):
        return out[how[4:]]
    raise ValueError(how)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--src", required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--inputs", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--precision", choices=("fp32", "nvidia_train"), default="fp32",
                   help="nvidia_train: Isaac-GR00T's fine-tuning precision (frozen backbone bf16, top-4 LLM layers "
                        "fp32, bf16 autocast)")
    a = p.parse_args()
    sys.path.insert(0, os.path.abspath(a.src))
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "32")))
    from transformers import PreTrainedModel

    PreTrainedModel._check_and_enable_flash_attn_2 = classmethod(lambda cls, config, *args, **kw: config)
    from gr00t.model.gr00t_n1d6.gr00t_n1d6 import Gr00tN1d6

    model = Gr00tN1d6.from_pretrained(a.ckpt, torch_dtype=torch.float32).float().eval()
    eagle = model.backbone.model
    autocast = torch.autocast("cpu", dtype=torch.bfloat16, enabled=a.precision == "nvidia_train")
    if a.precision == "nvidia_train":
        eagle.to(torch.bfloat16)
        for layer in eagle.language_model.model.layers[-4:]:
            layer.float()
    eagle.language_model.config._attn_implementation = "eager"
    sys.modules[type(eagle.vision_model).__module__].flash_attention_forward_for_packing = packed_attention
    spec = torch.load(a.inputs, weights_only=False)
    results = {}
    for name, s in spec.items():
        mod = model.get_submodule(s["path"])
        for q in mod.parameters():
            q.requires_grad_(True)
        mod.zero_grad(set_to_none=True)
        leaves, tspec = tree_flatten((s["args"], s["kwargs"]))
        grads = []
        new = []
        for x in leaves:
            if isinstance(x, torch.Tensor) and x.is_floating_point():
                x = x.detach().clone().requires_grad_(True)
                grads.append(x)
            new.append(x)
        args, kwargs = tree_unflatten(new, tspec)
        method = s.get("method")
        if a.precision == "nvidia_train":
            with autocast:
                out = select(mod(*args, **kwargs), s["select"])
            results[name] = {"output": out.detach().float()}
            print(f"reference block {name} ({a.precision}): output {tuple(out.shape)} {out.dtype}", flush=True)
            continue
        if method == "shuffle_mlp1":  # Eagle extract_feature after the vision tower: pixel_shuffle_back -> mlp1
            out = mod.mlp1(mod.pixel_shuffle_back(*args)[0])
        else:
            out = select((getattr(mod, method) if method else mod)(*args, **kwargs), s["select"])
        out.backward(s["grad_out"].to(out.dtype))
        results[name] = {
            "output": out.detach().float(),
            "input_grads": [g.grad.detach().float() if g.grad is not None else None for g in grads],
            "param_grads": {n: q.grad.detach().float() for n, q in mod.named_parameters() if q.grad is not None},
        }
        print(f"reference block {name}: output {tuple(out.shape)}, {len(results[name]['param_grads'])} param grads", flush=True)
    torch.save(results, a.out)


if __name__ == "__main__":
    main()
