"""Reference outputs of Isaac-GR00T n1d6 (``Gr00tN1d6`` + ``Gr00tN1d6Processor``) for parity tests.

Runs in the *reference* venv (Python 3.12, transformers 4.51.3, torch 2.7.1 CPU; see
``requirements.txt`` next to this file and ``setup_reference_env.sh``), not in the training venv:
the vendored Eagle model / processor need transformers 4.51. CPU, fp32. Called by
``tests/test_reference_fixtures.py``, which also writes the inputs::

    assets/ref/venv-gr00t-n1d6/bin/python make_fixtures.py --src assets/ref/Isaac-GR00T-n1d6 \
        --ckpt assets/hf/GR00T-N1.6-3B --inputs inputs.npz --out reference.pt

The released model uses flash-attention 2, which needs CUDA. On CPU this harness:
  * skips transformers' flash-attn availability check while building the model;
  * runs the Qwen3 LLM with eager attention (same math, explicit causal + padding mask);
  * replaces the SigLIP2 packed flash-attention (``flash_attention_forward_for_packing``: one
    attention per image, given by ``seq_len_list``) by per-image SDPA.
Randomness inside the reference forward (flow noise, flow time, state dropout, inference noise) is
replaced by tensors from the inputs file, so the reference's own ``forward`` / ``get_action`` run.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

GRAD_PARAMS = (  # full gradients saved for these (norms for all trainable parameters)
    "action_head.mask_token",
    "action_head.state_encoder.layer1.W",
    "action_head.action_decoder.layer2.W",
    "action_head.model.transformer_blocks.0.attn1.to_q.weight",
    "action_head.model.transformer_blocks.31.ff.net.2.weight",
    "action_head.vlln.weight",
    "backbone.model.language_model.model.layers.15.self_attn.q_proj.weight",
    "backbone.model.language_model.model.layers.12.mlp.down_proj.weight",
)


def packed_attention(module, query, key, value, attention_mask=None, dropout=0.0, scaling=None, seq_len_list=None,
                     **kwargs):
    """CPU stand-in for SigLIP2's ``flash_attention_forward_for_packing``: attention within each image."""
    outs, start = [], 0
    for n in seq_len_list:
        sl = slice(start, start + n)
        outs.append(F.scaled_dot_product_attention(query[:, :, sl], key[:, :, sl], value[:, :, sl], scale=scaling))
        start += n
    assert start == query.shape[2], (start, query.shape)
    return torch.cat(outs, dim=2).transpose(1, 2).contiguous(), None


@contextlib.contextmanager
def replace_randomness(*, randn=None, rand=None):
    """Make ``torch.randn`` / ``torch.rand`` return the given tensors for matching shapes."""
    orig_randn, orig_rand = torch.randn, torch.rand

    def _randn(*size, **kw):
        shape = tuple(size[0]) if len(size) == 1 and isinstance(size[0], (tuple, list, torch.Size)) else tuple(size)
        shape = tuple(kw.pop("size", shape))
        if randn is not None and shape == tuple(randn.shape):
            return randn.clone().to(kw.get("dtype") or randn.dtype)
        return orig_randn(*size, **kw)

    def _rand(*size, **kw):
        shape = tuple(size[0]) if len(size) == 1 and isinstance(size[0], (tuple, list, torch.Size)) else tuple(size)
        if rand is not None and shape == tuple(rand.shape):
            return rand.clone()
        return orig_rand(*size, **kw)

    torch.randn, torch.rand = _randn, _rand
    try:
        yield
    finally:
        torch.randn, torch.rand = orig_randn, orig_rand


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--src", required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--inputs", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--aug-seeds", type=int, default=256)
    a = p.parse_args()
    sys.path.insert(0, os.path.abspath(a.src))
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "32")))

    from transformers import PreTrainedModel

    PreTrainedModel._check_and_enable_flash_attn_2 = classmethod(lambda cls, config, *args, **kw: config)
    from transformers.feature_extraction_utils import BatchFeature

    from gr00t.configs.data.embodiment_configs import MODALITY_CONFIGS
    from gr00t.data.embodiment_tags import EmbodimentTag
    from gr00t.data.types import VLAStepData
    from gr00t.model.gr00t_n1d6.gr00t_n1d6 import Gr00tN1d6
    from gr00t.model.gr00t_n1d6.processing_gr00t_n1d6 import Gr00tN1d6Processor

    inp = np.load(a.inputs, allow_pickle=False)
    meta = json.loads(str(inp["meta"]))
    tag = EmbodimentTag(meta["tag"])
    out: dict = {"meta": meta}

    # ---------------------------------------------------------------- data
    proc = Gr00tN1d6Processor.from_pretrained(
        a.ckpt, modality_configs={tag.value: MODALITY_CONFIGS[tag.value]},
        transformers_loading_kwargs={"trust_remote_code": True})
    proc.set_statistics({tag.value: meta["statistics"]}, override=True)
    proc.eval()
    groups_s, groups_a = meta["state_groups"], meta["action_groups"]
    rows = []
    for k in range(len(meta["languages"])):
        st, ac = inp["state"][k], inp["action"][k]
        content = VLAStepData(
            images={v: [np.ascontiguousarray(inp["frames"][k, i])] for i, v in enumerate(meta["views"])},
            states={g: st[None, s:e] for g, (s, e) in groups_s.items()},
            actions={g: ac[:, s:e] for g, (s, e) in groups_a.items()},
            text=meta["languages"][k], embodiment=tag)
        rows.append(proc([{"content": content}]))
    single = [proc.collator([r])["inputs"]["input_ids"][0] for r in rows]
    batch = proc.collator(rows)["inputs"]
    out["data"] = {
        "input_ids_single": single,
        "input_ids": batch["input_ids"], "attention_mask": batch["attention_mask"],
        "pixel_values": torch.cat([pv for pv in batch["pixel_values"]]).float(),  # [N, 3, H, W]
        "state": batch["state"].float(), "action": batch["action"].float(),
        "action_mask": batch["action_mask"].float(), "embodiment_id": batch["embodiment_id"],
    }
    # train-mode augmentation (albumentations 1.4.18 draws from the global python / numpy RNGs): the
    # replayed parameters of every op and the augmented image, on the first frame
    import random

    img = np.ascontiguousarray(inp["frames"][0, 0])
    draws = []
    for seed in range(a.aug_seeds):
        random.seed(seed)
        np.random.seed(seed)
        res = proc.train_image_transform(image=img)
        ops = [{"name": t["__class_fullname__"].split(".")[-1],
                "params": {k: (list(map(float, v)) if isinstance(v, (tuple, list)) else v)
                           for k, v in (t.get("params") or {}).items() if k in
                           ("crop_coords", "brightness", "contrast", "saturation", "hue", "order")}}
               for t in res["replay"]["transforms"]]
        draws.append({"ops": json.loads(json.dumps(ops, default=float)), "image": torch.from_numpy(res["image"])})
    out["augment"] = draws

    # ---------------------------------------------------------------- model
    model = Gr00tN1d6.from_pretrained(a.ckpt, torch_dtype=torch.float32, state_dropout_prob=0.8,
                                      tune_llm=False, tune_visual=False, tune_projector=True,
                                      tune_diffusion_model=True, tune_vlln=True).float()
    torch.manual_seed(0)
    with torch.no_grad():
        model.action_head.mask_token.copy_(0.02 * torch.randn(1, 1, model.action_head.mask_token.shape[-1]))
    eagle = model.backbone.model
    eagle.language_model.config._attn_implementation = "eager"
    siglip_mod = sys.modules[type(eagle.vision_model).__module__]
    siglip_mod.flash_attention_forward_for_packing = packed_attention
    model.eval()
    out["mask_token"] = model.action_head.mask_token.detach().clone()

    d = out["data"]
    pv_list = [x[None] for x in d["pixel_values"]]
    vl_in = BatchFeature(data={"input_ids": d["input_ids"], "attention_mask": d["attention_mask"], "pixel_values": pv_list})
    with torch.no_grad():
        out["vit_embeds"] = eagle.extract_feature(pv_list)
        bb = model.backbone(vl_in)
    out["backbone_features"] = bb["backbone_features"].detach()

    # training forward / backward (dropout off = eval mode), the reference's own forward with
    # the flow noise / time / state-dropout draws taken from the inputs file
    n, t = torch.from_numpy(inp["noise"]), torch.from_numpy(inp["t"])
    drop_u = torch.from_numpy(inp["dropout_u"])
    model.action_head.sample_time = lambda bsz, device, dtype: t.to(dtype)
    act_in = BatchFeature(data={"state": d["state"], "action": d["action"], "embodiment_id": d["embodiment_id"],
                                "action_mask": d["action_mask"]})
    model.zero_grad(set_to_none=True)
    with replace_randomness(randn=n, rand=drop_u):
        bb_g = model.backbone(vl_in)
        res = model.action_head(bb_g, act_in)
    res["loss"].backward()
    out["loss"] = res["loss"].detach()
    out["action_loss"] = res["action_loss"].detach()
    out["grad_norms"] = {k: p.grad.norm().item() for k, p in model.named_parameters() if p.grad is not None}
    out["grads"] = {k: dict(model.named_parameters())[k].grad.detach().clone() for k in GRAD_PARAMS}

    # inference
    with torch.no_grad(), replace_randomness(randn=torch.from_numpy(inp["init_noise"])):
        out["action_pred"] = model.get_action({**{k: d[k] for k in ("input_ids", "attention_mask")}, "pixel_values": pv_list,
                                               "state": d["state"], "embodiment_id": d["embodiment_id"]})["action_pred"]
    torch.save(out, a.out)
    print("wrote", a.out, "loss", float(out["loss"]))


if __name__ == "__main__":
    main()
