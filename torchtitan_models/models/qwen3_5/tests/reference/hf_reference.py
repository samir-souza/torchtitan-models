"""Hugging Face Qwen3.5-MoE (transformers 5.2) on CPU fp32, truncated: logits, loss and selected gradients.

Runs in the reference venv (``setup_reference_env.sh``). The config is the checkpoint's own with the text stack
cut to ``--layers`` (``layer_types[:layers]``) and the vision tower to ``--vision-layers``; the kept layers'
weights are loaded from the checkpoint (``from_pretrained`` ignores the rest, and the MTP head).

    <ref venv>/bin/python hf_reference.py --ckpt <dir> --inputs in.pt --out ref.pt --layers 4 --vision-layers 4

``in.pt``: ``input_ids`` [B, S] (+ ``pixel_values`` / ``image_grid_thw`` for images). ``ref.pt``: ``logits``
[B, S, V] (fp32), ``loss`` (next-token CE, mean), ``grads`` {HF parameter name: tensor}.
"""

import argparse

import torch

GRAD_PARAMS = (
    "model.language_model.embed_tokens.weight",
    "model.language_model.layers.0.linear_attn.in_proj_qkv.weight",
    "model.language_model.layers.0.linear_attn.A_log",
    "model.language_model.layers.0.mlp.experts.gate_up_proj",
    "model.language_model.layers.0.mlp.shared_expert.down_proj.weight",
    "model.language_model.layers.0.mlp.gate.weight",
    "model.language_model.layers.3.self_attn.q_proj.weight",
    "model.language_model.norm.weight",
    "lm_head.weight",
    "model.visual.blocks.0.attn.qkv.weight",
    "model.visual.merger.linear_fc2.weight",
)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--inputs", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--vision-layers", type=int, default=4)
    a = p.parse_args()
    from transformers import AutoConfig, Qwen3_5MoeForConditionalGeneration

    torch.manual_seed(0)
    cfg = AutoConfig.from_pretrained(a.ckpt)
    cfg.text_config.num_hidden_layers = a.layers
    cfg.text_config.layer_types = cfg.text_config.layer_types[: a.layers]
    cfg.vision_config.depth = a.vision_layers
    model = Qwen3_5MoeForConditionalGeneration.from_pretrained(a.ckpt, config=cfg, dtype=torch.float32,
                                                               attn_implementation="eager")
    model.train()  # no dropout in this model; enables gradients
    inp = torch.load(a.inputs)
    ids = inp["input_ids"]
    kwargs = {k: inp[k] for k in ("pixel_values", "image_grid_thw") if k in inp}
    out = model(input_ids=ids, **kwargs)
    logits = out.logits.float()
    loss = torch.nn.functional.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]), ids[:, 1:].reshape(-1))
    loss.backward()
    params = dict(model.named_parameters())
    grads = {n: params[n].grad.detach().clone() for n in GRAD_PARAMS if n in params and params[n].grad is not None}
    torch.save({"logits": logits.detach(), "loss": loss.detach(), "grads": grads,
                "params": {n: params[n].detach().clone() for n in GRAD_PARAMS if n in params}}, a.out)
    print(f"loss {float(loss):.6f}, logits {tuple(logits.shape)}, {len(grads)} grads")


if __name__ == "__main__":
    main()
