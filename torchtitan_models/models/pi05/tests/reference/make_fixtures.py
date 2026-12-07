"""Reference outputs of openpi's π0.5 (``PI0Pytorch``, ``pi05_libero`` transforms) for parity tests.

Runs in the *reference* venv (``setup_reference_env.sh``: Python 3.11, transformers 4.53.2 with
openpi's ``transformers_replace`` patches, torch 2.7.1 CPU, jax CPU), CPU fp32. Called by
``tests/test_reference_fixtures.py``, which writes the raw inputs (LIBERO-10 steps, noise, times)::

    assets/ref/venv-openpi/bin/python make_fixtures.py --ckpt assets/hf/pi05_libero --norm-stats <json> \
        --inputs inputs.npz --out reference.pt

Data: openpi's own ``pi05_libero`` transform chain (repacked keys -> ``LiberoInputs`` -> quantile
``Normalize`` -> ``ResizeImages(224)`` -> ``TokenizePrompt`` -> ``PadStatesAndActions(32)``), collated
by stacking as openpi's loader does. Model: the training forward with openpi's augmentation disabled
(``train=False`` preprocessing) and the given noise / time, loss backward, and ``sample_actions``
from the given noise. Also: ``augmax`` augmentation draws (openpi's JAX training augmentation).
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch

GRAD_PARAMS = (
    "action_in_proj.weight", "action_out_proj.weight", "time_mlp_in.weight",
    "paligemma_with_expert.gemma_expert.model.layers.0.input_layernorm.dense.weight",
    "paligemma_with_expert.gemma_expert.model.layers.17.mlp.down_proj.weight",
    "paligemma_with_expert.paligemma.model.language_model.layers.0.self_attn.q_proj.weight",
    "paligemma_with_expert.paligemma.model.language_model.layers.16.mlp.up_proj.weight",
    "paligemma_with_expert.paligemma.model.vision_tower.vision_model.encoder.layers.0.self_attn.q_proj.weight",
    "paligemma_with_expert.paligemma.model.vision_tower.vision_model.embeddings.patch_embedding.weight",
    "paligemma_with_expert.paligemma.model.multi_modal_projector.linear.weight",
    "paligemma_with_expert.paligemma.model.language_model.embed_tokens.weight",  # tied with lm_head
)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--norm-stats", required=True)
    p.add_argument("--inputs", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--aug-draws", type=int, default=64)
    a = p.parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "32")))

    import openpi.models.model as _model
    import openpi.models_pytorch.pi0_pytorch as pi0_pytorch
    import openpi.models_pytorch.preprocessing_pytorch as prep
    import openpi.training.config as _config
    from openpi import transforms as T
    from openpi.shared import normalize as _normalize
    from safetensors.torch import load_file

    inp = np.load(a.inputs, allow_pickle=False)
    meta = json.loads(str(inp["meta"]))
    cfg = _config.get_config("pi05_libero")
    mcfg = cfg.model
    data_cfg = cfg.data.create(cfg.assets_dirs, mcfg)
    norm = _normalize.deserialize_json(open(a.norm_stats).read())
    chain = [*data_cfg.data_transforms.inputs, T.Normalize(norm, use_quantiles=True), *data_cfg.model_transforms.inputs]
    out: dict = {"meta": meta}

    # ---------------------------------------------------------------- data
    rows = []
    for k, lang in enumerate(meta["languages"]):
        x = {"observation/image": inp["frames"][k, 0], "observation/wrist_image": inp["frames"][k, 1],
             "observation/state": inp["state"][k], "actions": inp["action"][k], "prompt": lang}
        for t in chain:
            x = t(x)
        rows.append(x)
    batch = {
        "image": {key: np.stack([r["image"][key] for r in rows]) for key in rows[0]["image"]},
        "image_mask": {key: np.stack([r["image_mask"][key] for r in rows]) for key in rows[0]["image_mask"]},
        "state": np.stack([r["state"] for r in rows]).astype(np.float32),
        "tokenized_prompt": np.stack([r["tokenized_prompt"] for r in rows]),
        "tokenized_prompt_mask": np.stack([r["tokenized_prompt_mask"] for r in rows]),
    }
    actions = np.stack([r["actions"] for r in rows]).astype(np.float32)
    out["data"] = {
        "images_uint8": {k: torch.from_numpy(v) for k, v in batch["image"].items()},
        "image_mask": {k: torch.from_numpy(np.asarray(v)) for k, v in batch["image_mask"].items()},
        "state": torch.from_numpy(batch["state"]), "actions": torch.from_numpy(actions),
        "tokens": torch.from_numpy(batch["tokenized_prompt"].astype(np.int64)),
        "token_mask": torch.from_numpy(batch["tokenized_prompt_mask"]),
    }

    # ---------------------------------------------------------------- augmax draws (JAX training augmentation)
    import augmax
    import jax

    img = np.asarray(batch["image"]["base_0_rgb"][0], np.float32) / 255.0
    base_chain = augmax.Chain(augmax.RandomCrop(int(224 * 0.95), int(224 * 0.95)), augmax.Resize(224, 224),
                              augmax.Rotate((-5, 5)), augmax.ColorJitter(brightness=0.3, contrast=0.4, saturation=0.5))
    wrist_chain = augmax.Chain(augmax.ColorJitter(brightness=0.3, contrast=0.4, saturation=0.5))
    keys = jax.random.split(jax.random.key(0), a.aug_draws)
    out["augment"] = {"input": torch.from_numpy(img),
                      "base": torch.from_numpy(np.asarray(jax.vmap(base_chain, (0, None))(keys, img))),
                      "wrist": torch.from_numpy(np.asarray(jax.vmap(wrist_chain, (0, None))(keys, img))),
                      "keys": torch.from_numpy(np.asarray(jax.random.key_data(keys)))}

    # ---------------------------------------------------------------- model
    import dataclasses

    mcfg = dataclasses.replace(mcfg, dtype="float32", pytorch_compile_mode=None)
    model = pi0_pytorch.PI0Pytorch(mcfg)
    sd = load_file(os.path.join(a.ckpt, "model.safetensors"))
    missing, unexpected = model.load_state_dict(sd, strict=False)
    out["load"] = {"missing": list(missing), "unexpected": list(unexpected)}
    model.float().eval()
    orig = prep.preprocess_observation_pytorch
    pi0_pytorch._preprocessing.preprocess_observation_pytorch = lambda obs, train=False, **kw: orig(obs, train=False, **kw)

    obs_dict = {"image": {k: torch.from_numpy(v) for k, v in batch["image"].items()},
                "image_mask": {k: torch.from_numpy(np.asarray(v)) for k, v in batch["image_mask"].items()},
                "state": torch.from_numpy(batch["state"]),
                "tokenized_prompt": torch.from_numpy(batch["tokenized_prompt"].astype(np.int64)),
                "tokenized_prompt_mask": torch.from_numpy(batch["tokenized_prompt_mask"])}
    obs = _model.Observation.from_dict(obs_dict)
    out["data"]["images_float"] = {k: v.clone() for k, v in obs.images.items()}
    noise, t = torch.from_numpy(inp["noise"]), torch.from_numpy(inp["t"])
    model.zero_grad(set_to_none=True)
    loss = model(obs, torch.from_numpy(actions), noise=noise, time=t)
    loss.mean().backward()
    out["loss_elements"] = loss.detach()
    params = dict(model.named_parameters())
    out["grad_norms"] = {k: v.grad.norm().item() for k, v in params.items() if v.grad is not None}
    out["grads"] = {k: params[k].grad.detach().clone() for k in GRAD_PARAMS if k in params and params[k].grad is not None}
    with torch.no_grad():
        out["prefix_tokens"] = model.paligemma_with_expert.embed_image(obs.images["base_0_rgb"]).detach()
        out["actions_pred"] = model.sample_actions("cpu", obs, noise=torch.from_numpy(inp["init_noise"]), num_steps=10)
    torch.save(out, a.out)
    print("wrote", a.out, "loss", float(loss.mean()))


if __name__ == "__main__":
    main()
