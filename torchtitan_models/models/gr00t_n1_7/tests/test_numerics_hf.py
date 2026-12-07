"""E2E numerics: torchtitan model + state-dict adapter vs. the reference implementations (CPU fp32).

Loads the same GR00T checkpoint into the torchtitan model (through ``Gr00tStateDictAdapter``) and
into HF transformers ``Qwen3VLForConditionalGeneration`` / Isaac-GR00T ``Gr00tN1d7ActionHead``
(diffusers), feeds identical inputs and compares the outputs.

    PYTHONPATH=<repo> python -m pytest torchtitan_models/models/gr00t_n1_7/tests/test_numerics_hf.py -m slow -s
"""

from __future__ import annotations

import glob
import json

import numpy as np
import pytest
import torch

from torchtitan_models.models.gr00t_n1_7.data.collator import collate_samples
from torchtitan_models.datasets.lerobot.embodiment import libero_embodiment
from torchtitan_models.models.gr00t_n1_7.data.processor import Gr00tSampleProcessor, ProcessorConfig
from torchtitan_models.datasets.lerobot.video import decode_video
from torchtitan_models.models.gr00t_n1_7.model import build_model_config, load_pretrained

pytestmark = pytest.mark.slow


def _report(name, a, b, tol):
    err = (a.double() - b.double()).abs().max().item()
    rel = err / max(b.double().abs().max().item(), 1e-12)
    print(f"[{'OK ' if err <= tol else 'FAIL'}] {name:36s} max|diff|={err:.3e} (rel {rel:.2e})")
    return err <= tol


def _ckpt_state_dict(ckpt_dir: str, prefix: str) -> dict[str, torch.Tensor]:
    from safetensors.torch import load_file

    out = {}
    for f in sorted(glob.glob(f"{ckpt_dir}/model-*.safetensors")):
        out.update({k[len(prefix):]: v.float() for k, v in load_file(f).items() if k.startswith(prefix)})
    return out


@pytest.fixture(scope="module")
def setup(ckpt_dir, tokenizer_dir, data_dir):
    torch.manual_seed(0)
    proc = Gr00tSampleProcessor(ProcessorConfig(), libero_embodiment(),
                                Gr00tSampleProcessor.load_statistics(f"{data_dir}/meta/gr00t_statistics.json"),
                                tokenizer_dir)
    proc.training = False
    vids = sorted(glob.glob(f"{data_dir}/videos/chunk-000/observation.images.image/*.mp4"))[:2]
    frames = [np.stack([decode_video(v)[10], decode_video(v.replace(".images.image", ".images.wrist_image"))[10]])
              for v in vids]
    langs = ["Put both the alphabet soup and the tomato sauce in the basket.", "turn on the stove"]
    rows = [proc(frames=f, state=np.zeros(8), action=np.zeros((16, 7)), language=l, rng=None)
            for f, l in zip(frames, langs)]
    batch = collate_samples(rows, seq_len=max(len(r["input_ids"]) for r in rows), pad_token_id=proc.pad_id,
                            image_token_id=151655)
    model = build_model_config("gr00t-n1.7-3b").build().float().eval()
    load_pretrained(model, ckpt_dir)  # through Gr00tStateDictAdapter.from_hf
    return batch, model


def test_backbone_and_mrope_vs_transformers(setup, tokenizer_dir, ckpt_dir):
    from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration

    batch, model = setup
    valid = batch["attention_mask"]
    grid_thw = torch.tensor([[1, *batch["grid_hw"]]] * (2 * valid.shape[0]))
    cfg = Qwen3VLConfig.from_pretrained(tokenizer_dir)
    cfg.text_config.num_hidden_layers = len(model.backbone.language_model.layers)
    for c in (cfg, cfg.text_config, cfg.vision_config):
        c._attn_implementation = "eager"
    ref = Qwen3VLForConditionalGeneration(cfg).float().eval()
    missing, _ = ref.load_state_dict(_ckpt_state_dict(ckpt_dir, "backbone.model."), strict=False)
    assert not [m for m in missing if "rotary" not in m], missing
    pos_ref, _ = ref.model.get_rope_index(batch["input_ids"], grid_thw, None, valid.long())
    assert torch.equal(pos_ref[:, valid], batch["position_ids"][:, valid]), "M-RoPE position ids differ"
    with torch.no_grad():
        out = ref(input_ids=batch["input_ids"], attention_mask=valid.long(), pixel_values=batch["pixel_values"],
                  image_grid_thw=grid_thw, output_hidden_states=True)
        feats = model.backbone_features(batch)
    ref_feats = out.hidden_states[-1]
    assert _report("backbone_features (valid tokens)", feats[valid], ref_feats[valid], 2e-3 * ref_feats.abs().max().item())
    rel_l2 = ((feats[valid] - ref_feats[valid]).norm() / ref_feats[valid].norm()).item()
    assert rel_l2 < 1e-5, rel_l2
    setup[1]._ref_feats = ref_feats  # reuse in the action-head test


def test_action_head_vs_isaac_gr00t(setup, ckpt_dir, ref_src):
    from transformers.feature_extraction_utils import BatchFeature

    from torchtitan_models.models.gr00t_n1_7.tests.reference import load_reference_modules

    batch, model = setup
    feats = getattr(model, "_ref_feats", None)
    if feats is None:
        with torch.no_grad():
            feats = model.backbone_features(batch)
    valid = batch["attention_mask"]
    Gr00tN1d7Config, RefHead = load_reference_modules()
    g = json.load(open(f"{ckpt_dir}/config.json"))
    rcfg = Gr00tN1d7Config(**{k: v for k, v in g.items() if k not in ("architectures", "model_type")})
    ref_head = RefHead(rcfg).float().eval()
    m, u = ref_head.load_state_dict(_ckpt_state_dict(ckpt_dir, "action_head."), strict=False)
    assert not m and not u, (m, u)
    ah = model.action_head
    b = feats.shape[0]
    action = torch.rand(b, ah.cfg.action_horizon, ah.cfg.max_action_dim) * 2 - 1
    amask, state, emb = batch["action_mask"], batch["state"], batch["embodiment_id"]
    image_mask = batch["input_ids"] == 151655
    torch.manual_seed(123)
    with torch.no_grad():
        r = ref_head(BatchFeature(data={"backbone_features": feats.clone(), "backbone_attention_mask": valid,
                                        "image_mask": image_mask}),
                     BatchFeature(data={"state": state.clone(), "action": action, "embodiment_id": emb,
                                        "action_mask": amask}))
    torch.manual_seed(123)  # reference RNG order: noise, then Beta time
    noise = torch.randn(action.shape)
    t = (1 - ref_head.beta_dist.sample([b])) * rcfg.noise_s
    noisy = (1 - t[:, None, None]) * noise + t[:, None, None] * action
    with torch.no_grad():
        sf = ah.encode_state(state, emb)
        pred = ah.velocity(ah.encode_vl(feats, valid), valid, image_mask, sf, noisy, (t * 1000).long(), emb)
    loss = ((pred - (action - noise)) ** 2 * amask).sum() / (amask.sum() + 1e-6)
    ok = _report("state_features", sf, r["state_features"], 1e-5)
    ok &= _report("flow-matching loss", loss, r["loss"], 1e-5)
    ok &= _report("per-element action loss", (pred - (action - noise)) ** 2 * amask, r["action_loss"], 1e-4)
    assert ok
