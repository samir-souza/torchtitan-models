"""Qwen3.5-35B-A3B (truncated to 4 text + 4 vision layers, real weights) vs Hugging Face transformers 5.2, CPU fp32.

The reference (``tests/reference/hf_reference.py``, ``make_mm_inputs.py``) runs in the reference venv and writes
fixtures; this side builds ``build_model_config(layers=4, vision_layers=4)`` (all Neuron / CPU seams active,
router auxiliary loss off: Hugging Face's loss is plain next-token cross entropy) and compares logits, loss and
the gradients of parameters in every part of the model, mapped to Hugging Face names by torchtitan's adapter.
"""

from __future__ import annotations

import os
import subprocess

import pytest
import torch

pytestmark = pytest.mark.slow
REF = os.path.join(os.path.dirname(__file__), "reference")


def _fixture(ref_python, ckpt_dir, fixtures_dir, name: str, make_inputs) -> tuple[dict, dict]:
    inp, ref = os.path.join(fixtures_dir, f"{name}_in.pt"), os.path.join(fixtures_dir, f"{name}_ref.pt")
    if not os.path.exists(inp):
        make_inputs(inp)
    if not os.path.exists(ref):
        subprocess.run([ref_python, os.path.join(REF, "hf_reference.py"), "--ckpt", ckpt_dir, "--inputs", inp,
                        "--out", ref], check=True)
    return torch.load(inp), torch.load(ref)


def _compare(ckpt_dir, inp: dict, ref: dict, positions: torch.Tensor, **mm) -> None:
    from torchtitan_models.models.qwen3_5.model import build_model_config
    from torchtitan_models.models.qwen3_5.model.weights import load_pretrained
    from torchtitan.models.qwen3_5.state_dict_adapter import Qwen35StateDictAdapter

    ids = inp["input_ids"]
    b, s = ids.shape
    cfg = build_model_config("35B-A3B", seq_len=s, layers=4, vision_layers=4, capacity_factor=None,
                             router_aux_loss=False)
    with torch.device("meta"):
        m = cfg.build()
    m.to_empty(device="cpu")
    m.init_states()
    load_pretrained(m, ckpt_dir)
    m.train()
    logits = m(ids.reshape(-1), positions=positions, **mm).float().view(b, s, -1)
    loss = torch.nn.functional.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]), ids[:, 1:].reshape(-1))
    loss.backward()
    rl = ref["logits"]
    assert float((logits - rl).norm() / rl.norm()) < 1e-5
    assert float((logits.argmax(-1) == rl.argmax(-1)).float().mean()) == 1.0
    torch.testing.assert_close(loss.detach(), ref["loss"], rtol=1e-6, atol=1e-6)
    grads = Qwen35StateDictAdapter(cfg, ckpt_dir).to_hf({k: v.grad for k, v in m.named_parameters() if v.grad is not None})
    for name, g_ref in ref["grads"].items():
        g = grads[name].reshape(g_ref.shape)
        rel = float((g - g_ref).norm() / g_ref.norm())
        assert rel < 1e-4, (name, rel)


def test_text(ref_python, ckpt_dir, fixtures_dir):
    def make(path):
        torch.manual_seed(0)
        torch.save({"input_ids": torch.randint(0, 200000, (2, 128))}, path)

    inp, ref = _fixture(ref_python, ckpt_dir, fixtures_dir, "text", make)
    b, s = inp["input_ids"].shape
    _compare(ckpt_dir, inp, ref, torch.arange(s).repeat(b))


def test_image_text(ref_python, ckpt_dir, fixtures_dir):
    """One real 448 x 448 image (196 tokens) + text, Hugging Face's processor and multimodal RoPE positions."""
    def make(path):
        from PIL import Image

        img = os.path.join(fixtures_dir, "image448.png")
        if not os.path.exists(img):
            Image.effect_mandelbrot((448, 448), (-2.0, -1.5, 1.0, 1.5), 100).convert("RGB").save(img)
        subprocess.run([ref_python, os.path.join(REF, "make_mm_inputs.py"), "--ckpt", ckpt_dir, "--image", img,
                        "--out", path], check=True)

    inp, ref = _fixture(ref_python, ckpt_dir, fixtures_dir, "mm", make)
    b, s = inp["input_ids"].shape
    pos = inp["position_ids"].permute(1, 2, 0).reshape(b * s, 3)
    _compare(ckpt_dir, inp, ref, pos, pixel_values=inp["pixel_values"], grid_thw=inp["image_grid_thw"],
             special_tokens={"image_id": inp["image_token_id"]})
