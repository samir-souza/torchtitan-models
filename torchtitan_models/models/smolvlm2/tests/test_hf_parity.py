"""SmolVLM2 vs Hugging Face ``SmolVLMForConditionalGeneration`` (transformers in the training venv), CPU fp32.

HF computes the SigLIP position ids in the pixel dtype (``SmolVLMVisionEmbeddings``): in bf16 / fp16 they are
the regular 32 x 32 grid, in fp32 ``bucketize`` rounding shifts them to rows / columns 0, 0, 1, ..., 30. The
model uses the grid, so the reference image features are built from HF's own modules with grid positions
and handed to HF through ``image_hidden_states``.
"""

from __future__ import annotations

import pytest
import torch

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def models(ckpt_dir):
    transformers = pytest.importorskip("transformers")
    from torchtitan_models.models.smolvlm2.model import build_model_config, load_pretrained

    hf = transformers.SmolVLMForConditionalGeneration.from_pretrained(ckpt_dir, dtype=torch.float32).eval()
    m = build_model_config("256m", seq_len=512, compile_mode="none").build()
    load_pretrained(m, ckpt_dir)
    return hf, m.eval()


def _ref_image_features(hf, pixels: torch.Tensor) -> torch.Tensor:
    vm = hf.model.vision_model
    e = vm.embeddings.patch_embedding(pixels).flatten(2).transpose(1, 2) + vm.embeddings.position_embedding.weight[None]
    return hf.model.connector(vm.post_layernorm(vm.encoder(inputs_embeds=e).last_hidden_state))


@pytest.fixture(scope="module")
def sample(processor, data_dir):
    from torchtitan_models.datasets.cauldron.source import CauldronSource

    r = CauldronSource(CauldronSource.Config(root=data_dir, split="val"))[3]
    o = processor(r["image"], r["turns"])
    _, pixels = processor.encode(r["image"], r["turns"][:1])
    return o, torch.tensor(pixels)


def test_logits_loss_and_grads(models, sample, processor):
    hf, m = models
    o, pixels = sample
    ids, labels, n = torch.tensor(o["input_ids"]), torch.tensor(o["labels"]), len(o["input_ids"])
    tok = torch.full((512,), processor.pad_id, dtype=torch.long)
    tok[:n] = ids
    lab = torch.full((512,), -100, dtype=torch.long)
    lab[:n] = labels
    px = torch.tensor(o["pixel_values"])

    img_ref = _ref_image_features(hf, pixels)
    ref = hf(input_ids=ids[None], image_hidden_states=img_ref).logits[0]
    out = m(tok, pixel_values=px)
    torch.testing.assert_close(m.vision_encoder(px).view_as(img_ref), img_ref, rtol=1e-4, atol=2e-3)
    torch.testing.assert_close(out[:n], ref, rtol=1e-4, atol=2e-3)

    loss_ref = torch.nn.functional.cross_entropy(ref, labels, ignore_index=-100)
    loss = torch.nn.functional.cross_entropy(out, lab, ignore_index=-100)
    torch.testing.assert_close(loss, loss_ref, rtol=1e-5, atol=1e-5)
    loss_ref.backward()
    loss.backward()
    pairs = {  # native parameter -> HF parameter
        "lm_head.weight": hf.lm_head.weight,
        "layers.0.attention.wo.weight": hf.model.text_model.layers[0].self_attn.o_proj.weight,
        "layers.29.feed_forward.w2.weight": hf.model.text_model.layers[29].mlp.down_proj.weight,
        "vision_encoder.connector.weight": hf.model.connector.modality_projection.proj.weight,
        "vision_encoder.encoder.layers.0.mlp.fc1.weight": hf.model.vision_model.encoder.layers[0].mlp.fc1.weight,
    }
    params = dict(m.named_parameters())
    for name, ref_p in pairs.items():
        g, gr = params[name].grad, ref_p.grad
        cos = torch.nn.functional.cosine_similarity(g.flatten(), gr.flatten(), dim=0)
        assert cos > 0.9999 and (g - gr).norm() / gr.norm() < 1e-2, (name, float(cos))
