"""CPU unit tests for SmolVLM2 (tiny ``debugmodel`` + adapter / data helpers)."""

from __future__ import annotations

import numpy as np
import pytest
import torch


def _model(seq_len: int = 32):
    from torchtitan_models.models.smolvlm2.model import build_model_config

    torch.manual_seed(0)
    with torch.device("meta"):
        m = build_model_config("debugmodel", seq_len=seq_len, compile_mode="none").build()
    m.to_empty(device="cpu")
    m.init_states()
    return m.float().eval()


def _tokens(b: int, s: int, image_id: int, tiles: int = 1) -> torch.Tensor:
    """Rows of ``s`` tokens, each with ``tiles * 64`` image placeholders after two text tokens."""
    t = torch.randint(10, 1000, (b, s))
    t[:, 2:2 + 64 * tiles] = image_id
    return t.flatten()


def test_rows_are_independent_and_causal():
    """CausalSDPA rows: a row's logits ignore other rows and its own later tokens."""
    m = _model(seq_len=96)
    tok, px = _tokens(2, 96, m.config.image_token_id), torch.randn(2 * 1024, 768)
    with torch.no_grad():
        both = m(tok, pixel_values=px)
        alone = m(tok[:96], pixel_values=px[:1024])
        tok2 = tok.clone()
        tok2[90:96] = 7  # change the tail of row 0
        tail = m(tok2, pixel_values=px)
    torch.testing.assert_close(both[:96], alone, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(both[:90], tail[:90], rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(both[96:], tail[96:], rtol=1e-5, atol=1e-5)


def test_image_tokens_take_tile_embeddings_in_order():
    m = _model(seq_len=96)
    tok, px = _tokens(2, 96, m.config.image_token_id), torch.randn(2 * 1024, 768)
    with torch.no_grad():
        h = m.embed(tok, px)
        bank = m.vision_encoder(px)
    img = tok == m.config.image_token_id
    torch.testing.assert_close(h[img], bank)
    torch.testing.assert_close(h[~img], m.tok_embeddings(tok[~img]))


def test_pixel_shuffle_matches_reference():
    pytest.importorskip("transformers")
    from transformers.models.smolvlm.modeling_smolvlm import SmolVLMConnector

    from torchtitan_models.models.smolvlm2.model.model import pixel_shuffle

    x = torch.randn(3, 1024, 8)
    torch.testing.assert_close(pixel_shuffle(x, 4), SmolVLMConnector.pixel_shuffle(None, x, 4))


def test_adapter_roundtrip():
    from torchtitan_models.models.smolvlm2.model import SmolVLM2StateDictAdapter

    m = _model()
    ad = SmolVLM2StateDictAdapter(m.config, None)
    sd = m.state_dict()
    hf = ad.to_hf(sd)
    assert hf["model.vision_model.embeddings.patch_embedding.weight"].shape == (64, 3, 16, 16)
    assert "model.text_model.layers.0.mlp.gate_proj.weight" in hf and "lm_head.weight" in hf
    back = ad.from_hf(hf)
    assert set(back) == set(sd)
    for k in sd:
        torch.testing.assert_close(back[k], sd[k])


def test_generate_matches_full_forward():
    """Greedy step 1 = argmax of the full forward at the last prompt token."""
    m = _model(seq_len=96)
    tok, px = _tokens(2, 96, m.config.image_token_id), torch.randn(2 * 1024, 768)
    lengths = torch.tensor([70, 80])
    with torch.no_grad():
        logits = m(tok, pixel_values=px)
        out = m.generate(tok, lengths, px, max_new_tokens=1, stop_token_id=-1)
    assert [o[0] for o in out] == [int(logits[69].argmax()), int(logits[96 + 79].argmax())]


def test_collate_layout():
    from torchtitan_models.models.smolvlm2.components.data import collate_rows

    rows = [{"input_ids": np.arange(5), "labels": np.full(5, -100), "pixel_values": np.zeros((2, 768), np.float32)},
            {"input_ids": np.arange(7), "labels": np.arange(7), "pixel_values": np.ones((2, 768), np.float32)}]
    b = collate_rows(rows, 8, pad_id=2, pixel_dtype=torch.bfloat16)
    assert b["input"].tolist() == [0, 1, 2, 3, 4, 2, 2, 2, 0, 1, 2, 3, 4, 5, 6, 2]
    assert b["positions"].tolist() == list(range(8)) * 2
    assert b["padding_mask"].tolist() == [False] * 5 + [True] * 3 + [False] * 7 + [True]
    assert (b["labels"] != -100).sum() == 7 and b["pixel_values"].shape == (4, 768)


def test_answer_labels(processor):
    from PIL import Image

    turns = [("How many dogs?", "2."), ("What color?", "Brown.")]
    o = processor(Image.new("RGB", (640, 480)), turns)
    assert o["pixel_values"].shape == (5 * 1024, 768)
    assert (o["input_ids"] == 49190).sum() == 5 * 64
    targets = processor.tok.decode([t for t in o["labels"] if t != -100])
    assert targets == " 2.<end_of_utterance> Brown.<end_of_utterance>"


def test_turns_truncated_to_seq_len(processor):
    from PIL import Image

    turns = [(f"Question number {i}, how many?", f"{i}.") for i in range(40)]
    o = processor(Image.new("RGB", (64, 64)), turns)
    assert len(o["input_ids"]) <= processor.cfg.seq_len
    assert 1 < processor.tok.decode(o["labels"][o["labels"] != -100]).count("<end_of_utterance>") < 40
