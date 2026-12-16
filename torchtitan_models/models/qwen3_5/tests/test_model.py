"""CPU unit tests on torchtitan's tiny ``debugmodel_moe`` Qwen3.5 with the Neuron / CPU seams."""

from __future__ import annotations

import torch

S = 64


def _model(**kw):
    from torchtitan_models.models.qwen3_5.model import build_model_config

    torch.manual_seed(0)
    cfg = build_model_config("debugmodel_moe", seq_len=S, capacity_factor=None, image_size=64, **kw)
    with torch.device("meta"):
        m = cfg.build()
    m.to_empty(device="cpu")
    m.init_states()
    return m.float().eval()


def test_seams_replaced():
    from torchtitan_models.models.qwen3_5.model.gdn import ChunkGDNKernel, RowInnerGDN
    from torchtitan_models.models.qwen3_5.model.moe import StaticRoutedExperts
    from torchtitan_models.models.qwen3_5.model.vision import ImageSDPA, RowVisionEncoder
    from torchtitan_models.models.smolvlm2.model.model import CausalSDPA

    m = _model()
    kinds = [type(layer.attention.inner_attention) for layer in m.layers.values()]
    assert kinds.count(RowInnerGDN) == 3 and kinds.count(CausalSDPA) == 1
    assert all(isinstance(layer.attention.inner_attention.kernel, ChunkGDNKernel)
               for layer in m.layers.values() if isinstance(layer.attention.inner_attention, RowInnerGDN))
    assert all(isinstance(layer.feed_forward.routed_experts, StaticRoutedExperts) for layer in m.layers.values())
    assert isinstance(m.vision_encoder, RowVisionEncoder)
    assert all(isinstance(blk.attn.flex_attention, ImageSDPA) for blk in m.vision_encoder.layers.values())


def test_rows_are_independent_and_causal():
    m = _model()
    torch.manual_seed(1)
    tok = torch.randint(0, 1000, (2 * S,))
    pos = torch.arange(S).repeat(2)
    with torch.no_grad():
        both = m(tok, positions=pos)
        alone = m(tok[:S], positions=pos[:S])
        tok2 = tok.clone()
        tok2[S - 5:S] = 3  # change the tail of row 0
        tail = m(tok2, positions=pos)
    torch.testing.assert_close(both[:S], alone, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(both[:S - 5], tail[:S - 5], rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(both[S:], tail[S:], rtol=1e-4, atol=1e-4)


def test_training_backward_reaches_every_trainable_parameter():
    m = _model(router_aux_loss=False).train()
    tok = torch.randint(0, 1000, (S,))
    out = m(tok, positions=torch.arange(S))
    torch.nn.functional.cross_entropy(out[:-1].float(), tok[1:]).backward()
    no_grad = [n for n, p in m.named_parameters() if p.requires_grad and p.grad is None
               and not n.startswith("vision_encoder.")]  # text-only batch: the dummy image path still connects
    assert not no_grad, no_grad[:5]


def test_folded_sublayer_norms_match():
    """compile_mode="sublayers" runs each GDN-layer half's pre-norm inside the half: same output and gradients."""
    import copy

    from torchtitan_models.models.qwen3_5.model.model import _fold_sublayer_norms, _is_gdn_layer

    m = _model(router_aux_loss=False).train()
    folded = copy.deepcopy(m)
    gdn = [i for i, layer in folded.layers.items() if _is_gdn_layer(layer)]
    assert gdn
    for i in gdn:
        _fold_sublayer_norms(folded.layers[i])
    tok = torch.randint(0, 1000, (S,))
    grads = []
    for model in (m, folded):
        out = model(tok, positions=torch.arange(S))
        torch.nn.functional.cross_entropy(out[:-1].float(), tok[1:]).backward()
        grads.append((out.detach(), {n: p.grad for n, p in model.named_parameters() if p.grad is not None}))
    torch.testing.assert_close(grads[1][0], grads[0][0], rtol=1e-6, atol=1e-6)
    assert grads[1][1].keys() == grads[0][1].keys()
    assert any("attention_norm" in n for n in grads[1][1]) and any("ffn_norm" in n for n in grads[1][1])
    for n, g in grads[0][1].items():
        torch.testing.assert_close(grads[1][1][n], g, rtol=1e-5, atol=1e-6, msg=n)


def test_gdn_half_per_row_calls_match():
    """``gdn_rows_per_call``: the GDN half applied row by row equals one call on all rows."""
    from torchtitan_models.models.qwen3_5.model.model import _is_gdn_layer, _per_row_calls

    m = _model()
    layer = next(layer for layer in m.layers.values() if _is_gdn_layer(layer))
    x = torch.randn(3 * S, layer.attention_norm.weight.shape[0])
    with torch.no_grad():
        whole = layer.attention(x, None)
        rows = _per_row_calls(layer.attention, S)(x, None)
    torch.testing.assert_close(rows, whole, rtol=1e-5, atol=1e-6)


def test_head_major_gdn_stages_match():
    """With the NKI kernel, ``RowInnerGDN.run_stages`` feeds the kernel head-major: same result as torchtitan's path
    (on CPU the kernel's head-major entry runs the chunked rule)."""
    from torchtitan.models.common.attention.gdn import InnerGDN

    from torchtitan_models.models.qwen3_5.model.gdn import RowInnerGDN
    from torchtitan_models.models.qwen3_5.model.model import _is_gdn_layer

    m = _model(gdn_kernel="nki")
    layer = next(layer for layer in m.layers.values() if _is_gdn_layer(layer))
    inner = layer.attention.inner_attention
    assert isinstance(inner, RowInnerGDN)
    x = torch.randn(2 * S, layer.attention_norm.weight.shape[0])
    with torch.no_grad():
        new = layer.attention(x, None)
        inner.run_stages = lambda *a, **k: InnerGDN.run_stages(inner, *a, **k)
        old = layer.attention(x, None)
    torch.testing.assert_close(new, old, rtol=1e-5, atol=1e-6)
