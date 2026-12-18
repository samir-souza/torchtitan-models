"""CPU unit tests for the Neuron / CPU seams: chunked GDN, static-capacity experts, row / image attention."""

from __future__ import annotations

import pytest
import torch


def _gdn_inputs(b, s, h, kd, vd, gscale, *, correlated=False, seed=0):
    from torchtitan_models.models.qwen3_5.model.gdn import l2norm

    g = torch.Generator().manual_seed(seed)
    k = torch.randn(b, s, h, kd, generator=g, dtype=torch.float64)
    if correlated:  # nearly parallel keys + high beta: large in-chunk system entries (as real Qwen3.5 inputs)
        k = k * 0.15 + torch.randn(b, 1, h, kd, generator=g, dtype=torch.float64)
    q = l2norm(torch.randn(b, s, h, kd, generator=g, dtype=torch.float64)) * kd**-0.5
    k = l2norm(k)
    v = torch.randn(b, s, h, vd, generator=g, dtype=torch.float64)
    gate = -torch.rand(b, s, h, generator=g, dtype=torch.float64) * gscale
    beta = 0.5 + 0.5 * torch.rand(b, s, h, generator=g, dtype=torch.float64) if correlated else \
        torch.rand(b, s, h, generator=g, dtype=torch.float64)
    return q, k, v, gate, beta


@pytest.mark.parametrize("shape", [(2, 64, 2, 8, 8, 0.1), (2, 150, 3, 16, 12, 0.5), (1, 256, 2, 128, 128, 0.05),
                                   (1, 200, 2, 32, 32, 3.0)])
def test_chunked_gdn_matches_recurrence(shape):
    from torchtitan_models.models.qwen3_5.model.gdn import gated_delta_rule_chunked, gated_delta_rule_recurrent

    q, k, v, g, beta = _gdn_inputs(*shape)
    ref = gated_delta_rule_recurrent(q, k, v, g, beta)
    out = gated_delta_rule_chunked(q.float(), k.float(), v.float(), g.float(), beta.float()).double()
    assert float((out - ref).norm() / ref.norm()) < 2e-6


def test_chunked_gdn_stays_accurate_on_ill_conditioned_chunks():
    """Correlated keys + high beta: a single 64-wide Neumann product diverges here (rel. error ~1e25); the blocked
    inverse stays at the fp32 limit of this ill-conditioned system (~2e-5)."""
    from torchtitan_models.models.qwen3_5.model.gdn import gated_delta_rule_chunked, gated_delta_rule_recurrent

    q, k, v, g, beta = _gdn_inputs(1, 256, 2, 64, 64, 0.01, correlated=True)
    ref = gated_delta_rule_recurrent(q, k, v, g, beta)
    out = gated_delta_rule_chunked(q.float(), k.float(), v.float(), g.float(), beta.float()).double()
    assert float((out - ref).norm() / ref.norm()) < 1e-4


def test_strict_lower_inverse():
    from torchtitan_models.models.qwen3_5.model.gdn import _strict_lower_inverse

    n = torch.empty(3, 64, 64).uniform_(-0.8, 0.8).tril(-1)
    ref = torch.linalg.inv(torch.eye(64, dtype=torch.float64) - n.double())
    torch.testing.assert_close(_strict_lower_inverse(n).double(), ref, rtol=1e-4, atol=1e-4)


def _experts(e=8, d=16, f=24, capacity_factor=None):
    from torchtitan.models.common.config_utils import make_routed_experts_config

    from torchtitan_models.models.qwen3_5.model.moe import StaticRoutedExperts

    init = {name: torch.nn.init.normal_ for name in ("w1_EFD", "w2_EDF", "w3_EFD")}
    base = make_routed_experts_config(dim=d, hidden_dim=f, num_experts=e, top_k=2, param_init=init, enable_ep=False)
    from torchtitan_models.models.qwen3_5.model.flavors import _fields

    cfg = StaticRoutedExperts.Config(**_fields(base), capacity_factor=capacity_factor)
    torch.manual_seed(0)
    mod = cfg.build()
    with torch.no_grad():
        mod.w13.weight.normal_(0, 0.1)
        mod.w2.weight.normal_(0, 0.1)
    return mod


def _naive(mod, x, scores, ids):
    w13, w2 = mod.w13.weight, mod.w2.weight
    out = torch.zeros_like(x)
    for t in range(x.shape[0]):
        for j in range(ids.shape[1]):
            e = int(ids[t, j])
            h = torch.nn.functional.silu(w13[e, 0] @ x[t]) * (w13[e, 1] @ x[t])
            out[t] += scores[t, j] * (w2[e] @ h)
    return out


def test_static_experts_match_naive_routing():
    mod = _experts()
    t = 40
    x = torch.randn(t, 16)
    ids = torch.stack([torch.randperm(8)[:2] for _ in range(t)])
    scores = torch.rand(t, 2)
    out = mod(x, scores, ids, torch.bincount(ids.flatten(), minlength=8))
    torch.testing.assert_close(out, _naive(mod, x, scores, ids), rtol=1e-5, atol=1e-5)
    assert mod.last_dropped == 0


def test_static_experts_drop_past_capacity():
    mod = _experts(capacity_factor=1.0)  # C = T * K / E = 10 slots for T = 40
    x = torch.randn(40, 16)
    ids = torch.zeros(40, 2, dtype=torch.long)
    ids[:, 1] = torch.arange(40) % 7 + 1  # every token picks expert 0: 30 of its 40 assignments overflow
    scores = torch.rand(40, 2)
    out = mod(x, scores, ids, torch.bincount(ids.flatten(), minlength=8))
    assert mod.last_dropped == 30
    keep = torch.arange(40) < 10  # expert 0 keeps its first 10 tokens (token order)
    ref = _naive(mod, x, scores * torch.stack([keep.float(), torch.ones(40)], 1), ids)
    torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("routing", ["random", "overflow"])
def test_slot_dispatch_matches_default_path(routing):
    """The NKI-kernel dispatch / combine composition (``dispatch_kernel="nki"``; on CPU its ops run the torch
    references) gives the default path's output and gradients, including dropped assignments."""
    mod = _experts(capacity_factor=1.0)
    t = 64
    if routing == "random":
        ids = torch.stack([torch.randperm(8)[:2] for _ in range(t)])
    else:  # every token picks expert 0: 48 of its 64 assignments overflow C = 16
        ids = torch.stack([torch.zeros(t, dtype=torch.long), torch.arange(t) % 7 + 1], 1)
    x0, s0 = torch.randn(t, 16), torch.rand(t, 2)
    grads = []
    for path in ("default", "slots"):
        x, s = x0.clone().requires_grad_(), s0.clone().requires_grad_()
        mod.zero_grad()
        if path == "default":
            out = mod(x, s, ids, torch.bincount(ids.flatten(), minlength=8))
        else:
            out = mod._forward_nki_dispatch(x, s, ids)
        (out * torch.linspace(-1, 1, 16)).sum().backward()
        grads.append((out.detach(), x.grad, s.grad, mod.w13.weight.grad.clone(), mod.w2.weight.grad.clone()))
    for a, b in zip(*grads):
        torch.testing.assert_close(b, a, rtol=1e-5, atol=1e-5)


def test_image_sdpa_is_per_image():
    from torchtitan_models.models.qwen3_5.model.vision import ImageSDPA

    attn = ImageSDPA.Config(patches_per_image=16).build()
    q, k, v = (torch.randn(32, 2, 8) for _ in range(3))
    both, first = attn(q, k, v), attn(q[:16], k[:16], v[:16])
    torch.testing.assert_close(both[:16], first)
    assert attn(q[:4], k[:4], v[:4]).shape == (4, 2, 8)  # text-only batches: one small dummy image


def test_explicit_gdn_backward_matches_autograd():
    """The NKI backward's specification (``gdn_bwd``) vs autograd of the reference forward: GQA, 2 chunks."""
    import torch.nn.functional as F

    from torchtitan_models.models.qwen3_5.model import gdn_bwd
    from torchtitan_models.models.qwen3_5.model.gdn import l2norm
    from torchtitan_models.models.qwen3_5.kernels.gdn_nki import reference_fwd

    gen = torch.Generator().manual_seed(0)
    b, hk, hv, s, d = 1, 2, 4, 256, 32
    scale = d ** -0.5
    q = l2norm(torch.randn(b, hk, s, d, generator=gen)).requires_grad_()
    k = l2norm(torch.randn(b, hk, s, d, generator=gen)).requires_grad_()
    v = torch.randn(b, hv, s, d, generator=gen).requires_grad_()
    g = (-F.softplus(torch.randn(b, hv, s, generator=gen)) * 0.3 - 0.01).requires_grad_()
    beta = torch.sigmoid(torch.randn(b, hv, s, generator=gen)).requires_grad_()
    out = reference_fwd(q, k, v, g, beta, scale)
    out_c, _ = gdn_bwd.chunk_states(q.detach(), k.detach(), v.detach(), g.detach(), beta.detach(), scale)
    torch.testing.assert_close(out_c, out.detach(), rtol=1e-5, atol=1e-5)
    up = torch.randn(out.shape, generator=gen)
    want = torch.autograd.grad((out * up).sum(), (q, k, v, g, beta))
    got = gdn_bwd.gdn_backward(q.detach(), k.detach(), v.detach(), g.detach(), beta.detach(), scale, up)
    for name, a, w in zip(("dq", "dk", "dv", "dg", "dbeta"), got, want):
        assert float((a - w).norm() / w.norm()) < 1e-5, name


def test_fused_attention_reference_matches_stock():
    """``kernels.nki_attn_fused`` (its PyTorch reference off Neuron) == torchtitan's ``Qwen35Attention`` forward and
    every gradient, CPU fp32, on the real model's attention shapes."""
    import copy
    import types

    from torchtitan_models.models.qwen3_5.kernels import nki_attn_fused
    from torchtitan_models.models.qwen3_5.model import build_model_config

    seq, rows = 256, 2
    cfg = build_model_config("35B-A3B", seq_len=seq, layers=4, vision_layers=1, capacity_factor=1.0,
                             router_aux_loss=False)
    with torch.device("meta"):
        stock = cfg.layers[3].attention.build()
    stock.to_empty(device="cpu")
    torch.manual_seed(0)
    stock.init_states()
    for p in stock.parameters():
        torch.nn.init.normal_(p, std=0.02 if p.ndim > 1 else 0.3)
    fused = copy.deepcopy(stock)
    fused.forward = types.MethodType(nki_attn_fused.fused_attention_forward, fused)
    x, up = torch.randn(rows * seq, 2048), torch.randn(rows * seq, 2048)
    pos = torch.arange(seq).repeat(rows)
    res = []
    for a in (stock, fused):
        xi = x.clone().requires_grad_()
        a(xi, None, pos).backward(up)
        res.append([xi.grad] + [p.grad for p in a.parameters()])
    for g_s, g_f in zip(*res):
        assert float((g_f - g_s).norm() / g_s.norm()) < 1e-5
    out_s, out_f = stock(x, None, pos), fused(x, None, pos)
    assert float((out_f - out_s).norm() / out_s.norm()) < 1e-5


def test_attn_fused_config():
    from torchtitan.models.qwen3_5.model import OffsetRMSNorm

    from torchtitan_models.models.qwen3_5.model import build_model_config
    from torchtitan_models.models.qwen3_5.model.attention import NkiOffsetRMSNorm, RowQwen35Attention

    base = build_model_config("debugmodel_moe", seq_len=64, image_size=64)
    cfg = build_model_config("debugmodel_moe", seq_len=64, image_size=64, attn_fused=True)
    full = [i for i, layer in enumerate(cfg.layers) if isinstance(layer.attention, RowQwen35Attention.Config)]
    assert full and all(type(cfg.layers[i].attention_norm) is NkiOffsetRMSNorm.Config for i in full)
    assert all(type(layer.attention_norm) is OffsetRMSNorm.Config for i, layer in enumerate(cfg.layers) if i not in full)
    with torch.device("meta"):
        assert list(base.build().state_dict()) == list(cfg.build().state_dict())
