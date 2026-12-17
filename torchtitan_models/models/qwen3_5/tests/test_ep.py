"""Static-capacity expert parallelism (``StaticRoutedExperts._experts_ep``) vs the single-process experts.

Two CPU processes (gloo), fp32. Every rank routes its own tokens; with EP each rank keeps half the experts and the
capacity buffer moves through an equal-split all-to-all. Per rank, the output and the input gradient must equal the
same tokens through the full (unsharded) experts; the local expert-weight gradient must equal the slice of the
full-weight gradient summed over ranks. Capacity factor 1.0 with skewed routing, so dropped assignments are covered.
"""

from __future__ import annotations

import os
import socket

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

WORLD, E, D, F, T, K = 2, 8, 16, 24, 40, 2


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _worker(rank: int, port: int, out: dict) -> None:
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=WORLD)
    try:
        from torchtitan_models.models.qwen3_5.tests.test_kernels import _experts

        full = _experts(e=E, d=D, f=F, capacity_factor=1.0)          # same weights on every rank (seeded)
        g = torch.Generator().manual_seed(100 + rank)
        x = torch.randn(T, D, generator=g)
        skew = torch.tensor([4.0] + [1.0] * (E - 1))                 # expert 0 overflows its capacity
        ids = torch.stack([torch.multinomial(skew, K, generator=g) for _ in range(T)])
        scores = torch.rand(T, K, generator=g)
        up = torch.randn(T, D, generator=g)

        x_ref = x.clone().requires_grad_()
        (full(x_ref, scores, ids, torch.bincount(ids.flatten(), minlength=E)) * up).sum().backward()
        ref_dropped = full.last_dropped

        ep = _experts(e=E, d=D, f=F, capacity_factor=1.0)
        el = E // WORLD
        with torch.no_grad():
            ep.w13.weight = torch.nn.Parameter(ep.w13.weight[rank * el:(rank + 1) * el].clone())
            ep.w2.weight = torch.nn.Parameter(ep.w2.weight[rank * el:(rank + 1) * el].clone())
        ep.ep_group = dist.group.WORLD
        x_ep = x.clone().requires_grad_()
        y = ep(x_ep, scores, ids, torch.bincount(ids.flatten(), minlength=E))
        (y * up).sum().backward()

        y_ref = full(x, scores, ids, torch.bincount(ids.flatten(), minlength=E)).detach()
        grads = {}
        for name in ("w13", "w2"):
            g_full = getattr(full, name).weight.grad.clone()
            dist.all_reduce(g_full)                                   # experts see every rank's tokens
            grads[name] = float((getattr(ep, name).weight.grad - g_full[rank * el:(rank + 1) * el]).abs().max())
        out[rank] = {"out": float((y.detach() - y_ref).abs().max()), "in_grad": float((x_ep.grad - x_ref.grad).abs().max()),
                     "dropped": (ep.last_dropped, ref_dropped), **grads}
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="needs gloo")
def test_static_ep_matches_unsharded_experts():
    port = _free_port()
    with mp.Manager() as manager:
        out = manager.dict()
        mp.start_processes(_worker, args=(port, out), nprocs=WORLD, start_method="spawn", join=True)
        res = dict(out)
    assert sorted(res) == list(range(WORLD))
    for rank, r in res.items():
        assert r["dropped"][0] == r["dropped"][1] > 0, (rank, r)
        for key in ("out", "in_grad", "w13", "w2"):
            assert r[key] < 1e-5, (rank, key, r)


def _pairs_worker(rank: int, port: int, out: dict, routing: str, path: str) -> None:
    """``ep_ranks_per_token`` (one copy per destination rank) vs the unsharded experts, dropless. ``path="nki"``:
    the gather-kernel composition (``_forward_nki_pairs``; on CPU its ops run the torch references)."""
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=WORLD)
    try:
        from torchtitan_models.models.qwen3_5.tests.test_kernels import _experts

        g = torch.Generator().manual_seed(100 + rank)
        x = torch.randn(T, D, generator=g)
        if routing == "contiguous":            # the fake balanced gate: token t -> experts tK .. tK+K-1 (mod E)
            ids = torch.arange(T * K).view(T, K) % E
        else:
            ids = torch.stack([torch.randperm(E, generator=g)[:K] for _ in range(T)])
        scores = torch.rand(T, K, generator=g)
        up = torch.randn(T, D, generator=g)
        full = _experts(e=E, d=D, f=F, capacity_factor=None)
        x_ref = x.clone().requires_grad_()
        s_ref = scores.clone().requires_grad_()
        (full(x_ref, s_ref, ids, torch.bincount(ids.flatten(), minlength=E)) * up).sum().backward()
        ep = _experts(e=E, d=D, f=F, capacity_factor=None)
        el = E // WORLD
        with torch.no_grad():
            ep.w13.weight = torch.nn.Parameter(ep.w13.weight[rank * el:(rank + 1) * el].clone())
            ep.w2.weight = torch.nn.Parameter(ep.w2.weight[rank * el:(rank + 1) * el].clone())
        ep.ep_group, ep.ep_ranks_per_token = dist.group.WORLD, float(min(K, WORLD))
        x_ep = x.clone().requires_grad_()
        s_ep = scores.clone().requires_grad_()
        if path == "nki":
            y = ep._forward_nki_pairs(x_ep, s_ep, ids)
        elif path == "nki_chunked":  # ep_chunks=2: independent token chunks, concatenated
            y = torch.cat([ep._forward_nki_pairs(x, s, i) for x, s, i in zip(x_ep.chunk(2), s_ep.chunk(2), ids.chunk(2))])
        else:
            y = ep(x_ep, s_ep, ids, torch.bincount(ids.flatten(), minlength=E))
        (y * up).sum().backward()
        y_ref = full(x, scores, ids, torch.bincount(ids.flatten(), minlength=E)).detach()
        res = {"out": float((y.detach() - y_ref).abs().max()), "in_grad": float((x_ep.grad - x_ref.grad).abs().max()),
               "score_grad": float((s_ep.grad - s_ref.grad).abs().max()), "dropped": ep.last_dropped}
        for name in ("w13", "w2"):
            g_full = getattr(full, name).weight.grad.clone()
            dist.all_reduce(g_full)
            res[name] = float((getattr(ep, name).weight.grad - g_full[rank * el:(rank + 1) * el]).abs().max())
        out[rank] = res
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="needs gloo")
@pytest.mark.parametrize("path", ["pytorch", "nki", "nki_chunked"])
@pytest.mark.parametrize("routing", ["contiguous", "random"])
def test_ep_one_copy_per_destination_matches_unsharded(routing, path):
    port = _free_port()
    with mp.Manager() as manager:
        out = manager.dict()
        mp.start_processes(_pairs_worker, args=(port, out, routing, path), nprocs=WORLD, start_method="spawn", join=True)
        res = dict(out)
    for rank, r in res.items():
        assert r["dropped"] == 0, (rank, r)
        for key in ("out", "in_grad", "score_grad", "w13", "w2"):
            assert r[key] < 1e-5, (rank, key, r)
