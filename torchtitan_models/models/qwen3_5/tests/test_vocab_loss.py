"""``VocabChunkedLoss`` vs torchtitan's ``ChunkedLossWrapper``: loss, hidden-state gradient, head gradient.

Single process (plain head) and two CPU processes with the head under FSDP2 (``Shard(0)``), where each vocabulary
piece is gathered from both ranks' shards. Ignored labels (-100) and the global token-count normalization included.
"""

from __future__ import annotations

import os
import socket

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

T, D, V = 48, 16, 64


def _losses(num_chunks=4, vocab_chunks=4):
    from torchtitan.components.loss import ChunkedLossWrapper, CrossEntropyLoss

    from torchtitan_models.models.qwen3_5.vocab_loss import VocabChunkedLoss

    ref = ChunkedLossWrapper.Config(num_chunks=num_chunks, loss_fn=CrossEntropyLoss.Config()).build()
    new = VocabChunkedLoss.Config(num_chunks=num_chunks, vocab_chunks=vocab_chunks,
                                  loss_fn=CrossEntropyLoss.Config()).build()
    return ref, new


def _inputs(seed):
    g = torch.Generator().manual_seed(seed)
    h = torch.randn(T, D, generator=g)
    labels = torch.randint(0, V, (T,), generator=g)
    labels[::7] = -100
    return h, labels


def _run(loss, head, h, labels, count):
    loss.set_lm_head(head)
    head.zero_grad(set_to_none=True)
    x = h.clone().requires_grad_()
    out, _ = loss(x, labels, count)
    out.backward()
    return out.detach(), x.grad


def test_vocab_chunked_loss_matches_chunked_loss():
    torch.manual_seed(0)
    head = torch.nn.Linear(D, V, bias=False)
    h, labels = _inputs(1)
    count = torch.tensor(float((labels != -100).sum() * 2))  # as if another rank had as many tokens
    ref, new = _losses()
    l_ref, dh_ref = _run(ref, head, h, labels, count)
    gw_ref = head.weight.grad.clone()
    l_new, dh_new = _run(new, head, h, labels, count)
    torch.testing.assert_close(l_new, l_ref, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(dh_new, dh_ref, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(head.weight.grad, gw_ref, rtol=1e-5, atol=1e-6)


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _fsdp_worker(rank: int, port: int, out: dict) -> None:
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=2)
    try:
        from torch.distributed.device_mesh import init_device_mesh
        from torch.distributed.fsdp import fully_shard

        torch.manual_seed(0)
        full = torch.nn.Linear(D, V, bias=False)                    # same weights on both ranks
        h, labels = _inputs(10 + rank)
        count = torch.tensor(float((labels != -100).sum()))
        dist.all_reduce(count)
        ref, new = _losses()
        l_ref, dh_ref = _run(ref, full, h, labels, count)
        gw_ref = full.weight.grad.clone()
        dist.all_reduce(gw_ref)                                     # the head sees both ranks' tokens

        head = torch.nn.Linear(D, V, bias=False)
        head.load_state_dict(full.state_dict())
        fully_shard(head, mesh=init_device_mesh("cpu", (2,)))
        l_new, dh_new = _run(new, head, h, labels, count)
        g_local = head.weight.grad.to_local()
        out[rank] = {"loss": float((l_new - l_ref).abs()), "dh": float((dh_new - dh_ref).abs().max()),
                     "dw": float((g_local - gw_ref[rank * V // 2:(rank + 1) * V // 2]).abs().max())}
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="needs gloo")
def test_vocab_chunked_loss_under_fsdp():
    port = _free_port()
    with mp.Manager() as manager:
        out = manager.dict()
        mp.start_processes(_fsdp_worker, args=(port, out), nprocs=2, start_method="spawn", join=True)
        res = dict(out)
    assert sorted(res) == [0, 1]
    for rank, r in res.items():
        for key, v in r.items():
            assert v < 1e-5, (rank, key, r)
