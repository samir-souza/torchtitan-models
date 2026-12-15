"""Explicit chunked backward of the gated delta rule (the specification of the NKI GDN backward).

Same contract as ``gdn_nki.reference_fwd`` / nkilib ``gdn_cte``: q, k ``[B, Hk, S, Dk]`` (L2-normalized; q scaled
here by ``scale``), v ``[B, Hv, S, Dv]``, g (per-token log decay) and beta ``[B, Hv, S]``, zero initial state,
value head ``h`` reads key head ``h // (Hv / Hk)``.

Per chunk of ``C`` tokens (scaled queries; ``M_ij = exp(G_i - G_j)`` for ``i >= j``, else 0):

    G = cumsum(g)    E = exp(G)    L = exp(G_last)    W_j = exp(G_last - G_j)
    A = (beta_i M_ij k_i . k_j) strictly lower        T = (I + A)^-1
    delta = T (beta * v - (beta * E * k) S0)
    o     = (E * q) S0 + ((q k^T) * M) delta
    S1    = L S0 + (W * k)^T delta

``chunk_states`` runs the forward sweep and keeps every chunk's starting state ``S0``. ``gdn_backward`` runs the
reverse sweep: ``dS`` (zero after the last chunk: the final state is not an output) flows from chunk ``c`` to
``c - 1``, and each chunk's local gradients follow from the formulas above. ``dg`` is the reverse cumulative sum
of ``dG`` inside each chunk.
"""

from __future__ import annotations

import torch


def _chunks(x: torch.Tensor, chunk: int) -> torch.Tensor:
    """[B, H, S, ...] -> [B, H, N, C, ...]."""
    b, h, s = x.shape[:3]
    return x.reshape(b, h, s // chunk, chunk, *x.shape[3:])


def _prepare(q, k, v, g, beta, scale, chunk):
    rep = v.shape[1] // q.shape[1]
    qs = _chunks((q.float() * scale).repeat_interleave(rep, 1), chunk)
    ks = _chunks(k.float().repeat_interleave(rep, 1), chunk)
    vs, gs, bs = (_chunks(x.float(), chunk) for x in (v, g, beta))
    G = gs.cumsum(-1)
    c = qs.shape[-2]
    tri = torch.tril(torch.ones(c, c, dtype=torch.bool, device=q.device))
    M = torch.where(tri, G[..., :, None] - G[..., None, :], -torch.inf).exp()          # [B,H,N,C,C]
    A = (bs[..., :, None] * M * (ks @ ks.transpose(-1, -2))).tril(-1)
    eye = torch.eye(c, dtype=torch.float32, device=q.device)
    T = torch.linalg.solve_triangular(eye + A, eye.expand_as(A), upper=False)          # (I + A)^-1
    return rep, qs, ks, vs, gs, bs, G, M, A, T


def chunk_states(q, k, v, g, beta, scale: float, chunk: int = 128):
    """Forward sweep: output ``[B, Hv, S, Dv]`` (fp32) and each chunk's starting state ``[B, Hv, N, Dk, Dv]``."""
    rep, qs, ks, vs, gs, bs, G, M, A, T = _prepare(q, k, v, g, beta, scale, chunk)
    E, L, W = G.exp(), G[..., -1].exp(), (G[..., -1:] - G).exp()
    b_, h, n, c, dk = qs.shape
    dv = vs.shape[-1]
    S = qs.new_zeros(b_, h, dk, dv)
    states, outs = [], []
    for i in range(n):
        states.append(S)
        delta = T[:, :, i] @ (bs[:, :, i, :, None] * vs[:, :, i]
                              - (ks[:, :, i] * (bs[:, :, i] * E[:, :, i])[..., None]) @ S)
        outs.append((qs[:, :, i] * E[:, :, i, :, None]) @ S
                    + ((qs[:, :, i] @ ks[:, :, i].transpose(-1, -2)) * M[:, :, i]) @ delta)
        S = L[:, :, i, None, None] * S + (ks[:, :, i] * W[:, :, i, :, None]).transpose(-1, -2) @ delta
    out = torch.stack(outs, 2).reshape(b_, h, n * c, dv)
    return out, torch.stack(states, 2)


def gdn_backward(q, k, v, g, beta, scale: float, grad_out: torch.Tensor, chunk: int = 128):
    """Gradients (dq, dk, dv, dg, dbeta) of ``sum(grad_out * out)``; shapes and dtypes of the inputs."""
    rep, qs, ks, vs, gs, bs, G, M, A, T = _prepare(q, k, v, g, beta, scale, chunk)
    _, S0s = chunk_states(q, k, v, g, beta, scale, chunk)
    E, L, W = G.exp(), G[..., -1].exp(), (G[..., -1:] - G).exp()
    dO = _chunks(grad_out.float(), chunk)
    b_, h, n, c, dk = qs.shape
    tri = torch.tril(torch.ones(c, c, dtype=torch.bool, device=q.device))
    strict = torch.tril(tri, -1)
    dS = qs.new_zeros(b_, h, dk, vs.shape[-1])
    dq, dkk, dvv, dG, dbeta = (torch.zeros_like(x) for x in (qs, ks, vs, gs, bs))
    for i in reversed(range(n)):
        q_, k_, v_, b, Ti, Mi, S0 = qs[:, :, i], ks[:, :, i], vs[:, :, i], bs[:, :, i], T[:, :, i], M[:, :, i], S0s[:, :, i]
        Ei, Li, Wi, dOi = E[:, :, i], L[:, :, i], W[:, :, i], dO[:, :, i]
        Kb = k_ * (b * Ei)[..., None]
        delta = Ti @ (b[..., None] * v_ - Kb @ S0)
        QK = (q_ @ k_.transpose(-1, -2)) * Mi
        KK = k_ @ k_.transpose(-1, -2)
        # output
        dQKm = (dOi @ delta.transpose(-1, -2)) * tri          # d(QK), lower incl. diagonal
        d_delta = QK.transpose(-1, -2) @ dOi + (k_ * Wi[..., None]) @ dS
        dq_i = (dOi @ S0.transpose(-1, -2)) * Ei[..., None] + (dQKm * Mi) @ k_
        dk_i = (dQKm * Mi).transpose(-1, -2) @ q_
        dM = dQKm * (q_ @ k_.transpose(-1, -2))
        dE = ((dOi @ S0.transpose(-1, -2)) * q_).sum(-1)
        dS0 = (q_ * Ei[..., None]).transpose(-1, -2) @ dOi + Li[..., None, None] * dS
        # state update S1 = L S0 + (W k)^T delta
        dkW = delta @ dS.transpose(-1, -2)                     # d(W * k), [C, Dk]
        dk_i = dk_i + dkW * Wi[..., None]
        dW = (dkW * k_).sum(-1)
        dL = (S0 * dS).sum((-1, -2))
        # delta = T b, b = beta * v - Kb S0
        db = Ti.transpose(-1, -2) @ d_delta
        dv_i = b[..., None] * db
        dbeta_i = (db * v_).sum(-1)
        dKb = -(db @ S0.transpose(-1, -2))
        dS0 = dS0 + Kb.transpose(-1, -2) @ (-db)
        dk_i = dk_i + dKb * (b * Ei)[..., None]
        dbE = (dKb * k_).sum(-1)
        dbeta_i = dbeta_i + dbE * Ei
        dE = dE + dbE * b
        # T = (I + A)^-1: dA = -db delta^T on the strictly lower part
        dA = -(db @ delta.transpose(-1, -2)) * strict
        dbeta_i = dbeta_i + (dA * Mi * KK).sum(-1)
        dM = dM + dA * b[..., None] * KK
        dKK = dA * b[..., None] * Mi
        dk_i = dk_i + dKK @ k_ + dKK.transpose(-1, -2) @ k_
        # G: M_ij = exp(G_i - G_j), E = exp(G), L = exp(G_last), W_j = exp(G_last - G_j)
        dMM = dM * Mi
        dG_i = dMM.sum(-1) - dMM.sum(-2) + dE * Ei - dW * Wi
        dG_i[..., -1] += dL * Li + (dW * Wi).sum(-1)
        dq[:, :, i], dkk[:, :, i], dvv[:, :, i], dG[:, :, i], dbeta[:, :, i] = dq_i, dk_i, dv_i, dG_i, dbeta_i
        dS = dS0
    dg = dG.flip(-1).cumsum(-1).flip(-1)                       # G = cumsum(g)
    flat = lambda x: x.reshape(b_, h, n * c, *x.shape[4:])  # noqa: E731
    dq, dkk = flat(dq) * scale, flat(dkk)
    hk = q.shape[1]
    dq = dq.reshape(b_, hk, rep, n * c, dk).sum(2)            # GQA: sum over the value heads sharing a key head
    dkk = dkk.reshape(b_, hk, rep, n * c, dk).sum(2)
    return (dq.to(q.dtype), dkk.to(k.dtype), flat(dvv).to(v.dtype), flat(dg).reshape(g.shape).to(g.dtype),
            flat(dbeta).reshape(beta.shape).to(beta.dtype))
