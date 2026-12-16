# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License").
# You may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Derived from nkilib.experimental.gdn.gdn_cte_schur / gdn_cte_utils (Apache-2.0, Amazon.com, Inc.);
# restructured and optimized for the Qwen3.5 training shape.
# Created by Neuron Agentic Development (NAD)

"""Chunked gated-delta-rule (GDN) forward for Trainium2: a faster drop-in for nkilib's ``gdn_cte`` (Schur).

Same math and the same bf16 rounding points as nkilib's Schur path, so the output agrees with nkilib's to ~1e-5
(relative), far inside bf16 noise. What differs is how the work is laid out on the engines:

* GQA SHARING. The value heads that read one key head form a "lane group": q/k are loaded once per chunk and
  ``k^T k`` / ``q k^T`` are computed once for the whole group.
* BATCHED ELEMENTWISE. Every per-chunk (CHUNK, 1) gate column is computed for a whole unit of chunks at once
  (``[CHUNK, NG]`` tiles), and the merge levels evacuate PSUM four chunks per instruction (one PSUM bank).
* MASK-ON-EVACUATION MERGE. With Inv block diagonal at the level's block size, ``Mid = (Inv R)^T`` (R = -A * off)
  equals ``(-off)^T * (A^T Inv^T)``. A's diagonal is never read, so it is set to exactly 1 (one GpSimd
  ``affine_select``); then masking ``A'^T Inv^T`` with ``(-off)^T + I`` yields ``MidP = I + Mid`` in ONE vector
  evacuation, and both orientations of the next level are single matmuls with no identity accumulate:
  ``Inv_T' = Inv^T MidP`` and ``Inv' = MidP^T Inv``. Level 0 (Inv = I) needs no merge matmul at all. All sums
  involved have disjoint supports, so the results are bit-identical to nkilib's adds.
* GATE SPREAD ON THE TENSOR ENGINE. ``M = exp(log_G[t] - log_G[s])`` is one scalar-engine ``exp(-x + col)``
  straight out of PSUM, where ``x = spread(log_G) + 1e9 * upper`` is built by bf16 matmuls (an exact 3-way bf16
  split of the fp32 log gate, plus a shared mask matmul). ``W_T`` is a DMA transpose (no engine time).
* STATE IN PSUM. ``S' = I @ (G_last * S) + ((G_last/G) k)^T delta`` accumulates in PSUM (an fp32 identity matmul
  plus the contribution), so the reference's two state STTs become two evacuations (fp32 decayed, bf16 operand).
* SOFTWARE PIPELINE IN PROGRAM ORDER. Work is split into units (lane group x chunk group). Unit u's recurrence
  (sequential over chunks) is emitted interleaved, instruction group by instruction group, with unit u+1's
  state-independent work (loads, gate columns, stage 1, the inverse), so the engines -- which execute largely
  in program order -- always have independent work beside the sequential chain. The first and last units are
  short (``edge_group``) to shorten the pipeline fill and drain.

Restrictions: Dk == Dv == 128, S a multiple of 128, the Hv / Hk value heads of a key head on one shard (true for B * Hv divisible by 2 * Hv / Hk), q/k L2-normalized
(as nkilib). Measured at B=1, Hk=16, Hv=32, S=4096 (trn2, LNC=2, profile device time): ~2.17 ms vs nkilib's
~4.11 ms; ~2.22 ms bit-identical to nkilib with ``w_dma=0``.
"""

from typing import Optional

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from nkilib.core.utils.kernel_assert import kernel_assert

CHUNK = 128
N_LEVELS = 7  # merge levels for block sizes 1, 2, 4, ..., 64
QUAD = 4  # chunks per PSUM-bank-wide evacuation ([128, 4 * 128] fp32 = one 2 KiB bank)

P_UPPER = 0  # +1e9 on the strict upper triangle (added to the log-gate spread before exp(-x + col))
P_EYE = 1
P_MIDMASK = 2  # 2 + l: (-off_l)^T + I -- the masked evacuation of A'^T Inv^T is then I + Mid directly
P_INV1 = P_MIDMASK + N_LEVELS  # I - off_0 (natural orientation): Inv after level 0 is A' * this
P_SEL_LAST = P_INV1 + 1  # stationary that broadcasts partition CHUNK-1 to every partition
N_PLANES = P_SEL_LAST + 1
_BIG = 1.0e9


def _off_mask(block: int) -> np.ndarray:
    """Merge-level off-block mask: rows of the Q half against columns of the P half of each 2*block pair."""
    off = np.zeros((CHUNK, CHUNK), dtype=np.float32)
    for base in range(0, CHUNK, 2 * block):
        off[base + block:base + 2 * block, base:base + block] = 1.0
    return off


def build_mask_pack() -> np.ndarray:
    """(N_PLANES, CHUNK, CHUNK) fp32 constant planes this kernel reads (build once on the host)."""
    planes = np.zeros((N_PLANES, CHUNK, CHUNK), dtype=np.float32)
    idx = np.arange(CHUNK)
    eye = np.eye(CHUNK, dtype=np.float32)
    planes[P_UPPER] = (idx[None, :] > idx[:, None]).astype(np.float32) * _BIG
    planes[P_EYE] = eye
    for level in range(N_LEVELS):
        planes[P_MIDMASK + level] = eye - _off_mask(2 ** level).T
    planes[P_INV1] = eye - _off_mask(1)
    planes[P_SEL_LAST, CHUNK - 1, :] = 1.0
    return np.ascontiguousarray(planes)


@nki.jit
def gdn_fwd(
    query: nl.NkiTensor,
    key: nl.NkiTensor,
    value: nl.NkiTensor,
    g_log: nl.NkiTensor,
    beta: nl.NkiTensor,
    scale: float = 1.0,
    mask_pack: Optional[nl.NkiTensor] = None,
    recurrent_state: Optional[nl.NkiTensor] = None,
    group_size: int = 16,
    split_bcast: int = 1,
    w_dma: int = 1,
    kh_group: int = 1,
    p2_engine: int = 0,
    p3_engine: int = 0,
    so_engine: int = 1,
    delta_engine: int = 0,
    pipeline: int = 1,
    kt_engine: int = 0,
    bv_engine: int = 0,
    rec_fine: int = 1,
    st_engine: int = 2,
    edge_group: int = 8,
    exact_a: int = 1,
):
    """Chunked GDN forward; same contract as ``nkilib.experimental.gdn.gdn_cte`` (Schur).

    Args:
        query: [B, Hk, S, 128] bf16, L2-normalized (sets the compute dtype).
        key: [B, Hk, S, 128] bf16, L2-normalized.
        value: [B, Hv, S, 128] bf16; Hv a multiple of Hk (value head h reads key head h // (Hv // Hk)).
        g_log: [B, Hv, S] fp32 per-token log decay (<= 0).
        beta: [B, Hv, S] fp32 update strength.
        scale: query scale, applied on device.
        mask_pack: [N_PLANES, 128, 128] fp32 from ``build_mask_pack()`` (this module's, not nkilib's).
        recurrent_state: optional [B, Hv, 128, 128] fp32 initial state (aliased to the second output).
        group_size: chunks per unit (level-major inside a unit; a residual unit takes the remainder).
        split_bcast: build the fp32 log-gate spread from an exact 3-way bf16 split (3 bf16 matmuls) instead of
            one fp32 matmul.
        w_dma: 1 -> W_T = DMA transpose of bf16(scale * QK * M) (no engine time); 0 -> nkilib's fp32 product,
            tensor-engine fp32 transpose and scaled scalar-engine evacuation (bit-identical W_T).
        kh_group: key heads per lane group (lanes = kh_group * Hv / Hk independent recurrences in flight).
        p2_engine / p3_engine: bit l set -> merge level l's Inv_T' / Inv' PSUM evacuation on the vector engine,
            else the scalar engine.
        so_engine: 1 -> the bf16 state operand is evacuated by the vector engine, 0 -> scalar engine.
        delta_engine: 1 -> stage-3 delta evacuation on the vector engine, 0 -> scalar engine.
        pipeline: 0 none; 1 unit u's recurrence interleaved with unit u+1's state-independent work; 2 the
            prologue prepares units 0 and 1 together, then recurrence(u) || preparation(u+2) (program order).
        rec_fine: the recurrence yields between its dependent instructions (finer program-order interleave).
        exact_a: 1 forms A = (M * KK) * beta in nkilib's fp32 association (two vector passes); 0 uses one
            (KK * beta) * M pass (~3% faster, but its last-ulp differences in A flip occasional bf16 roundings,
            which a long-memory recurrence amplifies: 1.6e-3 vs nkilib on weak-decay inputs instead of 2e-5).
            With exact_a=1 and w_dma=0 the output is bit-identical to nkilib's (~5% slower than the default).
        edge_group: width of the first and the last unit (shorter pipeline fill / drain); 0 = group_size.
        st_engine: decayed fp32 state evacuation (G_last * S): 0 scalar-engine activation, 1 vector
            tensor_scalar, 2 scalar-engine tensor_scalar.
        kt_engine / bv_engine: engine of the (G_last/G) * k and beta * v row scalings (0 GpSimd, 1 vector,
            2 scalar).

    The keyword knobs after ``recurrent_state`` are trace-time choices; the defaults are the measured best at the
    training shape. Only ``exact_a`` / ``w_dma`` / ``split_bcast`` touch the numerics, and only at the fp32
    association level; the scheduling and engine knobs never do.

    Returns:
        (out [B, Hv, S, 128] in the compute dtype (head-major, like nkilib), final state [B, Hv, 128, 128] fp32 --
        the caller's ``recurrent_state`` buffer, updated in place, when one is supplied).
    """
    batch, n_k_heads, seqlen, dk = query.shape
    n_v_heads = value.shape[1]
    dv = value.shape[-1]
    kernel_assert(dk == CHUNK and dv == CHUNK and key.shape[-1] == dk, "head dims must be 128")
    kernel_assert(seqlen % CHUNK == 0, "seqlen must be a multiple of 128")
    kernel_assert(n_v_heads % n_k_heads == 0, "Hv must be a multiple of Hk")
    kernel_assert(mask_pack is not None and mask_pack.shape[0] == N_PLANES, "use this module's build_mask_pack()")
    rep = n_v_heads // n_k_heads
    kernel_assert(rep * CHUNK <= 512, "at most 4 value heads per key head")
    n_chunks = seqlen // CHUNK
    ng = min(group_size, n_chunks)
    kernel_assert(ng >= 1 and edge_group >= 0, "group_size must be >= 1 and edge_group >= 0")
    cdt = query.dtype
    f32 = nl.float32
    bf16 = nl.bfloat16

    n_shards = nl.num_programs(axes=0)
    shard_id = nl.program_id(axis=0)
    n_lanes = batch * n_v_heads
    kernel_assert(n_lanes % (n_shards * rep) == 0, "lanes must split into whole key-head groups per shard")
    lanes_per_shard = n_lanes // n_shards
    lane_start = shard_id * lanes_per_shard

    out = nl.ndarray((batch, n_v_heads, seqlen, dv), dtype=cdt, buffer=nl.shared_hbm)
    state_is_input = recurrent_state is not None
    if not state_is_input:
        recurrent_state = nl.ndarray((batch, n_v_heads, dk, dv), dtype=f32, buffer=nl.shared_hbm)

    q_view = query.reshape((batch, n_k_heads, n_chunks, CHUNK, dk))
    k_view = key.reshape((batch, n_k_heads, n_chunks, CHUNK, dk))
    v_view = value.reshape((batch, n_v_heads, n_chunks, CHUNK, dv))
    o_view = out.reshape((batch, n_v_heads, n_chunks, CHUNK, dv))
    g_rows_view = g_log.reshape((batch, n_v_heads, n_chunks, CHUNK))
    b_rows_view = beta.reshape((batch, n_v_heads, n_chunks, CHUNK))

    # ---- constants ----
    eye_f = nl.ndarray((CHUNK, CHUNK), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=eye_f, src=mask_pack[P_EYE, :, :])
    sel_last = nl.ndarray((CHUNK, CHUNK), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=sel_last, src=mask_pack[P_SEL_LAST, :, :])
    tmp_f = nl.ndarray((CHUNK, N_LEVELS + 1, CHUNK), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=tmp_f, src=mask_pack[P_MIDMASK:P_INV1 + 1, :, :].permute((1, 0, 2)))
    mid_masks = nl.ndarray((CHUNK, N_LEVELS + 1, CHUNK), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=mid_masks, src=tmp_f, engine=nisa.engine.gpsimd)
    inv1_mask = mid_masks[:, N_LEVELS:N_LEVELS + 1, :]
    up_f = nl.ndarray((CHUNK, CHUNK), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=up_f, src=mask_pack[P_UPPER, :, :])
    upper4 = nl.ndarray((CHUNK, QUAD, CHUNK), dtype=bf16, buffer=nl.sbuf)
    eye4 = nl.ndarray((CHUNK, QUAD, CHUNK), dtype=bf16, buffer=nl.sbuf)
    for i in range(QUAD):
        nisa.tensor_copy(dst=upper4[:, i, :], src=up_f, engine=nisa.engine.gpsimd)
        nisa.tensor_copy(dst=eye4[:, i, :], src=eye_f, engine=nisa.engine.gpsimd)
    eye_b = eye4[:, 0, :]

    n_lg = kh_group * rep  # lanes per lane group: kh_group key heads and all their value heads
    kernel_assert(lanes_per_shard % n_lg == 0 and n_v_heads % n_lg == 0, "kh_group must divide the shard's heads")
    len_lane_groups = lanes_per_shard // n_lg

    def _scale_rows(dst, src, col, engine_id):
        """dst = src * col (per-partition scalar): 0 GpSimd, 1 vector (bf16 perf mode), 2 scalar engine."""
        if engine_id == 2:
            nisa.activation(dst=dst, op=nl.copy, data=src, scale=col)
        else:
            nisa.tensor_scalar(dst=dst, data=src, op0=nl.multiply, operand0=col,
                               engine=nisa.engine.vector if engine_id == 1 else nisa.engine.gpsimd)

    def lane_group_init(grp):
        """Per lane group: head indices, and per lane the carried state: ``raw`` (the fp32 state, in PSUM or SBUF,
        not yet decayed by the next chunk's G_last) and its bf16 matmul operand ``so``."""
        lane0 = lane_start + grp * n_lg
        lgd = {"b": lane0 // n_v_heads, "h0": lane0 % n_v_heads, "raw": [], "so": []}
        for r in range(n_lg):
            if state_is_input:
                st = nl.ndarray((dk, dv), dtype=f32, buffer=nl.sbuf)
                nisa.dma_copy(dst=st, src=recurrent_state[lgd["b"], lgd["h0"] + r, :, :])
                so = nl.ndarray((dk, dv), dtype=cdt, buffer=nl.sbuf)
                nisa.tensor_copy(dst=so, src=st, engine=nisa.engine.scalar)
                lgd["raw"].append(st)
                lgd["so"].append(so)
            else:
                lgd["raw"].append(None)
                lgd["so"].append(None)
        return lgd

    def prep(lgd, c0, ng, u):
        """State-independent work of one unit (lane group x chunk group): gate columns, stage 1, the inverse.
        A generator: yields between pieces so the caller can interleave it with another unit's recurrence."""
        b_idx, h0 = lgd["b"], lgd["h0"]
        kh0 = h0 // rep
        n_quads = (ng + QUAD - 1) // QUAD
        # ---------------- every input load of the unit first ----------------
        # (the DMA queue is in order: a load queued behind a compute-dependent DMA -- a W_T transpose, an output
        # store -- would wait for that compute)
        loads = []
        for m in range(ng):
            c = c0 + m
            per_kh = []
            for j in range(kh_group):
                kh = kh0 + j
                q_tile = nl.ndarray((dk, CHUNK), dtype=cdt, buffer=nl.sbuf)
                nisa.dma_transpose(dst=q_tile, src=q_view[b_idx, kh, c, :, :], dge_mode=nisa.dge_mode.none)
                k_tile = nl.ndarray((dk, CHUNK), dtype=cdt, buffer=nl.sbuf)
                nisa.dma_transpose(dst=k_tile, src=k_view[b_idx, kh, c, :, :], dge_mode=nisa.dge_mode.none)
                k_tok = nl.ndarray((CHUNK, dk), dtype=cdt, buffer=nl.sbuf)
                nisa.dma_copy(dst=k_tok, src=k_view[b_idx, kh, c, :, :], dge_mode=nisa.dge_mode.none)
                hv0 = h0 + j * rep
                v_grp = nl.ndarray((CHUNK, rep, dv), dtype=cdt, buffer=nl.sbuf)
                nisa.dma_copy(dst=v_grp, src=v_view[b_idx, hv0:hv0 + rep, c, :, :].permute((1, 0, 2)),
                              dge_mode=nisa.dge_mode.none)
                per_kh.append((q_tile, k_tile, k_tok, v_grp))
            loads.append(per_kh)
        g_rows_l, bt_l = [], []
        for r in range(n_lg):
            g_rows = nl.ndarray((ng, CHUNK), dtype=f32, buffer=nl.sbuf)
            nisa.dma_copy(dst=g_rows, src=g_rows_view[b_idx, h0 + r, c0:c0 + ng, :])
            bt = nl.ndarray((CHUNK, ng), dtype=f32, buffer=nl.sbuf)
            nisa.dma_copy(dst=bt, src=b_rows_view[b_idx, h0 + r, c0:c0 + ng, :].permute((1, 0)))
            g_rows_l.append(g_rows)
            bt_l.append(bt)

        # ---------------- gate columns, whole group per instruction ----------------
        lg_cols, bt_cols, bg_cols, gs_cols, ratio_cols, gl_cols, lg_split = [], [], [], [], [], [], []
        for r in range(n_lg):
            g_rows = g_rows_l[r]
            lg_rows = nl.ndarray((ng, CHUNK), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_scalar_cumulative(dst=lg_rows, src=g_rows, op0=nl.multiply, imm0=1.0, op1=nl.add)
            lg_ps = nl.ndarray((CHUNK, ng), dtype=f32, buffer=nl.psum)
            nisa.nc_transpose(dst=lg_ps, data=lg_rows, engine=nisa.tensor_engine)
            lg = nl.ndarray((CHUNK, ng), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=lg, src=lg_ps, engine=nisa.engine.scalar)
            bt = bt_l[r]
            gate = nl.ndarray((CHUNK, ng), dtype=f32, buffer=nl.sbuf)
            nisa.activation(dst=gate, op=nl.exp, data=lg)
            bg = nl.ndarray((CHUNK, ng), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=bg, data1=gate, data2=bt, op=nl.multiply)
            gs = gate
            if scale != 1.0:
                gs = nl.ndarray((CHUNK, ng), dtype=f32, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=gs, data=gate, op0=nl.multiply, operand0=scale)
            last_ps = nl.ndarray((CHUNK, ng), dtype=f32, buffer=nl.psum)
            nisa.nc_matmul(dst=last_ps, stationary=sel_last, moving=lg)
            diff = nl.ndarray((CHUNK, ng), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=diff, data1=last_ps, data2=lg, op=nl.subtract)
            ratio = nl.ndarray((CHUNK, ng), dtype=f32, buffer=nl.sbuf)
            nisa.activation(dst=ratio, op=nl.exp, data=diff)
            gl = nl.ndarray((CHUNK, ng), dtype=f32, buffer=nl.sbuf)
            nisa.activation(dst=gl, op=nl.exp, data=last_ps)
            if split_bcast:
                lg_hi = nl.ndarray((CHUNK, ng), dtype=bf16, buffer=nl.sbuf)
                nisa.tensor_copy(dst=lg_hi, src=lg, engine=nisa.engine.gpsimd)
                lg_r1 = nl.ndarray((CHUNK, ng), dtype=f32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=lg_r1, data1=lg, data2=lg_hi, op=nl.subtract)
                lg_mid = nl.ndarray((CHUNK, ng), dtype=bf16, buffer=nl.sbuf)
                nisa.tensor_copy(dst=lg_mid, src=lg_r1, engine=nisa.engine.gpsimd)
                lg_lo = nl.ndarray((CHUNK, ng), dtype=bf16, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=lg_lo, data1=lg_r1, data2=lg_mid, op=nl.subtract)
                lg_split.append((lg_hi, lg_mid, lg_lo))
            lg_cols.append(lg)
            bt_cols.append(bt)
            bg_cols.append(bg)
            gs_cols.append(gs)
            ratio_cols.append(ratio)
            gl_cols.append(gl)
        units[u] = {"bg": bg_cols, "gs": gs_cols, "gl": gl_cols}
        yield

        # ---------------- stage 1: per chunk, state independent ----------------
        q_tiles = [[] for _ in range(kh_group)]
        k_tiles = [[] for _ in range(kh_group)]
        w_t = [[] for _ in range(n_lg)]  # scale * (M * QK)^T (bf16)
        kt_t = [[] for _ in range(n_lg)]  # (G_last / G) * k, token-major (bf16)
        bv_t = [[] for _ in range(n_lg)]  # beta * v (fp32), or b_vec (bf16) for a zero-state first chunk
        x_quads = [[None] * n_quads for _ in range(n_lg)]
        a_quads = [[] for _ in range(n_lg)]
        for m in range(ng):
            c = c0 + m
            qd, ci = divmod(m, QUAD)
            for j in range(kh_group):
                q_tile, k_tile, k_tok, v_grp = loads[m][j]
                kk_ps = nl.ndarray((CHUNK, CHUNK), dtype=f32, buffer=nl.psum)
                nisa.nc_matmul(dst=kk_ps, stationary=k_tile, moving=k_tile)
                qk_ps = nl.ndarray((CHUNK, CHUNK), dtype=f32, buffer=nl.psum)
                nisa.nc_matmul(dst=qk_ps, stationary=q_tile, moving=k_tile)
                q_tiles[j].append(q_tile)
                k_tiles[j].append(k_tile)
                for rr in range(rep):
                    r = j * rep + rr
                    if ci == 0:
                        xq = nl.ndarray((CHUNK, QUAD, CHUNK), dtype=f32, buffer=nl.psum)
                        nisa.nc_matmul(dst=xq, stationary=eye_b, moving=upper4, accumulate=False)
                        x_quads[r][qd] = xq
                    xq = x_quads[r][qd]
                    lg_col = lg_cols[r][:, m:m + 1]
                    # x = log_G[s] (spread along the free axis) + 1e9 * (s > t), in PSUM
                    if split_bcast:  # hi + mid + lo == log_G exactly (8 + 8 + 8 mantissa bits)
                        for part in lg_split[r]:
                            nisa.nc_matmul(dst=xq[:, ci, :], stationary=part[:, m:m + 1].broadcast(1, CHUNK),
                                           moving=eye_b, accumulate=True)
                    else:
                        nisa.nc_matmul(dst=xq[:, ci, :], stationary=lg_col.broadcast(1, CHUNK), moving=eye_f,
                                       accumulate=True)
                    # M[t, s] = exp(log_G[t] - log_G[s]) on s <= t, 0 above
                    decay = nl.ndarray((CHUNK, CHUNK), dtype=f32, buffer=nl.sbuf)
                    nisa.activation(dst=decay, op=nl.exp, data=xq[:, ci, :], bias=lg_col, scale=-1.0)
                    # A = beta * M * (k^T k); its diagonal is never read (every off mask is zero there)
                    a_raw = nl.ndarray((CHUNK, CHUNK), dtype=bf16, buffer=nl.sbuf)
                    if exact_a:  # nkilib's association: (M * KK) * beta
                        dg = nl.ndarray((CHUNK, CHUNK), dtype=f32, buffer=nl.sbuf)
                        nisa.tensor_tensor(dst=dg, data1=decay, data2=kk_ps, op=nl.multiply)
                        nisa.tensor_scalar(dst=a_raw, data=dg, op0=nl.multiply, operand0=bt_cols[r][:, m:m + 1],
                                           engine=nisa.engine.vector)
                    else:
                        nisa.scalar_tensor_tensor(dst=a_raw, data=kk_ps, op0=nl.multiply,
                                                  operand0=bt_cols[r][:, m:m + 1], op1=nl.multiply, operand1=decay)
                    # A' = A with its (never read) diagonal set to exactly 1: then (A'^T Inv^T) has a unit
                    # diagonal, so masking it with (I - off)^T gives I + Mid in one evacuation.
                    if ci == 0:
                        a_quads[r].append(nl.ndarray((CHUNK, QUAD, CHUNK), dtype=bf16, buffer=nl.sbuf))
                    a_tile = a_quads[r][qd][:, ci, :]
                    nisa.affine_select(dst=a_tile, pattern=[[-1, CHUNK]], channel_multiplier=1, on_true_tile=a_raw,
                                       on_false_value=1.0, cmp_op=nl.not_equal)
                    w_tile = nl.ndarray((CHUNK, CHUNK), dtype=cdt, buffer=nl.sbuf)
                    if w_dma:  # bf16(scale * QK * M), transposed off the engines (needed only in stage 3)
                        wqk_b = nl.ndarray((CHUNK, CHUNK), dtype=cdt, buffer=nl.sbuf)
                        nisa.scalar_tensor_tensor(dst=wqk_b, data=qk_ps, op0=nl.multiply, operand0=scale,
                                                  op1=nl.multiply, operand1=decay)
                        nisa.dma_transpose(dst=w_tile, src=wqk_b)
                    else:
                        wqk = nl.ndarray((CHUNK, CHUNK), dtype=f32, buffer=nl.sbuf)
                        nisa.tensor_tensor(dst=wqk, data1=decay, data2=qk_ps, op=nl.multiply)
                        wqk_ps = nl.ndarray((CHUNK, CHUNK), dtype=f32, buffer=nl.psum)
                        nisa.nc_transpose(dst=wqk_ps, data=wqk, engine=nisa.tensor_engine)
                        nisa.activation(dst=w_tile, op=nl.copy, data=wqk_ps, scale=scale)
                    kt = nl.ndarray((CHUNK, dk), dtype=cdt, buffer=nl.sbuf)
                    _scale_rows(kt, k_tok, ratio_cols[r][:, m:m + 1], kt_engine)
                    first = (not state_is_input) and c == 0
                    bv = nl.ndarray((CHUNK, dv), dtype=cdt if first else f32, buffer=nl.sbuf)
                    _scale_rows(bv, v_grp[:, rr, :], bt_cols[r][:, m:m + 1], bv_engine)
                    w_t[r].append(w_tile)
                    kt_t[r].append(kt)
                    bv_t[r].append(bv)
            yield

        yield "levels"
        # ---------------- (I + A)^-1 by level-major block merge ----------------
        # Level l (block size 2^l -> 2^(l+1)), Inv block diagonal at 2^l. With A' = A off the diagonal and 1 on it:
        #   MidP   = ((-off_l)^T + I) * (A'^T Inv^T)   (= I + Mid, Mid = (Inv R)^T, R = -A * off_l)
        #   Inv_T' = Inv^T MidP                       (= Inv_T + Inv^T Mid)
        #   Inv'   = MidP^T Inv                       (= Inv + Mid^T Inv)
        # Level 0 has Inv = I: Inv_T' = MidP = mask_0 * A'^T and Inv' = A' * (I - off_0), no merge matmul.
        inv_t = [[None] * n_quads for _ in range(n_lg)]
        inv_n = [[None] * n_quads for _ in range(n_lg)]
        for level in range(N_LEVELS):
            mask_b = mid_masks[:, level:level + 1, :]
            for r in range(n_lg):
                for qd in range(n_quads):
                    nq = min(QUAD, ng - qd * QUAD)
                    p1 = nl.ndarray((CHUNK, QUAD, CHUNK), dtype=f32, buffer=nl.psum)
                    for ci in range(nq):
                        mov = eye_b if level == 0 else inv_t[r][qd][:, ci, :]
                        nisa.nc_matmul(dst=p1[:, ci, :], stationary=a_quads[r][qd][:, ci, :], moving=mov)
                    midp = nl.ndarray((CHUNK, QUAD, CHUNK), dtype=cdt, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=midp[:, 0:nq, :], data1=p1[:, 0:nq, :], data2=mask_b.broadcast(1, nq),
                                       op=nl.multiply)
                    if level == 0:
                        in_new = nl.ndarray((CHUNK, QUAD, CHUNK), dtype=cdt, buffer=nl.sbuf)
                        nisa.tensor_tensor(dst=in_new[:, 0:nq, :], data1=a_quads[r][qd][:, 0:nq, :],
                                           data2=inv1_mask.broadcast(1, nq), op=nl.multiply)
                        inv_t[r][qd] = midp
                        inv_n[r][qd] = in_new
                        yield
                        continue
                    p2 = nl.ndarray((CHUNK, QUAD, CHUNK), dtype=f32, buffer=nl.psum)
                    for ci in range(nq):
                        nisa.nc_matmul(dst=p2[:, ci, :], stationary=inv_n[r][qd][:, ci, :], moving=midp[:, ci, :])
                    it_new = nl.ndarray((CHUNK, QUAD, CHUNK), dtype=cdt, buffer=nl.sbuf)
                    nisa.tensor_copy(dst=it_new[:, 0:nq, :], src=p2[:, 0:nq, :],
                                     engine=nisa.engine.vector if (p2_engine >> level) & 1 else nisa.engine.scalar)
                    if level < N_LEVELS - 1:
                        p3 = nl.ndarray((CHUNK, QUAD, CHUNK), dtype=f32, buffer=nl.psum)
                        for ci in range(nq):
                            nisa.nc_matmul(dst=p3[:, ci, :], stationary=midp[:, ci, :], moving=inv_n[r][qd][:, ci, :])
                        in_new = nl.ndarray((CHUNK, QUAD, CHUNK), dtype=cdt, buffer=nl.sbuf)
                        nisa.tensor_copy(dst=in_new[:, 0:nq, :], src=p3[:, 0:nq, :],
                                         engine=nisa.engine.vector if (p3_engine >> level) & 1 else nisa.engine.scalar)
                        inv_n[r][qd] = in_new
                    inv_t[r][qd] = it_new
                    yield
        units[u].update({"q": q_tiles, "k": k_tiles, "w": w_t, "kt": kt_t, "bv": bv_t, "inv_t": inv_t})

    def rec(lgd, c0, ng, u):
        """Stage 3 of one unit: the recurrence, every lane its own chain. A generator (yields per lane-chunk).

        The fp32 state never leaves PSUM between chunks except as ``G_last * S`` (one scaled evacuation): the next
        chunk's state is ``I @ (G_last * S) + ((G_last/G) * k)^T @ delta``, both accumulated in PSUM, so the two
        vector STTs of the reference become an evacuation per orientation (fp32 decayed, bf16 operand)."""
        b_idx, h0 = lgd["b"], lgd["h0"]
        d = units[u]
        for m in range(ng):
            c = c0 + m
            qd, ci = divmod(m, QUAD)
            o_tiles = []
            for j in range(kh_group):
                o_tiles.append(nl.ndarray((CHUNK, rep, dv), dtype=cdt, buffer=nl.sbuf))
            for r in range(n_lg):
                j, rr = divmod(r, rep)
                raw, so = lgd["raw"][r], lgd["so"][r]
                first = raw is None
                if first:
                    b_vec = d["bv"][r][m]
                else:
                    # G_last * S, fp32 (the same product the reference's STT forms)
                    st_sc = nl.ndarray((dk, dv), dtype=f32, buffer=nl.sbuf)
                    if st_engine == 0:
                        nisa.activation(dst=st_sc, op=nl.copy, data=raw, scale=d["gl"][r][:, m:m + 1])
                    else:
                        nisa.tensor_scalar(dst=st_sc, data=raw, op0=nl.multiply, operand0=d["gl"][r][:, m:m + 1],
                                           engine=nisa.engine.vector if st_engine == 1 else nisa.engine.scalar)
                    ks_ps = nl.ndarray((CHUNK, dv), dtype=f32, buffer=nl.psum)
                    nisa.nc_matmul(dst=ks_ps, stationary=d["k"][j][m], moving=so)
                    b_vec = nl.ndarray((CHUNK, dv), dtype=cdt, buffer=nl.sbuf)
                    nisa.scalar_tensor_tensor(dst=b_vec, data=ks_ps, op0=nl.multiply,
                                              operand0=d["bg"][r][:, m:m + 1], op1=nl.subtract,
                                              operand1=d["bv"][r][m], reverse1=True)
                    if rec_fine:
                        yield
                d_ps = nl.ndarray((CHUNK, dv), dtype=f32, buffer=nl.psum)
                nisa.nc_matmul(dst=d_ps, stationary=d["inv_t"][r][qd][:, ci, :], moving=b_vec)
                delta = nl.ndarray((CHUNK, dv), dtype=cdt, buffer=nl.sbuf)
                nisa.tensor_copy(dst=delta, src=d_ps, engine=nisa.engine.vector if delta_engine else nisa.engine.scalar)
                if rec_fine:
                    yield
                s_ps = nl.ndarray((dk, dv), dtype=f32, buffer=nl.psum)
                if not first:
                    nisa.nc_matmul(dst=s_ps, stationary=eye_f, moving=st_sc, accumulate=False)
                nisa.nc_matmul(dst=s_ps, stationary=d["kt"][r][m], moving=delta, accumulate=not first)
                so_new = nl.ndarray((dk, dv), dtype=cdt, buffer=nl.sbuf)
                nisa.tensor_copy(dst=so_new, src=s_ps, engine=nisa.engine.vector if so_engine else nisa.engine.scalar)
                if rec_fine:
                    yield
                i_ps = nl.ndarray((CHUNK, dv), dtype=f32, buffer=nl.psum)
                nisa.nc_matmul(dst=i_ps, stationary=d["w"][r][m], moving=delta)
                if first:
                    nisa.tensor_copy(dst=o_tiles[j][:, rr, :], src=i_ps, engine=nisa.engine.scalar)
                else:
                    qs_ps = nl.ndarray((CHUNK, dv), dtype=f32, buffer=nl.psum)
                    nisa.nc_matmul(dst=qs_ps, stationary=d["q"][j][m], moving=so)
                    intra = nl.ndarray((CHUNK, dv), dtype=f32, buffer=nl.sbuf)
                    nisa.tensor_copy(dst=intra, src=i_ps, engine=nisa.engine.scalar)
                    nisa.scalar_tensor_tensor(dst=o_tiles[j][:, rr, :], data=qs_ps, op0=nl.multiply,
                                              operand0=d["gs"][r][:, m:m + 1], op1=nl.add, operand1=intra)
                lgd["raw"][r] = s_ps
                lgd["so"][r] = so_new
                yield
            for j in range(kh_group):
                hv0 = h0 + j * rep
                nisa.dma_copy(dst=o_view[b_idx, hv0:hv0 + rep, c, :, :].permute((1, 0, 2)), src=o_tiles[j],
                              dge_mode=nisa.dge_mode.none)

    def drain(gen):
        for _ in gen:
            pass

    # Units in order: lane group major, chunk group minor. Software pipeline in PROGRAM ORDER (the scheduler
    # keeps it largely in order per engine): unit u's recurrence is emitted interleaved with unit u+1's merge
    # levels and (pipeline >= 2) unit u+2's stage 1, so the sequential chain always has independent work beside it.
    lane_groups = [lane_group_init(grp) for grp in range(len_lane_groups)]
    # Chunk groups per lane group: `ng` wide, except that the very first unit and the very last unit are
    # `edge_group` wide (a short pipeline fill and drain).
    unit_list = []
    for grp in range(len_lane_groups):
        sizes = [ng] * (n_chunks // ng) + ([n_chunks % ng] if n_chunks % ng else [])
        if edge_group and grp == 0 and sizes[0] > edge_group:
            sizes = [edge_group, sizes[0] - edge_group] + sizes[1:]
        if edge_group and grp == len_lane_groups - 1 and sizes[-1] > edge_group:
            sizes = sizes[:-1] + [sizes[-1] - edge_group, edge_group]
        c0 = 0
        for sz in sizes:
            unit_list.append((grp, c0, sz))
            c0 += sz
    n_units = len(unit_list)
    units = {}

    def steps(u):
        """(stage-1 steps, level steps, recurrence steps) of unit u, for the interleave weights."""
        sz = unit_list[u][2]
        return 1 + sz, N_LEVELS * n_lg * ((sz + QUAD - 1) // QUAD), sz * n_lg * (4 if rec_fine else 1)

    def prep_gen(u):
        grp, c0, sz = unit_list[u]
        return prep(lane_groups[grp], c0, sz, u)

    def rec_gen(u):
        grp, c0, sz = unit_list[u]
        return rec(lane_groups[grp], c0, sz, u)

    def interleave(streams):
        """Emit generators' pieces evenly mixed by fraction done. streams: list of (generator, n_steps)."""
        done = [0] * len(streams)
        alive = [True] * len(streams)
        while any(alive):
            k = min((x for x in range(len(streams)) if alive[x]),
                    key=lambda x: (done[x] + 1) / streams[x][1])
            try:
                next(streams[k][0])
                done[k] += 1
            except StopIteration:
                alive[k] = False

    if pipeline == 0:
        for u in range(n_units):
            drain(prep_gen(u))
            drain(rec_gen(u))
    elif pipeline == 1:
        drain(prep_gen(0))
        for u in range(n_units):
            streams = [(rec_gen(u), steps(u)[2])]
            if u + 1 < n_units:
                streams.append((prep_gen(u + 1), steps(u + 1)[0] + steps(u + 1)[1] + 1))
            interleave(streams)
            del units[u]
    else:
        # prologue: prepare units 0 and 1 together; then recurrence(u) || preparation(u+2)
        interleave([(prep_gen(u), steps(u)[0] + steps(u)[1] + 1) for u in range(min(2, n_units))])
        for u in range(n_units):
            streams = [(rec_gen(u), steps(u)[2])]
            if u + 2 < n_units:
                streams.append((prep_gen(u + 2), steps(u + 2)[0] + steps(u + 2)[1] + 1))
            interleave(streams)
            del units[u]
    for lgd in lane_groups:
        for r in range(n_lg):
            st = nl.ndarray((dk, dv), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=st, src=lgd["raw"][r], engine=nisa.engine.vector)
            nisa.dma_copy(dst=recurrent_state[lgd["b"], lgd["h0"] + r, :, :], src=st)

    return out, recurrent_state
