# GR00T N1.7 on trn2: profiling, bottlenecks and optimization map (2026-11-17)

Hardware and software: trn2.48xlarge (LNC=2, 64 logical cores), torch 2.14 + torch_neuronx 2.14.3, neuronx-cc 2.28, torchtitan 0.4.
Model: `gr00t-n1.7-3b`. The Qwen3-VL backbone is frozen and runs as one compiled graph (`compile_mode=auto`). The action head (VL self-attention + 32-block DiT) is trained eagerly, with FSDP2 per block and fp32 gradient reduce.
Method: the neuron-agentic-development profiling skills (system-trace analysis, per-NEFF bounds), adapted to eager PyTorch training (see §5).

## 1. How to profile

```bash
# 2 active steps after warmup; Neuron runtime (+ device) trace on rank 0, host op tables on every rank
GR00T_PROFILE=12 GR00T_PROFILE_WARMUP=2 GR00T_PROFILE_ACTIVE=2 GR00T_STEPS=14 \
GR00T_PROFILE_DEVICE=0 GR00T_PROFILE_MAX_EVENTS=4000000 \
NPROC=8 bash torchtitan_models/scripts/train.sh
python -m torchtitan_models.tools.profile_report outputs/<run>     # step breakdown (§2)
```

- **`torchtitan_models/components/profiler.py`** (`NeuronTraceProfiler`) is torchtitan's `Profiler`, extended with a `torch_neuronx.profiling.NeuronConfig`. On the ranks listed in `GR00T_PROFILE_NEURON_RANKS`, the Neuron runtime writes a session directory containing `ntrace.pb`, the device NTFF when `GR00T_PROFILE_DEVICE=1`, and the Chrome trace.
- **Model regions** are labelled `gr00t::backbone`, `gr00t::action_head`, `gr00t::vl_self_attention` and `gr00t::dit` with `record_function`. The labels are skipped inside compiled regions.
- **`torchtitan_models/tools/profile_report.py`** ingests the system trace with `neuron-explorer view --ingest-only`. It joins framework ops to NEFF executions through the runtime flow ids, then reports:
  - device-busy time versus wall time;
  - dispatch gaps;
  - device time per phase and per op.
- **Device NTFFs are large** (3.6 GB for one eager step). For engine-level detail, replay a single NEFF instead: `neuron-explorer capture -n x.neff -s p.ntff --profile-nth-exec=2`, then `neuron-explorer view -n x.neff -s p_exec_2.ntff --ingest-only`. The runtime name `module.neff_<uuid>` matches the 16-byte UUID in the NEFF header.

## 2. Where the time goes

### 2a. 8 ranks, batch 8/rank (1.15 s/step; 1.22 s profiled), rank 0, one step

| | Host window | Device busy |
|---|---:|---:|
| whole step | 1217 ms | **653 ms (54%)** |
| pre-forward (data, global token-count all-reduce, zero_grad, H2D) | 106 ms | 1 ms |
| forward (compiled backbone + eager head) | 328 ms | 248 ms |
| backward (eager head + FSDP reduce-scatter) | 704 ms | 361 ms (51%) |
| optimizer (foreach AdamW, grad-norm clip) | 104 ms | 67 ms |

- **The step is host-dispatch-bound.** A step runs 2,232 NEFFs (234 distinct). The median NEFF runs for 57 µs, 70% run under 100 µs, and the median gap between NEFFs is 46 µs. The head alone accounts for about 2,100 tiny eager programs. The device is idle 46% of the step.
- **Device time by item:**

  | Item | Device time |
  |---|---:|
  | Compiled backbone (one NEFF) | 140 ms |
  | FSDP all-gather (76 calls) | 149 ms |
  | FSDP reduce-scatter (39 calls) | 86 ms |
  | Head compute | ~235 ms |
  | Optimizer | 43 ms |

  The collective NEFF times include waiting for peers; actual collective execution (`cc_running`) is 109 ms.

### 2b. 64 ranks, batch 16/rank (production run: 4.3–4.5 s/step)

| | Host window | Device busy |
|---|---:|---:|
| whole step | 4508 ms | **1203 ms (27%)** |
| pre-forward | 850 ms | 86 ms |
| forward | 1201 ms | 526 ms |
| backward | 2354 ms | 579 ms |

- **The host is the bottleneck.** The NEFF count is the same as at 8 ranks, but host time per op is 3× higher (the median gap rises from 46 to 81 µs).
- **CPU oversubscription is the cause** (§3, O2). Per rank, the defaults run 16 Grain reader threads with a 500-sample prefetch buffer, plus OMP=4, OpenCV and the runtime workers. Across 64 processes that saturates the 96 physical cores (192 vCPUs).

## 3. Bottlenecks and opportunities (ranked by expected gain)

| # | Opportunity | Evidence | Expected gain | Numerics |
|---|---|---|---|---|
| **O1** ✅ (§6) | **Make the head compile-friendly and compile it per block.** Pad the DiT token sequence from 41 to 48, masking the pad keys. Split the alternating cross-attention KV into the 128 image tokens (no mask) and the text tokens padded to 32 (masked). Pad VL self-attention from 152 to 256 tokens with a mask, or keep it eager. | **neuronx-cc generates 4–6× slower code for sequence lengths that are not multiples of 16 (≤128) or of 128 (>128).** In compiled form, the DiT cross block at kv=152 takes 59 ms against 8 ms at kv=128. VL self-attention takes 34 ms at 152 tokens against 9.6 ms at 128. The DiT self block takes 17.5 ms at q=41 against 3.7 ms at q=48 (§4). This is why `compile_mode=blocks` measured 1.62 s against 1.15 s eager: 870 ms of the step went to two slow NEFFs. | Head fwd+bwd goes from ~1 s host-bound to ~0.2 s device-bound. Step: **~1.15 → ~0.6 s at 8 ranks (~1.8×)**; more at 64 ranks, where host cost dominates. | identical: pad tokens are masked as keys and their outputs dropped |
| **O2** | **Reduce host CPU contention at scale**: `GR00T_DATA_THREADS=2 GR00T_DATA_PREFETCH=64 OMP_NUM_THREADS=1`. | 64 ranks × batch 16: **4.36 → 2.99 s/step**; host CPU busy 57% → 32% (§2b). Repeats in §4b. It is also the most likely explanation for the "bimodal" 16/64-rank launches recorded in the benchmark. | **1.46× at 64 ranks** (+6% at 8); **applied as defaults** | identical (per-sample seeded augmentation) |
| **O3** | **Train only the active embodiment's slice of the category-specific weights.** | 326M of the head's 1,621M parameters (20%) are `CategorySpecificLinear` weights for 32 embodiments. LIBERO uses one embodiment (10M). FSDP still all-gathers all 32 (the root group's 44 ms forward all-gather), reduce-scatters their fp32 gradients and AdamW-updates them. The per-sample `W[cat_ids]` gather has a dense backward (`IndexBackward` → `index_put`). | −20% head comm and optimizer bytes; removes the dense index backward. Grows in share once O1 lands. | identical for the trained embodiment. Original GR00T applies weight decay to the unused slices; that is a convention choice, and checkpoints keep the full tensor. |
| **O4** | **Backbone NEFF efficiency.** | 137 ms for 4.9 TFLOP is **23% MFU**. TensorE is active 70% of the time, but **56% of its instruction time is transposes**: 1.03M transpose instructions, 376k of them 2×2 tiles, likely from RoPE `rotate_half`, the reshapes and head transposes. In compile mode, SDPA is decomposed to the NKI kernel only for `seqlen % 2048 == 0`, so the ViT (256 tokens) and the LLM (152) use math attention. | Up to ~70–90 ms/step from NKI `attention_cte` called inside the compiled graph via `torch_neuronx.nki_hop.wrap_nki` (frozen, so forward only), from fixing the layouts that cause transposes, and from a 128-aligned LLM length. | NKI attention ≈ bf16 flash; validate against `test_numerics_hf` |
| **O5** | **FSDP communication** (exposed once O1 makes the head device-bound). | All-gather 149 ms, reduce-scatter 86 ms of device time per step. 38 of the all-gathers are backward re-gathers (`reshard_after_forward=True`). | Keep head blocks unsharded after forward (+~0.2 GB/rank of bf16 weights) to remove ~75 ms. A bf16 reduce-scatter halves RS bytes; it was measured earlier at −3% time and −5 GiB, but it changes numerics. | reshard: identical |
| **O6** | **Pre-forward stalls** (106 ms at 8 ranks, 850 ms at 64). | A blocking `dist_sum_tensor` (torchtitan's global loss-token count) adds a 32 ms per-step sync. GR00T's count is static (batch × horizon × action dims). The main thread also waits 23 ms for collation (59 ms per batch on one thread). | Count tokens locally in `Gr00tTrainer`; lean collation (tokenizer/processor work per sample). ~5% at 8 ranks. | identical |
| **O7** | **Optimizer.** | foreach AdamW: 104 ms host, 43 ms device. | Try `AdamW(fused=True)`, which runs torch_neuronx's nkilib `adamw_kernel`. O3 shrinks the work by 20%. | same math |
| **O8** | **NKI attention for the trainable head** (nkilib `attention_cte` with `cache_softmax` + `attention_bwd`, padding via `bound_min`/`bound_max`). | After O1 the head's attention runs on 48 / 128 / 32 / 256 tokens at head_dim 48/64, which is small. | Second-order; revisit after O1 with a per-NEFF device profile. | flash vs math |

Not bottlenecks: data loading at 8 ranks (except the 23 ms stall), and dropout in compiled graphs. The batch-size trade-off (batch 24/32 amortizes eager dispatch: 1.82 s for 3× the samples) changes once the head is compiled; re-sweep after O1.

## 4. Evidence

### 4a. Single-block micro-benchmark (ad-hoc micro-benchmark: 1 core, batch 8, bf16, fwd+bwd, dropout 0.2)

| Block | Tokens (q / kv) | Mask | Eager | Compiled |
|---|---|---|---:|---:|
| DiT cross (today) | 41 / 152 | yes | 10.8 ms | **59.0 ms** |
| DiT cross | 41 / 152 | no | 9.0 ms | 52.6 ms |
| DiT cross | 41 / 256 | yes | 10.1 ms | 8.6 ms |
| DiT cross | 41 / 128 | no | 8.4 ms | 8.2 ms |
| DiT cross, image tokens | 48 / 128 | no | 6.2 ms | **4.2 ms** |
| DiT cross, text tokens | 41 / 32 | yes | 10.7 ms | 5.6 ms |
| DiT cross | 41 / 24 | yes | 12.8 ms | 7.4 ms |
| DiT self (today) | 41 | no | 11.1 ms | 17.5 ms |
| DiT self | 48 | yes | 6.2 ms | **3.7 ms** |
| DiT self | 64 | yes | 6.2 ms | 3.9 ms |
| DiT self | 128 | yes | 8.0 ms | 6.0 ms |
| VL self-attn (today) | 152 | no | 13.6 ms | **34.4 ms** |
| VL self-attn | 160 | no | 13.8 ms | 30.9 ms |
| VL self-attn | 128 | no | 10.6 ms | 9.6 ms |
| VL self-attn | 256 | yes | 16.2 ms | 15.9 ms |

Masks and dropout barely matter: kv152 with no dropout still takes 53 ms compiled. Sequence length is what matters.
Projected head with O1, compiled: 16 self blocks × 3.7 + 8 image-cross × 4.2 + 8 text-cross × ~5 + 4 VL-SA × ~14 (eager or 256-masked) ≈ 190 ms fwd+bwd.

### 4b. Host CPU at 64 ranks (batch 16, no profiler, steps 20–30)

| Config | s/step | Host CPU busy |
|---|---:|---:|
| default (16 Grain threads, prefetch 500, OMP 4) | 4.36 | 57% |
| default, repeat | 4.35 | 54% |
| `GR00T_DATA_THREADS=2 GR00T_DATA_PREFETCH=64 OMP_NUM_THREADS=1` | 2.99, 3.15 (repeat) | 32%, 31% |
| `GR00T_DATA_THREADS=1 GR00T_DATA_PREFETCH=16 OMP_NUM_THREADS=1` | 2.96 | 30% |
| 8 ranks × batch 8, `2 / 64 / OMP 1` (was 1.14–1.15 s) | 1.08 | 6% |

Loss at step 30 is bitwise identical in all runs (1.18479), so data order and augmentation are unchanged. **Applied as the new defaults:** `GR00T_DATA_THREADS=2`, `GR00T_DATA_PREFETCH=64`, and `OMP_NUM_THREADS=1` in `scripts/train.sh`.

Same setup, changing one setting at a time:

| Data threads | Prefetch | OMP | s/step | Host CPU busy | Rank-0 threads (Grain pool threads) |
|---:|---:|---:|---:|---:|---:|
| 16 | 500 | 4 | 4.29 | 53% | 175 (64) |
| 2 | 500 | 4 | 3.30 | 42% | 119 (8) |
| 2 | 64 | 4 | 3.34 | 41% | 119 (8) |
| 2 | 64 | 1 | **2.93** | 31% | 95 (2) |

- **Data threads account for about two-thirds of the gain.** Prefetch depth makes no difference.
- **OMP 4 → 1 accounts for the rest.**
- **Grain thread pools:** each rank has 4 pools of `num_threads` threads, so 16 configured threads become 64. The pools create threads lazily, as work arrives.

### 4c. Compiled backbone NEFF (device replay, `neuron-explorer capture`)

| Metric | Value |
|---|---|
| Time | 136.7 ms |
| Model / hardware FLOPs | 4.88 / 5.74 TFLOP (MFU 22.7%) |
| Active time | TensorE 70%, VectorE 69%, ScalarE 60%, DMA 70%, GpSimd 14% |
| HBM traffic | 15.7 GB read + 7.8 GB written |
| TensorE matmul instruction time | bf16 regular 168 ms (4.8 TFLOP); **bf16 transposes 219 ms** (1.03M instructions; 761k at 128×128, 377k at 2×2); fp32 12 ms |

Layer attribution needs a compile with framework debug info (`NEURON_FRAMEWORK_DEBUG=1 XLA_HLO_DEBUG=1 XLA_IR_DEBUG=1`, cold cache).

## 5. Methodology notes for this stack

- **Per-op device times from `correlate_device_time` are queue-to-completion latencies.** In eager async mode they overlap: they sum to 7.8 s for a 2.4 s window. Use `nc_exec_running` from the system trace, interval-merged over one physical core (LNC=2 records each execution twice).
- **Phases are assigned from the host timestamp of the submitting framework op.** The runtime's `nrta_execute_schedule` can lag it. Join framework → `nrta_execute_schedule` by flow id, then schedule → execution FIFO per `model_id`.
- **The default ring buffer drops events in an eager step**: up to 154k on one core. Set `GR00T_PROFILE_MAX_EVENTS=4000000`.
- **`NeuronConfig` copies the NEFF cache (~1 GB) into each session.** Keep the device profile off (`GR00T_PROFILE_DEVICE=0`) unless you need engine detail.

## 6. O1 implemented: aligned head sequences + compiled head blocks (2026-11-17)

**Change:**

- **`Gr00tActionHead.Config.align_seq_lengths`.** On by default; `GR00T_ALIGN_SEQ=0` restores the original shapes. Every padding is masked, so the result is the same model:
  - **DiT tokens:** 1 + 40 = 41 → 48. The 7 pad tokens are masked as keys, and their outputs are dropped.
  - **Alternate-VL cross-attention:** the DiT attends to compact, gathered key/value sequences instead of one masked 152-token sequence. Image blocks get the 128 image tokens with no mask; text blocks get the valid non-image tokens padded to 32 and masked. Attention does not depend on key order, so this is exact. `vl_kv_index` builds static-shape positions on the device with cumsum + scatter.
  - **Gathering:** a one-hot `bmm`. Its backward is also a matmul; Neuron's eager `gather` backward (`scatter_add_`) took ~200 ms per call, which erased the whole gain in the first attempt.
  - **VL self-attention:** 152 → 256 tokens. Only the new pad keys are masked, so the original 152 tokens keep today's unmasked semantics.
- **`head` / `regions` modes (the whole head as one graph) keep the original lengths.** neuronx-cc 2.28 hits an internal error (`NCC_ILPR902`, LayerNorm reduce) on the padded head as a single graph, so `parallelize` turns alignment off for those modes and logs a warning. The per-block graphs compile fine.
- **`compile_mode=head_blocks`.** The frozen backbone runs as one graph, and each of the 36 head blocks is compiled. FSDP stays per block. This produces 4 graph variants (VL-SA, DiT self, DiT image-cross, DiT text-cross), each with forward and backward.

**Correctness:**

- `tests/test_model.py::test_aligned_seq_lengths_match_original`: on CPU fp32 with dropout off, the original path and the aligned path give the same velocity, sampled actions and every gradient (1e-5 / 1e-4).
- `test_vl_kv_index_matches_masks` passes.
- The full-model HF-reference numerics tests (`test_numerics_hf.py`) still pass.
- Integration tests (torchrun on trn2) pass: eager, FSDP ×2, `regions`, the new `head_blocks` ×2, HF load + export, and DCP save/resume.
- Training is not bitwise identical, because dropout masks are drawn over the new shapes. Loss curves: §6c.

### 6a. Throughput (unprofiled, steady state)

| Ranks × batch/rank | Config | s/step | Samples/s | Speed-up | Peak HBM |
|---|---|---:|---:|---:|---:|
| 8 × 8 | before (eager head, `auto`) | 1.065 | 60 | — | 12.1 GiB |
| 8 × 8 | aligned, eager head | 0.843 | 76 | 1.26× | 12.3 GiB |
| 8 × 8 | **aligned + `head_blocks`** | **0.760** | **84** | **1.40×** | 12.6 GiB |
| 8 × 16 | aligned + `head_blocks` | 1.017 | 126 | 2.1× | 14.3 GiB |
| 64 × 16 | before (eager head, `auto`) | 2.99 | 342 | — | 16.8 GiB |
| 64 × 16 | aligned + `head_blocks`, fp32 reduce | out of memory, step 3 | | | |
| 64 × 24 | aligned + `head_blocks`, fp32 reduce | out of memory, step 20 (1.86 s/step before that) | | | |
| 64 × 12 | **aligned + `head_blocks`, fp32 reduce** | **1.32** | **581** | **1.70×** | 16.9 GiB |
| 64 × 16 | aligned + `head_blocks`, **bf16 reduce** | **1.24** | **828** | **2.42×** | 11.7 GiB |

**The 64 × 16 fp32 failure is HBM fragmentation, not exhaustion.** The runtime failed to place a single 2.65 GB block while `nrt_free` reported 9.98 GB free. The compiled head NEFFs add a 2.3 GB shared scratchpad per core. With fp32 gradient reduce, the reduce-scatter inputs stay alive until the collectives complete, which costs ~5 GiB more than bf16 reduce.

**Options at 64 ranks:**

- batch 12 with fp32 reduce (numerics unchanged);
- batch 16 or more with bf16 reduce, after checking convergence, since reducing gradients in bf16 across 64 ranks loses precision;
- shrinking memory first, with O3 (embodiment slice) or O5.

### 6b. Where the time goes now

**8 × 8** (`profile_o1_8r_headblocks_v2`, profiled step 783 ms; unprofiled 0.760 s):

| Item | Value |
|---|---|
| Device busy | 82% (was 54%) |
| NEFFs per step | 875 (was 2,232) |
| Compiled head blocks | 133 ms of device time (DiT ~1–1.5 ms per block in each direction; VL-SA 5.8 ms fwd / 8.5 ms bwd) |
| Backbone | 141 ms |
| FSDP all-gather / reduce-scatter | 149 / 88 ms |
| Optimizer | 97 ms host |

**64 × 12** (`profile_o1_64r_b12_headblocks`, profiled step 1,350 ms):

| Item | Value |
|---|---|
| Device busy | 70% (was 27%) |
| Compiled graphs | 393 ms (backbone 204 + head ~188) |
| All-gather | 311 ms (includes waiting) |
| Eager glue (cat / copy / pad) | ~120 ms |
| Optimizer | 131 ms host |

**Next levers:**

- **O5:** keep head blocks unsharded after forward, removing the backward re-gathers.
- **O3:** train only the active embodiment slice, cutting comm and memory and letting batch 16 fit with fp32 reduce.
- **O4:** backbone attention and transposes.
- **Eager glue and optimizer host time:** a compiled or fused optimizer.

### 6c. Convergence (8 × 8, 300 steps, same data order)

![loss](benchmarks/plots/o1_loss_8r_300.png)

| Run | Loss @100 (20-step avg) | Loss @300 (raw / 20-step avg) | Mean rel. diff vs control (smoothed) |
|---|---:|---:|---:|
| control (eager head, original shapes, seed 0) | 0.695 | 0.153 / 0.159 | — |
| control, **seed 1** (natural run-to-run variance) | 0.537 | 0.149 / 0.160 | 4.6% |
| aligned, eager head | 0.624 | 0.153 / 0.160 | 3.5% |
| aligned + `head_blocks` | 0.446 | 0.152 / 0.155 | 9.0% (ends −2.7%) |

- **The steep drop between steps 60 and 140 shifts with the random seed**: 0.69 vs 0.54 at step 100 between two seeds of the control.
- **The aligned eager run stays inside the seed band.**
- **The compiled run drops a little earlier and ends 2.7% lower.** It also uses bf16 compiled numerics; earlier, compiled vs eager agreed within ~2%.
- **All four runs end within ±3% at step 300.** No sign of a regression.

### 6d. Accuracy (single device vs CPU fp32, pretrained full model)

**CPU, original vs aligned path** (ad-hoc isolation script):

| | Velocity rel. error | Gradient rel. error |
|---|---:|---:|
| fp32, all three changes vs fp32 original path | 5.6e-7 | ≤ 2e-6 |
| bf16, original path | 2.27e-2 | 0.04–0.22 |
| bf16, each change alone or all together | 2.03–2.29e-2 | 0.04–0.33 |

The bf16 numbers are within bf16 rounding noise of each other: no systematic accuracy change.

**Neuron:**

| | Velocity rel. error |
|---|---:|
| fp32 eager | 4.7e-3 |
| bf16 eager | 4.3e-2 |
| bf16 compiled backbone | 2.2e-2 |
| CPU bf16, for comparison | 2.4e-2 |

- `pytest -m neuron tests/test_device_accuracy.py` (2-layer model) passes.
- The device-accuracy table in STATUS.md came from an earlier setup; today's CPU bf16 error is 2.3e-2 on the original path too.

## 7. Coarser FSDP collectives (2026-11-17)

**Knobs:**

- **`GR00T_FSDP_GROUP=N`** (`fsdp_blocks_per_group`): N consecutive head blocks share one FSDP group, so their parameters move in one all-gather and one reduce-scatter. Groups follow execution order (VL-SA blocks, then DiT blocks) and never span the two stacks. `0` means one group per stack.
- **Dtype:** each group's collective is already a single flat buffer of a single dtype. All head parameters are fp32 masters, gathered in bf16 (`param_dtype`) and reduced in fp32 (`reduce_dtype`), so there is nothing extra to group by dtype.
- **`GR00T_FSDP_RESHARD`** (`fsdp_reshard_after_forward`: `default` / `always` / `never`): with `never`, the gathered bf16 blocks stay resident from forward to backward, so backward does not gather them again.

**Sweep** (`head_blocks` + aligned lengths; median of steps 10–26; collectives from the rank-0 trace at steps 29–30):

| Config | s/step | Peak HBM | AG calls | AG device ms | RS calls | RS ms | NEFFs/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| 8 × 8, group 1 (baseline) | 0.752 | 12.4 GiB | 76 | 147 | 39 | 88 | 875 |
| 8 × 8, group 2 | 0.740 | 13.5 GiB | 40 | 145 | 21 | 86 | 695 |
| 8 × 8, group 4 | 0.783 | 15.2 GiB | 22 | 143 | 21 | 87 | 650 |
| 8 × 8, group 8 | 0.785 | 16.5 GiB | 22 | 143 | 17 | 86 | 606 |
| 8 × 8, one group per stack | out of memory (4.3 GB allocation) | | | | | | |
| **8 × 8, group 1, reshard never** | **0.662** | 15.2 GiB | 38 | **75** | 39 | 88 | 726 |
| 8 × 8, group 4, reshard never | 0.696 | 15.7 GiB | 11 | 72 | 21 | 86 | 609 |
| 64 × 12, group 1 (baseline) | 1.333 | 16.9 GiB | 78 | 318 | 41 | 66 | 969 |
| 64 × 12, group 4 / one per stack / group 4 + never | out of memory | | | | | | |
| **64 × 12, group 1, reshard never** | **1.124** | 18.3 GiB | 39 | **175** | 41 | 66 | 819 |

Loss at step 26 is bitwise identical across all groupings at each scale.

**Findings:**

- **Larger groups do not reduce collective time.** All-gather device time stays at ~145 ms (8 ranks) whether the step issues 76 or 22 collectives; reduce-scatter stays at ~86 ms. The collectives are bound by bytes moved, not by per-call latency.
- **Group 2 is 1.6% faster** at 8 ranks, from fewer FSDP copy-in/out NEFFs (875 → 695).
- **Groups of 4 or more are slower** at 8 ranks (a larger gathered working set, less overlap) and run out of memory at 64 × 12.
- **Reduce-scatter calls stop scaling with group count** (21 calls at groups 2 and 4). This suggests the Neuron collective layer splits large reduce-scatters; not verified.
- **Removing the backward re-gathers is what helps:** `reshard_after_forward=never` halves all-gather bytes, with identical numerics, for +1.4–2.8 GiB of HBM.
  - 8 × 8: 0.752 → 0.662 s/step (1.14×).
  - 64 × 12: 1.333 → 1.124 s/step (1.19×), i.e. 683 samples/s, 2.0× the original 342.

## 8. Batch size per rank at 64 ranks (2026-11-18)

Defaults: `head_blocks`, aligned head lengths, FSDP reshard never. 35 steps; median of steps 15–35 (35-step runs per batch size).

| Batch/rank | Grad reduce | s/step | Samples/s (node) | `tps` (per rank) | Peak HBM |
|---:|---|---:|---:|---:|---:|
| 12 | fp32 | 1.09 | 705 | 11 | 17.7 GiB |
| 14 | fp32 | out of memory | | | |
| 16 | bf16 | 1.081 | 947 | 14.8 | 14.2 GiB |
| **20** | bf16 | 1.112 | **1,151** | **18.0** | 16.5 GiB |
| 24 | bf16 | 1.481 | 1,037 | 16.2 | 15.8 GiB |
| 28 | bf16 | 1.735 | 1,033 | 16.1 | 17.6 GiB |
| 32 | bf16 | 1.851 | 1,106 | 17.3 | 17.9 GiB |

- **fp32 reduce caps the batch at 12 per rank.** Fragmentation plus fp32 reduce-scatter buffers.
- **bf16 reduce fits at least 32 per rank.**
- **Throughput peaks at batch 20** (1.63× the fp32 batch-12 run). Step time jumps between 20 and 24 per rank. The cause is not profiled yet; likely candidates are compiled-graph tiling at the larger shapes and host CPU time per step.
- **bf16 gradient reduce changes numerics, and it scored lower in closed loop.** The NVIDIA-matched LIBERO-10 run with bf16 reduce averaged 88.0% at step 18k (2 seeds); with fp32 reduce it averaged 93.5%, against 94.0% for NVIDIA's release (STATUS.md, 2026-11-20). Use bf16 reduce for exploration only.
- **fp32 reduce at 64 ranks:** `GR00T_GLOBAL_BATCH=1024` with 8 per rank (2× gradient accumulation), 1.6 s/step. It fits since the encoder/decoder FSDP groups were split out of the root group.

## 9. Validated recipe at 64 × 16, fp32 reduce (2026-11-20)

Default since 2026-11-20 (`recipes.gr00t_n1_7_libero10_full`): `head_blocks`, aligned head, FSDP reshard never, split encoder/decoder FSDP groups, fp32 gradient reduce. 1.15 s/step unprofiled (`profile_full_64r_b16_fp32`, profiled step 1217 ms):

| Item | Time | Note |
|---|---:|---|
| Device busy | 805 ms (66%) | |
| Backbone (one compiled graph) | 268 ms | largest single item (O4) |
| Compiled head blocks (fwd + bwd) | ~247 ms | |
| Reduce-scatter / all-gather / all-reduce | 71 / 58 / 8 ms | |
| Host-only time | ~230 ms | optimizer 120 ms host at 14% device-busy; pre-forward 107 ms at 5% (data wait, global token-count all-reduce, zero_grad) |
| Eager glue | ~110 ms | `cat` 38, copies 43, `index_put` 18 (dense backward of the per-embodiment weight gather, O3) |

**Next levers, in order of expected gain:**

1. **O4: backbone** (22% of the step) — NKI attention via `wrap_nki` inside the compiled graph, plus layout fixes for the transposes (§4c).
2. **Host-only time** (~19%).
   - The optimizer: fused AdamW gives −3.5% but costs +1 GiB.
   - Pre-forward: count loss tokens locally instead of the per-step all-reduce. It needs a `train_step` override in `Gr00tTrainer`.
3. **O3: train only the active embodiment slice** (~5%).
   - Removes ~20% of head comm and optimizer work and the 18 ms `index_put`.
   - Needs DTensor-aware slicing in `Gr00tStateDictAdapter`: torchtitan passes sharded DTensors to `to_hf`, which also produces the HF-load placeholders.
   - Needs an `--embodiments` option for `export_hf`.

## 10. O4: ViT attention as plain matmuls (2026-11-20)

**Diagnosis.** Device profile of the frozen backbone graph at the training shape (batch 16 = 32 images; NEFF compiled with framework debug info, `neuron-explorer capture` replay): 263 ms, 9.8 TFLOP, 23.6% MFU.

| Phase | Time | Share | Note |
|---|---:|---:|---|
| ViT (24 blocks) | ~215 ms | 82% | half of TensorE time is transposes: 128×128 tiles 122 ms, 2×2 tiles 55 ms |
| LLM (16 layers) | ~47 ms | | ~55% MFU, already efficient |

**Single-block bisection** (ad-hoc ViT block micro-benchmark; compiled fwd, bf16, 32 × 256 patches):

| ViT block variant | ms / block |
|---|---:|
| as is (`F.scaled_dot_product_attention` → NKI flash-attention custom call) | 8.84 |
| RoPE in bf16 / HF-style qkv split | 8.67 / 8.73 |
| attention removed (MLP only) | 1.47 |
| SDPA with `TORCH_NEURONX_ENABLE_NKI_SDPA=0` | 4.54 |
| **plain `softmax(q k^T / sqrt d)` (fp32 softmax) `@ v`** | **3.78** |

- **Cause:** attention cost ~7.3 ms per block (8.6 GFLOP, ~1.2 TFLOPS). The NKI flash-attention path's layout handling at 256 tokens × head_dim 64 dominates.
- **Fix:** `VisionAttention.Config.attn_impl = "matmul"` (default; `"sdpa"` keeps the old path) — same math.
  - CPU fp32: 1e-7 relative to SDPA.
  - The HF-reference numerics test passes.
- **Neuron numerics improve too** (block battery): fp32 ViT attention / blocks go from WARN to PASS, the full ViT matches CPU to 5e-6, and the backbone row passes in every config. The earlier fp32 gradient "sensitivity" FAILs came largely from the NKI kernel's reduced precision.
  - Caveat: compiled-bf16 *backward* through all 24 ViT blocks is noisy (gradient rel. error 17 vs 1.3 for CPU bf16). The recipe runs the frozen backbone forward-only; validate before unfreezing the ViT (`GR00T_TUNE_VISUAL`).

**Result at 64 × 16, fp32 reduce:** **1.152 → 1.067 s/step (−7.4%)**, 960 samples/s, same peak HBM (17.9 GiB). Inference uses the same backbone and speeds up likewise.

