# Qwen3.5-35B-A3B on Trainium: status

Model: torchtitan 0.4's own ``Qwen35Model`` (``35B-A3B`` flavor, vision encoder included) with the components that
cannot run on Trainium replaced at their config seams (``model/flavors.py``). Checkpoint:
``Qwen/Qwen3.5-35B-A3B-Base``. Phase 1 (this document): correctness with plain-PyTorch GDN and FSDP2, on a minified
model (4 text layers = 3 GDN + 1 full attention, 4 vision blocks, real weights), then the full model.

## Replaced components

| torchtitan component | why it cannot run on Trainium | replacement |
|---|---|---|
| GDN core (``GDNKernel``) | attn-gym only (Triton / cuDNN / CuTe) | ``ChunkGDNKernel``: chunked gated delta rule in PyTorch; in-chunk inverse by 2 x 2 block (Schur) recursion over 16 x 16 Neumann blocks |
| GDN short conv (``InnerGDN``) | constructor requires attn-gym | ``RowInnerGDN``: per-row depthwise causal conv |
| full attention (varlen / flex) | CUDA / Inductor kernels | ``CausalSDPA`` per row (shared with SmolVLM2) |
| routed experts (``_grouped_mm``) | CUDA, data-dependent shapes | ``StaticRoutedExperts``: fixed per-expert capacity, batched matmuls |
| vision attention (flex + BlockMask) | flex attention | ``ImageSDPA`` per image at a fixed size (448 px) |
| local-compile regions (Inductor) | no Neuron Inductor backend | off; whole blocks compiled with the Neuron backend |
| ``Linear.inplace_wgrad_accum`` | raises under tracing (graph breaks around every Linear) | off |
| FSDP2 (``apply_fsdp_to_decoder``) | needs torch >= 2.15 | ``Qwen35TrnModel._apply_fsdp`` (same policy) |

Fix found in torchtitan: its Qwen3.5 vision ``PatchMerger`` uses tanh GELU; Qwen3.5 uses exact GELU (1e-4 error in
image features). Overridden in ``flavors.py``.

## Parity vs Hugging Face transformers 5.2 (CPU fp32, minified, real weights; ``tests/test_hf_parity.py``)

| | text (2 x 128 tokens) | image + text (448 px image, 208 tokens) |
|---|---|---|
| logits rel. error | 6.3e-7 | 8.3e-7 |
| loss | 14.303004 vs 14.303005 | 14.013815 vs 14.013815 |
| gradients (embeddings, GDN, experts, shared expert, router, attention, head, vision block, merger) | rel <= 1.6e-5, cos 1.0 | rel <= 4.1e-6, cos 1.0 |

GDN numerics: a single Neumann product over 64-token chunks loses fp32 accuracy on real Qwen3.5 inputs (27%
error; it also let batch rows influence each other through rounding amplification). The blocked inverse is at
1.4e-7 vs the exact recurrence (``tests/test_kernels.py``).

## Neuron (one NeuronCore, bf16, forward + backward; ``tests/block_battery.py``)

256 tokens (numerics; dropless experts):

| block | eager | compiled | compiled fp32 error vs CPU fp32 |
|---|---:|---:|---|
| GDN alone | 44 ms | 23 ms | 1.0e-6 |
| full attention alone | 13.6 ms | 12.9 ms | 9.6e-4 (fused attention kernel computes in bf16) |
| MoE alone | 87 ms | 76 ms | 6.1e-7 |
| vision block | 10.1 ms | 7.2 ms | 4.0e-7 |
| layer 0 (GDN + MoE) | 131 ms | 97 ms | 9.7e-8 |
| layer 3 (attention + MoE) | 103 ms | 113 ms | 1.0e-4 |

4096 tokens (capacity factor 2; compiled bf16 vs CPU fp32, relative error of output / input grad / worst param grad):

| block | CPU fp32 | compiled bf16 | errors |
|---|---:|---:|---|
| GDN alone | | 350 ms | |
| full attention alone | 646 ms | 100 ms | 3.9e-3 / 7.3e-3 / 1.2e-2 |
| MoE alone | | 140 ms | |
| vision block (1 image) | 35 ms | 7.0 ms | 4.9e-3 / 8.2e-3 / 1.9e-2 |
| layer 0 (GDN + MoE) | 4552 ms | 653 ms | 3.5e-3 / 1.4e-2 / 6.7e-2 |
| layer 3 (attention + MoE) | 2900 ms | 266 ms | 3.7e-3 / 1.6e-2 / 7.7e-2 |

(bf16 errors are the bf16 floor; the fp32 rows at 256 tokens show the compiled math is exact.) Compile-memory fix:
indexing chunk ``i`` of the stacked chunk tensors inside the GDN loop made the compiled backward hold a full-size
gradient per iteration (34.8 GB needed at 4096 tokens); ``unbind`` once keeps it linear.

## Training (minified, 32 cores, real weights, FineWeb)

``tests/recipes.py::qwen35_minified_text``, rows of 2048 tokens, 1 row per core, full activation recompute
(GDN input projections kept), bf16 gradient reduce, reshard after forward, compiled blocks, 10 steps:

| parallelism | loss step 1 -> 10 | grad norm 1 -> 10 | tokens/s per core | peak HBM |
|---|---|---|---:|---:|
| FSDP2 only | 10.74404 -> 8.29660 | 70.58 -> 21.53 | 745 | 13.9 GiB |
| FSDP2 + EP 32 (``QWEN35_EP=32``) | 10.74426 -> 8.29681 | 70.59 -> 21.54 | 1240 | 8.6 GiB |

The two agree to ~2e-5 at every step. Expert parallelism: ``StaticRoutedExperts._experts_ep`` (equal-split
all-to-all of the fixed-capacity buffer; exact vs the unsharded experts on CPU, ``tests/test_ep.py``, and in the
training forward on Neuron), torchtitan's EP weight placement and its FSDP policy (experts on the
expert-data-parallel mesh).

Loading bug found on the way (fixed): ``_apply_fsdp`` sharded the routed experts' stacked gate / up weight
``[E, 2, F, D]`` on its row dim (the generic stacked-Linear placement) instead of torchtitan's ``Shard(0)`` over
experts; with that layout torchtitan's HF load reads the up half of the fused ``gate_up_proj`` from the wrong offset
(rows ``64 .. 575`` instead of ``512 .. 1023`` on 8 ranks). The CPU parity tests use the single-process loader, so
they could not see it; every FSDP-only multi-rank run before the fix trained with wrong up projections (earlier
figures in this document from such runs are superseded by the table above). ``tests/check_distributed_load.py``
compares every parameter after the distributed load with the single-process loader (all 153 exact after the fix).

### Activation recompute on Neuron (``QWEN35_REMAT=full``)

The first recompute runs were not compiled: under torchtitan's activation remat, dynamo fell back to eager for
every decoder layer. Three Neuron-specific fixes make the recompute run inside each compiled block:

1. dynamo refused the SPMD mesh-stack push / pop inside the checkpoint HOP (it is balanced; not replaying it is
   correct): ``skip_fwd_side_effects_in_bwd_under_checkpoint`` (``model.py``).
2. Recomputing the GDN input projections together with the GDN core inside the compiled backward gives wrong
   gradients on Neuron (fp32, 256 tokens: output exact, gradients rel. error 1-200; same with plain
   ``torch.utils.checkpoint``; exact on CPU ``aot_eager``; every piece exact when checkpointed alone, and a
   synthetic projection + conv / gate / chunked-rule reproduction is exact too, so this needs the full block):
   the recipe keeps the remat regions ``attention.in_proj_*`` (``QWEN35_REMAT_SAVE``; ~12k values per token per
   GDN layer).
3. Recomputing the MoE dispatch index math (one-hot, blocked cumsum, slots) crashes neuronx-cc at 2048 tokens
   (NCC_IBCG902 "Cannot reinterpret to dtype with different size"): ``StaticRoutedExperts`` keeps the dispatch
   slots in a retained remat region, like torchtitan's routing decision they derive from.

(An eager checkpoint around a compiled forward is correct but runs eagerly: torch.compile falls back under
torch_remat's dispatch mode.)

2048 tokens, compiled bf16 with recompute (``block_battery --remat --remat-save '*in_proj_*'``):

| block | fwd + bwd + recompute | errors vs CPU fp32 (out / in grad / worst param grad) |
|---|---:|---|
| layer 0 (GDN + MoE) | 305 ms | 3.4e-3 / 1.3e-2 / 6.3e-2 |
| layer 3 (attention + MoE) | 170 ms | 3.5e-3 / 1.5e-2 / 6.7e-2 |
| GDN alone | 218 ms | 5.5e-3 / 1.0e-2 / 2.3e-2 |
| MoE alone | 68 ms | 2.4e-2 / 3.1e-2 / 4.7e-2 |
| vision block | 6.9 ms | 4.9e-3 / 7.7e-3 / 1.6e-2 |

With these (FSDP only, before the loading fix): 720 tokens/s per core (2.85 s/step; eager 622), peak 15.8 GiB. The compiled blocks are now a small part of the
step (rank 0, profiled step: compiled forward 0.58 s, compiled backward with recompute 1.16 s). Device time is
FSDP2 moving the stacked expert weights (``[256, 2, 512, 2048]`` + ``[256, 2048, 512]``, 1.6 GB bf16 per layer):
``aten::cat`` 6.8 s (torch-neuronx's ``reduce_scatter_single`` and the all-gather copy-out concatenate), all-gather
4.5 s, ``constant_pad_nd`` / ``chunk_cat`` / ``split_with_sizes_copy`` 3.3 s; with remat and reshard-after-forward
every layer's experts are gathered twice per step. Expert parallelism removes this traffic (each rank keeps its
experts; only tokens move): 1.66x (table above).

At 4096 tokens the same setup fits step 1 (16.3 GiB) but runs out of memory at step 2 once Adam state exists.
FSDP2 alone holds, per decoder layer, the gathered experts (1.7 GB bf16), their gradients and the reduce copy,
plus the 248k x 2048 embedding and head: the full 40-layer model needs expert parallelism to train at 4096.

## Full model (40 layers, 64 cores of a trn2.48xlarge)

Text rows of 4096 tokens, random weights, expert capacity 1.0, FSDP2 + EP 64, full recompute (GDN input projections
kept), bf16 gradient reduce, fused AdamW (torch-neuronx NKI kernel), 1024 rows per optimizer step (16
accumulation micro-steps of one row per core): 377 s per step = 174 tokens/s per core (695 per Trainium2 chip),
peak 17.9 GiB per core. Loss (random init) falls 20.98 -> 12.71 over 6 steps. The step is the compiled blocks'
compute: one 4096-token row through 40 layers takes ~23.5 s (block battery at 4096 with recompute: GDN layer ~0.8 s
x 30, attention layer ~0.4 s x 10), i.e. the plain-PyTorch GDN and einsum experts.

Memory per core (measured, max over ranks): sharded fp32 weights 2.1 GiB, + gradients 4.5, + Adam 8.6 GiB steady;
forward / backward transients ~9 GiB (step 1 peak 10.9 GiB above 2.1). The Neuron runtime holds the compiled graphs
and collective buffers outside PyTorch's accounting: with real weights, the zero-weight vision pass on text-only
batches and capacity 2.0, step 2 failed (1 GiB embedding / head gathers) although PyTorch needed ~17.4 GiB.

## NKI GDN kernels (``QWEN35_GDN_KERNEL=nki``)

``kernels/gdn_nki.py``: the GDN core as a torch custom op (``qwen35::gdn_cte_fwd``, torch-neuronx ``nki_op``).
- **Forward:** nkilib ``experimental/gdn/gdn_cte`` (Schur, 128-token chunks, bf16 operands, fp32 state, native
  GQA). Same result as the PyTorch rule at the bf16 floor (4.4e-3); 4.1 ms device time per 4096-token row
  (32 value heads), against ~105 ms for the compiled PyTorch chunked forward.
- **Backward:** the NKI kernel ``kernels/nki_gdn_bwd.py::gdn_bwd`` (8.6 ms device time, 9.2 ms per call). It
  implements ``model/gdn_bwd.py``, an explicit chunked backward that matches autograd to ~1e-6
  (``test_kernels.py``): a forward sweep keeps each chunk's start state on chip, then a reverse sweep carries
  ``dS``. Error vs that oracle: 2.4-2.9e-3 for dq, dk, dv, dg, dbeta.
- **Masks:** both kernels' fp32 mask planes are module buffers, kept fp32 through the model's bf16 cast and passed
  into the op. A tensor cached during AOTAutograd's fake-tensor tracing would leak into the next compilation.
- **CPU:** falls back to the PyTorch rule, which keeps the HF parity tests valid.

GDN decoder layer, one core, 4096 tokens, forward + backward with full recompute: 250 ms (PyTorch GDN: 520 ms),
gradients at the bf16 floor. No input projections need to be kept under recompute any more (the PyTorch GDN's
workaround), which frees ~3 GB per core. Full model, 64 cores, 1024 x 4096 tokens per step, random weights:
154.6 s per step (PyTorch GDN: 274 s), identical loss curve (to 3e-4), peak 13.6 GiB per core (was 17.5).

## Split compile of the GDN layers (``QWEN35_COMPILE_MODE=sublayers``)

- **Layout:** each GDN layer is compiled as two graphs, the GDN half and the MoE half. Each half is its own remat
  region traced inside its graph, and the GDN input projections are kept. Full-attention layers stay one graph.
- **Why:** compiled together, a GDN layer's backward spills its hidden-state tensors. One core, 4096 tokens,
  forward + backward with recompute:
  - one graph: 247 ms (the same with or without the projections kept);
  - two graphs: 143 ms (GDN half 66 ms with projections kept, 164 ms without; MoE half 74 ms).
  - Attention layer: 93 ms as one graph, 174 ms split.
- **Full model**, 64 cores, 1024 x 4096 tokens per step, random weights, one row per core:
  - **106.1 s per step** (blocks: 154.6 s);
  - the same loss curve (2.4e-4);
  - peak 18.8 GiB per core.
- **Local batch:** two rows per core don't fit (the 1 GB embedding / head gathers fail).

## NKI MoE dispatch / combine (``QWEN35_MOE_DISPATCH=nki``)

``kernels/nki_moe_dispatch.py``: the static-capacity dispatch and combine as row gathers through slot maps built once
per micro-step (``StaticRoutedExperts._slot_maps``: ``slot_TK`` [T, K] slot per assignment, ``slot_token`` [E * C]
token per slot; a retained remat region, not recomputed). Four torch-neuronx ``nki_op`` kernels: dispatch
(gather rows by ``slot_token``), combine (weighted sum of K gathered rows per token, fp32 accumulation on the PE /
ScalarE / VectorE), and their backward (scaled row gather, per-assignment dot products). The CPU fallback is the
torch reference of each op (``tests/test_kernels.py::test_slot_dispatch_matches_default_path``).
- **MoE half of a GDN layer**, one core, 4096 tokens, compiled, forward + backward with recompute: 28.4 ms
  (default one-hot / matmul path: 74 ms); with ``QWEN35_MOE_KERNEL=nki`` (NKI expert MLP) 24.2 ms. Output 5.4e-3,
  gradients 5.8-6.5e-3 vs CPU fp32 (the default path's bf16 floor).
- **Found on the way:** the combine kernel seeded its PSUM accumulator from ScalarE (``w0 * g0``) and accumulated
  matmuls onto it. On a PSUM bank's first use after other kernels that loses part of the seed (k = 0 weight ~0.5x
  on the first two 128-token tiles per program, 5e-2 block error, only inside the model; the kernel alone and every
  later call were exact). The PE accumulation now always starts PSUM (``accumulate=False``); ScalarE seeding is
  only allowed for the SBUF accumulator (``n_pe=0``), and asserted.
- **Full model**, 64 cores, one 64-row micro-step: 5.8 s (was 6.8 s), the same losses (4e-5), peak 19.2 GiB.

## Rows per core: memory and the head

Trainium2 needs several rows per core to be efficient: one core, compiled, with recompute (ms per 4096-token row):

| graph | 1 row | 2 rows | 4 rows |
|---|---:|---:|---:|
| GDN half, nothing kept | 166 | 164 | **54** |
| GDN half, input projections kept | 66 | 169 | 57 |
| MoE half | 44-49 | 21 | **18** |
| attention layer | 51 | 42 | **40** |

1-2 rows hit a compiler pathology in the GDN half; at 4 rows recompute keeps nothing and is still the fastest.
Three changes make 4 rows fit a core's 24 GB and pay off:
- **Pre-norms inside the halves** (``compile_mode=sublayers``, ``model._fold_sublayer_norms``). Run eagerly between
  the compiled halves, the fp32 ``OffsetRMSNorm`` kept its fp32 input and output for the backward: 128 MiB per row
  per layer (measured: 0.56 vs 0.205 GiB per layer at 4 rows). Now each half recomputes its norm.
- **One copy per destination with the NKI kernels** (``QWEN35_MOE_DISPATCH=nki`` + ``QWEN35_EP_RANKS_PER_TOKEN``,
  ``StaticRoutedExperts._forward_nki_pairs``): the four indexed copies of the pair path are row gathers through slot
  maps (send = dispatch, receiver slots = dispatch, weighted sum per pair = combine, per-token sum = collect). The
  all-to-alls inside the MoE graphs run at the link rate (24.8 ms each for 512 MiB at 4 rows) and block the graph;
  under the fake balanced gate a token's experts sit on 2 ranks, so they shrink 4x (6.2 ms). Exact vs the
  unsharded experts (``tests/test_ep.py``). With a learned router a token's experts usually span ~8 ranks: little
  gain there.
- **Vocabulary-chunked loss** (``QWEN35_LOSS_VOCAB_CHUNKS``, ``vocab_loss.VocabChunkedLoss``): torchtitan's
  chunked loss gathers the whole 1 GB head and keeps its whole gradient until the last chunk, at the memory peak
  (end of the forward); at 4 rows that overflowed the core and the runtime stalled ~4.6 s per micro-step freeing
  and retrying allocations. The head now stays sharded and is gathered one vocabulary piece at a time (two
  passes: online log-sum-exp, then gradients with an immediate fp32 reduce-scatter). Matches torchtitan's loss
  (``tests/test_vocab_loss.py``, also under FSDP). The head is its own FSDP unit (the final norm moved to the root).

Full model, 64 cores, 4 rows per core, one micro-step: 13.5 s (3.4 s per row; 1 row per core: 5.37 s).

**GDN half: short convolution and per-row calls.** Device profile of the GDN half (one core, 4 rows, replayed
NEFFs): VectorE-bound (88 % active forward, 79 % backward), 14 GB of spill traffic in the backward, and the largest
VectorE item was the depthwise causal short convolution (``F.conv1d(groups=C)``: 62 of 108 ms forward, 69 of
213 ms backward of summed VectorE time). ``RowInnerGDN.short_convolution`` is now four shifted multiply-adds along
time in a ``[rows, channels, time]`` layout with fp32 accumulation (the layout of nkilib's inference
``gdn_conv1d``). One core, forward + backward with recompute, GDN half:

| | 1 row | 4 rows |
|---|---:|---:|
| ``F.conv1d`` | 166 ms | 217 ms |
| shifted multiply-adds | **40 ms** | 242 ms |

The GDN half still scales badly with rows, so ``gdn_rows_per_call`` (``QWEN35_GDN_ROWS_PER_CALL``) runs it one row
per compiled call while the MoE half and the attention layers keep the whole micro-batch (exact: the convolution
and the recurrent state restart at each row). Full model, 4 rows per core: 12.24 s per micro-step (was 13.5 s).

**Optimized GDN kernels** (``kernels/``). The GDN core runs three times per row (forward, recompute, backward);
both kernels were latency-bound (sequential 128-token chunk recurrences of small 128x128 ops):
- ``nki_gdn_fwd.gdn_fwd``: derived from nkilib's ``gdn_cte`` (Schur), same contract and bf16 rounding points
  (matches it to ~1e-5, identical final state). Value heads sharing a key head share the q/k work; each block's
  recurrence is emitted interleaved with the next block's independent work; one masked PSUM evacuation per merge
  level. 4.11 -> 2.17 ms per call (B=1, Hk=16, Hv=32, S=4096, D=128). Own mask pack (``build_mask_pack``).
- ``nki_gdn_bwd.gdn_bwd``: the reverse sweep reuses the forward sweep's M and A, lanes are pipelined (forward of
  lane i+1 with the reverse of lane i), both state recurrences are affine chains (one matmul + fp32 update per
  chunk). 8.58 -> 4.83 ms per call; same or lower error vs the oracle (dv / dbeta 2.4e-3 -> 1.7e-3).
- Also, the convolution output reaches the kernel head-major (``RowInnerGDN.run_stages``), no ``[T, C]`` round trip.

GDN half (one core, 1 row, fwd + bwd with recompute): 39.7 -> 32.1 ms. Full model, 4 rows per core: 11.31 s per
micro-step; 1024 x 4096 tokens per step in 44.9 s.

**Fused GDN prologue** (``kernels/nki_gdn_prologue.gdn_prologue``, used by ``RowInnerGDN.run_stages`` on Neuron):
the short convolution + silu, l2norm(q, k), decay / beta gates and the head-major layout of the GDN core inputs in
one NKI forward and one NKI backward kernel (fp32 math, autograd saves only the inputs). The convolution runs on
TensorE as a matmul against ``[diag(w3) | diag(w2) | diag(w1) | diag(w0)]`` fused with the transpose back to
token-major. Before, these ops were the largest non-kernel cost of the GDN half (the backward graph was DMA-bound,
3.8 GB of spills per row). One row: forward 0.45 ms, backward 1.37 ms of device time. GDN half (one core, 1 row,
fwd + bwd with recompute): 32.1 -> 27.0 ms, errors vs CPU fp32 slightly lower. Loss: 2048-token chunks
(``QWEN35_LOSS_CHUNKS=8`` at 4 rows) instead of 1024: 11.31 -> 11.06 s per micro-step.

## MoE half, GDN epilogue, all-to-all overlap, attention (2026-12-17)

**MoE half** (``StaticRoutedExperts._forward_nki_pairs``, ``kernels/nki_moe_dispatch.py``). A one-core harness of the
training MoE half (4 local experts of 256, one copy per destination, all-to-alls replaced by identity) showed
~37 of its 84 ms of device time per 4 rows in XLA scatters / gathers building the index maps (serial on GpSimd).
Now: an NKI indirect-DMA scatter kernel (``moe_scatter_index``) and NKI row gathers for all index maps and metadata,
int32 sort-free index math, and, when the receiver capacity covers every received pair (capacity 1.0 under
balanced routing), a pair-slot receiver: no receiver slot maps, the 4 local experts as one dense MLP (gate / up
in one matmul, the routing score applied to the hidden state, down projection + expert sum in one matmul, fp32
accumulation). Other settings take the compact path. Harness: 84.1 -> 38.1 ms per 4 rows, gradients at the bf16
level. Full model, 4 rows per core: 11.06 -> 8.72 s per micro-step.

**GDN epilogue** (``kernels/nki_gdn_epilogue.py``, ``RowGDN``, ``QWEN35_GDN_EPILOGUE``, off by default): the gated
RMSNorm reading the GDN core's head-major output, as one NKI forward (0.22 ms per row) and backward (0.46 ms)
instead of 1.56 + 1.40 ms compiled. GDN half on one core 27.0 -> 24.0 ms per row, but no gain in the full model and
its bf16 intermediate rounding (3.4e-3 vs 1.7e-3 relative error) moves the loss curve more than the other kernels.

**All-to-all overlap** (``QWEN35_MOE_CHUNKS``): inside one compiled graph neuronx-cc does overlap a collective with
independent compute (8 ranks: all-to-all 3.9 ms + matmuls 2.3 ms -> 4.1 ms together). Splitting the MoE call into
2 or 4 independent token chunks gave no full-model gain (8.72 / 8.73 / 8.81 s per micro-step).

**Attention layers**: compiled as one graph per layer (attention + MoE) they cost ~162 ms per 4 rows on one core;
the attention half compiled alone hits a far worse backward (440 ms), so splitting is not an option. Remaining
attention-specific cost: the fp32 q / k OffsetRMSNorm (~20 ms of backward per 4 rows), the sigmoid output gate and
flash attention (~26 ms with recompute).

Full model, 64 cores, 4 rows per core: **37.8 s per 1024 x 4096-token step** (was 39.7 s), same loss curve, peak
14.7 GiB allocated per core. (With ``NKI_ENABLE_TRACE_CACHE=0`` the peak is 16.8 GiB with allocation retries.)

**Step-time drift.** Steps 2-4 run at 33.7 s, then the step time rises to ~37.9 s by step 10 and stays there. Step
profiles of rank 0 at steps 4 and 20: the compute-only graphs (GDN halves) are unchanged; the graphs containing
all-to-alls are slower and the all-to-alls themselves take longer (the 687 large ones per step: median 6.2 ms at step
4, 8.5 ms with p90 10.9 ms at step 20), plus ~1.2 s more idle. Not memory pressure (no allocation failures, 14.7 GiB);
not seen with the previous MoE code (39.7 s flat over 30 steps).
Experiments (12-step runs, GBS 1024):

| change | steps 2-4 | steady state |
|---|---:|---:|
| none | 33.7 s | 37.9 s |
| device sync before every step | 33.7 s | 38.0 s |
| 15 s idle before every step | 33.65 s + 15 s | 33.65 s + 15 s (no drift) |
| 2 s idle before every step | 33.7 s + 2 s | 35.2 s + 2 s |
| dispatch all-to-all outputs kept for 16 layers (-8 % link bytes) | 34.3 s | 38.0 s |

Only idle time prevents it. **Cause: one throttling chip on that instance.** ``neuron-monitor`` per-core
utilization and the per-device sysfs counters (5 s sampling) show device 12 (cores 48-51) drawing ~2.6x the idle
power of the other chips; its ``ham_throttle`` level drops from 172 to ~140 after ~2 minutes of load, its cores run
96.6 % busy while the others sit at ~92 %, and every all-to-all waits for it. **On another trn2.48xlarge the same
commit runs flat: 34.34 s per step (34.30-34.40 over the last 20 of 30 steps) = 122.1k tokens/s, 21.9 % MFU
(29.2 % counting recompute)**, with losses identical to the digit to the first instance. A two-stage (per-chip)
dispatch that would halve the inter-chip bytes needs an all-to-all over one core per chip, which the collective
engine rejects ("not a supported operation for mesh"). The fused GDN epilogue, re-measured with the trace cache on:
8.59 vs 8.48 s per micro-step without it (stays off).

## Fused NKI attention (``QWEN35_ATTN_FUSED=1``, 2026-12-18)

``model/attention.py``: on the 10 full-attention layers, ``RowQwen35Attention`` runs q / k OffsetRMSNorm + partial
RoPE (prologue kernel), nkilib ``attention_cte`` / ``attention_bwd`` (q / k channel-major, native GQA, no K / V
expansion) and the sigmoid output gate (epilogue kernel) as one op, forward and backward
(``kernels/nki_attn_fused.py``); ``NkiOffsetRMSNorm`` runs those layers' two pre-norms
(``kernels/nki_offset_rmsnorm.py``; alone, with the stock attention, it is slower). The op's PyTorch reference
matches torchtitan's ``Qwen35Attention`` to 1e-5 (output and every gradient, CPU fp32, ``test_kernels.py``).

One attention layer, 4 rows, one core: ~157 -> 138.6 ms wall (forward + backward with recompute); the backward
graph's attention elementwise work 25 -> 15.6 ms. Full model, same instance and session, 8-step runs:

| step | without | with |
|---|---:|---:|
| 2 | 33.71 s | 32.96 s |
| 3 | 33.68 s | 32.86 s |
| 4 | 33.98 s | 33.16 s |

-0.8 s per step (-2.4 %), same loss (to 1e-4), same peak (14.5-14.6 GiB), no allocation failures.

## Rows per core, loss chunks, step profile (2026-12-18)

Step profile (rank 0, step 3, fused attention, per full step): GDN halves backward ~9.7 s (incl. ~2.5 s recompute),
MoE halves backward ~5.7 s, attention layers backward ~4.2 s, MoE halves forward ~3.0 s (re-run in backward), output
head + loss ~3.1 s (matmuls at ~50 % of peak; floor ~1.6 s), GDN halves forward ~2.5 s, embedding / small ops / idle
~2.4 s. Recompute is ~7 s per step (~21 %) but skipping it needs several GB per core that are not free (MoE half
~0.7 GB per layer).

More rows per core is slower per row (same instance, steps 2-4):

| rows per core (GBS) | step | tokens/s | s per row |
|---:|---:|---:|---:|
| 4 (1024) | 32.9 s | 127.5k | 2.06 |
| 5 (1280) | 46.0 s | 114.0k | 2.30 |
| 6 (1536) | 54.2 s | 116.0k | 2.26 |

Loss chunks (token chunks x vocabulary pieces, 4 rows): 8 x 8 32.9 s; **4 x 8 32.6 s, 14.5 GiB**; 8 x 4 32.7 s,
15.2 GiB; 4 x 4 32.5 s, 15.2 GiB. Same loss in all. 4 x 8 is the new benchmark setting (-1.1 %).

## Validation of the fast configuration (2026-12-18)

**Per layer, current code, one core, 4096 tokens, forward + backward with recompute, bf16 on Neuron vs CPU fp32**
(relative L2; ``block_check`` with the NKI GDN kernels and split compile):

| layer | output | parameter gradients | input gradients |
|---|---:|---:|---:|
| GDN layer | 3.9e-3 | 1.4e-2 | 6.4e-3 |
| full-attention layer | 2.9e-3 | 9.5e-3 | 2.9e-3 |

**Real data, full model** (pretrained weights, FineWeb, learned router, capacity 2.0, 64 cores, 128 rows per step,
bf16 states). The fast configuration (NKI GDN, NKI MoE dispatch / combine, vocabulary-chunked loss, 2 rows per core)
trains stably at 12.3 s per step, loss 2.61 -> 2.52 over 20 steps. A reference with PyTorch MoE dispatch / combine and
torchtitan's standard loss at 1 row per core sits 0.058 higher at every step, from step 1. On the 4-layer model,
step-1 loss:

| rows per core | fast dispatch + loss | PyTorch dispatch + standard loss |
|---|---:|---:|
| 1 | 10.79016 | 10.79010 |
| 2 | 10.79330 | 10.79326 |
| 1, capacity 8.0 | 10.80911 | |

At equal rows per core the paths agree to 6e-5. The offset is token dropping: the capacity is per micro-batch
(``ceil(T * top_k / E * factor)`` slots per source rank and expert), so a learned router drops different tokens at
different rows per core. The capacity factor itself moves the loss (10.790 -> 10.809 at 1 row). Without drops a
token's MoE output depends only on that token, so the result no longer depends on the batch. Capacity 8.0 at 2 rows
per core does not fit (device allocation failures). Dropless training with a learned router therefore needs fewer
rows per core or a dropless MoE kernel (nkilib blockwise); the benchmark's balanced gate drops nothing at capacity 1.0.

**The plain-PyTorch GDN on Neuron is broken** and is now rejected there (``RowInnerGDN.run_stages``; the recipe
default is ``QWEN35_GDN_KERNEL=nki``). Compiled with neuronx-cc 2.28 at 4096 tokens it fails with an internal error
(``NCC_INAS001``, code ``IGAA901``) in both compile modes, on one GDN layer and in the full model. With the short
convolution written as ``F.conv1d`` instead of shifted multiply-adds it compiles, but its gradients are wrong
(relative error 0.89 parameter, 0.45 input vs CPU fp32; the NKI path: 0.014 / 0.006). It stays as the CPU reference:
Hugging Face parity, the kernels' oracle, and the NKI op's fallback off Neuron.

## Performance plan

Full model, 64 cores, 4 rows per core per micro-step: ~9.4 s per micro-step, 37.8 s per 1024 x 4096-token step.
Backlog, by expected gain:
1. **Step-time drift** (33.7 -> 37.8 s over the first ~10 steps, all-to-alls up to ~1.75x slower): find the cause
   (interconnect / DMA throttling under the higher load, or a runtime effect of the new MoE path's buffers).
2. **Loss phase** (~0.75 s per micro-step, ~0.4 s floor).
3. **Attention**: fused q / k OffsetRMSNorm + RoPE prologue and sigmoid-gate epilogue (~2-3 %).
4. **GDN epilogue**: precision of the fused kernel (bf16 intermediate rounding) so it can be enabled.
5. Then the vision + text data path (CC12M + FineWeb) and its throughput; learned-router throughput.
