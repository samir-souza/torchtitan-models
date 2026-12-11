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

## Full model: GB200 baseline workload (``recipes.py::qwen35_gb200_benchmark``)

Workload of ``nemo-automodel-qwen3.5-35b-a3b-gb200.html``: 40 text layers (vision encoder built, not run), random
weights, no MTP, rows of 4096 tokens, global batch 1024 rows (4.19M tokens; 16 accumulation micro-steps of one row
per core), expert capacity 1.0. trn2.48xlarge, 64 logical cores (16 Trainium2 chips): FSDP2 + EP 64, full recompute
(GDN input projections kept), bf16 gradient reduce, fused AdamW (torch-neuronx NKI kernel).

| | step time | tokens/s per chip / GPU | peak memory |
|---|---:|---:|---:|
| this port, 16 Trainium2 chips | 377 s | 695 | 17.9 GiB per core (71.6 per chip) |
| GB200 reference (internal code), 16 GPUs | 10.9 s | 24.0k | 155 GiB per GPU |
| NeMo Automodel best run, 16 GB200 | 14.71 s | 17.8k | 117 GiB per GPU |

Loss (random init) 20.98 -> 12.71 over 6 steps: the weights update. 35x off the reference. The step is the compiled
blocks' compute: one 4096-token row through 40 layers takes ~23.5 s (block battery at 4096 with recompute: GDN
layer ~0.8 s each x 30, attention layer ~0.4 s x 10), i.e. the plain-PyTorch GDN and einsum experts. This is the
performance phase below.

Uniform routing: the baseline forces uniform expert load so that step time does not depend on routing. With static
capacity our step time never depends on routing (every expert computes ``C`` slots, the all-to-all moves the whole
buffer), so the learned router at capacity 1.0 has the same cost. torchtitan's round-robin router
(``QWEN35_UNIFORM_ROUTING=1``) does not compile yet with recompute inside the GDN layer (NCC_IBCG902 at 4096 tokens;
routed at capacity 1.0 compiles; building the ids from a constant does not help).

Memory per core (measured, max over ranks): sharded fp32 weights 2.1 GiB, + gradients 4.5, + Adam 8.6 GiB steady;
forward / backward transients ~9 GiB (step 1 peak 10.9 GiB above 2.1). The Neuron runtime holds the compiled graphs
and collective buffers outside PyTorch's accounting: with the vision dummy pass and capacity 2.0 the real-weight run
failed at step 2 (1 GiB embedding / head gathers) although PyTorch needed ~17.4 GiB.

## Gap to the GB200 baseline and plan

GB200 baseline (in-house Megatron-LM + TE + FLA, 16 GPUs, EP16, global batch 1024 x 4096, forced uniform routing,
no MTP): 24.0k tokens/s/GPU. Matching it per Trainium2 chip (4 logical cores) needs ~6k tokens/s per core, i.e. the
full 40-layer forward + backward of a 4096-token row in ~0.7 s. Measured plain-PyTorch components alone: GDN
0.35 s x 30 layers + MoE 0.14 s x 40 layers ~ 16 s per row: ~20-25x off, almost all GDN and MoE.

Performance phase (after phase 1 on the full model):
1. GDN: nkilib ``experimental/gdn/gdn_cte`` is a forward-only (prefill) kernel matching these shapes (Hk 16,
   Hv 32, D 128, bf16 operands, fp32 state); the training backward has to be written in NKI.
2. MoE: dropless blockwise experts from nkilib ``experimental/moe`` (forward + backward), adapting
   aws-neuron/torchtitan-neuron's NKI MoE ops (BSD-3; that fork itself targets torchtitan 0.2 and has no Neuron GDN).
3. Expert parallelism, activation recompute, attention kernel, then the throughput benchmark at the baseline's
   settings.
