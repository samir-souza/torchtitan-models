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

## Training (minified, FSDP2 over 32 cores, real weights, FineWeb)

``tests/recipes.py::qwen35_minified_text``, rows of 2048 tokens, 1 row per core, full activation recompute, bf16
gradient reduce, reshard after forward: 20 steps, loss 10.98 -> 7.41 (the truncated 4-layer model starts far from
a language model), grad norm 102 -> 9.2, 622 tokens/s per core (3.3 s/step), peak HBM 16-20 GiB of 24.

Open issue (that run's step time is not a compiled number): with activation recompute, dynamo fell back to eager
for every decoder layer (a SPMD mesh-stack push / pop inside the checkpoint HOP; fixed with
``skip_fwd_side_effects_in_bwd_under_checkpoint``, ``model.py``). Compiled with the recompute inside the graph, the
GDN block then gets wrong gradients on Neuron (fp32, 256 tokens: output exact, gradients rel. error 1-200; at 2048
tokens neuronx-cc fails with NCC_IBCG902). Same with plain ``torch.utils.checkpoint``; exact on CPU (``aot_eager``);
every GDN piece (chunked rule, inverse, masks, l2norm, inner GDN, kernel, norm, single projections) is exact when
checkpointed alone; MoE and full attention are correct under recompute. An eager checkpoint around the compiled
forward is correct but runs eagerly (torch.compile falls back under torch_remat's dispatch mode).

At 4096 tokens the same setup fits step 1 (16.3 GiB) but runs out of memory at step 2 once Adam state exists.
FSDP2 alone holds, per decoder layer, the gathered experts (1.7 GB bf16), their gradients and the reduce copy,
plus the 248k x 2048 embedding and head: the full 40-layer model needs expert parallelism to train at 4096.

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
