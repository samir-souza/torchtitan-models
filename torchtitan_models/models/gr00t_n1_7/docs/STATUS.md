# Status

## 2026-11-13: new environment (Ubuntu 26.04 / glibc 2.43 / Python 3.14 venv)

- The venv was rebuilt on Python 3.14. The missing libraries were pip-installed: torchtitan 0.4.0, transformers 4.57.3, diffusers 0.35.1, albumentations, OpenCV, PyAV, torchvision 0.29.2+cpu and pandas. torch 2.14.0+cpu and torch-neuronx 2.14.3 are pinned. The exact freeze is in `requirements.txt`.
- **Removed:**
  - the glibc shadow-package workaround (no longer needed);
  - the hand-written video decoder, image augmentation and Qwen tokenizer/patchify, now PyAV, albumentations and `transformers.Qwen3VLProcessor`;
  - the test-only `assets/ref/pylibs`.
- **Still needed:** `_compat.py`, because torchtitan 0.4.0 still expects torch 2.15.
- **Re-verified:**
  - CPU smoke test passes.
  - Parity: M-RoPE ids identical, backbone rel. err 1.8e-7, action-head loss bit-exact.
  - Tiny model on 1 NeuronCore: losses match the previous environment (1.1638 vs 1.1631 at step 1).
  - Full 3.1B model on 8 NeuronCores: 20 steps, loss 1.32 → 1.21.
- **Faster in the new environment:** **1.19 s/step** at batch 8/rank on 8 ranks (forward/backward 1.09 s, optimizer 48 ms, preprocessing 15 ms, data fetch 5 ms), versus 2.7–3.0 s before. Pretrained weights now load in **10 s** instead of 100 s. The cause wasn't isolated. Candidates are the newer OS/kernel, the torch-neuronx build (…282 vs …281) and Python 3.14.
- **`torch.compile` re-check** (8 ranks, batch 8/rank, 20 steps, `GR00T_COMPILE=1`):
  - **What is compiled.** Compilation is **per block**: the 24 vision blocks, 16 LLM layers, 4 VL self-attention blocks and 32 DiT blocks, using `backend="neuron"` and `dynamic=False`. The glue between blocks stays eager: patch embedding, position-embedding and image-token gathers, mergers, state/action encoders and decoder, and the loss.
  - **Graph health.** There are 0 graph breaks. The shared block class compiles 3 variants once: VL self-attention (160 tokens, no mask), DiT cross-attention (41 tokens, mask) and DiT self-attention. After warm-up there are no recompiles.
  - **Speed.** Compiled mode is **slower than eager: 1.70 vs 1.19 s/step** (forward/backward 1.60 vs 1.09 s). Losses track eager (1.320 → 1.179).
  - Superseded by the region sweep below.
- **Compile-region sweep** (8 ranks, 20 steps, s/step at steady state, peak HBM per core):

  | Config | FSDP | Grad reduce | Batch 8/rank | Batch 4/rank |
  |---|---|---|---|---|
  | eager | per block | fp32 | 1.19 s | 1.01 s (15.0 GiB) |
  | `blocks` (each block compiled) | per block | fp32 | 1.70 s | – |
  | **`backbone` (frozen backbone = 1 graph)** | per block | fp32 | **1.09 s** | **0.92 s** (14.7 GiB) |
  | eager | root only | fp32 | out of memory | out of memory |
  | `head` / `regions` | root only | fp32 | out of memory | out of memory |
  | eager | per block | bf16 | – | 0.98 s (9.8 GiB) |
  | eager | root only | bf16 | – | 1.35 s (16.5 GiB) |
  | `head` (action head = 1 graph) | root only | bf16 | – | 1.07 s (16.4 GiB) |
  | `regions` (backbone + head) | root only | bf16 | – | 0.94 s (16.4 GiB) |

  - Every compiled config had 0 graph breaks and no steady-state recompiles.
  - Compiling the head needs root-only FSDP; FSDP hooks would otherwise split the graph per block. Root-only FSDP keeps the whole head gathered, which needs bf16 gradient reduce to fit in memory. It also loses comm/compute overlap (+0.37 s). Head compilation wins back 0.28 s of that.
  - **Default is now `GR00T_COMPILE_MODE=auto`**, which means `backbone` when the backbone is frozen and eager otherwise. It is ~8–9% faster than eager with no memory or numerics cost.
  - bf16 gradient reduce (`GR00T_REDUCE_DTYPE=bfloat16`) saves ~5 GiB/core and ~3% time, but changes numerics, so it is not the default.
- **Device accuracy vs CPU fp32** (`tests/test_device_accuracy.py`): pretrained weights, 2 LIBERO samples, fixed noise/t, eval mode, gradients of action-head params. Numbers are relative L2 error vs CPU fp32; the loss row is relative absolute error.

  | Metric (full 3.1B model) | CPU bf16 | Neuron fp32 eager | Neuron bf16 eager | Neuron bf16 + compiled backbone |
  |---|---|---|---|---|
  | backbone features | 8.2e-3 | 1.3e-3 | 1.1e-2 | 1.2e-2 |
  | VL embeds (after vlln + VL self-attention) | 1.2e-1 | 2.5e-2 | 1.8e-1 | 1.5e-1 |
  | velocity prediction | 1.3e-2 | 2.9e-3 | 1.4e-2 | 1.6e-2 |
  | loss | 1.2e-4 | 4.6e-6 | 8.4e-5 | 1.6e-4 |
  | grad `action_decoder.layer2.W` | 6.7e-3 | 1.2e-3 | 8.0e-3 | 9.6e-3 |
  | grad last DiT block `ff.net.2` | 5.0e-2 | 1.7e-2 | 4.9e-2 | 6.1e-2 |
  | grad DiT block 0 `to_k` | 1.2e-1 | 9.0e-2 | 2.0e-1 | 1.8e-1 |
  | grad VL-SA block 0 `to_q` | 2.7e-1 | 1.5e-1 | 4.2e-1 | 3.1e-1 |
  | grad `state_encoder.layer1.W` | 1.0e-1 | 2.2e-2 | 9.5e-2 | 5.4e-2 |

  - With the 2-layer reduced model (`--layers 2`), Neuron fp32 is within 1e-4 of CPU (features 3.5e-4, velocity 1.4e-4, loss 1.7e-6, grads ≤ 4e-4). The bf16 runs, on CPU and Neuron alike, sit at ~1e-2.
  - **Conclusion: Trainium is as accurate as CPU at the same precision.**
    - Neuron fp32 is 3–5× more accurate than CPU bf16. The compiler uses `--auto-cast=none`, so there is no hidden bf16 cast. The remaining error is most likely from Neuron's approximate transcendental functions, amplified through the deep model.
    - Neuron bf16, eager or compiled, matches the CPU-bf16 error level within ~1.5×.
    - The large relative errors of early-layer gradients (0.1–0.4) and of the VL embeds also appear for CPU bf16. They are inherent to bf16 through 32 DiT blocks fed by the backbone's ~1.5e4-magnitude "massive activations", not a device issue. The reference fine-tune also runs bf16 (autocast).
- The 600-step results below were produced in the previous environment.

## 2026-11-13 (later): torchtitan porting-guide compliance

The package was restructured per torchtitan's model guide; details in `IMPLEMENTATION.md` §11 and `model/README.md`.
- **Model.** Native torchtitan `Module`/`Config` components; `param_init`; `flavors.py` (`MODEL_FLAVORS`, `build_model_config`); `Gr00tStateDictAdapter`. HF load and save go through `CheckpointManager`.
- **Recipes.** Training recipes live in `recipes.py`, test-only configs in `tests/recipes.py`.
- **Tests:**
  - 19 unit tests;
  - numerics vs HF through the adapter: backbone rel. 1.8e-7, head bit-exact;
  - a Neuron accuracy test;
  - 5 integration tests (torchrun on trn2): loop, FSDP, compile, HF load + export, DCP resume.
  
  All pass.
- **Loss convergence:**
  - Reproduces NVIDIA's published LIBERO-10 curve: −3.5% at step 500 with the same recipe.
  - Identical runs are bitwise identical over 300 steps.
  - Compiled FSDP and HSDP 2 × 4 match the eager FSDP control within ~2% (mean) and ~1% at the end.
- **Benchmark.** `benchmarks/gr00t-n1.7_trn248xlarge_202611_arsamir.md`.
  - 8 ranks: 56 samples/s at 1.14 s/step.
  - 64 ranks: ~233 samples/s typical.
  - 16- and 64-rank launches are bimodal in speed (cause not isolated).
  - HSDP with shard groups spanning 2 devices crashes in the Neuron runtime.
- **Bugs fixed along the way:**
  - RoPE tables rounded to bf16 by `.to(bf16)`;
  - malformed HF export index;
  - thread-unsafe augmentation RNG.

# Status (2026-11-12)

## Verified

| Check | Result |
|---|---|
| Processor vs HF `Qwen3VLProcessor` (tokens, `pixel_values`, grids, M-RoPE ids) | identical |
| Backbone features vs HF `Qwen3VLForConditionalGeneration` (GR00T weights, fp32) | max rel. err 1.6e-7 |
| Action head vs Isaac-GR00T `Gr00tN1d7ActionHead` (state feats, loss, per-element) | bit-identical (fp32 CPU) |
| Dataset statistics vs NVIDIA `GR00T-N1.7-LIBERO/libero_10/statistics.json` | ≤ 8e-6 |
| End-to-end: NVIDIA's LIBERO-10 checkpoint evaluated through *this* pipeline | FM-MSE **0.012**, action-MSE **0.004** (base model: 1.215 / 1.330) |
| torchtitan training on trn2: tiny model (1 core) and full 3.1B model (8 and 16 cores, FSDP2) | runs; checkpoints save; export to GR00T layout works |
| `torch.compile(backend="neuron")` per block | runs (tiny + full); losses match eager to ~1e-3; no speed-up yet |

The verification scripts are in `tests/test_parity_reference.py`, `tests/test_smoke_cpu.py` and `scripts/eval_loss.py`.

## Sample fine-tune: LIBERO-10, 40 of 379 episodes (10,544 steps of data)

Setup: 16 logical NeuronCores (LNC=2) on trn2.48xlarge, batch 8 per rank (128 global), 600 steps, lr 1e-4 with cosine decay and 30 warmup steps, frozen backbone, eager mode.

```
step     1  loss 1.284      step   300  loss 0.113
step   100  loss 0.224      step   400  loss 0.098
step   200  loss 0.146      step   600  loss 0.082
```

Held-out evaluation uses 32 random steps from episodes 300–379, which are not in the training sample. Noise and flow times are fixed across checkpoints. Lower is better.

| Checkpoint | flow-matching MSE | sampled-action MSE (4 Euler steps) |
|---|---|---|
| base `GR00T-N1.7-3B` | 1.215 | 1.330 |
| this port, step 300 | 0.194 | 0.151 |
| this port, step 600 | 0.205 | 0.132 |
| NVIDIA `GR00T-N1.7-LIBERO/libero_10` (all episodes, 18k steps × 640) | 0.012 | 0.004 |

The held-out FM loss plateaus because only 40 episodes are used. Use `GR00T_EPISODES=-1` and many more steps for a real fine-tune.

Performance in eager mode:
- About 3.0 s per step at 8 samples/rank (≈ 43 samples/s on 16 cores).
- 14–15 GB of the 24 GB HBM per logical core is used.
- Per-step breakdown from the structured logs: `forward_backward` ≈ 3.6 s, optimizer ≈ 0.1 s, host preprocessing ≈ 0.09 s, data fetch ≈ 6 ms. The data pipeline is not the bottleneck.

One-time costs:
- First step: ≈ 3–5 min of Neuron compilation. It is cached in `.neuron_cache/`, so later runs with the same shapes start quickly.
- Pretrained weight loading: ≈ 100 s.

## Next steps / known limitations

1. **Throughput.** Per-block `torch.compile` currently gives no speed-up. Profile it with `TORCH_NEURONX_*` tracing / `NeuronProfiler`, check for graph breaks and for ops that fall back to CPU (`torch_neuronx.get_fallback_ops()`), and try whole-model or larger compile regions.
   - The text and DiT attentions use masks. That disables the NKI flash-attention path.
   - The DiT sequence is 41 tokens and the text sequence 160, neither a multiple of 128.
2. **Closed-loop evaluation in the LIBERO simulator is not done.** The venv has no MuJoCo/robosuite/LIBERO. The exported checkpoint (`scripts/export_hf.py`) is in GR00T's own layout, so Isaac-GR00T's eval server can load it.
3. Weight loading is done tensor by tensor on every rank. It could stream from rank 0 or use DCP's HF reader.
4. **Environment shims.**
   - `_compat.py` can be dropped once the venv has torch ≥ 2.15, which torchtitan 0.4.0 targets.

## Profiling (2026-11-17) — details in `PROFILING.md`

- **Tooling:** profile with `GR00T_PROFILE=...` (`torchtitan_models/components/profiler.py`, which adds Neuron runtime and device traces to torchtitan's profiler), then summarize with `python -m torchtitan_models.tools.profile_report <run>`.
- **8 ranks:** the step is host-dispatch-bound. About 2,200 tiny eager NEFFs run per step, and the device is busy only 54% of the time.
- **64 ranks:** the step is host-CPU-bound; the device is busy 27% of the time. Grain's default 16 threads/rank oversubscribed the host. The new defaults (`GR00T_DATA_THREADS=2`, `OMP_NUM_THREADS=1`) take the step from 4.36 to 2.99 s/step (batch 16) and from 1.15 to 1.08 s/step at 8 ranks, with identical losses.
- **Compiling the head is slow today** because of sequence lengths, not the compiler as such. neuronx-cc is 4–6× slower at 152/41 tokens than at 128/48. Next step (O1): pad and split the head's sequences to aligned lengths, then compile per block, for an estimated ~1.8× at 8 ranks.
- **O1 done (`PROFILING.md` §6).** Head sequence lengths are aligned (same math; `GR00T_ALIGN_SEQ`, on by default), and there is a new `GR00T_COMPILE_MODE=head_blocks`:
  - **8 × 8:** 1.065 → 0.760 s/step (1.40×).
  - **64 ranks:** 342 → 581 samples/s at batch 12 with fp32 reduce (1.70×), or 828 samples/s at batch 16 with bf16 reduce (2.42×).
  - **64 × 16 with fp32 reduce runs out of memory under `head_blocks`.** This is HBM fragmentation: the compiled blocks add a 2.3 GB scratchpad.
  - **The default compile mode is still `auto` (backbone only).**
- **FSDP collective granularity (`PROFILING.md` §7).**
  - Grouping more blocks per FSDP unit (`GR00T_FSDP_GROUP`) does not help: collective time is bound by bytes moved, not call count. Groups of 4 or more are slower or run out of memory.
  - `GR00T_FSDP_RESHARD=never` (no backward re-gather) is 1.14× faster at 8 × 8 and 1.19× at 64 × 12, with identical losses and +1.4–2.8 GiB of HBM. It is not the default.
- **Per-block numerics battery (`tests/block_battery.py`, `tests/test_block_numerics.py`; report in `outputs/block_battery/report.md`).**
  - Scope: 34 pretrained blocks/composites on real LIBERO activations, forward and backward, CPU vs Neuron eager vs compiled, fp32 and bf16, plus a dropout statistics check.
  - Result: no block differs on Neuron. All head and LLM blocks match within 7e-5 (fp32) or the CPU-bf16 floor (bf16), and dropout is correct.
  - ViT attention has bf16-level precision in fp32 (NKI flash attention).
  - The composite-row gradient FAILs reproduce on CPU with a 4e-4 input perturbation, so they come from gradient sensitivity.
  - The whole model compiled as one graph hits a neuronx-cc internal error; this path is not used in training.
- **Training-mode parity vs Isaac-GR00T (`tests/test_train_parity.py`, CPU fp32, real LIBERO batch, pretrained weights): 5/5 pass.**
  - **Dropout:** identical sites in call order with p and shapes (180 = 144 `F.dropout` at p 0.2 + 36 SDPA with `dropout_p = 0`).
  - **Train step** with deterministic dropout and the reference's RNG order: loss identical to 8 digits. All 537 parameter gradients match within 5e-8 (original lengths) / 9e-6 (aligned lengths).
  - **Loss normalization and sampling:** torchtitan loss normalization equals the reference's masked mean. Flow-time / noise / state-dropout sampling has the reference's distribution.
  - **Strict masks:** `strict_action_padding_mask` / `strict_vl_padding_mask` are absent from NVIDIA's released LIBERO-10 config, so the reference resolves them to False, which is our behaviour.
  - **Augmentation:** the reference replays the same augmentation across camera views, as we do.
  - **Remaining differences from NVIDIA's run** (none of them in the model code): their internal start checkpoint, their sharded episode sampler, GPU mixed-precision autocast vs Trainium bf16, and the HF Trainer's weight-decay exclusions (bias / norm; at wd 1e-5 these are negligible).
- **FSDP: the state encoder, action encoder and action decoder now have their own FSDP groups** (`model._apply_fsdp`). They hold ~326M of the root group's ~336M parameters.
  - Problem: at 64 ranks, the root group's single 2.65 GB fp32 reduce-scatter buffer could not find contiguous HBM despite ~12 GB free. This blocked fp32 reduce at 64 × 16 and at 64 × 8 with 2× gradient accumulation.
  - With separate groups every collective buffer is < 1 GB, and 64 × 8 × 2 fp32 runs at 1.57 s/step, 16.4 GiB peak.
  - Same numerics and checkpoint keys; the HF export, DCP resume and `head_blocks` integration tests pass.
- **Done:** the NVIDIA-matched recipe (now `recipes.gr00t_n1_7_libero10_full` with fp32 gradient reduce, global batch 1024 = 64 × 8 × 2), 18k steps, ~6.4 h of training. Results below.
- **Data pipeline parity vs Isaac-GR00T (`tests/test_data_parity.py`): 4/4 pass.** The reference `Gr00tN1d7Processor` and its collator are loaded with NVIDIA's released LIBERO-10 `processor_config.json` / `statistics.json`, on real LeRobot steps.
  - **Eval mode:** identical prompt tokens, pixel values, patch grid, normalized state, padded 40 × 132 action chunk, action mask and embodiment id.
  - **Train mode** (state dropout off): everything identical except the random image augmentation.
  - **Augmentation:** with the same seed, the color-jitter factors and order are identical. The crop window has the same size and the same position distribution (the reference's `FractionalRandomCrop` uses the RNG differently from albumentations' `RandomCrop`).
  - **Processor-level state dropout:** same semantics (normalized state zeroed) and rate (0.198 measured over 100k draws, p = 0.2).
  - **Not verifiable:** NVIDIA's processor uses the gated `nvidia/Cosmos-Reason2-2B` HF processor files (tokenizer / chat template / image-processor config); this port uses `Qwen3-VL-2B-Instruct`'s. NVIDIA's own checkpoint evaluated through our pipeline scores 94.5%.

## LIBERO-10 parity with NVIDIA (2026-11-20)

LIBERO-10 closed-loop success: 200 episodes per evaluation, same harness and seeds protocol (`outputs/eval/sweep_summary.md`).

| Run | Evals | Mean | Range | Notes |
|---|---:|---:|---:|---|
| NVIDIA release (step 18k of their 40k run) | 3 seeds | **94.0%** | 92.5–95.0 | |
| Ours, matched + **fp32 reduce**, step 18k | 2 seeds | **93.5%** | 91.5–95.5 | **parity** |
| Ours, matched + fp32 reduce, steps 12k / 14k / 16k / 18k | 5 | 91.4% | 89.0–95.5 | 91.5 / 89.0 / 89.5 / 93.5 |
| Ours, matched + bf16 reduce, step 18k | 2 seeds | 88.0% | 87.0–89.0 | |
| Ours, matched + bf16 reduce, steps 12k / 14k / 16k / 18k | 5 | 89.1% | 87.0–91.5 | 91.5 / 89.5 / 88.5 / 88.0 |
| Ours, run 1 (18k cosine, global batch 1024 → 768 at step 7k, fp32 reduce) | 2 seeds | 91.0% | 90.5–91.5 | |

- **Evaluation noise is large.** The same checkpoint scored 91.5% / 95.5% on two seeds, and NVIDIA's ranges 92.5–95.0%. Most of the variance is task 8 (40–95% across evaluations). Compare runs on ≥ 3 seeds (`SEEDS=... scripts/eval_libero.sh`, `scripts/eval_summary.py`).
- **bf16 gradient reduce scores lower:** −2.3 points over all checkpoints, −5.5 at step 18k. It is suggestive rather than conclusive at this noise level, but fp32 reduce stays the default for final models.
- **The first "87% vs 94.5%" gap** was bf16 reduce + single-evaluation noise + task 8, not a model error (see the parity tests above).
- **Validated recipe:** `recipes.gr00t_n1_7_libero10_full` (also `gr00t_n1_7_libero10_nvidia_baseline`).
  - Settings: 64 ranks × 8 × 2 accumulation = 1024, lr 1e-4, cosine over 40k with 2000 warmup, stop at 18k, fp32 reduce, data seed 24, checkpoints every 2000.
  - Speed: ~1.6 s/step, ~7.5 h with checkpoint saves.
  - Launch: `NPROC=64 RETRIES=20 CONFIG=gr00t_n1_7_libero10_full bash torchtitan_models/scripts/train.sh`. `RETRIES` relaunches and resumes after the post-checkpoint-save allreduce failures.

### Multi-seed update (2026-11-20, `outputs/eval/sweep2.log`)

Mean ± SE over evaluation seeds:

| Checkpoint | Seeds | Mean | Range | Task 8 |
|---|---:|---:|---:|---:|
| NVIDIA release | 5 | **93.1% ± 0.8** | 90.5–95.0 | 0.80 |
| Ours, fp32 reduce, 18k | 5 | **92.4% ± 0.9** | 90.0–95.5 | 0.77 |
| Ours, bf16 reduce, 18k | 5 | 88.8% ± 1.1 | 86.0–92.0 | 0.52 |
| fp32 reduce, 16k / 14k | 3 / 3 | 88.7 / 88.8% | | |
| bf16 reduce, 16k / 14k | 3 / 3 | 89.5 / 89.0% | | |

- **Parity confirmed:** −0.7 points, within one SE.
- **bf16 reduce:** equal at 14k–16k, but it does not make the 16k → 18k gain that fp32 makes (−3.6 points at 18k, ~2.5 SE, mostly task 8). Caveat: one training run per arm.

### Throughput, fp32 reduce at 64 ranks (after splitting the encoder/decoder FSDP groups)

| Batch/rank | Global | s/step | Samples/s | Peak HBM |
|---:|---:|---:|---:|---:|
| 8 × 2 accum (validation run) | 1024 | 1.603 | 639 | 16.5 GiB |
| **16 (new `gr00t_n1_7_libero10_full` default)** | 1024 | **1.150** | **890** | 18.1 GiB |
| 20 | 1280 | out of memory (fragmentation) | | |
| 24 | 1536 | 1.558 | 986 | 18.6 GiB |
| 16 + fused AdamW (`GR00T_FUSED_ADAMW=1`) | 1024 | 1.112 | 921 | 18.9 GiB |

- Batch 16 per rank is the same math as 8 × 2 accumulation and runs 1.39× faster.
- Fused AdamW is 3.5% faster but not bitwise identical, uses +1 GiB, and is not validated over a full run, so it stays opt-in.
| **16, ViT attention as matmuls (new default, PROFILING.md §10)** | 1024 | **1.067** | **960** | 17.9 GiB |

- **ViT attention:** `attn_impl="matmul"` replaces the NKI SDPA path. ViT block 8.8 → 3.8 ms; step −7.4%. Same math (1e-7 on CPU); Neuron fp32 ViT/backbone numerics now PASS the block battery. Full LIBERO-10 run: ~5.3 h for 18k steps.

