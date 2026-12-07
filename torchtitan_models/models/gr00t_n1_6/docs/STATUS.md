# GR00T N1.6: status

## Validation against Isaac-GR00T n1d6 (CPU, fp32)

Reference: NVIDIA's own `Gr00tN1d6` and `Gr00tN1d6Processor` (branch `n1d6`, commit 9b37aa1), run in a
separate venv pinned to its dependencies (transformers 4.51.3, torch 2.7.1, albumentations 1.4.18,
pillow 12.1.1). Flash-attention (CUDA only) is replaced by exact CPU attention: eager attention for
the LLM, per-image SDPA for SigLIP2's packed attention. Weights: `nvidia/GR00T-N1.6-3B`, with a
seeded `mask_token`. Inputs: 4 real LIBERO-10 steps from different tasks, so the prompts get
different amounts of left padding.

| Check (test) | Result |
|---|---|
| Prompt tokens per sample, left-padded batch ids / mask (`test_data_eval_matches_reference`) | identical |
| Eval pixels: albumentations + Eagle resize / normalize, patchified | identical (max abs diff 0) |
| Normalized state / action chunk / mask / embodiment id (min-max) | identical (atol 1e-6) |
| Train augmentation: our albumentations 2.0.8 ops with NVIDIA's 1.4.18 draws, 256 draws | identical pixels |
| Train augmentation parameter distributions (crop offset, jitter factors) | same ranges, means within 4 SE |
| SigLIP2 + projector image embeddings | rel. err 3.5e-6 |
| `backbone_features` on valid tokens (confirms the final RMSNorm is applied) | rel. err 8.9e-6 |
| Training loss (state dropout 0.8, our noise / time draws), original and aligned lengths | equal (1.166159) |
| Per-element `action_loss` | rel. err 3e-7 |
| Gradients: 8 selected tensors (head, `mask_token`, LLM layers 12 / 15) | rel. err <= 8.7e-5 |
| Gradient norms of all 518 trainable tensors | worst rel. diff 2.2e-4 |
| `get_action` (4-step Euler, same initial noise) | rel. err 1.6e-7 |
| Train-mode head: 160 dropout sites (order, p, shape) (`test_train_parity.py`) | identical |
| Train-mode head: loss, 474 gradients (identity dropout, reference RNG order) | loss equal, grads <= 2.7e-4 |
| State-dropout rate from `preprocess_inputs` (p = 0.8) | 0.7975 |

Statistics: the dataset has no `meta/stats.json`, so Isaac-GR00T computes min / max over all frames,
which is what `meta/gr00t_statistics.json` holds.

## Runs

### `gr00t_n1_6_libero10_full` (NVIDIA's LIBERO-10 recipe), 2026-11-24

64 NeuronCores, global batch 640 (10 per rank), 20k steps, 0.87-0.91 s/step (about 735 samples/s),
peak HBM 18 GiB. Loss 1.21 -> 0.0057. Output: `outputs/n16_libero10_full` (Trackio run `n16_libero10_full`).

Seven restarts by `RETRIES`: from step 10000 on, every checkpoint save (10k, 12k, ..., 18k) ended in
`NRT EXECUTION FAILED: NRT model scheduling failed, Invalid NEFF ... operation=allreduce`, twice also
`lazy::AllocBind: NRT_RESOURCE` (HBM allocation) right after a restart. The saves completed, so no
progress was lost (about 1.5 h of restarts). The saves at 2k-8k succeeded. Root cause not diagnosed.

LIBERO-10 simulator success at step 20000, 5 seeds x 200 episodes (GR00T protocol, as N1.7):
**84.5% +/- 1.3** (83.0-86.5) vs NVIDIA's reported 94.35% (no checkpoint released). Per task (mean
of 5 seeds): 0.87 0.99 0.95 0.98 0.96 **0.03** 0.89 1.00 0.85 0.93. Without task 5 ("pick up the book
and place it in the back compartment of the caddy"): 93.6%.

Task 5 investigation:
* open-loop action error on task-5 training samples equals the other tasks' (0.6% of range), so the
  task is fitted; the sim instruction is identical to the dataset's, and sim frames match dataset frames;
* replacing the state by `mask_token` (`--drop-state`): still 0/10; CPU fp32 instead of Neuron bf16: 0/10;
* earlier checkpoints, task 5 only, 10 episodes (CPU): **step 6000: 80%, step 12000: 10%**, step 20000: 0%.
  The skill is learned and then lost during training.
* full LIBERO-10 evals of the intermediate checkpoints (CPU fp32, 1 seed x 200 episodes):

  | step | success | task 5 | per task (0-9) |
  |---|---|---|---|
  | 6000 | 89.0% | 0.80 | 0.90 1.00 1.00 1.00 0.85 0.80 0.50 0.95 0.90 1.00 |
  | 10000 | 84.5% | 0.15 | 0.90 0.95 1.00 1.00 0.85 0.15 0.90 1.00 0.70 1.00 |
  | 14000 | 84.0% | 0.05 | 0.90 1.00 0.95 0.95 0.95 0.05 0.90 0.95 0.75 1.00 |
  | 16000 | 84.5% | 0.05 | 0.80 1.00 1.00 1.00 0.95 0.05 0.90 0.95 0.85 0.95 |
  | 20000 | 84.5% (5 seeds) | 0.03 | 0.87 0.99 0.95 0.98 0.96 0.03 0.89 1.00 0.85 0.93 |

  The other nine tasks are flat or improve after step 6000 (task 6: 0.50 -> 0.90); task 5 collapses between
  steps 6000 and 10000 and stays near 0.

### Per-block battery (`tests/block_battery.py`, 2026-11-25; `outputs/block_battery_n16/report.md`)

32 blocks, each imported (ours) and compared with Isaac-GR00T n1d6's own module (head blocks in-process,
Eagle blocks in the transformers-4.51 venv) on the inputs captured from a real LIBERO-10 batch with
the task-5 prompt first and state dropout on half the samples.

* **vs NVIDIA, CPU fp32:** every block with a counterpart matches. SigLIP2 attention / MLP / layers,
  projector, embedding, Qwen3 attention / MLP / frozen and trainable layers, final norm: output and
  parameter-gradient rel. err <= 2e-5. DiT blocks, whole DiT, encoders, decoder, vlln: <= 5e-8. The
  composites sit at the fp32 floor: the whole ViT 3.7e-6, the whole backbone 1.1e-4, which equals the
  fp32-vs-fp64 error of either implementation (ours 1.1e-4, NVIDIA 9.0e-5).
* **bf16 (training precision):** whole-backbone features differ from fp32 by 9.6e-2 for ours (pure bf16)
  and 1.01e-1 for NVIDIA's fine-tuning precision (frozen bf16 weights, top-4 layers fp32, bf16
  autocast); ViT 5.2e-2 vs 4.9e-2. Equivalent.
* **Neuron eager / compiled columns:** pending (NeuronCores busy with the π0.5 run; `--configs all` later).

So no block, at fp32 or bf16 on CPU, explains the task-5 drop. Still open: Neuron numerics in
training (eager / compiled columns), and run-to-run training variance (NVIDIA reports one eval of
one run).

