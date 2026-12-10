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

### `gr00t_n1_6_libero10_full` with Isaac-GR00T's sharded batches, 2026-12-09 (current recipe)

Same recipe with `GR00T_SAMPLER=gr00t_shards` (now the default; `datasets/lerobot/gr00t_shards.py` reproduces
Isaac-GR00T's shard construction, schedule and per-GPU/worker batches, laid out over 64 ranks). 20k steps,
8 runtime restarts after checkpoint saves (resumed). Output: `outputs/n16_libero10_shards`.

LIBERO-10, GR00T protocol (as NVIDIA's evaluation), 5 seeds x 200 episodes: **95.7% +/- 1.3** (94.0-97.0)
vs NVIDIA's reported 94.35%. Per task: 0.94 0.98 1.00 0.98 0.95 **1.00** 0.92 1.00 0.92 0.88.
Frame-0 probe (task 5, half-open reset): 0% gripper-closing at every checkpoint 2k-20k.

How the cause was isolated (frame-0 probe closing share at steps 8k / 10k; full LIBERO-10 at 10k, NVIDIA protocol):

| run | 8k | 10k | LIBERO-10 @10k |
|---|---|---|---|
| i.i.d. batches (run below) | 90% | 90% | 84.5% (task 5: 0.15) |
| B: sharded batches + HF weight-decay rule + bf16 grad reduce | 10% | 0% | 90.5% (task 5: 0.85) |
| C: sharded batches only | 10% | 0% | - |

The previous i.i.d. run's final checkpoint with 10 open-gripper settle steps before the policy starts
(diagnostic, not NVIDIA's protocol) scores 97.5% (1 seed): the start-state sensitivity accounts for the
whole gap.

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

### Task-5 failure mode (2026-12-08; `outputs/n16_task5_videos`)

Task 5, 10 episodes (seeds 5000-5009), CPU fp32 policy, recorded with `libero_client.py --video-dir`
(mp4 + per-step positions):

* **step 6000 (8/10):** opens the gripper, reaches the book (+y), grasps it at env step 64-99, lifts it
  ~30 cm, places it within 3 cm of the target; the two failures misplace (12 cm off) or drop it.
* **step 20000 (0/10):** from the first action the gripper closes on nothing (opening 0.001 m) and never
  opens; the arm never comes within 30 cm of the book and moves -x/-y toward and past the caddy. The book
  never moves. The policy acts as if it were already carrying the book.
* **Trigger: the half-open gripper at reset.** `env.reset()` leaves the gripper at 0.042 m; every training
  demonstration (all tasks) starts fully open (0.078 m), so the first frame is out of distribution. With
  10 open-gripper no-op steps before the policy starts (`--settle-steps 10`, diagnostic only), step 20000
  solves task 5 **10/10** (163-196 env steps). The skill is not lost; the late policy maps the unseen
  start state to the carrying phase. (While holding the book the demos' gripper is at 0.029 m, so the start
  does not literally look like a grasp.)
* **Onset (frame-0 probe, every checkpoint):** task 5 from the default reset, first 16 env steps
  (`outputs/n16_task5_videos/probe`): share of episodes commanding *close* and the end-effector y motion
  (book at +y, caddy at -y):

  | step | 2000 | 4000 | 6000 | 8000 | 10000 | 12000 | 14000 | 16000 | 18000 | 20000 |
  |---|---|---|---|---|---|---|---|---|---|---|
  | closing | 40% | 10% | **0%** | **90%** | 90% | 90% | 90% | 90% | 100% | 100% |
  | dy (cm) | +4.1 | +2.4 | +1.6 | -0.6 | -0.8 | -1.0 | -1.3 | -1.5 | -1.7 | -1.7 |

  The switch happens between steps 6000 and 8000 and strengthens monotonically afterwards.
* **Which input carries the cue** (`outputs/n16_task5_videos/attrib`): first frame of 10 starts with each of
  agent view / wrist image / state taken from the half-open (H) or the opened (O) start; share of
  episodes whose first chunk closes the gripper:

  | step | wrist H, agent H | wrist H, agent O | wrist O (any agent view / state) | state H vs O |
  |---|---|---|---|---|
  | 6000 | 0% | 0% | 0% | no effect |
  | 8000 | 90% | 30-40% | 0% | no effect |
  | 20000 | 100% | 90% | 0% | no effect |

  The wrist camera (the half-open fingers) carries it; the state is ignored (state dropout 0.8). The agent
  view still offsets it partly at step 8000, no longer at step 20000.
* NVIDIA's simulator stack is the same (LIBERO `8f1084e`, robosuite 1.4.0, mujoco 3.3.1); robosuite's
  Panda gripper `init_qpos` (+-0.0208) gives the 0.042 m start; the no-noops demos start after the
  gripper has opened, so every method sees this first frame out of distribution.
* NVIDIA's evaluation resets the same way (`gr00t/eval/sim/LIBERO/libero_env.py`: plain `reset()`, no
  wait steps), and this harness reproduces NVIDIA's N1.7 score; the 84.5% stands under NVIDIA's protocol.
  Open: why our run becomes sensitive to the start state between steps 6000 and 10000 (seed-1 rerun:
  `outputs/n16_libero10_seed1`; the batch composition differs from NVIDIA's shard sampler).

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
  and 1.01e-1 for NVIDIA's single-GPU precision (frozen bf16 weights, top-4 layers fp32, bf16
  autocast); ViT 5.2e-2 vs 4.9e-2. Equivalent. Note: NVIDIA's LIBERO recipe runs on 8 GPUs, where the HF
  Trainer uses DeepSpeed ZeRO-2 (`configs/deepspeed/zero2_config.json`, bf16 enabled): accelerate disables
  autocast and DeepSpeed casts the whole model to bf16 with fp32 master weights, i.e. pure bf16 compute as
  ours (norm statistics in fp32 inside the kernels in both). The one precision difference left is the
  gradient reduction: bf16 there (`communication_data_type`), fp32 here.
* **Neuron eager / compiled columns (2026-12-07):** ours on Neuron vs ours on CPU fp32, same inputs.
  Every block that ran passes. fp32 on Neuron sits at the CPU fp32 level (whole backbone output 1.4e-4,
  ViT 7e-6, every DiT block <= 1.6e-4); bf16 on Neuron equals the CPU-bf16 floor (backbone output 0.11-0.12
  vs 0.106, ViT 0.050-0.058 vs 0.050, LLM layers and DiT blocks within 1-3x of CPU bf16). The `FAIL`
  cells of the first run were Neuron runtime `Failed to allocate resource` errors (8 workers sharing 4
  cores); re-run one block per process on its own core, `vit.layer0.mlp` and `llm.layer11` pass in every
  configuration. Compiling the whole frozen prefix or the whole model as one graph stops with a
  `SystemError` in `find_torch_dispatch_rule` (torch-neuronx); training does not compile those graphs.
  The reference column's `FAIL` on `backbone` (and `WARN` on `vit`) is the worst single parameter
  gradient, a norm weight (2.7e-3 / 2.3e-4); the outputs match NVIDIA at 1.1e-4 / 3.7e-6.
* **`mask_token` gradient in bf16:** the whole action head run eagerly in bf16 on Neuron has 2.4x the
  parameter-gradient error of CPU bf16 (global 0.18 vs 0.075), driven by `mask_token` (1.76 vs 0.58);
  compiled as one graph it is at the CPU-bf16 level. `mask_token`'s gradient is a sum over the batch of
  state-token gradients that largely cancel, so bf16 already loses it on CPU (58%); Neuron eager is the
  same class of error, not a distinct defect. (Training compiles only the DiT blocks, `head_blocks`, so the
  substitution runs eagerly.)

### DiT bias (`tests/dit_bias.py`, 2026-12-07; `outputs/dit_bias_n16/report.md`)

Checks the claim that the Neuron-compiled rollout DiT biases actions. The trained step-20000 head runs on
CPU fp32 backbone features of one batch (one sample per task) in each configuration; "compiled" is the
training configuration (every DiT block `torch.compile(backend="neuron")`, the rest eager); 32 paired
noise draws; valid region 16 steps x 7 dims.

| config | action rel L2 | action bias / spread | gripper sign flips | head grad cos | head grad rel err |
|---|---:|---:|---:|---:|---:|
| cpu-bf16 (bf16 floor) | 4.0e-3 | 0.124 | 0 | 0.9872 | 0.163 |
| neuron-eager-bf16 | 4.1e-3 | 0.128 | 0 | 0.9862 | 0.169 |
| neuron-compiled-bf16 | 3.2e-3 | 0.080 | 0 | 0.9946 | 0.105 |
| neuron-eager-fp32 | 2.5e-6 | 1.6e-4 | 0 | 1.000000 | 1.7e-4 |
| neuron-compiled-fp32 | 2.5e-6 | 1.6e-4 | 0 | 1.000000 | 1.7e-4 |

Neuron eager bf16 equals CPU bf16; the compiled (training) configuration is *below* the bf16 floor; in
fp32, eager and compiled agree with CPU; no gripper flips. The claim does not reproduce. The bf16 sampling
bias is small (8-12% of the across-noise spread of an action) and is a property of bf16, not of Neuron.

So no block explains the task-5 drop, on CPU or on Neuron. Still open: the eager-bf16 parts of the head in
training (above), and run-to-run training variance (NVIDIA reports one eval of one run).

