# π0.5: status

## Validation against openpi (CPU, fp32)

Reference: openpi (commit 215abfb) `PI0Pytorch` with `pi05=True` and the `pi05_libero` data
transforms, in a separate venv with openpi's pins (transformers 4.53.2 + openpi's `transformers_replace`
patches, torch 2.7.1, jax 0.5.3 CPU). Weights: `pi05_libero`; openpi's JAX checkpoint converted by
openpi's script is bit-identical to `lerobot/pi05_libero`. Inputs: 4 real LIBERO-10 steps from
different tasks, with the same noise and flow times on both sides.

| Check (`tests/`) | Result |
|---|---|
| Prompt tokens / mask, images after `resize_with_pad` + scaling, quantile-normalized state / actions | identical (atol 1e-6) |
| Training augmentation (augmax via jax 0.12.1 vs openpi's jax 0.5.3, same keys), base + wrist | max abs diff 3e-7 |
| SigLIP + projector image tokens | rel. err 3e-7 |
| Training loss per element: openpi layout (3 cameras, 200 tokens) and ours (2 cameras, 24 tokens) | rel. err <= 1e-6 (loss 0.109364 both) |
| Gradients of 11 selected tensors (vision, projector, tied text embedding, VLM, expert, adaRMS, time MLP) | rel. err <= 1.2e-5 |
| Gradient norms of all 805 trainable tensors | worst rel. diff 1.1e-5 |
| `sample_actions` (10 Euler steps, prefix KV cache), both layouts | rel. err 1.5e-7 |
| Norm stats: `RunningStats` vs openpi's (`test_norm_stats.py`) | equal |

The two layouts agree, so dropping openpi's masked third camera and padding prompts to 24 tokens
instead of 200 is exact. That is 536 prefix tokens instead of 968.

## Runs

### Reference: openpi's released `pi05_libero` through this port and harness (2026-11-25)

`pi05_libero` weights, openpi's norm stats (four LIBERO suites), gripper convention `env`, openpi's
protocol (`--protocol openpi`: fixed initial states, 10 settle steps, re-plan every 5 actions, 520 steps),
Neuron bf16 inference, 3 seeds x 500 episodes: **92.1% +/- 1.0** (91.4-93.2); openpi publishes 92.4%.
Per task: 0.94 0.97 0.97 0.99 0.97 0.99 0.87 0.99 0.59 0.93.

### `pi05_libero10_full` (openpi's `pi05_libero` recipe on LIBERO-10), 2026-11-25

64 NeuronCores, global batch 256 = 64 x 2 x 2 gradient accumulation (4 per rank exceeds the 24 GiB HBM:
Gemma 2B activations at 546 tokens plus the dense fp32 gradient of the 257k-row embedding), 30k steps,
1.9-2.3 s/step (19.4 h including restarts), peak HBM 16.5 GiB. Loss 0.084 -> 0.0035. Five restarts by
`RETRIES`, each right after a checkpoint save (`NRT EXECUTION FAILED ... Invalid NEFF ... allreduce`,
see the repository README, Known issues), resumed without lost steps. Final checkpoint = EMA weights (0.999).

LIBERO-10 simulator success at step 30000, openpi's protocol, 5 seeds x 500 episodes:
**91.2% +/- 0.5** (90.4-91.6) vs 92.1% for openpi's release in the same harness (92.4% published).
Per task: 0.95 0.96 0.96 0.94 0.94 1.00 0.85 0.99 0.56 0.96 (task 8, "put both moka pots on the
stove", is the hardest for both: 0.56 vs 0.59). openpi trains on all four LIBERO suites; this run uses
LIBERO-10 only.
