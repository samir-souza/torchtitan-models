# GR00T N1.7 fine-tuning throughput on trn2.48xlarge

1. **Entity:** arsamir
2. **Model:** GR00T N1.7 3B (`gr00t-n1.7-3b` flavor): frozen bf16 Qwen3-VL backbone (1.52B params), trainable action head (1.62B params, fp32 master weights, bf16 compute via FSDP2 mixed precision).
3. **Hardware:** trn2.48xlarge (logical NeuronCore config 2). 16 Trainium2 devices × 4 logical NeuronCores, 24 GiB HBM per logical core. One rank per logical core.
4. **Performance** (100 steps per run; median step time over steps 51-100). Training recipe: `torchtitan_models.models.gr00t_n1_7.recipes:gr00t_n1_7_libero10` (LIBERO-10 sample, 40 episodes; 2 views at 256², 16-step action chunks); resolved configs in `configs/<name>.txt` (`--print-config`).

| Config | Ranks | Batch/rank | Step (s) | Samples/s | Samples/s/core | TFLOPs/core | Peak HBM/core (GiB) | Notes |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `fsdp8_eager` | 8 | 8 | 1.21 | 52.8 | 6.60 | 7.52 | 12.1 | eager |
| `fsdp8_compiled` | 8 | 8 | 1.14 | 56.1 | 7.01 | 7.99 | 12.0 | default: frozen backbone compiled as one graph |
| `fsdp16_compiled` | 16 | 8 | 2.19 | 58.3 | 3.65 | 4.15 | 14.8 |  |
| `fsdp32_compiled` | 32 | 8 | 1.39 | 184.0 | 5.75 | 6.55 | 12.1 |  |
| `fsdp64_compiled` | 64 | 8 | 3.00 | 170.4 | 2.66 | 3.04 | 18.8 | all 64 logical NeuronCores |
| `fsdp8_compiled_bf16reduce` | 8 | 8 | 1.12 | 57.2 | 7.16 | 8.16 | 10.1 | bf16 gradient reduce-scatter |

**Run-to-run variance and scaling.** Each launch settles into a step time at start-up and keeps
it for the whole run (step times are stable within a run). Repeated launches of the same config,
same cores, compiled backbone, batch 8/rank, 60–100 steps:

| Ranks | Step time per launch (s) | Throughput, typical launch (samples/s) |
|---:|---|---:|
| 8 | 1.14, 1.11, 1.09 | 56 |
| 16 | 2.19, 1.32, 1.33 (cores 16-31), 2.13 | 97 (fast launches) / 59 (slow) |
| 32 | 1.39, 1.39 | 184 |
| 64 | 3.00, 2.19, 2.20 | 233 |

16- and 64-rank launches are bimodal; 8 and 32 ranks were stable. *Update 2026-11-17 (`PROFILING.md`):* these runs used Grain's 16 reader threads per rank and OMP 4, which oversubscribe the host CPUs at 64 ranks. With the new defaults (2 threads, OMP 1), 64 ranks × batch 16 runs at 2.99–3.15 s/step instead of 4.36. Re-run this table with the new defaults. The original analysis follows.
It is per-launch rather than per-step, and the same cores were fast in one launch and slow in the
next, so a start-up choice (collective algorithm / ring order, NUMA thread pinning) is suspected
rather than the device set. To diagnose: profile a slow vs a fast launch with the Neuron
profiler, and log the collective topology at init.

**HSDP.** `data_parallel_replicate_degree > 1` works when each shard group stays within one
Trainium device (2 × 4 on 8 ranks: converges like FSDP). It crashes in the Neuron runtime when a
shard group spans 2 devices (2 × 8, 4 × 8, 8 × 8):
`enc_op_list::validate_and_merge_ccops: Assertion 'compl_report_addr.size() == 1' failed`.

5. **Versions / date:** 2026-11-13 18:56 UTC; torch 2.14.0+cpu, torch-neuronx 2.14.3.0.282+dc70ffa, neuronx-cc 2.28.7631.0+8f7b0cf5, torchtitan 0.4.0, transformers 4.57.3.
6. **Notes:**
   - TFLOPs are model FLOPs from `Gr00tN1d7Model.Config.get_nparams_and_flops`: 2× params × tokens for the frozen backbone forward, 6× for the trained head. Attention and elementwise FLOPs are not counted. One sample is one "token" in torchtitan's metrics.
   - Data loading is not a bottleneck (~5 ms per step).
   - Exact reproduction: `requirements.txt` (pip freeze) and `python -m torchtitan_models.models.gr00t_n1_7.scripts.benchmark`.
