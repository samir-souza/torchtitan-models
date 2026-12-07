# GR00T N1.7 for torchtitan (AWS Trainium2)

A self-contained port of NVIDIA **Isaac GR00T N1.7** (`nvidia/GR00T-N1.7-3B`) to
[torchtitan](https://github.com/pytorch/torchtitan). It fine-tunes on LeRobot datasets
(recipe: LIBERO-10) on AWS Trainium2 through `torch_neuronx`.

The **model is a native torchtitan model** (`Module`/`Config` components, `param_init`, flavors,
state-dict adapter; see [`model/README.md`](model/README.md)), not a wrapper around HF
`transformers`. The package follows torchtitan's
[model porting guide](https://github.com/pytorch/torchtitan/blob/main/torchtitan/models/README.md).
Everything around the model reuses standard libraries:
- `transformers.Qwen3VLProcessor` for the prompt, tokenization and image patches;
- `albumentations` / OpenCV for GR00T's image augmentation;
- PyAV for video decoding;
- torchtitan for the trainer, FSDP2, optimizer and checkpointing.

| Component | Implementation | Verified against |
|---|---|---|
| Qwen3-VL vision tower (24 ViT blocks, 2D RoPE, DeepStack) | `model/backbone.py` | HF `Qwen3VLForConditionalGeneration` 4.57.3 |
| Qwen3 LLM truncated to 16 layers (M-RoPE) | `model/backbone.py` | HF, features rel. err 1.8e-7 (fp32, weights loaded through the adapter) |
| VL self-attention (4 layers) + AlternateVLDiT (32 layers, AdaLN) | `model/action_head.py` | Isaac-GR00T `Gr00tN1d7ActionHead` (diffusers), loss bit-exact |
| Embodiment MLPs, flow matching (Beta(1.5, 1) time, 1000 buckets) | `model/action_head.py`, `model/model.py` | same |
| HF checkpoint ↔ torchtitan state dict | `model/state_dict_adapter.py` | load + export round-trip in integration tests |
| Processor: GR00T q01/q99 normalization + padding; albumentations augmentation; HF `Qwen3VLProcessor`; host-side M-RoPE ids | `data/processor.py` | M-RoPE ids identical to HF `get_rope_index` |
| LeRobot v2 loader (parquet + PyAV-decoded frame cache), shared with other models | `torchtitan_models/datasets/lerobot/` | statistics match NVIDIA's LIBERO-10 `statistics.json` (~1e-7) |
| torchtitan processor / collator / loss / tokenizer / trainer components, recipes | `components/`, `recipes.py` | integration tests + loss convergence on trn2 |

## Layout

This model lives in the `torchtitan_models` repository (see the top-level `README.md`):

```
torchtitan_models/
  train.py, scripts/train.sh     shared entry point (torchtitan.train + torch-2.14 import shim) and torchrun launcher
  components/                    shared torchtitan extensions: NeuronTraceProfiler, TrackioMetricsProcessor
  tools/                         shared tools: profile_report, loss_compare, tb_to_trackio, summarize_log
  datasets/lerobot/              LeRobot v2 dataset, video decoding, modality/embodiment configs, torchtitan
                                 source, prepare_libero (download + decode + statistics)
  models/gr00t_n1_7/             this model
    model/                       torchtitan model package: model.py, backbone.py, action_head.py,
                                 state_dict_adapter.py, flavors.py, README.md
    data/                        GR00T sample processor (normalization, augmentation, prompt) and collator
    components/                  torchtitan processor / collator / loss / tokenizer / trainer
    recipes.py                   training recipes (configured with env vars)
    eval/                        closed-loop LIBERO evaluation: policy server + simulator client
    scripts/                     eval_libero.sh, eval_summary, export_hf, eval_loss, benchmark, setup_libero_sim.sh
    tests/                       unit, numerics vs HF / Isaac-GR00T, training and data parity, block battery,
                                 device accuracy, integration tests, test recipes
    benchmarks/                  performance reports (torchtitan benchmark format)
    docs/                        STATUS.md, IMPLEMENTATION.md, PROFILING.md
```

## Quick start

Install the environment. It needs Python 3.14 and glibc ≥ 2.43; Ubuntu 26.04 works.

```bash
python3.14 -m venv venv && venv/bin/pip install -r requirements.txt
```

Paths below are relative to the repository root (the folder that contains `torchtitan_models/`). It
must be on `PYTHONPATH`; `torchtitan_models/scripts/train.sh` sets that up for you.

```bash
# 0. Assets. Cosmos-Reason2-2B is gated, but every backbone weight is inside the GR00T
#    checkpoint, so only the (identical) Qwen3-VL-2B config + tokenizer are needed.
python - <<'EOF'
from huggingface_hub import snapshot_download
snapshot_download("nvidia/GR00T-N1.7-3B", local_dir="assets/hf/GR00T-N1.7-3B",
                  allow_patterns=["*.json", "*.safetensors"])
snapshot_download("Qwen/Qwen3-VL-2B-Instruct", local_dir="assets/hf/Qwen3-VL-2B-Instruct",
                  allow_patterns=["*.json", "*.txt"])
EOF

# 1. Dataset: download LIBERO-10, decode a sample of 40 episodes, compute statistics.
PYTHONPATH=. python -m torchtitan_models.datasets.lerobot.prepare_libero \
    --root assets/data/libero_10_no_noops_1.0.0_lerobot --num-episodes 40

# 2. Fine-tune on 16 logical NeuronCores (one rank per core).
NPROC=16 GR00T_BATCH=8 GR00T_STEPS=2000 bash torchtitan_models/scripts/train.sh

# 2b. Full LIBERO-10 fine-tune, validated against NVIDIA's release (all 379 episodes: run
#     prepare_libero with --num-episodes -1 first). 64 ranks x 16 = global batch 1024, NVIDIA's
#     schedule, fp32 gradient reduce, checkpoints every 2000 steps. ~5.5 h on one trn2.48xlarge
#     (1.07 s/step). RETRIES resumes after the occasional post-checkpoint runtime failure.
NPROC=64 RETRIES=20 CONFIG=gr00t_n1_7_libero10_full OUTPUT_DIR=outputs/libero10_full \
    bash torchtitan_models/scripts/train.sh

# 3. Closed-loop LIBERO-10 evaluation (simulator env: torchtitan_models/models/gr00t_n1_7/scripts/setup_libero_sim.sh).
#    Success varies by several points between seeds of one checkpoint: evaluate >= 3 seeds.
SEEDS="0 1 2" CKPT=outputs/libero10_full/checkpoint/step-18000 OUT=outputs/eval/libero10_full.json \
    bash torchtitan_models/models/gr00t_n1_7/scripts/eval_libero.sh
#    Intermediate checkpoints are DCP: export first with
#    python -m torchtitan_models.models.gr00t_n1_7.scripts.export_hf --dcp <run>/checkpoint/step-N --base assets/hf/GR00T-N1.7-3B --out <dir>

# Bring-up configs
NPROC=1 MODULE=torchtitan_models.models.gr00t_n1_7.tests.recipes CONFIG=gr00t_n1_7_debugmodel      bash torchtitan_models/scripts/train.sh  # tiny random model
NPROC=8 MODULE=torchtitan_models.models.gr00t_n1_7.tests.recipes CONFIG=gr00t_n1_7_libero10_debug  bash torchtitan_models/scripts/train.sh  # real model, 20 steps
```

All knobs are environment variables, documented at the top of `recipes.py`:
`GR00T_EPISODES`, `GR00T_BATCH`, `GR00T_GLOBAL_BATCH`, `GR00T_STEPS`, `GR00T_LR`,
`GR00T_COMPILE_MODE` (default `auto` = the frozen backbone as one graph + each head block compiled), `GR00T_REDUCE_DTYPE`, `GR00T_SAVE_EVERY`, `GR00T_TUNE_LLM` / `GR00T_TUNE_VISUAL`, and the asset paths.
torchtitan 0.4's CLI has no free-form overrides, which is why env vars are used. For anything
else, write your own recipe function that returns a modified `Gr00tTrainer.Config`.

### Default recipe

This is NVIDIA's LIBERO fine-tune setup:
- The Qwen3-VL backbone is **frozen**: bf16, replicated, run under `no_grad`.
- The action head trains (~1.6B params): fp32 master weights, bf16 compute via the FSDP2 mixed-precision policy.
- AdamW: lr 1e-4, betas (0.9, 0.999), wd 1e-5. Cosine decay, 5% warmup, grad clip 1.0.
- Embodiment `libero_sim` (projector 2), with 2 views (`image`, `wrist_image`) at 256².
- State: 8-D, normalized and zero-padded to 132.
- Action chunk: 16×7, padded to 40×132 with a mask.
- State dropout 0.2 in both the processor and the model, as in the reference config.

"Tokens" in torchtitan logs are **samples**: `max_context_length=1` and
`num_tokens_per_microbatch_per_dp_rank = batch size`.

### Metrics (Trackio, TensorBoard) and profiling

- **Trackio:** every run logs torchtitan's metrics (loss, grad norm, lr, throughput, TFLOPs, MFU, memory, timings) to Trackio, run by run, in the local store `outputs/trackio` (`TRACKIO_DIR`, set by `scripts/train.sh`). Browse them with:

  ```bash
  TRACKIO_DIR=outputs/trackio venv/bin/trackio show --project gr00t-n1.7
  ```

  On a remote host, forward the port first, e.g. `ssh -L 7860:localhost:7860 <host>`.
  - **Knobs:** `GR00T_TRACKIO=0` turns it off. `GR00T_TRACKIO_PROJECT` / `GR00T_TRACKIO_RUN` set the project and run name; the run name defaults to the output folder. A restarted job appends to its run.
  - **Publishing:** `GR00T_TRACKIO_SPACE=<user>/<space>` syncs to a Hugging Face Space, which publishes the metrics.
  - **Older runs:** `python -m torchtitan_models.tools.tb_to_trackio outputs/<run>` imports a run's TensorBoard history.
- **TensorBoard:** scalars are also written to `outputs/<run>/tb/`.
- **Profiling:** see [`docs/PROFILING.md`](docs/PROFILING.md) (`GR00T_PROFILE=<N>`, then `python -m torchtitan_models.tools.profile_report outputs/<run>`).

### Other datasets / embodiments
1. Write a `meta/modality.json` (GR00T format) for your LeRobot dataset.
2. Compute statistics with `LeRobotDataset(...).compute_statistics()`.
3. Point `LeRobotSource.Config(modality_json=..., embodiment="new_embodiment", action_horizon=H)`
   and `Gr00tProcessor.Config(...)` at them.

New embodiments use projector index 10 (`new_embodiment`), as in Isaac-GR00T.

## Tests

```bash
# unit tests (CPU, ~1 min): flavors, param init, state-dict adapter, data pipeline, forward/backward
PYTHONPATH=. TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m pytest torchtitan_models/models/gr00t_n1_7/tests -m "not slow and not neuron"

# numerics vs HF transformers Qwen3-VL + Isaac-GR00T action head (CPU fp32, ~2 min). The torchtitan
# model is loaded through the state-dict adapter. The GR00T sources are read from a checkout.
git clone --depth 1 https://github.com/NVIDIA/Isaac-GR00T assets/ref/Isaac-GR00T
PYTHONPATH=. TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m pytest torchtitan_models/models/gr00t_n1_7/tests -m slow

# training-mode parity vs Isaac-GR00T (dropout sites, train-step loss + all gradients, loss
# normalization, flow-time sampling): part of -m slow, or alone:
PYTHONPATH=. TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m pytest torchtitan_models/models/gr00t_n1_7/tests/test_train_parity.py -m slow -s

# data pipeline parity vs Isaac-GR00T's processor + collator (NVIDIA's LIBERO-10 processor config)
PYTHONPATH=. TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m pytest torchtitan_models/models/gr00t_n1_7/tests/test_data_parity.py -m slow -s

# per-block numerics battery: every block, CPU vs Neuron eager vs Neuron compiled, fwd + bwd, fp32/bf16
PYTHONPATH=. python -m torchtitan_models.models.gr00t_n1_7.tests.block_battery all     # -> outputs/block_battery/report.md

# device accuracy vs CPU on Trainium (2-layer model; full model: run the module as a script)
PYTHONPATH=. python -m pytest torchtitan_models/models/gr00t_n1_7/tests -m neuron
PYTHONPATH=. python -m torchtitan_models.models.gr00t_n1_7.tests.test_device_accuracy [--layers 2]

# integration tests: real torchrun jobs (training loop, FSDP, compile regions, HF load/export, resume)
PYTHONPATH=. python -m torchtitan_models.models.gr00t_n1_7.tests.integration_tests outputs/integration --ngpu 8
```

## Environment notes / workarounds (no installed package is modified)

- **Host requirements.** The `torch_neuronx 2.14.3` wheel requires **glibc ≥ 2.43** (e.g. Ubuntu
  26.04). The venv uses Python 3.14 (see `requirements.txt`).

- **torchtitan 0.4.0 vs. torch 2.14.** torchtitan 0.4.0 targets the PyTorch 2.15 RC and imports two
  `torch.distributed.pipelining` names that 2.14 lacks: `analyze_pipeline_activation_liveness`
  and `PipelineStageInfo`. Only the MoE + pipeline-parallel runtime uses them.
  `torchtitan_models/_compat.py` defines *placeholders* for those two names, and only
  when they are missing. Without this, `import torchtitan.train` fails. Remove the shim once
  the venv has torch 2.15.
- **Static shapes for Neuron.** Prompts are left-padded to a fixed length: the longest task
  prompt, rounded to 8. All images share one patch grid. M-RoPE positions and the
  image-token gather index are computed on the host. Index tensors are int32. A batch
  therefore compiles once, and NEFFs are cached in `.neuron_cache/`.

## Fidelity notes

- Backbone features are `hidden_states[-1]` of transformers-4.57 Qwen3-VL, i.e. *without* the
  final RMSNorm (`TextArgs.final_norm=False`). This was verified numerically, and the
  checkpoint was trained that way.
- Image augmentation uses GR00T's albumentations recipe:
  1. `SmallestMaxSize(256, INTER_AREA)`;
  2. a crop of `int(0.95·side)` (`RandomCrop` for training, `CenterCrop` for eval), equivalent to GR00T's fractional crops at a fixed input size;
  3. `SmallestMaxSize` again;
  4. `ColorJitter` with brightness 0.3, contrast 0.4, saturation 0.5 and hue 0.08.

  It is wrapped in `ReplayCompose` so all views get the same draw.
- The VL self-attention does not mask padding, matching the reference default
  (`strict_vl_padding_mask=False`). Fixed-length padding adds at most
  `seq_len - len(prompt)` pad tokens, the same as the reference with a batch containing the
  longest task.
- The loss is normalized by the number of valid action elements over the *global* batch,
  which is torchtitan's convention. It equals GR00T's per-batch mean when all samples have the
  same horizon and dimensions.

## Status / results

**LIBERO-10 closed-loop success** (200 episodes per evaluation; same simulator harness and policy server for every row; mean ± standard error over evaluation seeds):

| Checkpoint | Seeds | Mean success | Range |
|---|---:|---:|---:|
| NVIDIA `GR00T-N1.7-LIBERO/libero_10` (released) | 5 | 93.1% ± 0.8 | 90.5–95.0% |
| **Ours, `gr00t_n1_7_libero10_full` (fp32 reduce), step 18000** | 5 | **92.4% ± 0.9** | 90.0–95.5% |
| Ours, same recipe with bf16 gradient reduce, step 18000 | 5 | 88.8% ± 1.1 | 86.0–92.0% |

- **Parity:** the torchtitan port fine-tuned on Trainium matches NVIDIA's released checkpoint within the evaluation noise.
- **bf16 gradient reduce:** it is faster but scores ~3.6 points lower at step 18k (equal at 14k / 16k). Keep fp32 reduce (the default).
- **Throughput:** 64 ranks × 16, fp32 reduce: 1.07 s/step (960 samples/s), ~5.3 h for 18k steps.
- **Full tables:** `outputs/eval/sweep_summary.md` and [`docs/STATUS.md`](docs/STATUS.md).

See [`docs/STATUS.md`](docs/STATUS.md) for results and [`docs/IMPLEMENTATION.md`](docs/IMPLEMENTATION.md) for detailed implementation notes and findings.
