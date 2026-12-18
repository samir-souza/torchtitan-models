# torchtitan-models

Native [torchtitan](https://github.com/pytorch/torchtitan) ports of robot foundation models
(vision-language-action, VLA), vision-language models and a large mixture-of-experts language model, with
shared datasets, training tooling and evaluation harnesses (closed-loop LIBERO simulation for the VLAs,
held-out VQA for the VLMs). Everything here was developed and validated on AWS Trainium2 (`torch_neuronx`,
trn2.48xlarge, 64 NeuronCores). The models are native torchtitan code, not wrappers around
`transformers`: `BaseModel` / `Module.Config` modules with `param_init`, flavors, a `StateDictAdapter`
for the released checkpoints, FSDP2 and `torch.compile` regions.

Each port is checked against its original implementation: data pipeline, every block, loss,
gradients and sampled actions. The VLAs are then fine-tuned on LIBERO-10 with the authors' published recipe
and evaluated in the LIBERO simulator against the authors' released checkpoint where one exists; the
language model is optimized for pretraining throughput with NKI kernels.

## Models

| Model | Package | Reference implementation | Status |
|---|---|---|---|
| NVIDIA Isaac **GR00T N1.7** (3B) | [`models/gr00t_n1_7`](torchtitan_models/models/gr00t_n1_7/README.md) | [Isaac-GR00T](https://github.com/NVIDIA/Isaac-GR00T) | parity with NVIDIA's LIBERO-10 release |
| NVIDIA Isaac **GR00T N1.6** (3B) | [`models/gr00t_n1_6`](torchtitan_models/models/gr00t_n1_6/README.md) | Isaac-GR00T, branch `n1d6` | parity with NVIDIA's reported LIBERO-10 score |
| Physical Intelligence **π0.5** (3.4B) | [`models/pi05`](torchtitan_models/models/pi05/README.md) | [openpi](https://github.com/Physical-Intelligence/openpi) | parity with openpi's LIBERO release |
| Hugging Face **SmolVLM2** (256M) | [`models/smolvlm2`](torchtitan_models/models/smolvlm2/README.md) | [transformers](https://github.com/huggingface/transformers) `SmolVLMForConditionalGeneration` | logits / gradient parity; VQA fine-tune |
| Alibaba **Qwen3.5-35B-A3B** (35B, 3B active, MoE + Gated DeltaNet) | [`models/qwen3_5`](torchtitan_models/models/qwen3_5/README.md) | torchtitan 0.4 Qwen3.5; [transformers](https://github.com/huggingface/transformers) `Qwen3_5Moe` | logits / gradient parity; 122.1k tokens/s pretraining on one trn2.48xlarge |

## Results: LIBERO-10 simulator success

All rows are evaluated with the same simulator client (`models/gr00t_n1_7/eval/libero_client.py`). Each
model family uses its authors' episode protocol: GR00T runs 20 episodes per task (seeded resets, 8 actions
per plan, 720 steps); openpi runs 50 per task (fixed initial states, 5 actions per plan, 520 steps).
Mean +/- std over evaluation seeds.

| Model | This repo: fine-tuned on trn2 | Authors' checkpoint in this harness | Authors' published | Training throughput (64 NeuronCores) |
|---|---|---|---|---|
| GR00T N1.7 | **92.4% +/- 0.9** (5 seeds, step 18k) | 93.1% +/- 0.8 (5 seeds) | n/a | 1.07 s/step at global batch 1024 (960 samples/s) |
| GR00T N1.6 | **95.7% +/- 1.3** (5 seeds, step 20k) | no checkpoint released | 94.35% | 0.88 s/step at global batch 640 (730 samples/s) |
| π0.5 | **91.2% +/- 0.5** (5 seeds, step 30k, EMA) | 92.1% +/- 1.0 (3 seeds) | 92.4% | 1.9-2.3 s/step at global batch 256 |

SmolVLM2-256M (held-out Cauldron VQA, `models/smolvlm2`): exact match 62.0% for the release -> 76.9% after
a 600-step full fine-tune on trn2 (answer loss 0.386 -> 0.187).

Notes:
- **GR00T N1.6:** the recipe reproduces Isaac-GR00T's sharded batch order. With i.i.d. batches the same
  recipe scores 84.5% +/- 1.3: the policy learns to read LIBERO's half-open reset gripper as "holding the
  book" and fails one task ([STATUS](torchtitan_models/models/gr00t_n1_6/docs/STATUS.md)). Ports should
  copy the reference's batch construction, not only its per-sample processing.
- **π0.5:** openpi trains on all four LIBERO suites; this repo fine-tunes on LIBERO-10 only, the
  same data as the GR00T N1.7 fine-tune.

## Results: Qwen3.5-35B-A3B pretraining throughput

One trn2.48xlarge (64 NeuronCores), sequences of 4096 tokens, 1024 sequences (4.2M tokens) per optimizer step,
4 sequences per core per micro-step, bf16 weights / gradients / Adam state, full activation recompute, random
weights, synthetic tokens and balanced expert routing: **34.34 s per step, 122.1k tokens/s, 21.9 % MFU** (model
FLOPs against 16 x 667 TFLOPS dense BF16). It comes from NKI kernels for the Gated DeltaNet layers (fused
prologue, chunked recurrence forward and backward) and the MoE token dispatch, split compilation of the GDN
layers, and the memory work that fits 4 sequences per core. Settings and the full optimization log:
[`models/qwen3_5`](torchtitan_models/models/qwen3_5/README.md), [STATUS](torchtitan_models/models/qwen3_5/docs/STATUS.md).

## Layout

```
torchtitan_models/
  train.py              entry point: torchtitan.train.main() (+ torch-2.14 import shim, _compat.py)
  scripts/train.sh      torchrun launcher: Neuron compiler caches, Trackio store, RETRIES=N auto-resume
  paths.py              repository paths (REPO_ROOT, assets/, outputs/)
  components/           model-agnostic torchtitan extensions
    profiler.py           NeuronTraceProfiler: torchtitan Profiler + Neuron runtime / device traces
    metrics.py            TrackioMetricsProcessor: torchtitan metrics -> Trackio (local by default)
  tools/                profile_report.py, loss_compare.py, tb_to_trackio.py, summarize_log.py
  datasets/lerobot/     LeRobot v2 dataset (parquet + mp4), embodiments (GR00T modality.json),
                        torchtitan source, prepare_libero.py
  datasets/cauldron/    The Cauldron VQA subsets (Hugging Face datasets, held-out split), torchtitan source
  models/
    gr00t_n1_7/         model, data, components, recipes, eval (policy server + LIBERO client), scripts,
                        tests, benchmarks, docs
    gr00t_n1_6/         same layout; reuses the N1.7 action head, Qwen3 decoder, loss,
                        trainer and eval harness, and the shared SigLIP modules
    common/             modules shared by several ports (SigLIP vision tower)
    pi05/               same layout; reuses the shared SigLIP modules, trainer and eval harness
    smolvlm2/           multimodal decoder from torchtitan's Llama blocks + shared SigLIP; VQA eval
    qwen3_5/            Qwen3.5-35B-A3B on torchtitan's Qwen3.5 model: Trainium seams, kernels/ (NKI GDN and
                        MoE kernels), vocabulary-chunked loss, FineWeb continued-pretraining recipe
requirements.txt        exact pip freeze of the training venv (Python 3.14, torch 2.14 + torch-neuronx 2.14.3)
```

Not tracked in git, created by the setup steps below: `venv/`, `assets/` (checkpoints, datasets,
reference checkouts, reference venvs), `outputs/` (runs, evals), `sim/` (LIBERO simulator venv),
`.neuron_cache/`.

## Setup

Run everything from the repository root. `scripts/train.sh` puts the repository on `PYTHONPATH`; for
other commands use `PYTHONPATH=.` (or `pip install -e .`).

**1. Training environment** (trn2, Ubuntu 26.04 with glibc >= 2.43, Python 3.14):

```bash
python3.14 -m venv venv && venv/bin/pip install -r requirements.txt   # includes the AWS Neuron pip index
```

**2. Checkpoints and tokenizers** (into `assets/hf/`; the weights are not redistributed here, see their licenses):

```bash
hf() { venv/bin/python -c "from huggingface_hub import snapshot_download as s; s('$1', local_dir='assets/hf/$2')"; }
hf nvidia/GR00T-N1.7-3B GR00T-N1.7-3B;  hf Qwen/Qwen3-VL-2B-Instruct Qwen3-VL-2B-Instruct     # GR00T N1.7
hf nvidia/GR00T-N1.7-LIBERO GR00T-N1.7-LIBERO                                                 # N1.7 reference: libero_10/
hf nvidia/GR00T-N1.6-3B GR00T-N1.6-3B                                                         # GR00T N1.6
git clone --depth 1 -b n1d6 https://github.com/NVIDIA/Isaac-GR00T assets/ref/Isaac-GR00T-n1d6 && \
  mkdir -p assets/hf/Eagle-Block2A-2B-v2 && cp assets/ref/Isaac-GR00T-n1d6/gr00t/model/modules/nvidia/Eagle-Block2A-2B-v2/\
{vocab.json,merges.txt,tokenizer_config.json,added_tokens.json,special_tokens_map.json,chat_template.json} assets/hf/Eagle-Block2A-2B-v2/
hf lerobot/pi05_base pi05_base;  hf lerobot/pi05_libero pi05_libero                           # π0.5 (= openpi's weights)
mkdir -p assets/hf/paligemma_tokenizer && curl -o assets/hf/paligemma_tokenizer/paligemma_tokenizer.model \
  https://storage.googleapis.com/big_vision/paligemma_tokenizer.model
mkdir -p assets/hf/pi05_libero_openpi_assets/assets/physical-intelligence/libero && curl -o \
  assets/hf/pi05_libero_openpi_assets/assets/physical-intelligence/libero/norm_stats.json \
  https://storage.googleapis.com/openpi-assets/checkpoints/pi05_libero/assets/physical-intelligence/libero/norm_stats.json
```

SmolVLM2: `hf HuggingFaceTB/SmolVLM2-256M-Video-Instruct SmolVLM2-256M-Video-Instruct`.
Qwen3.5: `hf Qwen/Qwen3.5-35B-A3B-Base Qwen3.5-35B-A3B-Base` (only `*.json` and `merges.txt` when training from
random weights).

**3. Datasets** (LIBERO-10 in LeRobot v2 format, `IPEC-COMMUNITY/libero_10_no_noops_1.0.0_lerobot`;
The Cauldron `cocoqa` + `tallyqa` for SmolVLM2):

```bash
D=assets/data/libero_10_no_noops_1.0.0_lerobot
PYTHONPATH=. venv/bin/python -m torchtitan_models.datasets.lerobot.prepare_libero --root $D --num-episodes -1   # + GR00T stats
PYTHONPATH=. venv/bin/python -m torchtitan_models.models.pi05.data.norm_stats --data $D --out $D/meta/pi05_norm_stats.json
PYTHONPATH=. venv/bin/python -m torchtitan_models.datasets.cauldron.source --root assets/data/the_cauldron  # 5.6 GB
```

**4. LIBERO simulator** (Python 3.12 venv in `sim/`, headless EGL rendering):
`bash torchtitan_models/models/gr00t_n1_7/scripts/setup_libero_sim.sh`

**5. Reference environments** (optional, only for the parity tests): each model's
`tests/reference/setup_reference_env.sh` (N1.6: Isaac-GR00T n1d6 with transformers 4.51; π0.5: openpi
with transformers 4.53 + openpi's patches). N1.7's reference runs in the training venv
(`git clone --depth 1 https://github.com/NVIDIA/Isaac-GR00T assets/ref/Isaac-GR00T`).

## Train and evaluate

```bash
# MODULE = recipe module, CONFIG = recipe function (see each model's README / recipes.py docstring)
NPROC=64 RETRIES=20 MODULE=torchtitan_models.models.gr00t_n1_7.recipes CONFIG=gr00t_n1_7_libero10_full \
    OUTPUT_DIR=outputs/n17 bash torchtitan_models/scripts/train.sh
NPROC=64 RETRIES=20 MODULE=torchtitan_models.models.gr00t_n1_6.recipes CONFIG=gr00t_n1_6_libero10_full \
    OUTPUT_DIR=outputs/n16 bash torchtitan_models/scripts/train.sh
NPROC=64 RETRIES=20 MODULE=torchtitan_models.models.pi05.recipes CONFIG=pi05_libero10_full \
    OUTPUT_DIR=outputs/pi05 bash torchtitan_models/scripts/train.sh
NPROC=64 MODULE=torchtitan_models.models.smolvlm2.recipes CONFIG=smolvlm2_cauldron \
    OUTPUT_DIR=outputs/smolvlm2 bash torchtitan_models/scripts/train.sh
NPROC=64 MODULE=torchtitan_models.models.qwen3_5.recipes CONFIG=qwen35_text_cpt \
    OUTPUT_DIR=outputs/qwen35 bash torchtitan_models/scripts/train.sh   # + the settings in models/qwen3_5/README.md

# closed-loop LIBERO-10 (policy servers on NeuronCores, simulator clients on CPU); SEEDS runs seeds in parallel
CKPT=outputs/n17/checkpoint/step-18000  OUT=outputs/eval/n17.json  SEEDS="0 1 2 3 4" bash torchtitan_models/models/gr00t_n1_7/scripts/eval_libero.sh
CKPT=outputs/n16/checkpoint/step-20000  OUT=outputs/eval/n16.json  SEEDS="0 1 2 3 4" bash torchtitan_models/models/gr00t_n1_6/scripts/eval_libero.sh
CKPT=outputs/pi05/checkpoint/step-30000 OUT=outputs/eval/pi05.json SEEDS="0 1 2 3 4" bash torchtitan_models/models/pi05/scripts/eval_libero.sh
# held-out VQA (answer loss + exact match, CPU shards)
WEIGHTS=outputs/smolvlm2/checkpoint/step-600 OUT=outputs/eval/smolvlm2.json bash torchtitan_models/models/smolvlm2/scripts/eval_vqa.sh
```

Metrics go to TensorBoard (`outputs/<run>/tb`) and Trackio (`TRACKIO_DIR=outputs/trackio venv/bin/trackio show`).
To profile, set `GR00T_PROFILE=<N>`, then run `python -m torchtitan_models.tools.profile_report outputs/<run>`.

## Tests

```bash
PYTHONPATH=. TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m pytest torchtitan_models -m "not slow and not neuron"   # CPU unit tests
PYTHONPATH=. TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m pytest torchtitan_models/models/<model>/tests -m slow -s # parity vs reference
PYTHONPATH=. python -m pytest torchtitan_models/models/gr00t_n1_7/tests -m neuron                              # Trainium accuracy
PYTHONPATH=. python -m torchtitan_models.models.gr00t_n1_7.tests.block_battery all                           # per-block CPU / Neuron battery
PYTHONPATH=. python -m torchtitan_models.models.gr00t_n1_6.tests.block_battery all [--configs cpu]           # N1.6: + vs Isaac-GR00T n1d6
PYTHONPATH=. python -m torchtitan_models.models.<model>.tests.integration_tests outputs/<empty_dir>            # torchrun jobs on Trainium
```

## Known issues

- **Restarts after checkpoint saves.** On long multi-rank runs, the Neuron runtime sometimes fails right
  after a checkpoint save (`NRT EXECUTION FAILED: ... Invalid NEFF ... operation=allreduce`, sometimes
  with `lazy::AllocBind: NRT_RESOURCE`). The save itself completes, and `RETRIES=N` in `scripts/train.sh`
  resumes from it without losing steps. Not yet root-caused.
- **torch 2.14 vs torchtitan 0.4.** torchtitan 0.4.0 targets torch 2.15; `torchtitan_models/_compat.py`
  adds two placeholder names to `torch.distributed.pipelining` (pipeline parallelism is not used).

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for how to add a model or a dataset and what a port is expected to
validate.

## License and acknowledgements

The code in this repository is MIT-licensed ([LICENSE](LICENSE)). The ports follow, and their tests run
against, the original implementations: [torchtitan](https://github.com/pytorch/torchtitan) (BSD-3-Clause),
[Isaac-GR00T](https://github.com/NVIDIA/Isaac-GR00T) (Apache-2.0), [openpi](https://github.com/Physical-Intelligence/openpi)
(Apache-2.0), [LeRobot](https://github.com/huggingface/lerobot) (Apache-2.0) and
[LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) (MIT) and
[transformers](https://github.com/huggingface/transformers) (Apache-2.0). See [NOTICE](NOTICE). Model weights
are not included and are governed by their own licenses: NVIDIA Open Model License for GR00T,
Gemma terms for PaliGemma / π0.5, and Apache-2.0 for SmolVLM2 and Qwen3.5. The Qwen3.5 GDN forward kernel
(`models/qwen3_5/kernels/nki_gdn_fwd.py`) is derived from AWS's nkilib (Apache-2.0).
