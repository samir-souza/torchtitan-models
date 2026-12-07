# GR00T N1.6 in torchtitan

> **Work in progress.** The port matches Isaac-GR00T n1d6 numerically, but the LIBERO-10 fine-tune does not yet
> reproduce NVIDIA's reported score (see Status below and `docs/STATUS.md`).

A native torchtitan port of NVIDIA Isaac **GR00T N1.6** (`nvidia/GR00T-N1.6-3B`, Isaac-GR00T branch
`n1d6`), fine-tuned on LIBERO-10 on Trainium2. Same structure, data source and tooling as
[GR00T N1.7](../gr00t_n1_7/README.md); the action head, Qwen3 decoder modules, loss, trainer, Trackio
metrics, profiler, launcher and LIBERO evaluation harness are shared with it.

| | GR00T N1.6 | GR00T N1.7 |
|---|---|---|
| VLM | Eagle-Block2A-2B-v2: SigLIP2 (27 layers, 252 px, patch 14) + pixel-unshuffle MLP + Qwen3-1.7B | Cosmos-Reason2-2B (Qwen3-VL) |
| LLM layers kept / trained | 16 / top 4 (fp32) | 16 / none |
| Backbone features | after the final RMSNorm | before it |
| Action head | 32-block AlternateVLDiT, 128-dim state / action, horizon 50 | + 4-block VL self-attention, 132-dim, horizon 40 |
| State dropout | learned `mask_token` (p = 0.8 for LIBERO-10) | zeroed state (p = 0.2) |
| Normalization | min / max | q01 / q99 |
| LIBERO embodiment | `libero_panda` (projector 2) | `libero_sim` (projector 2) |

**Status:** numerics match Isaac-GR00T n1d6 (data, every block, loss, gradients, actions; `docs/STATUS.md`).
The LIBERO-10 fine-tune with NVIDIA's recipe reaches 89.0% at step 6000 but ends at 84.5% +/- 1.3
(5 seeds) vs NVIDIA's reported 94.35%: one task ("pick up the book and place it in the back compartment
of the caddy") is learned and then lost after step 6000 (0.80 -> 0.03); the other nine average 93.6%.
Open: Neuron eager / compiled block checks (`tests/block_battery.py --configs all`) and run-to-run variance.

## Layout

```
model/            eagle.py (SigLIP2, projector, backbone), action_head.py (N1.7 head + mask_token),
                  model.py (Gr00tN1d6Model), flavors.py, state_dict_adapter.py
data/             processor.py (Eagle prompt / pixels, normalization), collator.py
components/       data.py (torchtitan SampleProcessor / Collator)
recipes.py        gr00t_n1_6_libero10 (40 episodes), gr00t_n1_6_libero10_full (NVIDIA's recipe)
eval/             policy_server.py (N1.6 policy for the shared LIBERO client)
scripts/          eval_libero.sh
tests/            unit, reference parity (reference/ = separate transformers-4.51 venv), integration
docs/STATUS.md    validation results and run log
```

## Assets

```
assets/hf/GR00T-N1.6-3B          huggingface-cli download nvidia/GR00T-N1.6-3B
assets/hf/Eagle-Block2A-2B-v2    tokenizer + chat template, copied from Isaac-GR00T n1d6
                                 gr00t/model/modules/nvidia/Eagle-Block2A-2B-v2 (no weights)
assets/data/libero_10_no_noops_1.0.0_lerobot   shared with N1.7 (datasets/lerobot/prepare_libero.py)
```

The released base checkpoint has no `mask_token` (its config has `state_dropout_prob=0`); like
Isaac-GR00T, it starts from N(0, 0.02). The state-dict adapter skips it on load and saves it.

## Train

```bash
NPROC=64 RETRIES=20 MODULE=torchtitan_models.models.gr00t_n1_6.recipes CONFIG=gr00t_n1_6_libero10_full \
    OUTPUT_DIR=outputs/n16_libero10_full bash torchtitan_models/scripts/train.sh
```

`gr00t_n1_6_libero10_full` is NVIDIA's published LIBERO-10 command (`examples/LIBERO/README.md`):
20k steps, global batch 640, lr 1e-4 cosine with 5% warmup, weight decay 1e-5, state dropout 0.8,
frozen VLM except the top 4 LLM layers. Knobs: see the `recipes.py` docstring (same `GR00T_*`
variables as N1.7).

## Evaluate

```bash
CKPT=outputs/n16_libero10_full/checkpoint/step-20000 OUT=outputs/eval/n16.json SEEDS="0 1 2 3 4" \
    bash torchtitan_models/models/gr00t_n1_6/scripts/eval_libero.sh
```

## Test

```bash
PYTHONPATH=. TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m pytest torchtitan_models/models/gr00t_n1_6/tests -m "not slow and not neuron"
bash torchtitan_models/models/gr00t_n1_6/tests/reference/setup_reference_env.sh      # once: reference venv
PYTHONPATH=. TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m pytest torchtitan_models/models/gr00t_n1_6/tests -m slow -s
PYTHONPATH=. python -m torchtitan_models.models.gr00t_n1_6.tests.integration_tests outputs/<empty_dir>
```

The reference parity tests run NVIDIA's own `Gr00tN1d6` / `Gr00tN1d6Processor` (transformers 4.51.3,
torch 2.7.1, albumentations 1.4.18 in `assets/ref/venv-gr00t-n1d6`) on CPU with flash-attention
replaced by exact CPU attention, and compare data, backbone, loss, gradients and actions.
