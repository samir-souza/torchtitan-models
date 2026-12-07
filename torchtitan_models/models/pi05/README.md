# π0.5 in torchtitan

A native torchtitan port of Physical Intelligence's **π0.5** (openpi `pi05`), fine-tuned on LIBERO-10
on Trainium2 with openpi's `pi05_libero` recipe. It shares the LeRobot data source, launcher, Trackio
metrics, profiler and LIBERO evaluation harness with the GR00T models, and uses the shared SigLIP
modules (`models/common/siglip.py`) for the vision tower.

| | π0.5 (openpi `pi05_libero`) |
|---|---|
| VLM | PaliGemma: SigLIP So400m/14 (27 layers, 224 px, 256 tokens per camera) + linear projector + Gemma 2B (18 layers) |
| Action expert | Gemma 300M (18 layers, 1024 wide), adaRMS time conditioning, joint attention with the VLM per layer |
| Action | flow matching, horizon 10, 32-dim (7 used), 10 Euler steps at inference, no state input |
| Training | full fine-tune of `pi05_base`, batch 256, 30k steps, lr 5e-5 (10k warmup, then constant), AdamW (0.9, 0.95), EMA 0.999 |
| Data | quantile normalization, `resize_with_pad` to 224, augmax augmentation (crop / rotate / colour jitter) |
| Result | LIBERO-10 91.2% +/- 0.5 (5 seeds) vs openpi's release 92.1% in the same harness (92.4% published); `docs/STATUS.md` |

## Layout

```
model/      gemma.py (Gemma layers, adaRMS, joint attention block), model.py (Pi05Model), flavors.py,
            state_dict_adapter.py (openpi / lerobot PyTorch checkpoints)
data/       processor.py (openpi pi05_libero input pipeline), collator.py, norm_stats.py (openpi RunningStats)
components/ data.py, trainer.py (EMA export), tokenizer.py (SentencePiece)
recipes.py  pi05_libero10 (40 episodes), pi05_libero10_full (openpi's recipe on LIBERO-10)
eval/       policy_server.py      scripts/  eval_libero.sh (openpi's LIBERO protocol by default)
tests/      unit, parity vs openpi (reference/ = separate openpi venv), norm stats, integration
docs/STATUS.md
```

## Assets

```
assets/hf/pi05_base, assets/hf/pi05_libero      huggingface-cli download lerobot/pi05_{base,libero}
    (bit-identical to openpi's gs://openpi-assets/checkpoints/pi05_{base,libero}, converted to PyTorch by
    openpi's examples/convert_jax_model_to_pytorch.py; checked except the unused expert lm_head)
assets/hf/paligemma_tokenizer/paligemma_tokenizer.model   gs://big_vision/paligemma_tokenizer.model
assets/hf/pi05_libero_openpi_assets/assets/physical-intelligence/libero/norm_stats.json   openpi's stats (4 suites)
assets/data/libero_10_no_noops_1.0.0_lerobot/meta/pi05_norm_stats.json
    python -m torchtitan_models.models.pi05.data.norm_stats --data <root> --out <root>/meta/pi05_norm_stats.json
```

Note the LIBERO data conventions: openpi's dataset (`physical-intelligence/libero`) stores the gripper
action in the environment convention (-1 open, +1 close); the GR00T LIBERO-10 data used here stores
1 = open, 0 = closed. The policy server is told which (`--gripper env|unit_open`).

## Train / evaluate

```bash
NPROC=64 RETRIES=20 MODULE=torchtitan_models.models.pi05.recipes CONFIG=pi05_libero10_full \
    OUTPUT_DIR=outputs/pi05_libero10_full bash torchtitan_models/scripts/train.sh
CKPT=outputs/pi05_libero10_full/checkpoint/step-30000 OUT=outputs/eval/pi05_ours.json SEEDS="0 1 2 3 4" \
    bash torchtitan_models/models/pi05/scripts/eval_libero.sh
```

## Test

```bash
PYTHONPATH=. TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m pytest torchtitan_models/models/pi05/tests -m "not slow and not neuron"
bash torchtitan_models/models/pi05/tests/reference/setup_reference_env.sh   # once: openpi reference venv
PYTHONPATH=. TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m pytest torchtitan_models/models/pi05/tests -m slow -s
PYTHONPATH=. python -m torchtitan_models.models.pi05.tests.integration_tests outputs/<empty_dir>
```
