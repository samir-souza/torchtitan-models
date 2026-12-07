# Contributing

Contributions of new model ports, datasets, performance work and fixes are welcome.

## Adding a model

Create `torchtitan_models/models/<name>/` with the layout of the existing models:

| Path | Contents |
|---|---|
| `model/` | Native torchtitan model: `BaseModel` / `Module.Config` modules with `param_init`, `flavors.py` (the released size plus a tiny `debugmodel`), a `StateDictAdapter` for the released checkpoint format |
| `data/` | Framework-agnostic sample processor and collator (static shapes) |
| `components/` | torchtitan `SampleProcessor` / `Collator` / tokenizer / trainer wrappers |
| `recipes.py` | Functions returning a `Trainer.Config`, selected with `MODULE=... CONFIG=...`; the authors' published recipe as `<model>_<dataset>_full` |
| `eval/`, `scripts/` | Policy server for the shared LIBERO client, `eval_libero.sh` wrapper |
| `tests/` | See below |
| `README.md`, `docs/STATUS.md` | What the model is, how to run it, validation results and run log |

Follow torchtitan's [model porting guide](https://github.com/pytorch/torchtitan/blob/main/torchtitan/models/README.md).
Reuse the shared pieces: `components/` (profiler, Trackio metrics), `tools/`, `datasets/`, `scripts/train.sh`,
the GR00T N1.7 eval client / policy-server protocol, and existing blocks where the math is the same (shared modules live in
`models/common/`). Do not wrap `transformers` models; external libraries are fine for
everything that is not the model itself (pin them in `requirements.txt`).

Keep package `__init__.py` files free of heavy imports: the simulator venv and the reference venvs import
single submodules without torch or torchtitan.

## What a port should validate

1. **Unit tests** (`-m "not slow and not neuron"`, CPU, seconds): `debugmodel` forward / backward, trainability,
   state-dict adapter round trip, checkpoint key coverage, data helpers.
2. **Parity vs the original implementation** (`-m slow`, CPU fp32): data pipeline (tokens, pixels,
   normalization, augmentation), outputs and gradients of the training forward, sampled actions. If the original
   needs other library versions, run it in its own venv (`tests/reference/setup_reference_env.sh`) and compare
   through saved fixtures, as GR00T N1.6 and π0.5 do.
3. **Per-block battery** (`tests/block_battery.py`): every block imported from both implementations on captured
   real inputs, plus CPU vs Neuron eager vs Neuron compiled, fp32 and bf16.
4. **Integration tests** (`tests/integration_tests.py`): torchrun jobs on Trainium: eager, FSDP, compile regions,
   HF checkpoint load and export, DCP save and resume.
5. **End-to-end**: the authors' recipe on the target benchmark, evaluated with >= 3 seeds (closed-loop success
   varies by several points between seeds), next to the authors' checkpoint in the same harness.

## Adding a dataset

Create `torchtitan_models/datasets/<name>/` with a raw-sample dataset class and a torchtitan `Configurable`
source (see `datasets/lerobot/source.py`). Model-specific processing (tokenization, augmentation,
normalization) belongs to the model's `data/` and `components/`.

## Style

Python 3.14, 120-character lines, type hints, docstrings that state what is reproduced from where. Run the
CPU unit tests of every model you touch before opening a pull request.
