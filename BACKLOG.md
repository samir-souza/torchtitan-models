# Backlog

Planned work, roughly in priority order. Open an issue or a pull request to pick one up.

- **LoRA for every model.** Parameter-efficient fine-tuning as a model-agnostic option (torchtitan's
  `LoRAConverter` / `torchtitan.models.common.lora`): adapters on selected linears, the rest frozen, adapter-only
  checkpoints and merge-on-export through each model's `StateDictAdapter`. Needs a per-model default target set
  (e.g. decoder attention projections) and integration tests (FSDP, resume, HF export).
