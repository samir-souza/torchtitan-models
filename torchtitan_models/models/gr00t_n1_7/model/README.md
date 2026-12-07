# GR00T N1.7 (torchtitan model package)

Native torchtitan implementation of NVIDIA **Isaac GR00T N1.7**, a 3.1B vision-language-action
policy:
- a Qwen3-VL / Cosmos-Reason2-2B backbone, truncated to 16 LLM layers;
- a 4-block VL self-attention;
- a 32-block AlternateVLDiT flow-matching action head.

Every component is a torchtitan `Module` with a nested `Config`, built from the common `Linear`,
`LayerNorm`, `RMSNorm` and `Embedding` building blocks. Initialization uses `param_init` on each
sub-config, and device-aware buffers come from `_init_self_buffers`. HF checkpoints are loaded
and saved through `Gr00tStateDictAdapter`.

| File | Contents |
|---|---|
| `model.py` | `Gr00tN1d7Model` (`BaseModel`): lifecycle, FSDP, compile regions, `preprocess_inputs`, FLOPs |
| `backbone.py` | Qwen3-VL vision tower (2D RoPE, DeepStack) + Qwen3 text decoder (interleaved M-RoPE) |
| `action_head.py` | embodiment MLPs, AlternateVLDiT (AdaLN), VL self-attention, Euler sampling |
| `state_dict_adapter.py` | native ↔ GR00T HF keys (Conv3d ↔ Linear patch embed, `lm_head` dropped) |
| `flavors.py` | `MODEL_FLAVORS` (`gr00t-n1.7-3b`, `debugmodel`) and `build_model_config(flavor, parallelism=..., layers=...)` |

There is no `sharding.py`: only data parallelism (FSDP2 / HSDP) is supported, and
`build_model_config` rejects TP/CP/PP/EP degrees > 1. There is no `pipeline.py` either; the
model is small enough without it.

## Downloads

The tokenizer/processor comes from `Qwen/Qwen3-VL-2B-Instruct`. `nvidia/Cosmos-Reason2-2B` is
gated, but it has the same architecture and tokenizer, and all backbone weights are already in
the GR00T checkpoint.

```bash
python - <<'EOF'
from huggingface_hub import snapshot_download
snapshot_download("nvidia/GR00T-N1.7-3B", local_dir="assets/hf/GR00T-N1.7-3B",
                  allow_patterns=["*.json", "*.safetensors"])                 # checkpoint
snapshot_download("Qwen/Qwen3-VL-2B-Instruct", local_dir="assets/hf/Qwen3-VL-2B-Instruct",
                  allow_patterns=["*.json", "*.txt"])                         # tokenizer / processor
EOF
```

Fine-tuned LIBERO checkpoints for comparison: `nvidia/GR00T-N1.7-LIBERO` (subfolder `libero_10`).

## Status

| Feature | Status |
|---|---|
| Forward / backward, flow-matching loss, 4-step Euler sampling | done; numerics match HF transformers + Isaac-GR00T (`tests/test_numerics_hf.py`) |
| HF checkpoint load / save (`CheckpointManager` + adapter) | done (`tests/integration_tests.py`) |
| FSDP2, HSDP, gradient accumulation, DCP checkpoint / resume | done |
| `torch.compile` regions (`compile_mode`: `auto` / `backbone` / `head_blocks` / `head` / `regions` / `blocks`) | done. The default `auto` compiles the frozen backbone as one graph. `head_blocks` also compiles each head block and is 1.40× faster at 8 × 8 (see `PROFILING.md` §6) |
| Compiler-friendly head sequence lengths (`action_head.align_seq_lengths`, `GR00T_ALIGN_SEQ`) | done, on by default. Same math as the original lengths (all padding is masked) |
| Activation checkpointing of action-head blocks | wired (`activation_remat`), not benchmarked |
| AWS Trainium2 (`torch_neuronx`) | done; device accuracy vs CPU in `tests/test_device_accuracy.py` |
| Tensor / context / pipeline / expert parallelism | not supported (not needed at 3B) |
| Relative actions, sin/cos state encoding, RTC inference | not implemented (not used by LIBERO) |

## Loss convergence

Two validations follow torchtitan's
[debugging guide](https://github.com/pytorch/torchtitan/blob/main/docs/debugging.md#validating-a-distributed-training-technique).
Curves are compared with `torchtitan_models/tools/loss_compare.py` on full-precision TensorBoard scalars.
They were run on 2026-11-13 on trn2.48xlarge, with torch 2.14.0, torch-neuronx 2.14.3 and torchtitan 0.4.0.

**1. Against a verified baseline: NVIDIA's published LIBERO-10 fine-tune**
(`nvidia/GR00T-N1.7-LIBERO/libero_10/trainer_state.json`).
- Recipe: `gr00t_n1_7_libero10_nvidia_baseline`. It reproduces NVIDIA's setup: all 379 episodes, global batch 1024, lr 1e-4, 2000 warmup steps, cosine schedule over 40k steps, frozen VLM.
- Run as 32 NeuronCores × 8 samples × 4 gradient-accumulation steps, for the first 500 steps.

| Step | NVIDIA (20-step avg) | torchtitan on trn2 (20-step avg) |
|---:|---:|---:|
| 1 | 1.279 | 1.276 |
| 100 | 1.132 | 1.104 |
| 200 | 0.340 | 0.241 |
| 300 | 0.201 | 0.180 |
| 400 | 0.171 | 0.163 |
| 500 | 0.152 | 0.146 |

Both runs start at the same loss and plateau at the same level, then drop sharply. The drop
starts about 30 steps earlier on trn2. The timing of this transition is sensitive to small
perturbations; see the noise band below. From step ~250 on, the curves agree within 3–10%,
and at step 500 within 3.5%.

![loss vs NVIDIA](../benchmarks/loss_vs_nvidia_libero10_500steps.png)

**2. Techniques under test vs a 1D FSDP control.**
- Setup: DP degree 8, identical data and seeds, 300 steps, `GR00T_DETERMINISTIC=1`.
- Data: the 40-episode sample, 8 samples per rank, 10 warmup steps, cosine schedule over 300 steps.

| Run | Parallelism | Techniques | Result |
|---|---|---|---|
| control | FSDP 8 | eager | 1D control set |
| repeat | FSDP 8 | eager | **bitwise identical** to control (loss and grad-norm, all 300 steps) |
| fsdp8_compiled | FSDP 8 | `torch.compile` frozen backbone (default `auto`) | mean rel. diff 2.3%, −1.2% at step 300 |
| hsdp2x4_compiled | HSDP 2 × 4 | `torch.compile` frozen backbone | mean rel. diff 2.0%, −0.9% at step 300 |

![technique comparison](../benchmarks/loss_techniques_fsdp8_300steps.png)

Without the deterministic augmentation fix (§11 of `IMPLEMENTATION.md`), two runs of the
*same* config differed by up to 36% at the transition. That shows how chaotic this phase is,
and why bitwise reproducibility is checked first.
