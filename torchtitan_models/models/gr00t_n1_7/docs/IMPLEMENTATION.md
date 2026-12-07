# GR00T N1.7 on torchtitan / Trainium2: implementation notes and findings

This document records *what was learned* while porting NVIDIA Isaac GR00T N1.7 to
torchtitan on AWS Trainium2. It covers the reference behaviour that had to be matched,
the environment problems and how they were worked around, the design decisions, the
verification method and results, and the open issues. For usage see `README.md`. For the
latest numbers see `STATUS.md`.

---

## 1. Starting point

| Item | Finding |
|---|---|
| Hardware | trn2.48xlarge: 16 Neuron devices × 4 cores, `logical-neuroncore-config: 2` → **64 logical cores, 24 GB HBM each**; 192 vCPU, 2 TB RAM |
| Preconfigured venv | Python 3.12, torch **2.14.0+cpu**, torch_neuronx **2.14.3** (native `neuron` PrivateUse1 device, eager + `torch.compile(backend="neuron")`), neuronx-cc 2.28, torchtitan **0.4.0**, plus grain, pandas, pyarrow, safetensors, tokenizers, huggingface_hub 1.x |
| Not in the original venv | `transformers`, `diffusers`, `torchvision`, `av`/`torchcodec`, `albumentations`, `opencv`. On 2026-11-13 the venv was rebuilt on Python 3.14 and these were pip-installed (see §10, `requirements.txt`). |
| Model | `nvidia/GR00T-N1.7-3B` (bf16 safetensors, 1031 tensors, `Gr00tN1d7`, transformers 4.57.1) |
| Reference code | `github.com/NVIDIA/Isaac-GR00T`, pinned to `transformers==4.57.3` and `diffusers==0.35.1` |
| Dataset | `IPEC-COMMUNITY/libero_10_no_noops_1.0.0_lerobot`: LeRobot v2.1, 379 episodes / 101,469 frames / 10 tasks, two 256×256 **AV1** mp4 views, 8-D state, 7-D action, 20 fps, 0.64 GB. This is the dataset NVIDIA's LIBERO example uses. |

## 2. GR00T N1.7 architecture (as actually executed)

```
images (2 views, 256²) ─► Qwen3-VL vision tower ─┐   (Cosmos-Reason2-2B = Qwen3-VL-2B arch)
prompt tokens ────────► embed ◄── image embeds ──┤
                         Qwen3 LLM, first 16 of 28 layers (select_layer=16), DeepStack
                         injection after layers 0,1,2 ─► backbone_features [B,S,2048]
                                                     (NO final RMSNorm, see §3.1)
backbone_features ─► vlln LayerNorm ─► VL self-attention (4 blocks, 32×64) ─► vl_embeds
state ─► CategorySpecificMLP[embodiment] ─► 1 token ┐
noisy action chunk + t ─► MultiEmbodimentActionEncoder ─► 40 tokens + pos-emb ┤
                         AlternateVLDiT: 32 blocks (inner dim 32×48=1536, AdaLN on timestep)
                           odd blocks: self-attention over state+action tokens
                           even blocks: cross-attention to vl_embeds, alternating
                                        text-only (idx % 4 == 0) / image-only tokens
                         ─► norm_out + AdaLN shift/scale ─► proj_out_2 (→1024)
                         ─► action_decoder[embodiment] ─► velocity [B,40,132]
```

- Parameters: **3.144B total**. Backbone 1.524B (vision ~0.4B, LLM 16 layers + 311M embedding). Action head 1.621B (DiT 1.09B, VL self-attention 0.20B).
- Flow matching:
  - t = (1 − Beta(1.5, 1)) · 0.999
  - x_t = (1 − t)·noise + t·action
  - target = action − noise
  - t is discretized as ⌊t·1000⌋
  - Loss: Σ(mask · (v̂ − target)²) / Σmask
- Inference: 4 Euler steps from noise, using t_k = k/4.
- Dropout is heavy and duplicated, as in diffusers:
  - The attention output gets two dropouts of 0.2 each: `to_out[1]`, then the block's `final_dropout`.
  - The feed-forward has Dropout(0.2) after the GELU and another after the output projection.
  - Frozen modules are forced to `eval()` every step.
- State dropout is applied **twice** in the reference fine-tune config:
  - processor level: zero the normalized state with p=0.2;
  - model level: zero the state *features* with p=0.2 (`config.json: state_dropout_prob=0.2`).

  Both are reproduced.
- The `use_vl_self_attention` flag in `config.json` is **ignored** by the reference action head. Only `vl_self_attention_cfg.num_layers` matters, and this port matches that.
- Note that `experiment_cfg/conf.yaml` in the LIBERO checkpoint is an *internal* config whose values disagree with `config.json`. `config.json` is authoritative for the architecture.

### NVIDIA's LIBERO fine-tune recipe

This is reproduced as the default (`recipes.gr00t_n1_7_libero10`):
- `tune_llm=False`, `tune_visual=False`; train projector, DiT, `vlln` and VL self-attention.
- AdamW: lr 1e-4, betas (0.9, 0.999), eps 1e-8, wd 1e-5. Cosine schedule with 5% warmup, grad clip 1.0, bf16.
- Embodiment tag `libero_sim` → **projector index 2**.
- Views `image` and `wrist_image`.
- State groups x, y, z, roll, pitch, yaw (1 dim each) + gripper (2 dims) = 8.
- Action groups are the same with gripper = 1 dim, giving 7. Representation is ABSOLUTE (no relative actions).
- Action horizon 16 (`delta_indices` 0..15), padded to 40×132 with a mask.
- q01/q99 min-max normalization to [−1, 1] with clipping.
- Images: random crop of 0.95·side (243 px), resize the shortest edge back to 256 with INTER_AREA, then ColorJitter (brightness 0.3, contrast 0.4, saturation 0.5, hue 0.08). The same parameters are replayed for every view.
- Language: lower-case, punctuation removed (`formalize_language`).
- Step sampling: steps `0 … len−16` of each episode. Indices are never padded past the episode end.

## 3. Non-obvious reference behaviour (each one was verified numerically)

### 3.1 Backbone features are NOT normalized
GR00T takes `outputs.hidden_states[-1]` from `Qwen3VLForConditionalGeneration` under
transformers 4.57. Reading the source suggested that the last entry is replaced by the
final-RMSNorm output (`check_model_inputs(tie_last_hidden_states=True)`). Running it shows the
opposite: `hidden_states[-1]` is the **raw residual stream after layer 16**, with magnitudes of
about 1.5e4 ("massive activations").

The checkpoint was trained on that, and the action head's `vlln` LayerNorm does the
normalization. The first parity run differed by 1.5e4 for this reason, while every individual
layer matched to ~1e-3. The fix is `Qwen3VLTextModel.Config.final_norm = False` (default), documented in
`model/backbone.py`.

### 3.2 Prompt format and tokenization
- The chat template is applied with `add_generation_prompt=False` and **no system prompt** (the Qwen3-VL template only adds one if it is given):
  `<|im_start|>user\n` + 2 × (`<|vision_start|>` + 64×`<|image_pad|>` + `<|vision_end|>`) + language + `<|im_end|>\n`.
- A 256² image → `smart_resize` with factor 32 → unchanged → a 16×16 patch grid → 256 patches → **64 merged tokens**.
- Left padding uses pad id 151643 (`<|endoftext|>`). Image token id 151655.
- Tokenizing the assembled string with the `tokenizers` library (`add_special_tokens=False`) reproduces HF exactly. LIBERO-10 prompts are at most ~150 tokens, so the fixed length is 152 after rounding up to a multiple of 8.

### 3.3 Image patchification (Qwen2-VL image processor)
- Normalization: `(x/255 − 0.5)/0.5`.
- Each still image is repeated ×2 along time (`temporal_patch_size=2`).
- Patches are flattened in **merge-block order**:
  `view(N,1,T,C,gh/2,2,P,gw/2,2,P).permute(0,1,4,7,5,8,3,2,6,9)`
  This gives rows of 3·2·16·16 = 1536 values.
- The Conv3d patch embedding (kernel = stride) equals a `Linear(1536, 1024)` with the weight reshaped `[D, C, T, P, P] → [D, 1536]`.

### 3.4 Vision tower position handling
- The learned 48×48 position table is bilinearly interpolated to the grid (`fast_pos_embed_interpolate`), then permuted to merge-block order.
- The 2D RoPE uses (row, col) of each patch in merge-block order with head_dim/2 frequencies, computed in fp32.
- Attention is block-diagonal per image (`cu_seqlens`).
- DeepStack features come from vision blocks 5, 11 and 17 through post-shuffle-norm mergers. They are **added** at image-token positions after LLM layers 0, 1 and 2.
- The vision MLP uses GELU-tanh, the merger exact GELU, and the LayerNorm eps is 1e-6.

### 3.5 Text M-RoPE
- Interleaved M-RoPE with sections (24, 20, 20) over 64 frequencies. Frequency d uses axis H if d≡1 (mod 3) and d<60, W if d≡2 (mod 3) and d<60, otherwise T.
- θ = 5e6.
- Text tokens get T=H=W = running index. Image tokens get (0, row, col) + offset, and the next text token starts at max + 1.
- Left-padded positions are 1, as in `get_rope_index` with an attention mask.
- q_norm / k_norm are RMSNorms applied *per head before* RoPE. Attention uses GQA with 16 q heads and 8 kv heads.

### 3.6 Action head details
- diffusers `Timesteps(256, flip_sin_to_cos=True, downscale_freq_shift=1)` gives `[cos | sin]` with exponent / (half − 1).
- The action encoder uses a *different* sinusoid: `[sin | cos]` with exponent / half, over the discretized t broadcast to every action token.
- AdaLayerNorm chunks the projection into `scale, shift` (in that order). The output layer chunks into `shift, scale`.
- Norms:
  - DiT `norm1`/`norm3` have no affine parameters (eps 1e-5); `norm_out` has no affine parameters (eps 1e-6).
  - The VL self-attention blocks use affine LayerNorms.
- diffusers bool masks `[B, S]` are broadcast to `[B, H, 1, S]` (True = attend).
  - The DiT always masks VL padding in cross-attention.
  - The VL self-attention does **not** mask padding by default (`strict_vl_padding_mask=False`).

## 4. Environment problems and workarounds

All workarounds live in `torchtitan_models/models/gr00t_n1_7/`. The venv is never modified.


### 4.1 `import torch` failed on the original host (glibc) — resolved, workaround removed
`torch_neuronx/_C.so` (a 240 MB non-manylinux wheel) references 9 libm float functions at
version **GLIBC_2.43**: `atanhf acosf asinf coshf sinhf atan2f sqrtf acoshf log10f`. The
original host ran Ubuntu 24.04 with glibc 2.39, and `torch` autoloads the backend through an
entry point, so *every* `import torch` failed.

- During the port, a temporary workaround made a patched *copy* of `_C.so` (symbol versions
  relaxed with `patchelf`, leftover `Vernaux` entry marked weak) in a shadow `torch_neuronx`
  package prepended to `PYTHONPATH`. An LD_PRELOAD shim cannot work, because version
  requirements are bound to the soname `libm.so.6`.
- **2026-11-13:** the host was upgraded to Ubuntu 26.04 (glibc 2.43). Host `libm.so.6` now
  exports all 9 symbols at `GLIBC_2.43` and `ldd` reports nothing missing, so the workaround
  (`tools/neuron_compat.sh`, `tools/elf_weaken_verneed.py`, `.neuron_compat/`) was **deleted**.
  **Requirement: glibc ≥ 2.43.**
- ⚠️ The same upgrade removed `/usr/bin/python3.12` (26.04 ships 3.14). The venv's interpreter
  symlink points there and every wheel in it is built for CPython 3.12, so the venv cannot start
  until a Python 3.12 is installed at that path again.

### 4.2 `import torchtitan.train` fails: torchtitan 0.4.0 targets torch 2.15
The import chain `components.data → collators → deepseek_v3 → config.transform → dist_moe → runtime.py` imports `torch.distributed.pipelining.{analyze_pipeline_activation_liveness, PipelineStageInfo}`. Those names exist only in torch ≥ 2.15. torchtitan's own `_torch_compat` backports only activate for torch 2.15.0.

- Probing the import chain showed that these are the **only two** missing names.
- They are used only by the MoE + pipeline-parallel runtime (one as a type annotation, one called), which GR00T never runs.
- **Fix:** `_compat.py` defines placeholders for exactly these two names, and only if they are absent. The function placeholder raises `NotImplementedError` if anything calls it. It runs from the `python -m torchtitan_models.train` entry point and the `torchtitan_models.models.gr00t_n1_7.model` / `torchtitan_models.models.gr00t_n1_7.components` package `__init__`s.
- ⚠️ This adds names to an installed module at runtime. It is behaviour-neutral but borderline with respect to "don't monkey patch installed libs". Remove it once the venv has torch ≥ 2.15, or fix the venv.

### 4.3 Libraries vs. native code
- **Native by design.** The model (Qwen3-VL backbone, DiT action head) is implemented natively and does not wrap HF `transformers` or `diffusers` modules. Parameter names follow the checkpoint, so weights load by a simple rename.
- **Libraries since 2026-11-13.** Everything else comes from libraries:

  | Need | Library |
  |---|---|
  | prompt, tokenization, image patches | `transformers.Qwen3VLProcessor` (fast image processor; requires torchvision) |
  | augmentation | `albumentations` + OpenCV (GR00T's recipe) |
  | video decoding | `av` (PyAV, with libdav1d for AV1) |
  | parity references | `transformers` / `diffusers` |

- **History.** The first version re-implemented these, because the original venv did not have them (pure-torch augmentation, an `ffmpeg` CLI decoder, a `tokenizers`-based prompt builder). Those re-implementations were removed.
- **Kept in-repo** (GR00T-specific logic, not available as a library without the full `gr00t` package):
  - q01/q99 normalization;
  - padding and the action mask;
  - host-side M-RoPE position ids (static shapes; verified identical to HF `get_rope_index`);
  - the LeRobot parquet loader.

### 4.4 Gated backbone repo
`nvidia/Cosmos-Reason2-2B` is gated and the available token has no access. Every backbone
weight is inside the GR00T checkpoint, so only the architecture config and tokenizer are
needed. They are taken from **`Qwen/Qwen3-VL-2B-Instruct`**, which is the same architecture and
tokenizer. The parity tests confirm that this is sufficient.

### 4.5 torchtitan contract details that mattered
- **No free-form CLI overrides.** The torchtitan 0.4 CLI is `--module/--config` only, so the recipes read `GR00T_*` environment variables.
- **Module protocol.** Every component is a torchtitan `Module`, so the declarative `_parallelize` runs; it is a no-op without TP/CP sharding configs. `Gr00tN1d7Model.parallelize` is overridden (like Flux) only to add the steps the default lifecycle lacks, in this order:
  1. compile regions (before FSDP wrapping);
  2. `_parallelize`;
  3. optional remat;
  4. `annotate_replicated_parameters`;
  5. FSDP2.
- **Initialization.** The engine builds on `meta`, then `to_empty`, then `init_weights`.
  - Parameters are initialized by `param_init` on every sub-config, set in `flavors.py`.
  - Constant tables are non-persistent buffers rebuilt in `_init_self_buffers` on the target device: vision pos-embed indices/weights, 2D-RoPE cos/sin, text RoPE `inv_freq`, the M-RoPE axis selector.
  - These buffers stay **fp32 across `.to(dtype)`** (`_apply` override). Without it, casting the frozen backbone to bf16 rounds the RoPE tables, and HF parity drops from 1.8e-7 to 2.7e-3 rel-L2. Isaac-GR00T re-derives fp32 RoPE for the same reason.
- **Gradient reduction requires a root `fully_shard`.** It is applied even at world size 1, followed by `disable_fsdp_gradient_division`. The loss is divided by the *global* number of valid action elements, i.e. `loss_token_counts` summed over DP and grad-accumulation.
- **Frozen backbone.** It stays replicated in bf16 and is passed to FSDP as `ignored_params`, which avoids all-gathering frozen weights every step. It runs under `no_grad`.
- **Batch size.** One "token" is one sample: `max_context_length=1` and `num_tokens_per_microbatch_per_dp_rank = batch size`.
- **AdamW.** `fused=False` (the fused kernel is CUDA-oriented); `foreach=True` works.
- **Per-epoch augmentation.** Grain's `random_map` derives each sample's RNG from its *index*, so plain epoch repetition would replay identical augmentations. The LeRobot source therefore exposes `len = steps × repeat_factor` (1000), giving fresh RNG per pass.
- **Device-side RNG.** Noise, flow time and state dropout are drawn on the host in `preprocess_inputs`, with per-DP-rank seeding (`set_determinism` with distinct DP axes, like Flux). Beta sampling stays on the CPU.
- **Pretrained weight loading.** torchtitan's `CheckpointManager` (`initial_load_in_hf=True`, `initial_load_path=<GR00T dir>`) reads the HF checkpoint through `Gr00tStateDictAdapter`, directly into the FSDP-sharded model; it takes ~36 s. A torchtitan checkpoint in `checkpoint/` (resume) takes precedence.
  - `hf_assets_path` is the GR00T folder: the adapter needs its `model.safetensors.index.json`.
  - The tokenizer is configured separately (`components/tokenizer.py`).
- **HF export.** The final checkpoint is saved in GR00T's HF layout (`last_save_in_hf`). The adapter restricts `fqn_to_index_mapping` to the tensors actually produced. With the base checkpoint's full index (including the unused `lm_head`, or blocks dropped by a reduced flavor), the HF writer produced malformed safetensors headers.
- **Startup order on Neuron.** torchtitan calls `set_device` before `init_process_group`, and torch_neuronx asserts that the runtime is not initialized before the process group. In practice this was **not** a problem with `torchrun` and `NEURON_RT_VISIBLE_CORES` unset or set to a range such as `16-23`.

### 4.6 Neuron-specific design choices
- **Static shapes everywhere.**
  - Prompts are left-padded to a fixed length: the longest task prompt rounded up to a multiple of 8.
  - Every image in a batch shares one patch grid.
  - M-RoPE position ids and the image-token → image-embedding **gather index** are computed on the host in the collator. This replaces `masked_scatter`/`nonzero`, which force host syncs on Neuron.
- **Vision attention without masks.** Block-diagonal per-image attention becomes a batched SDPA over `[num_images, 256, …]`, so no mask is needed.
- **Padded LLM query rows.** These rows attend to themselves, which avoids fully masked rows (NaN risk). Their outputs only reach the unmasked VL self-attention, as in the reference.
- **int32 index tensors.** Token ids, position ids, gather indices and embodiment ids are int32, because torch_neuronx emulates int64 gather/embedding.
- **bf16 pixel values** halve host-to-device traffic.

## 5. Verification

| Test | Method | Result |
|---|---|---|
| Module tree vs checkpoint | native names vs `model.safetensors.index.json` | 1:1. `lm_head` is dropped; it is tied and unused. |
| Processor | first version: hand-written processor vs HF `Qwen3VLProcessor`; now the HF processor is used directly | tokens/pixels identical (first version); M-RoPE ids identical to HF `get_rope_index` (both versions) |
| Backbone | same test vs HF `Qwen3VLForConditionalGeneration` (16 layers, GR00T weights, fp32, eager attention) | max abs 2.5e-3 on values ~1.5e4, **rel 1.6e-7** |
| Action head | same test vs Isaac-GR00T `Gr00tN1d7ActionHead` (diffusers DiT), with identical noise/t RNG order and identical backbone features | state features, loss and per-element loss **bit-identical** |
| Statistics | `prepare_libero.py` (all 379 episodes) vs NVIDIA `libero_10/statistics.json` | ≤ 8e-6 |
| End-to-end pipeline | `scripts/eval_loss.py` on 32 steps from episodes 300–379 with fixed noise | NVIDIA LIBERO-10 checkpoint: FM-MSE **0.012**, sampled-action MSE **0.004**; base: 1.215 / 1.330 |
| Unit tests | `tests/test_model.py`, `tests/test_data.py` (pytest, CPU): flavors, published sizes, flavor ↔ `config.json`, adapter coverage / round-trip / export index, `param_init` + buffers after `to_empty`, forward/backward/sampling, padding invariance, data pipeline, augmentation determinism under threads | 19 passed |
| Integration tests | `tests/integration_tests.py` (torchrun on trn2): training loop (1 rank), FSDP ×2, compile regions, HF load through adapter + HF export (reloaded and checked), DCP save + resume 6 → 9 | 5 / 5 pass |
| torchtitan on trn2 | tiny model on 1 core; full model on 8 and 16 cores (FSDP2), plus compile mode | all run; tiny-model losses agree between eager and compile to ~4e-4 |

The reference libraries (transformers 4.57.3, diffusers 0.35.1) are installed in the venv. The
Isaac-GR00T model files are loaded from a source checkout by path, with stub parent packages:
the `gr00t` package's `__init__` pulls in its whole training stack and pins its own torch.

## 6. Results: LIBERO-10 sample fine-tune

Setup: 40 of 379 episodes (10,544 training steps of data), 16 logical cores, batch 8/rank
(128 global), 600 steps, eager mode, NVIDIA's hyper-parameters, frozen backbone.

| | train loss | held-out FM-MSE | held-out sampled-action MSE |
|---|---|---|---|
| base model | 1.284 (step 1) | 1.215 | 1.330 |
| step 300 | 0.113 | 0.194 | 0.151 |
| step 600 | 0.082 | 0.205 | 0.132 |
| NVIDIA LIBERO-10 (all episodes, 18k steps × 640) | – | 0.012 | 0.004 |

- The training loss curve: 1.28 → 0.22 by step 100, 0.146 at 200, 0.113 at 300, 0.098 at 400, 0.091 at 500, 0.082 at 600.
- The base checkpoint's `libero_sim` projector is effectively untrained. Its loss is about that of a non-informative predictor (≈ Var(action) + 1).
- Held-out FM loss plateaus after ~300 steps because of the 40-episode sample. Train on all episodes for longer for a real policy.

## 7. Performance findings

| Measure | Value |
|---|---|
| Eager step time | ~2.7–3.0 s at batch 8/rank on 16 ranks (≈ 43–48 samples/s), ~3.4–3.8 s with a second job contending for the host |
| Per-step breakdown (rank 0, structured logs) | forward_backward 3.6 s, optim 0.10 s, preprocess_inputs 0.09 s, data fetch 6 ms. Device execution dominates; the data pipeline is not the bottleneck. |
| Memory | 14–15 GB of 24 GB per logical core (batch 8): fp32 head shards, Adam state, bf16 replicated backbone, activations |
| First step | 3–5 min of per-op/graph Neuron compilation, cached in `.neuron_cache/` (NEFF + HLO) |
| Weight loading | ~100 s per run |
| `torch.compile(backend="neuron")` per block | works, but brought **no speed-up** in the first measurement (≈ 3.4 s/step, concurrent with the eager job) |
| Minimum ranks for the full model | the trainable head alone needs ~26 GB with fp32 master weights + Adam + grads, so FSDP over ≥ 2 ranks; 8 was used for bring-up |

Likely reasons and next steps:
1. Attention masks force SDPA onto the math path; the NKI flash kernel requires no mask and L % 128 == 0. The DiT sequence is 41 tokens and the LLM sequence 152.
2. Possible graph breaks or CPU fallbacks: check `torch_neuronx.get_fallback_ops()` and set `TORCH_NEURONX_FALLBACK_ONLY_FOR_UNIMPLEMENTED_OPS=1`.
3. Eager per-op dispatch overhead in the frozen backbone. Try compiling the whole backbone forward, or precomputing backbone features, which is valid when the backbone is frozen and augmentation is limited.
4. Profile with `NeuronProfiler` / `ProfilerActivity.PrivateUse1`.
5. Faster weight loading: rank-0 streaming or DCP's HF storage reader.

## 8. Known limitations / deviations

- Image augmentation uses albumentations with GR00T's transform list. GR00T's custom `FractionalRandomCrop` / `FractionalCenterCrop` are expressed as `RandomCrop` / `CenterCrop` of `int(0.95·side)`, which is identical for a known input size. Albumentations is seeded from Grain's per-sample RNG.
- The loss is normalized by the global valid-element count rather than per device. It is identical when all samples share one horizon and dimension count, as in LIBERO.
- Fixed-length padding: with `strict_vl_padding_mask=False`, the unmasked VL self-attention sees up to `seq_len − len(prompt)` pad tokens. That equals the reference with a batch containing the longest task.
- No closed-loop evaluation in the LIBERO simulator: MuJoCo, robosuite and LIBERO are not installed. `scripts/export_hf.py` writes checkpoints in GR00T's original key layout (Conv3d patch-embed shape restored, `lm_head` copied from the base), so Isaac-GR00T tooling can load them.
- Pipeline, tensor and context parallelism are not supported; `supports_pipeline_parallel = False`. Data parallelism (FSDP2) only.
- Relative actions, sin/cos state encoding, mean/std normalization and RTC inference are not implemented, because LIBERO does not need them.

## 9. File map

| File | Role |
|---|---|
| `model/model.py` | `Gr00tN1d7Model` (`BaseModel`): lifecycle, FSDP, compile regions, `preprocess_inputs`, FLOPs |
| `model/backbone.py` | Qwen3-VL vision tower + M-RoPE text decoder (`Module`s) |
| `model/action_head.py` | embodiment MLPs, DiT/AlternateVLDiT, VL self-attention, Euler sampling (`Module`s) |
| `model/state_dict_adapter.py` | `Gr00tStateDictAdapter` (`StateDictAdapter`), `load_pretrained` |
| `model/flavors.py` | `MODEL_FLAVORS`, `build_model_config` (`param_init` set here) |
| `model/README.md` | downloads + feature status (torchtitan model README) |
| `torchtitan_models/datasets/lerobot/embodiment.py`, `lerobot.py`, `processor.py`, `collator.py`, `video.py` | data pipeline |
| `components/data.py`, `loss.py`, `tokenizer.py`, `trainer.py` | torchtitan components |
| `recipes.py` | training recipes: `gr00t_n1_7_libero10`, `gr00t_n1_7_libero10_nvidia_baseline` |
| `tests/recipes.py` | test-only configs: `gr00t_n1_7_debugmodel`, `_2layer_pretrained`, `_libero10_debug` |
| `train.py`, `_compat.py` | entry point + torch-2.14 import shim |
| `scripts/` | `prepare_libero.py`, `train.sh`, `eval_loss.py`, `export_hf.py`, `loss_compare.py`, `benchmark.py`, `summarize_log.py` |
| `tests/` | `test_model.py`, `test_data.py`, `test_numerics_hf.py`, `test_device_accuracy.py`, `integration_tests.py`, `reference.py`, `conftest.py` |
| `benchmarks/` | performance report(s), resolved configs, loss-curve plots |

Artifacts outside the package: `assets/` (HF checkpoints, tokenizer, dataset with frame cache,
Isaac-GR00T reference source), `outputs/` (torchtitan runs and checkpoints),
`exports/` (GR00T-layout safetensors).

## 10. Changelog: environment refresh (2026-11-13)

- **Host:** Ubuntu 26.04, glibc 2.43, kernel 7.0. torch-neuronx loads natively, so the glibc workaround was deleted (§4.1).
- **Venv:** rebuilt on Python 3.14.4 (Ubuntu 26.04 has no python3.12).
  - Installed with `pip install -c <torch/torch-neuronx/numpy pins> --extra-index-url https://download.pytorch.org/whl/cpu`: `torchtitan==0.4.0 transformers==4.57.3 diffusers==0.35.1 albumentations opencv-python-headless av torchvision pandas`.
  - `pip check` is clean. The full freeze is in `requirements.txt`.
- **Code:** the library re-implementations were replaced (§4.3) and `tests/test_parity_reference.py` was simplified. `_compat.py` remains: torchtitan 0.4.0 + torch 2.14 still lack the two `torch.distributed.pipelining` names.
- **Re-verification:**
  - smoke test passes;
  - parity: M-RoPE identical, backbone rel. 1.8e-7, head bit-exact;
  - tiny model on 1 core: same losses as before;
  - full model on 8 cores: 1.19 s/step at batch 8/rank (vs 2.7–3.0 s before), weight load 10 s (vs 100 s).

## 11. torchtitan porting-guide compliance (2026-11-13)

The package was restructured to follow
[torchtitan/models/README.md](https://github.com/pytorch/torchtitan/blob/main/torchtitan/models/README.md).
That guide describes torchtitan `main`; the code targets the installed 0.4.0 APIs. For example,
FLOPs come from `get_nparams_and_flops`, because `build_flops_estimator` does not exist in 0.4.0.

| Guide item | Before | Now |
|---|---|---|
| Model class inheriting a base model, nested `Config` with all hyper-parameters, `__init__` consumes it | `BaseModel` wrapper around plain `nn.Module`s configured by separate dataclasses | `Gr00tN1d7Model(BaseModel)`; every component is a torchtitan `Module` with a `Config`, built with `config.build()` from common `Linear` / `LayerNorm` / `RMSNorm` / `Embedding` |
| `param_init` on sub-configs; `init_states` auto-recursion; `_init_self_buffers` for device buffers | custom `init_states` | `param_init` set in `flavors.py`; RoPE / pos-embed tables are buffers rebuilt in `_init_self_buffers` (kept fp32) |
| `state_dict_adapter.py` (`BaseStateDictAdapter`), bound with `state_dict_adapter_cls`, used by `CheckpointManager` | custom loader in the trainer + custom export script | `Gr00tStateDictAdapter`; HF load (`initial_load_in_hf`) and HF save (`last_save_in_hf`) by torchtitan's `CheckpointManager` |
| `sharding.py` | – | skipped: only FSDP/HSDP is supported (allowed by the guide); `build_model_config` rejects TP/CP/PP/EP |
| `parallelize()` / `_apply_fsdp()` overrides only when needed | full custom lifecycle | lifecycle kept (`_parallelize`, remat, FSDP); override adds compile regions + frozen-backbone `ignored_params` |
| `flavors.py`: `MODEL_FLAVORS`, `build_model_config(flavor, *, parallelism=...)` | – | `gr00t-n1.7-3b`, `debugmodel`; `layers=N` for reduced numerics tests |
| `__init__.py` re-exports | – | `Gr00tN1d7Model`, `MODEL_FLAVORS`, `build_model_config`, `Gr00tStateDictAdapter` |
| Training recipes outside the model package; test-only configs separate | one `recipes.py` with test configs | `recipes.py` (training) + `tests/recipes.py` (test-only) |
| Model `README.md`: tokenizer / checkpoint download, feature status | top-level README only | `model/README.md` |
| Numerics: same checkpoint in torchtitan model **+ adapter** vs HF | model vs HF, bypassing the adapter | `tests/test_numerics_hf.py` loads through the adapter: backbone rel. 1.8e-7, head bit-exact |
| Loss converging vs a verified baseline; technique validation per debugging guide | – | NVIDIA's published curve reproduced (§6b); bitwise reproducibility + convergence of compile / HSDP (`model/README.md`) |
| Performance benchmarking in the benchmarks format | ad-hoc numbers | `benchmarks/gr00t-n1.7_trn248xlarge_202611_arsamir.md` + resolved configs (`scripts/benchmark.py`) |
| CI tests: unit + integration tests (in the model folder for experiments) | ad-hoc scripts | pytest unit tests (19), slow numerics (2), Neuron accuracy (1), `tests/integration_tests.py` (5 torchrun tests) |

**Bugs found by the new tests and validations**
1. **RoPE / pos-embed tables rounded to bf16** by `.to(bfloat16)` of the frozen backbone. Found by the adapter-based numerics test (rel 2.7e-3 vs HF). Fix: `_apply` keeps them fp32.
2. **Malformed HF export.** The adapter inherited the base checkpoint's full `fqn_to_index_mapping`, which includes `lm_head` and dropped blocks, so the HF writer produced invalid safetensors headers. Found by the export round-trip check. Fix: restrict the mapping in `to_hf`.
3. **Non-deterministic augmentation.** Seeding the global `random` / `np.random` per sample races across Grain's reader threads. Found by the bitwise-reproducibility check: two identical runs differed from step 1. Fix: per-thread albumentations pipelines seeded per sample from Grain's RNG. Identical runs are now bitwise identical over 300 steps.

### 6b. Loss convergence vs NVIDIA (summary; details and plots in `model/README.md`)
- Setup: NVIDIA's LIBERO-10 recipe (global batch 1024) on 32 NeuronCores, 500 steps.
- Start (1.276 vs 1.279) and plateau match. The sharp drop happens ~30 steps earlier.
- From step 250 the curves agree within 3–10%; at step 500 the loss is 0.146 vs 0.152 (−3.5%).
