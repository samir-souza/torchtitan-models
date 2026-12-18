# Qwen3.5-35B-A3B in torchtitan

A native torchtitan port of **Qwen3.5-35B-A3B** (`Qwen/Qwen3.5-35B-A3B-Base`) for training on Trainium2, built on
torchtitan 0.4's Qwen3.5 model with Trainium replacements for the layers that need them and NKI kernels for the
hot paths. Text continued pretraining reads FineWeb parquet shards; the model keeps its vision encoder.

| | Qwen3.5-35B-A3B |
|---|---|
| Layers | 40: 30 Gated DeltaNet (linear attention) + 10 full attention, hidden 2048 |
| Gated DeltaNet | 16 key heads / 32 value heads of 128, causal short convolution (width 4), chunked delta rule |
| Full attention | 16 query heads (with output gate) / 2 KV heads of 256, partial RoPE, q / k RMSNorm |
| MoE | 256 experts, top-8, expert hidden 512, shared expert with gate |
| Vocabulary | 248,320 tokens, untied head |
| Vision | ViT encoder + patch merger (built and trained; text-only batches feed it a dummy image) |
| Parallelism | FSDP2 for the dense weights, expert parallelism over all ranks (static-capacity all-to-all) |

## Throughput on one trn2.48xlarge

64 logical NeuronCores, sequences of 4096 tokens, 4 sequences per core per micro-step, 1024 sequences
(4,194,304 tokens) per optimizer step, bf16 weights / gradients / Adam state, full activation recompute, random
weights and synthetic tokens, balanced expert routing (token t -> experts 8t..8t+7):

| | step time | tokens/s | MFU |
|---|---:|---:|---:|
| this port, settings below | **34.34 s** | **122.1k** | **21.9 %** |

MFU counts model FLOPs (19.12 GFLOP per token, forward + backward, recompute excluded) against the box peak
(16 chips x 667 TFLOPS dense BF16); 29.2 % counting the recompute FLOPs. Mean of the last 20 of 30 steps
(34.30-34.40 s). The path from the first full run (377 s per step) to this one, with a profile behind every
change, is in [docs/STATUS.md](docs/STATUS.md).

Settings (environment knobs of `recipes.py`):

```bash
QWEN35_BATCH=4 QWEN35_GLOBAL_BATCH=1024 QWEN35_EP=64 QWEN35_CAPACITY=1.0 \
QWEN35_GDN_KERNEL=nki QWEN35_COMPILE_MODE=sublayers QWEN35_GDN_ROWS_PER_CALL=1 \
QWEN35_MOE_DISPATCH=nki QWEN35_EP_RANKS_PER_TOKEN=2 \
QWEN35_REMAT=full QWEN35_REMAT_SAVE=none QWEN35_FSDP_RESHARD=always \
QWEN35_LOSS_CHUNKS=8 QWEN35_LOSS_VOCAB_CHUNKS=8 QWEN35_REDUCE_DTYPE=bfloat16
```

`QWEN35_ATTN_FUSED=1` (fused NKI attention on the 10 full-attention layers) is a further -2.4 % per step, measured
on an instance with a throttling chip (docs/STATUS.md); not yet in the numbers above.

`QWEN35_EP_RANKS_PER_TOKEN=2` sends a token once to each core owning one of its experts; 2 is exact for the
balanced routing above (8 consecutive experts on 2 cores). With a learned router leave it unset (one copy per
token and expert). With a learned router the static expert capacity drops the tokens past each expert's
slots, and the drops depend on the rows per core; set `QWEN35_CAPACITY` high enough that drops are negligible
when comparing with dropless MoE training (docs/STATUS.md, validation).

The GDN layers run the NKI kernels on Neuron (`QWEN35_GDN_KERNEL=nki`, the default). The plain-PyTorch GDN is a
CPU reference (tests, Hugging Face parity) and is rejected on Neuron, where neuronx-cc 2.28 miscompiles it.

What the throughput comes from:
- **NKI kernels for the Gated DeltaNet layers**: a fused prologue (short convolution + silu, l2norm, decay / beta
  gates, head-major layout), the chunked recurrence forward (derived from nkilib's `gdn_cte`) and its backward.
- **Split compilation**: each GDN layer is compiled as two graphs (GDN half, MoE half), the GDN half one sequence
  per call; full-attention layers stay one graph.
- **NKI MoE dispatch / combine**: row gathers and scatters through slot maps instead of indexed copies; with full
  capacity the local experts run as one dense MLP.
- **Memory for 4 sequences per core**: the pre-norms of each GDN-layer half run inside its recompute region, and
  the output head + loss are computed per vocabulary piece (`vocab_loss.VocabChunkedLoss`), so the 1 GB head is
  never gathered whole.

## Train

```bash
NPROC=64 MODULE=torchtitan_models.models.qwen3_5.recipes CONFIG=qwen35_text_cpt \
    OUTPUT_DIR=outputs/qwen35 bash torchtitan_models/scripts/train.sh
```

Prefix the settings above for the fast configuration. `QWEN35_PRETRAINED=1` (default) loads the Hugging Face
checkpoint from `assets/hf/Qwen3.5-35B-A3B-Base`; `QWEN35_TEXT_DATA` points at the FineWeb parquet shards. The first
step compiles every graph (long on an empty compile cache; `QWEN35_COMM_TIMEOUT` keeps the collectives waiting).
All knobs are documented in the `recipes.py` docstring.

## Layout

```
model/      model.py (Qwen35TrnModel: split compile, FSDP2 / EP placement, folded pre-norms), attention.py (fused
            NKI attention + pre-norms, QWEN35_ATTN_FUSED), flavors.py (seam
            replacements), gdn.py (RowInnerGDN, RowGDN, chunked GDN rule, short convolution), gdn_bwd.py (explicit
            chunked backward, the kernels' oracle), moe.py (StaticRoutedExperts: static capacity, EP paths),
            vision.py, weights.py
kernels/    gdn_nki.py (GDN core op), nki_gdn_fwd.py, nki_gdn_bwd.py, nki_gdn_prologue.py, nki_gdn_epilogue.py,
            nki_attn_fused.py, nki_offset_rmsnorm.py, nki_moe_dispatch.py, nki_experts.py; each with a PyTorch
            reference used off Neuron
vocab_loss.py  output head + cross-entropy chunked over tokens and vocabulary
recipes.py  qwen35_text_cpt (FineWeb continued pretraining) and its knobs
tests/      CPU tests (model, kernels' references, EP, vocabulary loss, Hugging Face parity), block_battery.py
docs/       STATUS.md: validation, every optimization with its measurements, backlog
```

## Tests

```bash
PYTHONPATH=. python -m pytest torchtitan_models/models/qwen3_5/tests                        # CPU: model, kernels, EP, loss, HF parity
PYTHONPATH=. python -m torchtitan_models.models.qwen3_5.tests.block_battery --help          # per-block CPU / Neuron checks
```

The Hugging Face parity test compares logits and gradients with `transformers`' Qwen3.5 on a minified model. The
kernel tests check each NKI path's PyTorch reference against the model's own math; the device kernels were
validated against those references (and fp32 CPU) at the training shapes.
