# SmolVLM2 in torchtitan

A native torchtitan port of Hugging Face's **SmolVLM2-256M** (`HuggingFaceTB/SmolVLM2-256M-Video-Instruct`,
`SmolVLMForConditionalGeneration`), fine-tuned on visual question answering from The Cauldron on
Trainium2. The decoder is assembled from torchtitan's own Llama blocks (`Llama3TransformerBlock`,
`make_gqa_config`, `make_ffn_config`, `CosSinRoPE`) inside a `MultimodalModel`; the vision tower is the
shared SigLIP (`models/common/siglip.py`).

| | SmolVLM2-256M |
|---|---|
| Vision | SigLIP-base/16 (12 layers, 768 wide) on 512 px tiles (1024 patches) + pixel shuffle 4 + Linear(12288 -> 576): 64 tokens per tile |
| Images | resized to 1024 x 1024 -> 2 x 2 tiles + the global view = 5 tiles, 320 image tokens (Hugging Face `SmolVLMProcessor`) |
| Text | Llama decoder, 30 layers, 576 wide, 9 heads / 3 KV heads, MLP 1536, RoPE theta 1e5, vocab 49280, untied head |
| Attention | causal SDPA per fixed-length row (`CausalSDPA`, no mask tensor); SigLIP with SDPA: both lower to the fused Neuron flash kernel |
| Training | full fine-tune, Cauldron `cocoqa` + `tallyqa` (144k images, 1000 held out), seq 512, loss on the answers |
| Result | held-out exact match 62.0% -> **76.9%**, answer loss 0.386 -> 0.187 (600 steps, global batch 512, 37 min on 32 NeuronCores) |

## Results

Held-out split: 500 rows per subset (seed 0), first question per image, greedy decoding, exact match after
lower-casing and stripping a final period (`eval/vqa.py`, CPU fp32). The release was trained on a mix
that includes The Cauldron, so these rows may not be unseen by the base model either.

| Weights | answer loss | exact match | cocoqa | tallyqa |
|---|---:|---:|---:|---:|
| `SmolVLM2-256M-Video-Instruct` (release) | 0.386 | 62.0% | 59.2% | 64.8% |
| fine-tuned here, step 600 | **0.187** | **76.9%** | **81.0%** | **72.8%** |

Training (`smolvlm2_cauldron`, 32 NeuronCores x batch 8 x 2 gradient accumulation = global 512, ~2 epochs):
held-out loss in the trainer 0.385 (step 1) -> 0.221 (100) -> 0.192 (300) -> 0.177 (500) -> 0.183 (600);
2.95 s/step (2,800 tokens/s per core), 19 GB of 24 GB HBM per core. The trainer's step-1 loss on Neuron
(bf16 parameters) matches the CPU fp32 evaluator on the release (0.3852 vs 0.3860).

## Layout

```
model/      model.py (SmolVLM2Model, CausalSDPA, LlamaRMSNorm, vision encoder + connector), flavors.py,
            state_dict_adapter.py (Hugging Face checkpoints, fused q/k/v and gate/up)
data/       processor.py (chat template, tiling and patches via SmolVLMProcessor, answer-only labels)
components/ data.py (Grain processor, fixed-shape collator)
recipes.py  smolvlm2_cauldron
eval/       vqa.py (held-out answer loss + exact-match accuracy, greedy decoding)
tests/      unit, parity vs transformers, integration
datasets/cauldron/ (shared)   CauldronSource: local parquet -> memory-mapped Arrow, seeded held-out split
```

## Assets

```
assets/hf/SmolVLM2-256M-Video-Instruct     weights + processor (snapshot_download of the repo above)
assets/data/the_cauldron/{cocoqa,tallyqa}  python -m torchtitan_models.datasets.cauldron.source --root assets/data/the_cauldron
```

## Train / evaluate

```bash
NPROC=64 MODULE=torchtitan_models.models.smolvlm2.recipes CONFIG=smolvlm2_cauldron bash torchtitan_models/scripts/train.sh
PYTHONPATH=. python -m torchtitan_models.models.smolvlm2.eval.vqa \
    --weights outputs/smolvlm2_cauldron/checkpoint/step-600 --out outputs/smolvlm2_eval/finetuned.json
PYTHONPATH=. python -m torchtitan_models.models.smolvlm2.eval.vqa --out outputs/smolvlm2_eval/base.json   # the release
```

## Test

```bash
PYTHONPATH=. python -m pytest torchtitan_models/models/smolvlm2/tests -m "not slow"   # CPU unit tests
PYTHONPATH=. python -m pytest torchtitan_models/models/smolvlm2/tests -m slow         # parity vs transformers 4.57
PYTHONPATH=. python -m torchtitan_models.models.smolvlm2.tests.integration_tests <empty_dir>   # Neuron, 1-2 ranks
```

## Notes

- **Parity.** Against `SmolVLMForConditionalGeneration` in fp32 on CPU, on a real Cauldron sample: image
  features and logits agree to about 1e-5 relative (max abs 2e-4 / 3e-4), greedy tokens 100%, loss to 1e-5,
  and gradient cosine > 0.9999 across the vision tower, connector, decoder and head (`tests/test_hf_parity.py`).
- **SigLIP position ids.** Hugging Face computes them in the pixel dtype (`SmolVLMVisionEmbeddings`):
  in bf16 / fp16 they are the regular 32 x 32 grid, in fp32 `bucketize` rounding shifts them to rows /
  columns 0, 0, 1, ..., 30. This port always uses the grid; the parity test feeds Hugging Face the same.
- **Packed rows.** torchtitan decoders take flattened tokens. Each row of `seq_len` tokens holds one
  sample, right-padded, so causal attention per row is exact without a mask (padding only follows the
  real tokens and carries no labels). `seq_len` must be a multiple of 512 for the fused Neuron kernel.
- **RMSNorm.** `LlamaRMSNorm` writes out the Hugging Face math (fp32 normalize, cast, scale) instead of
  `nn.RMSNorm`, whose fused op does not lower in the Neuron compile backend.
- **FSDP.** `SmolVLM2Model._apply_fsdp` mirrors torchtitan's multimodal policy because
  `apply_fsdp_to_decoder` needs torch >= 2.15; stacked gate / up weights shard their rows.
- **LoRA** is on the repository backlog (`BACKLOG.md`), for every model.
