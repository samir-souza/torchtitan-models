"""torchtitan training recipes for Qwen3.5-35B-A3B on Trainium (test-only configs: ``tests/recipes.py``).

    NPROC=64 MODULE=torchtitan_models.models.qwen3_5.recipes CONFIG=<recipe> bash torchtitan_models/scripts/train.sh

Text continued pretraining reads FineWeb (CommonCrawl) parquet shards through torchtitan's streaming source,
tokenizes with end-of-text and packs Megatron-style: documents concatenated into rows of ``seq_len`` tokens,
positions ``0 .. S-1`` per row (``Qwen35TrnModel.preprocess_inputs``). The loss applies the 248k-wide head in
chunks (``ChunkedLossWrapper``).

Environment knobs (defaults in brackets):

  QWEN35_CKPT           Hugging Face checkpoint (weights + tokenizer)  [$ASSETS/hf/Qwen3.5-35B-A3B-Base]
  QWEN35_TEXT_DATA      parquet glob of the text data                    [$ASSETS/data/fineweb/sample/10BT/*.parquet]
  QWEN35_LAYERS / QWEN35_VISION_LAYERS  keep the first N layers (minified model; unset = all)
  QWEN35_SEQ_LEN        tokens per row                                   [4096]
  QWEN35_BATCH          rows per rank per micro-batch                    [1]
  QWEN35_GLOBAL_BATCH   rows per step (gradient accumulation if larger)  [rows * world]
  QWEN35_STEPS / QWEN35_LR / QWEN35_WARMUP                               [100 / 1e-5 / 10]
  QWEN35_EP             expert-parallel degree (static all-to-all; experts shard over the rest by FSDP)  [1]
  QWEN35_EP_RANKS_PER_TOKEN  EP: send a token once per destination rank (value = expected distinct ranks per
                        token; sizes the per-rank-pair capacity); unset = once per (token, expert)  [unset]
  QWEN35_MOE_DISPATCH   pytorch (indexed copy / add) | nki (indirect-DMA dispatch / combine kernels)  [pytorch]
  QWEN35_MOE_KERNEL     pytorch (einsums) | nki (NKI SwiGLU expert-MLP kernels)  [pytorch]
  QWEN35_MOE_CHUNKS     NKI one-copy EP path: independent token chunks per MoE call, for all-to-all / compute
                        overlap (no full-model gain measured at 2 or 4)  [1]
  QWEN35_GDN_EPILOGUE   NKI GDN path: fused gated-RMSNorm epilogue (kernels.nki_gdn_epilogue; faster alone, no
                        full-model gain measured and coarser bf16 rounding)  [0]
  QWEN35_ATTN_FUSED     full-attention layers: q / k norm + RoPE + flash attention + output gate as one fused NKI op,
                        and NKI pre-norms (model/attention.py)  [0]
  QWEN35_CAPACITY       expert capacity factor (tokens past capacity are dropped)  [2.0]
  QWEN35_GDN_KERNEL     nki (NKI prologue + GDN forward / backward, kernels/) | pytorch (chunked rule; CPU reference
                        only, rejected on Neuron: see docs/STATUS.md)  [nki]
  QWEN35_COMPILE_MODE   none | blocks | sublayers (attention and MoE halves compiled separately)  [blocks]
  QWEN35_GDN_ROWS_PER_CALL  sublayers: rows per compiled call of the GDN half (unset = the whole micro-batch)  [unset]
  QWEN35_LOSS_CHUNKS    chunks of the output head + loss                 [8]
  QWEN35_LOSS_VOCAB_CHUNKS  > 1: also chunk the vocabulary; the head is gathered piece by piece, never whole
                        (``vocab_loss.VocabChunkedLoss``)  [1]
  QWEN35_REMAT          none | full (recompute each block in backward, saving ``QWEN35_REMAT_SAVE``)  [none]
  QWEN35_REMAT_SAVE     comma-separated remat regions kept under ``full`` (block-relative globs), or none
                        [attention.in_proj_*; none with the nki GDN kernel and compile mode blocks]
  QWEN35_REDUCE_DTYPE   FSDP gradient reduce dtype                       [float32]
  QWEN35_FSDP_RESHARD   default | always | never                         [default]
  QWEN35_PRETRAINED     1 = load the checkpoint (truncated to the kept layers)  [1]
  QWEN35_ADAM           fused (torch-neuronx's NKI AdamW kernel) | foreach | single  [fused]
  QWEN35_COMM_TIMEOUT   collective timeout for init + first step, seconds  [3600]
  QWEN35_SAVE_EVERY / QWEN35_LOG_FREQ / QWEN35_SEED / QWEN35_TRACKIO      [0 / 1 / 0 / 0]
"""

from __future__ import annotations

import os

from torchtitan_models._compat import ensure_torchtitan_importable

ensure_torchtitan_importable()

from torchtitan.components.checkpointer import CheckpointManager  # noqa: E402
from torchtitan.components.data import GrainDataLoader, SingleDatasetConfig  # noqa: E402
from torchtitan.components.data.packing import ConcatThenSplitPackingConfig  # noqa: E402
from torchtitan.components.data.sources import HuggingFaceStreamingSource  # noqa: E402
from torchtitan.components.data.text_datasets import TextProcessor  # noqa: E402
from torchtitan.components.loss import ChunkedLossWrapper, CrossEntropyLoss  # noqa: E402
from torchtitan.components.optim import AdamW, LRSchedulersContainer, Optim, OptimizersContainer  # noqa: E402
from torchtitan.components.tokenizer import HuggingFaceTokenizer  # noqa: E402
from torchtitan.config import CommConfig, TrainingConfig  # noqa: E402
from torchtitan.config.configs import DebugConfig  # noqa: E402
from torchtitan.config.parallelism import ParallelismConfig  # noqa: E402
from torchtitan.distributed.activation_remat import ActivationRematConfig  # noqa: E402
from torchtitan.trainer import Trainer  # noqa: E402

from torchtitan_models.components.metrics import TrackioMetricsProcessor  # noqa: E402
from torchtitan_models.models.gr00t_n1_7.recipes import env, profiler_config, world_size  # noqa: E402
from torchtitan_models.models.qwen3_5.model import build_model_config  # noqa: E402
from torchtitan_models.paths import ASSETS  # noqa: E402


# Saved under full recompute with the PyTorch GDN kernel (CPU only now): its input projections. On Neuron the
# plain-PyTorch GDN is rejected (neuronx-cc internal error / wrong gradients; docs/STATUS.md). The NKI kernel needs
# nothing kept.
# With compile_mode=sublayers the NKI GDN half compiles fastest with them kept too (143 vs 238 ms per GDN layer).
REMAT_SAVE_DEFAULT = {("pytorch", "blocks"): "attention.in_proj_*", ("pytorch", "sublayers"): "attention.in_proj_*",
                      ("nki", "blocks"): "none", ("nki", "sublayers"): "attention.in_proj_*"}


def _loss_config():
    chunks, vocab_chunks = env("QWEN35_LOSS_CHUNKS", 8), env("QWEN35_LOSS_VOCAB_CHUNKS", 1)
    if vocab_chunks > 1:
        from torchtitan_models.models.qwen3_5.vocab_loss import VocabChunkedLoss

        return VocabChunkedLoss.Config(num_chunks=chunks, vocab_chunks=vocab_chunks, loss_fn=CrossEntropyLoss.Config())
    return ChunkedLossWrapper.Config(num_chunks=chunks, loss_fn=CrossEntropyLoss.Config())


def _optional_float(name: str) -> float | None:
    v = os.environ.get(name, "")
    return float(v) if v else None


def _optional_int(name: str) -> int | None:
    v = os.environ.get(name, "")
    return int(v) if v else None


def text_cpt_recipe(flavor: str = "35B-A3B") -> Trainer.Config:
    """Continued pretraining on FineWeb text (FSDP2 over all ranks; optional expert parallelism)."""
    ckpt = env("QWEN35_CKPT", os.path.join(ASSETS, "hf", "Qwen3.5-35B-A3B-Base"))
    data = env("QWEN35_TEXT_DATA", os.path.join(ASSETS, "data", "fineweb", "sample", "10BT", "*.parquet"))
    seq_len, rows = env("QWEN35_SEQ_LEN", 4096), env("QWEN35_BATCH", 1)
    global_rows = env("QWEN35_GLOBAL_BATCH", rows * world_size())
    steps = env("QWEN35_STEPS", 100)
    save_every = env("QWEN35_SAVE_EVERY", 0)
    pretrained = env("QWEN35_PRETRAINED", True)
    parallelism = ParallelismConfig(data_parallel_replicate_degree=1, data_parallel_shard_degree=-1,
                                    expert_parallel_degree=env("QWEN35_EP", 1),
                                    fsdp_reshard_after_forward=env("QWEN35_FSDP_RESHARD", "default"))
    adam = env("QWEN35_ADAM", "fused")
    if adam not in ("fused", "foreach", "single"):
        raise ValueError(f"QWEN35_ADAM must be fused, foreach or single, got {adam!r}")
    remat = env("QWEN35_REMAT", "none")
    gdn_kernel = env("QWEN35_GDN_KERNEL", "nki")
    compile_mode = env("QWEN35_COMPILE_MODE", "blocks")
    save = env("QWEN35_REMAT_SAVE", REMAT_SAVE_DEFAULT.get((gdn_kernel, compile_mode), "none"))
    remat_save = [] if save == "none" else [r for r in save.split(",") if r]
    if remat not in ("none", "full"):
        raise ValueError(f"QWEN35_REMAT must be none or full, got {remat!r}")
    model = build_model_config(flavor, seq_len=seq_len, parallelism=parallelism,
                               layers=_optional_int("QWEN35_LAYERS"), vision_layers=_optional_int("QWEN35_VISION_LAYERS"),
                               capacity_factor=env("QWEN35_CAPACITY", 2.0),
                               gdn_kernel=gdn_kernel,
                               ep_ranks_per_token=_optional_float("QWEN35_EP_RANKS_PER_TOKEN"),
                               expert_kernel=env("QWEN35_MOE_KERNEL", "pytorch"),
                               dispatch_kernel=env("QWEN35_MOE_DISPATCH", "pytorch"),
                               ep_chunks=env("QWEN35_MOE_CHUNKS", 1), gdn_epilogue=env("QWEN35_GDN_EPILOGUE", False),
                               attn_fused=env("QWEN35_ATTN_FUSED", False),
                               compile_mode=compile_mode, gdn_rows_per_call=_optional_int("QWEN35_GDN_ROWS_PER_CALL"))
    checkpointer = None
    if pretrained or save_every > 0:
        checkpointer = CheckpointManager.Config(
            folder="checkpoint", interval=save_every if save_every > 0 else steps + 1, load_only=save_every <= 0,
            keep_latest_k=env("QWEN35_KEEP_CKPTS", 2), initial_load_path=ckpt if pretrained else None,
            initial_load_in_hf=pretrained, initial_load_model_only=True, last_save_model_only=True,
            last_save_in_hf=env("QWEN35_SAVE_HF", False), export_dtype="bfloat16")
    return Trainer.Config(
        hf_assets_path=ckpt,
        tokenizer=HuggingFaceTokenizer.Config(),
        model=model,
        loss=_loss_config(),
        parallelism=parallelism,
        training=TrainingConfig(
            max_context_length=seq_len, num_tokens_per_microbatch_per_dp_rank=rows * seq_len,
            num_tokens_per_train_step=global_rows * seq_len, steps=steps, dtype="float32",
            mixed_precision_param="bfloat16", mixed_precision_reduce=env("QWEN35_REDUCE_DTYPE", "float32"),
            disable_cuda_graphs=True),
        dataloader=GrainDataLoader.Config(
            dataset=ConcatThenSplitPackingConfig(dataset=SingleDatasetConfig(
                source=HuggingFaceStreamingSource.Config(path="parquet", split="train",
                                                         load_dataset_kwargs={"data_files": data}),
                processor=TextProcessor.Config(),
                post_filters=(lambda sample: sample is not None,))),
            seed=env("QWEN35_DATA_SEED", 42)),
        optim=Optim.Config(
            optimizer=OptimizersContainer.Config(optimizers=[AdamW.Config(
                pattern=r".*", lr=env("QWEN35_LR", 1e-5), betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1,
                fused=adam == "fused", foreach=adam == "foreach")]),
            lr_scheduler=LRSchedulersContainer.Config(warmup_steps=min(env("QWEN35_WARMUP", 10), max(1, steps // 2)),
                                                      decay_ratio=1.0, decay_type="cosine", min_lr_factor=0.1,
                                                      total_steps=steps),
            max_norm=1.0),
        metrics=TrackioMetricsProcessor.Config(
            log_freq=env("QWEN35_LOG_FREQ", 1), enable_tensorboard=True, enable_trackio=env("QWEN35_TRACKIO", False),
            trackio_project="qwen3.5", trackio_run_name=env("QWEN35_TRACKIO_RUN", "") or None),
        activation_remat=(ActivationRematConfig(save_regions=remat_save) if remat == "full" else None),
        checkpointer=checkpointer,
        validator=None,
        debug=DebugConfig(seed=env("QWEN35_SEED", 0)),
        # the first step compiles every block's forward and backward (minutes per graph at 4096 tokens); ranks that
        # finish first wait in a collective. torch-neuronx honours only the process-group creation timeout.
        comm=CommConfig(init_timeout_seconds=env("QWEN35_COMM_TIMEOUT", 3600)),
        profiler=profiler_config(),
    )


def qwen35_text_cpt() -> Trainer.Config:
    """Qwen3.5-35B-A3B continued pretraining on FineWeb, rows of 4096 tokens."""
    return text_cpt_recipe()
