"""torchtitan training recipes for fine-tuning SmolVLM2 (test-only configs: ``tests/recipes.py``).

    NPROC=64 MODULE=torchtitan_models.models.smolvlm2.recipes CONFIG=smolvlm2_cauldron bash torchtitan_models/scripts/train.sh

Environment knobs (defaults in brackets):

  SMOLVLM2_CKPT          pretrained checkpoint dir (weights + processor)   [$ASSETS/hf/SmolVLM2-256M-Video-Instruct]
  SMOLVLM2_DATA          Cauldron root (``datasets.cauldron.source``)       [$ASSETS/data/the_cauldron]
  SMOLVLM2_SUBSETS       comma-separated Cauldron subsets                  [cocoqa,tallyqa]
  SMOLVLM2_VAL_ROWS      held-out rows per subset                          [500]
  SMOLVLM2_SEQ_LEN       tokens per sample row (multiple of 512)           [512]
  SMOLVLM2_BATCH         per-rank micro-batch (rows)                       [8]
  SMOLVLM2_GLOBAL_BATCH  global batch (gradient accumulation if larger)    [B * world]
  SMOLVLM2_STEPS         training steps                                    [600]
  SMOLVLM2_LR / SMOLVLM2_WARMUP  peak lr / linear warmup, then cosine to 10%  [5e-5 / 50]
  SMOLVLM2_COMPILE_MODE  none | blocks                                     [blocks]
  SMOLVLM2_VAL_FREQ / SMOLVLM2_VAL_STEPS  held-out loss interval / steps (0 = off)  [100 / ceil(val rows / (B * world))]
  SMOLVLM2_SAVE_EVERY    checkpoint interval (0 = only the final HF export) [0]
  SMOLVLM2_MAX_ROWS      truncate the training split (smoke tests)         [all]
  SMOLVLM2_SEED / SMOLVLM2_DATA_SEED / SMOLVLM2_LOG_FREQ / SMOLVLM2_TRACKIO*  [0 / 42 / 10 / trackio project smolvlm2]
  SMOLVLM2_DATA_THREADS / SMOLVLM2_DATA_PREFETCH   Grain read options    [4 / 32]
"""

from __future__ import annotations

import math
import os

from torchtitan_models._compat import ensure_torchtitan_importable

ensure_torchtitan_importable()

import grain  # noqa: E402
from torchtitan.components.checkpointer import CheckpointManager  # noqa: E402
from torchtitan.components.data import GrainDataLoader, SingleDatasetConfig  # noqa: E402
from torchtitan.components.loss import CrossEntropyLoss  # noqa: E402
from torchtitan.components.optim import AdamW, LRSchedulersContainer, Optim, OptimizersContainer  # noqa: E402
from torchtitan.components.tokenizer import HuggingFaceTokenizer  # noqa: E402
from torchtitan.components.validator import Validator  # noqa: E402
from torchtitan.config import TrainingConfig  # noqa: E402
from torchtitan.config.configs import DebugConfig  # noqa: E402
from torchtitan.config.parallelism import ParallelismConfig  # noqa: E402
from torchtitan.trainer import Trainer  # noqa: E402

from torchtitan_models.components.metrics import TrackioMetricsProcessor  # noqa: E402
from torchtitan_models.datasets.cauldron.source import CauldronSource  # noqa: E402
from torchtitan_models.models.gr00t_n1_7.recipes import env, profiler_config, world_size  # noqa: E402
from torchtitan_models.models.smolvlm2.components.data import SmolVLM2Collator, SmolVLM2Processor  # noqa: E402
from torchtitan_models.models.smolvlm2.model import build_model_config  # noqa: E402
from torchtitan_models.paths import ASSETS  # noqa: E402


def asset_paths() -> dict[str, str]:
    return {"ckpt": env("SMOLVLM2_CKPT", os.path.join(ASSETS, "hf", "SmolVLM2-256M-Video-Instruct")),
            "data": env("SMOLVLM2_DATA", os.path.join(ASSETS, "data", "the_cauldron"))}


def cauldron_recipe(flavor: str = "256m", *, pretrained: bool = True, layers: int | None = None) -> Trainer.Config:
    """Full fine-tune on Cauldron VQA subsets (loss on the answers), held-out loss every ``SMOLVLM2_VAL_FREQ``."""
    p = asset_paths()
    seq_len = env("SMOLVLM2_SEQ_LEN", 512)
    bs = env("SMOLVLM2_BATCH", 8)
    global_bs = env("SMOLVLM2_GLOBAL_BATCH", bs * world_size())
    steps = env("SMOLVLM2_STEPS", 600)
    save_every = env("SMOLVLM2_SAVE_EVERY", 0)
    subsets = tuple(env("SMOLVLM2_SUBSETS", "cocoqa,tallyqa").split(","))
    val_rows = env("SMOLVLM2_VAL_ROWS", 500)
    max_rows = env("SMOLVLM2_MAX_ROWS", -1)
    val_freq = env("SMOLVLM2_VAL_FREQ", 100)
    val_steps = env("SMOLVLM2_VAL_STEPS", max(1, math.ceil(val_rows * len(subsets) / (bs * world_size()))))
    parallelism = ParallelismConfig(data_parallel_replicate_degree=1, data_parallel_shard_degree=-1)
    model = build_model_config(flavor, seq_len=seq_len, parallelism=parallelism, layers=layers,
                               compile_mode=env("SMOLVLM2_COMPILE_MODE", "blocks"),
                               compile_backend=env("SMOLVLM2_COMPILE_BACKEND", "neuron"))
    processor = SmolVLM2Processor.Config(processor_dir=p["ckpt"], seq_len=seq_len)
    collator = SmolVLM2Collator.Config()
    read = grain.ReadOptions(num_threads=env("SMOLVLM2_DATA_THREADS", 4),
                             prefetch_buffer_size=env("SMOLVLM2_DATA_PREFETCH", 32))

    def source(split: str) -> CauldronSource.Config:
        return CauldronSource.Config(root=p["data"], subsets=subsets, split=split, val_rows=val_rows,
                                     max_rows=None if (split == "val" or max_rows < 0) else max_rows)

    checkpointer = None
    if pretrained or save_every > 0:
        checkpointer = CheckpointManager.Config(
            folder="checkpoint", interval=save_every if save_every > 0 else steps + 1, load_only=False,
            keep_latest_k=env("SMOLVLM2_KEEP_CKPTS", 2),
            initial_load_path=p["ckpt"] if pretrained else None, initial_load_in_hf=pretrained,
            initial_load_model_only=True,
            last_save_model_only=env("SMOLVLM2_LAST_SAVE_MODEL_ONLY", True),
            last_save_in_hf=env("SMOLVLM2_LAST_SAVE_MODEL_ONLY", True), export_dtype="float32")
    validator = None
    if val_freq > 0:
        validator = Validator.Config(
            freq=val_freq, steps=val_steps,
            dataloader=GrainDataLoader.Config(
                dataset=SingleDatasetConfig(source=source("val"), processor=processor), collator=collator,
                shuffle=False, repeat=True, read_options=read))
    return Trainer.Config(
        hf_assets_path=p["ckpt"],
        tokenizer=HuggingFaceTokenizer.Config(),
        model=model,
        loss=CrossEntropyLoss.Config(),
        parallelism=parallelism,
        training=TrainingConfig(
            max_context_length=seq_len, num_tokens_per_microbatch_per_dp_rank=bs * seq_len,
            num_tokens_per_train_step=global_bs * seq_len, steps=steps, dtype="float32",
            mixed_precision_param="bfloat16", mixed_precision_reduce="float32", disable_cuda_graphs=True),
        dataloader=GrainDataLoader.Config(
            dataset=SingleDatasetConfig(source=source("train"), processor=processor), collator=collator,
            seed=env("SMOLVLM2_DATA_SEED", 42), read_options=read),
        optim=Optim.Config(
            optimizer=OptimizersContainer.Config(optimizers=[AdamW.Config(
                pattern=r".*", lr=env("SMOLVLM2_LR", 5e-5), betas=(0.9, 0.95), eps=1e-8, weight_decay=0.0,
                fused=False, foreach=True)]),
            lr_scheduler=LRSchedulersContainer.Config(
                warmup_steps=min(env("SMOLVLM2_WARMUP", 50), max(1, steps // 2)), decay_ratio=1.0,
                decay_type="cosine", min_lr_factor=0.1, total_steps=steps),
            max_norm=1.0),
        metrics=TrackioMetricsProcessor.Config(
            log_freq=env("SMOLVLM2_LOG_FREQ", 10), enable_tensorboard=True, enable_trackio=env("SMOLVLM2_TRACKIO", True),
            trackio_project=env("SMOLVLM2_TRACKIO_PROJECT", "smolvlm2"),
            trackio_run_name=env("SMOLVLM2_TRACKIO_RUN", "") or None),
        activation_remat=None,
        checkpointer=checkpointer,
        validator=validator,
        debug=DebugConfig(seed=env("SMOLVLM2_SEED", 0)),
        profiler=profiler_config(),
    )


def smolvlm2_cauldron() -> Trainer.Config:
    """Fine-tune SmolVLM2-256M on Cauldron cocoqa + tallyqa (144k rows minus 1000 held out).

    - **Batch / schedule:** 8 rows per rank (64 ranks: global 512, ~280 steps per epoch), 600 steps
      (~2 epochs), AdamW (0.9, 0.95), no weight decay, grad clip 1.0, lr 5e-5 (the workshop's measured
      best for this model), 50 warmup steps, cosine to 10%.
    - **Model / data:** full fine-tune; 1024 px square images -> 2 x 2 + 1 tiles (320 image tokens),
      seq 512, as many question / answer turns per image as fit, loss on the answers.
    """
    return cauldron_recipe()
