"""torchtitan training recipes for fine-tuning π0.5 (test-only configs: ``tests/recipes.py``).

    MODULE=torchtitan_models.models.pi05.recipes CONFIG=pi05_libero10_full bash torchtitan_models/scripts/train.sh

Environment knobs (defaults in brackets):

  PI05_CKPT          pretrained π0.5 checkpoint dir                 [$ASSETS/hf/pi05_base]
  PI05_TOKENIZER     PaliGemma SentencePiece model                  [$ASSETS/hf/paligemma_tokenizer/paligemma_tokenizer.model]
  PI05_DATA          LeRobot dataset root                           [$ASSETS/data/libero_10_no_noops_1.0.0_lerobot]
  PI05_NORM_STATS    openpi-format norm stats of the data           [$PI05_DATA/meta/pi05_norm_stats.json]
                     (``python -m torchtitan_models.models.pi05.data.norm_stats``)
  PI05_EPISODES      episodes to train on (-1 = all)                [40]
  PI05_BATCH         per-rank micro-batch                           [4; 2 in pi05_libero10_full]
  PI05_GLOBAL_BATCH  global batch (gradient accumulation if larger) [B * world]
  PI05_STEPS         training steps                                 [2000]
  PI05_LR / PI05_WARMUP  peak lr / linear warmup steps, then constant  [5e-5 / 10000 (capped at steps / 2)]
  PI05_EMA           EMA decay (0 = off); the final checkpoint holds the EMA weights  [0.999]
  PI05_COMPILE_MODE  none | blocks                                  [blocks]
  PI05_SAVE_EVERY    checkpoint interval (0 = only the final HF export)  [0]
  PI05_KEEP_CKPTS    checkpoints kept on disk (0 = all)            [2]
  PI05_LAST_SAVE_MODEL_ONLY  0 = final checkpoint keeps optimizer / EMA state (DCP, resumable) instead of the
                     HF export of the EMA weights  [1]
  PI05_REDUCE_DTYPE  FSDP gradient reduce dtype                     [float32]
  PI05_FSDP_RESHARD  default | always | never                       [default]
  PI05_SEED / PI05_DATA_SEED / PI05_LOG_FREQ / PI05_TRACKIO*        [0 / 42 / 10 / trackio project pi05]
  GR00T_DATA_THREADS / GR00T_DATA_PREFETCH (shared Grain read options)  [2 / 64]
"""

from __future__ import annotations

import os

from torchtitan_models._compat import ensure_torchtitan_importable

ensure_torchtitan_importable()

import grain  # noqa: E402
from torchtitan.components.checkpointer import CheckpointManager  # noqa: E402
from torchtitan.components.data import GrainDataLoader, SingleDatasetConfig  # noqa: E402
from torchtitan.components.optim import AdamW, LRSchedulersContainer, Optim, OptimizersContainer  # noqa: E402
from torchtitan.components.optim.ema import EMA  # noqa: E402
from torchtitan.config import TrainingConfig  # noqa: E402
from torchtitan.config.configs import DebugConfig  # noqa: E402
from torchtitan.config.parallelism import ParallelismConfig  # noqa: E402

from torchtitan_models.components.metrics import TrackioMetricsProcessor  # noqa: E402
from torchtitan_models.datasets.lerobot.source import LeRobotSource  # noqa: E402
from torchtitan_models.models.gr00t_n1_7.components.loss import Gr00tFlowMatchingLoss  # noqa: E402
from torchtitan_models.models.gr00t_n1_7.recipes import env, profiler_config, world_size  # noqa: E402
from torchtitan_models.models.pi05.components.data import Pi05Collator, Pi05Processor  # noqa: E402
from torchtitan_models.models.pi05.components.tokenizer import Pi05Tokenizer  # noqa: E402
from torchtitan_models.models.pi05.components.trainer import Pi05Trainer  # noqa: E402
from torchtitan_models.models.pi05.model import build_model_config  # noqa: E402
from torchtitan_models.paths import ASSETS  # noqa: E402

ACTION_HORIZON = 10  # openpi pi05_libero


def asset_paths() -> dict[str, str]:
    data = env("PI05_DATA", os.path.join(ASSETS, "data", "libero_10_no_noops_1.0.0_lerobot"))
    return {
        "ckpt": env("PI05_CKPT", os.path.join(ASSETS, "hf", "pi05_base")),
        "tokenizer": env("PI05_TOKENIZER", os.path.join(ASSETS, "hf", "paligemma_tokenizer", "paligemma_tokenizer.model")),
        "data": data,
        "norm_stats": env("PI05_NORM_STATS", os.path.join(data, "meta", "pi05_norm_stats.json")),
    }


def prompt_seq_len(data_root: str, tokenizer_path: str, multiple: int = 8) -> int:
    """Longest tokenized prompt over the dataset's tasks, rounded up (openpi pads to 200; padding is exact)."""
    import sentencepiece

    from torchtitan_models.datasets.lerobot.dataset import read_jsonl

    with open(tokenizer_path, "rb") as f:
        sp = sentencepiece.SentencePieceProcessor(model_proto=f.read())
    tasks = [t["task"] for t in read_jsonl(os.path.join(data_root, "meta", "tasks.jsonl"))]
    n = max(len(sp.encode(t.strip().replace("_", " ").replace("\n", " "), add_bos=True) + sp.encode("\n")) for t in tasks)
    return -(-n // multiple) * multiple


def libero_recipe(flavor: str = "pi05", *, pretrained: bool = True, layers: int | None = None,
                  episodes_default: int = 40) -> Pi05Trainer.Config:
    """LIBERO fine-tune with openpi's ``pi05_libero`` hyper-parameters (full fine-tune from pi05_base)."""
    p = asset_paths()
    episodes = env("PI05_EPISODES", episodes_default)
    bs = env("PI05_BATCH", 4)
    global_bs = env("PI05_GLOBAL_BATCH", bs * world_size())
    steps = env("PI05_STEPS", 2000)
    warmup = env("PI05_WARMUP", min(10000, max(1, steps // 2)))
    save_every = env("PI05_SAVE_EVERY", 0)
    ema = env("PI05_EMA", 0.999)
    seq_len = prompt_seq_len(p["data"], p["tokenizer"])
    parallelism = ParallelismConfig(data_parallel_replicate_degree=1, data_parallel_shard_degree=-1,
                                    fsdp_reshard_after_forward=env("PI05_FSDP_RESHARD", "default"))
    model = build_model_config(flavor, parallelism=parallelism, layers=layers, action_horizon=ACTION_HORIZON,
                               compile_mode=env("PI05_COMPILE_MODE", "blocks"),
                               compile_backend=env("PI05_COMPILE_BACKEND", "neuron"), flops_prompt_len=seq_len)
    checkpointer = None
    if pretrained or save_every > 0:
        checkpointer = CheckpointManager.Config(
            folder="checkpoint",
            interval=save_every if save_every > 0 else steps + 1,
            load_only=False,
            keep_latest_k=env("PI05_KEEP_CKPTS", 2),  # a full DCP checkpoint (model + Adam + EMA) is ~54 GB
            initial_load_path=p["ckpt"] if pretrained else None,
            initial_load_in_hf=pretrained,
            initial_load_model_only=True,
            last_save_model_only=env("PI05_LAST_SAVE_MODEL_ONLY", True),
            last_save_in_hf=env("PI05_LAST_SAVE_MODEL_ONLY", True),
            export_dtype="float32",
        )
    return Pi05Trainer.Config(
        hf_assets_path=p["ckpt"],
        tokenizer=Pi05Tokenizer.Config(path=p["tokenizer"]),
        model=model,
        loss=Gr00tFlowMatchingLoss.Config(),
        parallelism=parallelism,
        training=TrainingConfig(
            max_context_length=1, num_tokens_per_microbatch_per_dp_rank=bs, num_tokens_per_train_step=global_bs,
            steps=steps, dtype="float32", mixed_precision_param="bfloat16",
            mixed_precision_reduce=env("PI05_REDUCE_DTYPE", "float32"), disable_cuda_graphs=True,
        ),
        dataloader=GrainDataLoader.Config(
            dataset=SingleDatasetConfig(
                source=LeRobotSource.Config(root=p["data"], max_episodes=None if episodes < 0 else episodes,
                                            repeat_factor=1000, action_horizon=ACTION_HORIZON, pad_action_chunks=True),
                processor=Pi05Processor.Config(tokenizer_path=p["tokenizer"], norm_stats_path=p["norm_stats"],
                                               action_horizon=ACTION_HORIZON),
            ),
            collator=Pi05Collator.Config(seq_len=seq_len),
            seed=env("PI05_DATA_SEED", 42),
            read_options=grain.ReadOptions(num_threads=env("GR00T_DATA_THREADS", 2),
                                           prefetch_buffer_size=env("GR00T_DATA_PREFETCH", 64)),
        ),
        optim=Optim.Config(
            optimizer=OptimizersContainer.Config(optimizers=[AdamW.Config(
                pattern=r".*", lr=env("PI05_LR", 5e-5), betas=(0.9, 0.95), eps=1e-8, weight_decay=1e-10,
                fused=False, foreach=True)]),
            # openpi: linear warmup to the peak, then CosineDecay(peak -> 5e-5 over 1M steps) = constant
            lr_scheduler=LRSchedulersContainer.Config(warmup_steps=warmup, decay_ratio=0.0, total_steps=steps),
            max_norm=1.0,
            ema=EMA.Config(decays=[ema]) if ema > 0 else None,
        ),
        metrics=TrackioMetricsProcessor.Config(
            log_freq=env("PI05_LOG_FREQ", 10), enable_tensorboard=True, enable_trackio=env("PI05_TRACKIO", True),
            trackio_project=env("PI05_TRACKIO_PROJECT", "pi05"), trackio_run_name=env("PI05_TRACKIO_RUN", "") or None),
        activation_remat=None,
        checkpointer=checkpointer,
        validator=None,
        debug=DebugConfig(seed=env("PI05_SEED", 0), deterministic=env("PI05_DETERMINISTIC", False)),
        profiler=profiler_config(),
        export_ema=ema > 0 and env("PI05_LAST_SAVE_MODEL_ONLY", True),
    )


def pi05_libero10() -> Pi05Trainer.Config:
    """Fine-tune π0.5 on (a sample of) LIBERO-10 (default 40 episodes)."""
    return libero_recipe()


def pi05_libero10_full() -> Pi05Trainer.Config:
    """openpi's ``pi05_libero`` recipe on the LIBERO-10 data used for the GR00T models.

    - **Batch / schedule:** global batch 256 (64 ranks x 2 x 2 gradient accumulation; 4 per rank exceeds the
      24 GiB HBM), 30000 steps, AdamW (0.9, 0.95), eps 1e-8,
      weight decay 1e-10, grad clip 1.0, lr 5e-5 after a 10000-step linear warmup (then constant).
    - **Model:** full fine-tune of ``pi05_base`` (action horizon 10, no state input), EMA 0.999 (the final
      checkpoint holds the EMA weights, as openpi's release).
    - **Data:** every frame of all 379 episodes, action chunks completed with the last action at episode
      ends, quantile normalization with stats of this data, openpi's augmax augmentation.
    - **Difference from openpi:** openpi trains on all four LIBERO suites; this recipe uses LIBERO-10 only.
    - **Result:** 91.2% +/- 0.5 LIBERO-10 success (5 seeds, openpi protocol) vs 92.1% for openpi's release in
      the same harness (``docs/STATUS.md``); 1.9-2.3 s/step on 64 NeuronCores.
    """
    for k, v in (("PI05_EPISODES", "-1"), ("PI05_BATCH", "2"), ("PI05_GLOBAL_BATCH", "256"), ("PI05_STEPS", "30000"),
                 ("PI05_WARMUP", "10000"), ("PI05_LR", "5e-5"), ("PI05_SAVE_EVERY", "5000")):
        os.environ.setdefault(k, v)
    return libero_recipe(episodes_default=-1)
