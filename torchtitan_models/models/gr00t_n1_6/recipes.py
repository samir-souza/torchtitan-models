"""torchtitan training recipes for fine-tuning GR00T N1.6 (test-only configs: ``tests/recipes.py``).

    MODULE=torchtitan_models.models.gr00t_n1_6.recipes CONFIG=gr00t_n1_6_libero10_full bash torchtitan_models/scripts/train.sh

Same environment knobs as the N1.7 recipes (``torchtitan_models/models/gr00t_n1_7/recipes.py``), with
N1.6 defaults, plus:

  GR00T_CKPT          pretrained GR00T N1.6 HF checkpoint dir        [$GR00T_ASSETS/hf/GR00T-N1.6-3B]
  GR00T_TOKENIZER     Eagle tokenizer dir (copied from Isaac-GR00T n1d6)  [$GR00T_ASSETS/hf/Eagle-Block2A-2B-v2]
  GR00T_STATE_DROPOUT probability of replacing the state by ``mask_token``  [0.8: NVIDIA's LIBERO-10 command]
  GR00T_TUNE_TOP_LLM  trainable top LLM layers                        [4]
  GR00T_COMPILE_MODE  auto | none | blocks | head_blocks              [auto = head_blocks]
  GR00T_SEQ_MULTIPLE  prompt length rounded up to this multiple       [8]
  GR00T_TRACKIO_PROJECT                                               [gr00t-n1.6]
  GR00T_KEEP_CKPTS    intermediate checkpoints kept on disk (0 = all)  [10]
  GR00T_SAMPLER       uniform | gr00t_shards (Isaac-GR00T's sharded batch order, datasets/lerobot/gr00t_shards.py)  [uniform]
  GR00T_HF_WEIGHT_DECAY  1 = no weight decay on biases / norms, as the HF Trainer  [0]
"""

from __future__ import annotations

import os

from torchtitan_models._compat import ensure_torchtitan_importable

ensure_torchtitan_importable()

import grain  # noqa: E402
from torchtitan.components.checkpointer import CheckpointManager
from torchtitan.components.data import GrainDataLoader, SingleDatasetConfig
from torchtitan.components.optim import AdamW, LRSchedulersContainer, Optim, OptimizersContainer
from torchtitan.config import TrainingConfig
from torchtitan.config.configs import DebugConfig
from torchtitan.config.parallelism import ParallelismConfig

from torchtitan_models.components.metrics import TrackioMetricsProcessor
from torchtitan_models.datasets.lerobot.source import LeRobotSource
from torchtitan_models.models.gr00t_n1_6.components.data import Gr00tN1d6Collator, Gr00tN1d6Processor
from torchtitan_models.models.gr00t_n1_6.model import build_model_config
from torchtitan_models.models.gr00t_n1_7.components.loss import Gr00tFlowMatchingLoss
from torchtitan_models.models.gr00t_n1_7.components.tokenizer import Gr00tTokenizer
from torchtitan_models.models.gr00t_n1_7.components.trainer import Gr00tTrainer
from torchtitan_models.models.gr00t_n1_7.recipes import compile_mode, env, profiler_config, world_size
from torchtitan_models.paths import REPO_ROOT


def asset_paths() -> dict[str, str]:
    assets = env("GR00T_ASSETS", os.path.join(REPO_ROOT, "assets"))
    return {
        "ckpt": env("GR00T_CKPT", os.path.join(assets, "hf", "GR00T-N1.6-3B")),
        "tokenizer": env("GR00T_TOKENIZER", os.path.join(assets, "hf", "Eagle-Block2A-2B-v2")),
        "data": env("GR00T_DATA", os.path.join(assets, "data", "libero_10_no_noops_1.0.0_lerobot")),
    }


def prompt_seq_len(data_root: str, tokenizer_dir: str, num_views: int = 2, image_hw=(256, 256),
                   multiple: int | None = None) -> int:
    """Longest prompt over the dataset's tasks, rounded up (fixed shape for compilation)."""
    from torchtitan_models.datasets.lerobot.dataset import read_jsonl
    from torchtitan_models.datasets.lerobot.embodiment import libero_embodiment
    from torchtitan_models.models.gr00t_n1_6.data.processor import Gr00tN1d6SampleProcessor, ProcessorConfig

    multiple = multiple or env("GR00T_SEQ_MULTIPLE", 8)
    tasks = [t["task"] for t in read_jsonl(os.path.join(data_root, "meta", "tasks.jsonl"))]
    emb = libero_embodiment("libero_panda")
    dummy = {m: {g: {"min": [0.0] * (s.end - s.start), "max": [1.0] * (s.end - s.start)}
                 for g, s in getattr(emb, f"{m}_groups").items()} for m in ("state", "action")}
    proc = Gr00tN1d6SampleProcessor(ProcessorConfig(), emb, dummy, tokenizer_dir)
    n = max(proc.prompt_length(t, num_views, *image_hw) for t in tasks)
    return -(-n // multiple) * multiple


def libero_recipe(flavor: str = "gr00t-n1.6-3b", *, pretrained: bool = True, layers: int | None = None,
                  episodes_default: int = 40) -> Gr00tTrainer.Config:
    """LIBERO-10 fine-tune with NVIDIA's N1.6 hyper-parameters (VLM frozen but its top 4 LLM layers)."""
    p = asset_paths()
    episodes = env("GR00T_EPISODES", episodes_default)
    bs = env("GR00T_BATCH", 10)
    global_bs = env("GR00T_GLOBAL_BATCH", bs * world_size())
    steps = env("GR00T_STEPS", 2000)
    lr_total = env("GR00T_LR_TOTAL_STEPS", steps)
    warmup = env("GR00T_WARMUP", max(1, int(0.05 * lr_total)))
    save_every = env("GR00T_SAVE_EVERY", 0)
    seq_len = prompt_seq_len(p["data"], p["tokenizer"])
    sampler = env("GR00T_SAMPLER", "uniform")
    if sampler == "gr00t_shards" and global_bs != bs * world_size():
        raise ValueError("gr00t_shards lays out one global batch per step: needs no gradient accumulation")
    wd = 1e-5
    adamw = dict(lr=env("GR00T_LR", 1e-4), betas=(0.9, 0.999), eps=1e-8, fused=env("GR00T_FUSED_ADAMW", False),
                 foreach=env("GR00T_FOREACH", True) and not env("GR00T_FUSED_ADAMW", False))
    optimizers = [AdamW.Config(pattern=r".*", weight_decay=wd, **adamw)]
    if env("GR00T_HF_WEIGHT_DECAY", False):  # HF Trainer: no decay on LayerNorm modules / *bias* / *layernorm* / *rmsnorm*
        optimizers.insert(0, AdamW.Config(pattern=r"(\.bias$|layernorm|rmsnorm|vlln\.)", weight_decay=0.0, **adamw))
    parallelism = ParallelismConfig(data_parallel_replicate_degree=env("GR00T_DP_REPLICATE", 1),
                                    data_parallel_shard_degree=-1,
                                    fsdp_reshard_after_forward=env("GR00T_FSDP_RESHARD", "never"))
    model = build_model_config(
        flavor, parallelism=parallelism, layers=layers,
        tune_llm=env("GR00T_TUNE_LLM", False), tune_visual=env("GR00T_TUNE_VISUAL", False),
        tune_top_llm_layers=env("GR00T_TUNE_TOP_LLM", 4), state_dropout_prob=env("GR00T_STATE_DROPOUT", 0.8),
        compile_mode=compile_mode(), compile_backend=env("GR00T_COMPILE_BACKEND", "neuron"),
        fsdp_blocks_per_group=env("GR00T_FSDP_GROUP", 1), flops_prompt_len=seq_len,
    )
    ah, bb = model.action_head, model.backbone
    ah.align_seq_lengths = env("GR00T_ALIGN_SEQ", True)
    checkpointer = None
    if pretrained or save_every > 0:
        checkpointer = CheckpointManager.Config(
            folder="checkpoint",
            interval=save_every if save_every > 0 else steps + 1,
            load_only=save_every <= 0,
            keep_latest_k=env("GR00T_KEEP_CKPTS", 10),  # intermediate DCP checkpoints are ~21 GB each
            initial_load_path=p["ckpt"] if pretrained else None,
            initial_load_in_hf=pretrained,
            initial_load_model_only=True,
            last_save_model_only=env("GR00T_LAST_SAVE_MODEL_ONLY", True),
            last_save_in_hf=env("GR00T_SAVE_HF", True) and env("GR00T_LAST_SAVE_MODEL_ONLY", True),
            export_dtype="bfloat16",
        )
    tokens_per_image = (bb.grid_hw[0] // bb.mlp1.downsample) * (bb.grid_hw[1] // bb.mlp1.downsample)
    return Gr00tTrainer.Config(
        hf_assets_path=p["ckpt"],
        tokenizer=Gr00tTokenizer.Config(path=p["tokenizer"]),
        model=model,
        loss=Gr00tFlowMatchingLoss.Config(),
        parallelism=parallelism,
        training=TrainingConfig(
            max_context_length=1,  # one "token" == one sample
            num_tokens_per_microbatch_per_dp_rank=bs,
            num_tokens_per_train_step=global_bs,
            steps=steps,
            dtype="float32",
            mixed_precision_param="bfloat16",
            mixed_precision_reduce=env("GR00T_REDUCE_DTYPE", "float32"),
            disable_cuda_graphs=True,
        ),
        dataloader=GrainDataLoader.Config(
            dataset=SingleDatasetConfig(
                source=LeRobotSource.Config(root=p["data"], max_episodes=None if episodes < 0 else episodes,
                                            repeat_factor=1000, embodiment="libero_panda", sampler=sampler,
                                            shard_layout=(steps, world_size(), bs) if sampler == "gr00t_shards" else None,
                                            shard_seed=env("GR00T_DATA_SEED", 42)),
                processor=Gr00tN1d6Processor.Config(
                    tokenizer_dir=p["tokenizer"],
                    statistics_path=os.path.join(p["data"], "meta", "gr00t_statistics.json"),
                    max_state_dim=ah.state_encoder.layer1.input_dim,
                    max_action_dim=ah.max_action_dim,
                    max_action_horizon=ah.action_horizon,
                ),
            ),
            collator=Gr00tN1d6Collator.Config(seq_len=seq_len, image_token_id=bb.image_token_id,
                                              tokens_per_image=tokens_per_image),
            seed=env("GR00T_DATA_SEED", 42),
            shuffle=sampler == "uniform",
            read_options=grain.ReadOptions(num_threads=env("GR00T_DATA_THREADS", 2),
                                           prefetch_buffer_size=env("GR00T_DATA_PREFETCH", 64)),
        ),
        optim=Optim.Config(
            optimizer=OptimizersContainer.Config(optimizers=optimizers),
            lr_scheduler=LRSchedulersContainer.Config(warmup_steps=warmup, decay_type="cosine", total_steps=lr_total),
            max_norm=1.0,
        ),
        metrics=TrackioMetricsProcessor.Config(
            log_freq=env("GR00T_LOG_FREQ", 10), enable_tensorboard=env("GR00T_TENSORBOARD", True),
            enable_trackio=env("GR00T_TRACKIO", True), trackio_project=env("GR00T_TRACKIO_PROJECT", "gr00t-n1.6"),
            trackio_run_name=env("GR00T_TRACKIO_RUN", "") or None,
            trackio_space_id=env("GR00T_TRACKIO_SPACE", "") or None),
        activation_remat=None,
        checkpointer=checkpointer,
        validator=None,
        debug=DebugConfig(seed=env("GR00T_SEED", 0), deterministic=env("GR00T_DETERMINISTIC", False)),
        profiler=profiler_config(),
    )


def gr00t_n1_6_libero10() -> Gr00tTrainer.Config:
    """Fine-tune GR00T N1.6 on (a sample of) LIBERO-10 (default 40 episodes)."""
    return libero_recipe()


def gr00t_n1_6_libero10_full() -> Gr00tTrainer.Config:
    """Full LIBERO-10 fine-tune with NVIDIA's published N1.6 recipe (Isaac-GR00T n1d6 examples/LIBERO).

    - **Batch:** all 379 episodes, global batch 640 = 64 ranks x 10 (other world sizes accumulate).
    - **Schedule:** 20000 steps, lr 1e-4, cosine over the 20k steps with 5% (1000) warmup,
      AdamW (0.9, 0.999), weight decay 1e-5, grad clip 1.0.
    - **Model:** ``nvidia/GR00T-N1.6-3B``, frozen VLM except the top 4 LLM layers (fp32), state
      dropout 0.8 (``--state-dropout-prob 0.8``), embodiment ``libero_panda`` (projector 2).
    - **Data order:** Isaac-GR00T's sharded batches (``GR00T_SAMPLER=gr00t_shards``; ``datasets/lerobot/gr00t_shards.py``).
      With i.i.d. batches the policy learns, from step ~8000, to read the half-open gripper of LIBERO's reset in the
      wrist image as "holding the book" and fails task 5 (``docs/STATUS.md``).
    - **Other:** fp32 gradient reduce (as validated for N1.7), checkpoints every 2000 steps.
    - **NVIDIA's result:** 94.35% LIBERO-10 success (189/200; no released checkpoint).

        NPROC=64 RETRIES=20 MODULE=torchtitan_models.models.gr00t_n1_6.recipes CONFIG=gr00t_n1_6_libero10_full \\
            bash torchtitan_models/scripts/train.sh
    """
    for k, v in (("GR00T_EPISODES", "-1"), ("GR00T_BATCH", "10"), ("GR00T_GLOBAL_BATCH", "640"),
                 ("GR00T_STEPS", "20000"), ("GR00T_LR_TOTAL_STEPS", "20000"), ("GR00T_WARMUP", "1000"),
                 ("GR00T_LR", "1e-4"), ("GR00T_REDUCE_DTYPE", "float32"), ("GR00T_SAVE_EVERY", "2000"),
                 ("GR00T_STATE_DROPOUT", "0.8"), ("GR00T_SAMPLER", "gr00t_shards")):
        os.environ.setdefault(k, v)
    return libero_recipe(episodes_default=-1)
