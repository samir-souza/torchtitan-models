"""torchtitan training recipes for fine-tuning GR00T N1.7 (test-only configs: ``tests/recipes.py``).

    torchrun ... -m torchtitan_models.train --module torchtitan_models.models.gr00t_n1_7.recipes --config gr00t_n1_7_libero10

torchtitan 0.4's CLI has no free-form overrides, so the common knobs are environment variables
(defaults in brackets):

  GR00T_ASSETS        root folder with hf/ and data/ assets          [<repo>/assets]
  GR00T_CKPT          pretrained GR00T HF checkpoint dir             [$GR00T_ASSETS/hf/GR00T-N1.7-3B]
  GR00T_TOKENIZER     Qwen3-VL tokenizer/processor dir               [$GR00T_ASSETS/hf/Qwen3-VL-2B-Instruct]
  GR00T_DATA          LeRobot dataset root                           [$GR00T_ASSETS/data/libero_10_no_noops_1.0.0_lerobot]
  GR00T_EPISODES      number of episodes to train on (-1 = all)      [40]
  GR00T_BATCH         per-rank micro-batch size                      [8]
  GR00T_GLOBAL_BATCH  global batch (gradient accumulation if larger) [B * world]
  GR00T_STEPS         training steps                                 [2000]
  GR00T_LR            peak learning rate                             [1e-4]
  GR00T_WARMUP        warmup steps                                   [5% of GR00T_LR_TOTAL_STEPS]
  GR00T_LR_TOTAL_STEPS  steps of the LR schedule                     [GR00T_STEPS]
  GR00T_COMPILE_MODE  auto | none | blocks | backbone | head_blocks | head | regions  [auto = head_blocks if frozen]
  GR00T_ALIGN_SEQ     1 = head attentions at compiler-friendly lengths (same math)  [1]
  GR00T_FSDP_PER_BLOCK  1 / 0 = FSDP-wrap each head block / root only  [auto]
  GR00T_FSDP_GROUP    consecutive head blocks per FSDP group (fewer, larger collectives; 0 = per stack)  [1]
  GR00T_FSDP_RESHARD  FSDP reshard_after_forward: default | always | never  [never: no backward re-gather, PROFILING.md §7]
  GR00T_REDUCE_DTYPE  FSDP gradient reduce dtype (float32 | bfloat16)  [float32]
  GR00T_DP_REPLICATE  HSDP replicate degree (shard degree = world / replicate)  [1 = FSDP]
  GR00T_SAVE_EVERY    checkpoint interval in steps (0 = only load, never save)  [0]
  GR00T_SAVE_HF       1 = final checkpoint in GR00T HF format (model only)  [1]
  GR00T_LAST_SAVE_MODEL_ONLY  0 = final checkpoint keeps optimizer state (resumable DCP)  [1]
  GR00T_LOG_FREQ      metrics logging frequency                      [10]
  GR00T_TUNE_LLM / GR00T_TUNE_VISUAL  1 = unfreeze backbone parts    [0 / 0]
  GR00T_SEED          training RNG seed                              [0]
  GR00T_DETERMINISTIC 1 = deterministic algorithms (bitwise comparisons)  [0]
  GR00T_DATA_THREADS / GR00T_DATA_PREFETCH  Grain reader threads / prefetched samples per rank  [2 / 64]
                      (Grain's 16 / 500 oversubscribes the host CPUs at 64 ranks: 4.36 vs 2.99 s/step)
  GR00T_TRACKIO       1 = also log metrics to Trackio (local, $TRACKIO_DIR; `trackio show`)  [1]
  GR00T_TRACKIO_PROJECT / GR00T_TRACKIO_RUN  Trackio project / run name  [gr00t-n1.7 / output folder name]
  GR00T_TRACKIO_SPACE Hugging Face Space id to sync Trackio to (publishes metrics)  [unset = local only]
  GR00T_FUSED_ADAMW   1 = fused AdamW (torch_neuronx NKI adamw kernel) instead of foreach  [0]
  GR00T_PROFILE       profile every N steps (0 = off); see components/profiler.py  [0]
  GR00T_PROFILE_WARMUP / GR00T_PROFILE_ACTIVE  profiler warmup / active steps per cycle  [3 / 1]
  GR00T_PROFILE_NEURON_RANKS  ranks capturing Neuron runtime+device traces ("" = none)  [0]
  GR00T_PROFILE_DEVICE  0 = runtime system trace only (no device NTFF)  [1]
  GR00T_PROFILE_MAX_EVENTS  runtime trace events per NeuronCore (0 = runtime default)  [0]
"""

from __future__ import annotations

import os

from torchtitan_models.paths import REPO_ROOT

import grain
from torchtitan.components.checkpointer import CheckpointManager
from torchtitan.components.data import GrainDataLoader, SingleDatasetConfig
from torchtitan.components.optim import AdamW, LRSchedulersContainer, Optim, OptimizersContainer
from torchtitan.config import TrainingConfig
from torchtitan.config.configs import DebugConfig
from torchtitan.config.parallelism import ParallelismConfig

from torchtitan_models.datasets.lerobot.source import LeRobotSource
from torchtitan_models.models.gr00t_n1_7.components.data import Gr00tCollator, Gr00tProcessor
from torchtitan_models.models.gr00t_n1_7.components.loss import Gr00tFlowMatchingLoss
from torchtitan_models.components.metrics import TrackioMetricsProcessor
from torchtitan_models.components.profiler import NeuronTraceProfiler
from torchtitan_models.models.gr00t_n1_7.components.tokenizer import Gr00tTokenizer
from torchtitan_models.models.gr00t_n1_7.components.trainer import Gr00tTrainer
from torchtitan_models.models.gr00t_n1_7.model import build_model_config

REPO = REPO_ROOT


def env(name: str, default):
    v = os.environ.get(name)
    if v is None or v == "":
        return default
    if isinstance(default, bool):
        return v.lower() in ("1", "true", "yes")
    return type(default)(v)


def asset_paths() -> dict[str, str]:
    assets = env("GR00T_ASSETS", os.path.join(REPO, "assets"))
    return {
        "ckpt": env("GR00T_CKPT", os.path.join(assets, "hf", "GR00T-N1.7-3B")),
        "tokenizer": env("GR00T_TOKENIZER", os.path.join(assets, "hf", "Qwen3-VL-2B-Instruct")),
        "data": env("GR00T_DATA", os.path.join(assets, "data", "libero_10_no_noops_1.0.0_lerobot")),
    }


def prompt_seq_len(data_root: str, tokenizer_dir: str, num_views: int = 2, image_hw=(256, 256), multiple: int = 8) -> int:
    """Longest prompt over the dataset's tasks, rounded up (fixed shape for compilation)."""
    from torchtitan_models.datasets.lerobot.embodiment import libero_embodiment
    from torchtitan_models.datasets.lerobot.dataset import read_jsonl
    from torchtitan_models.models.gr00t_n1_7.data.processor import Gr00tSampleProcessor, ProcessorConfig

    tasks = [t["task"] for t in read_jsonl(os.path.join(data_root, "meta", "tasks.jsonl"))]
    emb = libero_embodiment()
    dummy = {emb.tag: {m: {g: {"q01": [0.0] * (s.end - s.start), "q99": [1.0] * (s.end - s.start)}
                           for g, s in getattr(emb, f"{m}_groups").items()} for m in ("state", "action")}}
    proc = Gr00tSampleProcessor(ProcessorConfig(), emb, dummy, tokenizer_dir)
    n = max(proc.prompt_length(t, num_views, *image_hw) for t in tasks)
    return -(-n // multiple) * multiple


def compile_mode() -> str:
    mode = os.environ.get("GR00T_COMPILE_MODE", "")
    if mode:
        return mode
    if os.environ.get("GR00T_COMPILE", "") != "":  # legacy switch
        return "blocks" if env("GR00T_COMPILE", False) else "none"
    return "auto"


def fsdp_per_block() -> bool | None:
    v = os.environ.get("GR00T_FSDP_PER_BLOCK", "")
    return None if v == "" else v.lower() in ("1", "true", "yes")


def world_size() -> int:
    return int(os.environ.get("WORLD_SIZE", "1"))


def libero_recipe(flavor: str = "gr00t-n1.7-3b", *, pretrained: bool = True, layers: int | None = None,
                  episodes_default: int = 40) -> Gr00tTrainer.Config:
    """LIBERO-10 fine-tune with NVIDIA's hyper-parameters (frozen VLM, trainable action head)."""
    p = asset_paths()
    episodes = env("GR00T_EPISODES", episodes_default)
    bs = env("GR00T_BATCH", 8)
    global_bs = env("GR00T_GLOBAL_BATCH", bs * world_size())
    steps = env("GR00T_STEPS", 2000)
    lr_total = env("GR00T_LR_TOTAL_STEPS", steps)
    warmup = env("GR00T_WARMUP", max(1, int(0.05 * lr_total)))
    save_every = env("GR00T_SAVE_EVERY", 0)
    seq_len = prompt_seq_len(p["data"], p["tokenizer"])
    parallelism = ParallelismConfig(data_parallel_replicate_degree=env("GR00T_DP_REPLICATE", 1),
                                    data_parallel_shard_degree=-1,
                                    fsdp_reshard_after_forward=env("GR00T_FSDP_RESHARD", "never"))
    model = build_model_config(
        flavor, parallelism=parallelism, layers=layers,
        tune_llm=env("GR00T_TUNE_LLM", False), tune_visual=env("GR00T_TUNE_VISUAL", False),
        compile_mode=compile_mode(), compile_backend=env("GR00T_COMPILE_BACKEND", "neuron"),
        fsdp_per_block=fsdp_per_block(), fsdp_blocks_per_group=env("GR00T_FSDP_GROUP", 1), flops_prompt_len=seq_len,
    )
    ah, bb = model.action_head, model.backbone
    ah.align_seq_lengths = env("GR00T_ALIGN_SEQ", True)
    checkpointer = None
    if pretrained or save_every > 0:
        checkpointer = CheckpointManager.Config(
            folder="checkpoint",
            interval=save_every if save_every > 0 else steps + 1,
            load_only=save_every <= 0,
            initial_load_path=p["ckpt"] if pretrained else None,
            initial_load_in_hf=pretrained,
            initial_load_model_only=True,
            last_save_model_only=env("GR00T_LAST_SAVE_MODEL_ONLY", True),
            last_save_in_hf=env("GR00T_SAVE_HF", True) and env("GR00T_LAST_SAVE_MODEL_ONLY", True),
            export_dtype="bfloat16",
        )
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
                                            repeat_factor=1000),
                processor=Gr00tProcessor.Config(
                    tokenizer_dir=p["tokenizer"],
                    statistics_path=os.path.join(p["data"], "meta", "gr00t_statistics.json"),
                    max_state_dim=ah.state_encoder.layer1.input_dim,
                    max_action_dim=ah.max_action_dim,
                    max_action_horizon=ah.action_horizon,
                    image_token_id=bb.image_token_id,
                    spatial_merge_size=bb.visual.spatial_merge_size,
                ),
            ),
            collator=Gr00tCollator.Config(seq_len=seq_len, image_token_id=bb.image_token_id),
            seed=env("GR00T_DATA_SEED", 42),
            read_options=grain.ReadOptions(num_threads=env("GR00T_DATA_THREADS", 2),
                                           prefetch_buffer_size=env("GR00T_DATA_PREFETCH", 64)),
        ),
        optim=Optim.Config(
            optimizer=OptimizersContainer.Config(optimizers=[AdamW.Config(
                pattern=r".*", lr=env("GR00T_LR", 1e-4), betas=(0.9, 0.999), eps=1e-8, weight_decay=1e-5,
                fused=env("GR00T_FUSED_ADAMW", False), foreach=env("GR00T_FOREACH", True) and not env("GR00T_FUSED_ADAMW", False))]),
            lr_scheduler=LRSchedulersContainer.Config(warmup_steps=warmup, decay_type="cosine", total_steps=lr_total),
            max_norm=1.0,
        ),
        metrics=TrackioMetricsProcessor.Config(
            log_freq=env("GR00T_LOG_FREQ", 10), enable_tensorboard=env("GR00T_TENSORBOARD", True),
            enable_trackio=env("GR00T_TRACKIO", True), trackio_project=env("GR00T_TRACKIO_PROJECT", "gr00t-n1.7"),
            trackio_run_name=env("GR00T_TRACKIO_RUN", "") or None,
            trackio_space_id=env("GR00T_TRACKIO_SPACE", "") or None),
        activation_remat=None,
        checkpointer=checkpointer,
        validator=None,
        debug=DebugConfig(seed=env("GR00T_SEED", 0), deterministic=env("GR00T_DETERMINISTIC", False)),
        profiler=profiler_config(),
    )


def profiler_config() -> NeuronTraceProfiler.Config:
    freq = env("GR00T_PROFILE", 0)
    if not freq:
        return NeuronTraceProfiler.Config()
    return NeuronTraceProfiler.Config(
        enable_profiling=True, profile_freq=freq, profiler_warmup=env("GR00T_PROFILE_WARMUP", 3),
        profiler_active=env("GR00T_PROFILE_ACTIVE", 1), profiler_repeat=1,
        neuron_ranks=str(env("GR00T_PROFILE_NEURON_RANKS", "0")), neuron_device=env("GR00T_PROFILE_DEVICE", True),
        neuron_max_events_per_nc=env("GR00T_PROFILE_MAX_EVENTS", 0) or None,
    )


def gr00t_n1_7_libero10() -> Gr00tTrainer.Config:
    """Fine-tune GR00T N1.7 on (a sample of) LIBERO-10 (default 40 episodes)."""
    return libero_recipe()


def gr00t_n1_7_libero10_full() -> Gr00tTrainer.Config:
    """Full LIBERO-10 fine-tune matched to NVIDIA's released run (validated: STATUS.md, 2026-11-20).

    - **Batch:** all 379 episodes, global batch 1024. Default 16 per rank, so 64 ranks run without
      gradient accumulation (1.07 s/step, 18 GiB peak HBM); other world sizes accumulate
      1024 / (16 * ranks). The validation run used 8 per rank x 2 accumulation, the same math at 1.6 s/step.
    - **Schedule:** lr 1e-4, cosine over 40k steps with 2000 warmup, stopped at step 18000 like
      ``GR00T-N1.7-LIBERO/libero_10`` (its ``experiment_cfg`` / ``trainer_state.json``).
    - **Other:** fp32 gradient reduce, data seed 24, checkpoints every 2000 steps.
    - **Result:** LIBERO-10 simulator success at step 18000 was 92.4% +/- 0.9 (5 eval seeds), vs
      93.1% +/- 0.8 for NVIDIA's checkpoint. The same recipe with bf16 gradient reduce reached 88.8%.

        NPROC=64 RETRIES=20 CONFIG=gr00t_n1_7_libero10_full bash torchtitan_models/scripts/train.sh
    """
    for k, v in (("GR00T_EPISODES", "-1"), ("GR00T_BATCH", "16"), ("GR00T_GLOBAL_BATCH", "1024"),
                 ("GR00T_STEPS", "18000"), ("GR00T_LR_TOTAL_STEPS", "40000"), ("GR00T_WARMUP", "2000"),
                 ("GR00T_LR", "1e-4"), ("GR00T_REDUCE_DTYPE", "float32"), ("GR00T_SAVE_EVERY", "2000"),
                 ("GR00T_DATA_SEED", "24")):
        os.environ.setdefault(k, v)
    return libero_recipe(episodes_default=-1)


def gr00t_n1_7_libero10_nvidia_baseline() -> Gr00tTrainer.Config:
    """Alias of :func:`gr00t_n1_7_libero10_full` (NVIDIA's published LIBERO-10 setup)."""
    return gr00t_n1_7_libero10_full()
