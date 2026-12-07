"""torchtitan ``MetricsProcessor`` with a Trackio backend (https://github.com/gradio-app/trackio).

Trackio stores runs locally in ``$TRACKIO_DIR`` (``scripts/train.sh`` sets it to ``<repo>/outputs/trackio``).
Browse them with ``trackio show --project <project>`` (local web UI); nothing leaves the machine
unless ``trackio_space_id`` names a Hugging Face Space to sync to.

The metrics are the ones torchtitan already logs (loss, grad norm, lr, memory, throughput,
TFLOPs, MFU, ...), from the same rank and at the same steps as TensorBoard. A run with the same
name continues the existing Trackio run (``resume="allow"``), so restarted jobs append to it.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from typing import Any

import torch

from torchtitan.observability.metrics import BaseLogger, LoggerContainer, MetricsProcessor, _get_metrics_rank

logger = logging.getLogger(__name__)


class TrackioLogger(BaseLogger):
    def __init__(self, *, project: str, name: str | None, config_dict: dict[str, Any] | None, resume: str,
                 space_id: str | None = None, tag: str | None = None):
        import trackio

        self.trackio = trackio
        self.tag = tag
        config = json.loads(json.dumps(config_dict or {}, default=str))  # Trackio stores the config as JSON
        trackio.init(project=project, name=name, config=config, resume=resume, space_id=space_id)
        where = f"Space {space_id}" if space_id else os.environ.get("TRACKIO_DIR", "~/.cache/huggingface/trackio")
        logger.info(f"Trackio logging enabled: project={project} run={name} ({where})")

    def log(self, metrics: dict[str, Any], step: int) -> None:
        self.trackio.log({(k if self.tag is None else f"{self.tag}/{k}"): v for k, v in metrics.items()}, step=step)

    def close(self) -> None:
        self.trackio.finish()


class TrackioMetricsProcessor(MetricsProcessor):
    @dataclass(kw_only=True, slots=True)
    class Config(MetricsProcessor.Config):
        enable_trackio: bool = False
        trackio_project: str = "gr00t-n1.7"
        trackio_run_name: str | None = None
        """Run name (default: the basename of the job's output folder)."""
        trackio_resume: str = "allow"
        """``allow``: append to an existing run of the same name (restarted / resumed jobs)."""
        trackio_space_id: str | None = None
        """Hugging Face Space to sync to (publishes the metrics). ``None`` = local only."""

    def _build_metric_logger(self, *, config: Config, parallelism_context, dump_folder: str, pp_schedule: str,
                             ft_enable: bool = False, ft_replica_id: int = 0,
                             config_dict: dict[str, Any] | None = None, tag: str | None = None) -> BaseLogger:
        base = super()._build_metric_logger(
            config=config, parallelism_context=parallelism_context, dump_folder=dump_folder, pp_schedule=pp_schedule,
            ft_enable=ft_enable, ft_replica_id=ft_replica_id, config_dict=config_dict, tag=tag)
        if not config.enable_trackio:
            return base
        rank = torch.distributed.get_rank()
        if rank != _get_metrics_rank(parallelism_context=parallelism_context, pp_schedule=pp_schedule):
            return base
        container = base if isinstance(base, LoggerContainer) else LoggerContainer()
        name = config.trackio_run_name or os.path.basename(os.path.normpath(dump_folder))
        try:
            container.add_logger(TrackioLogger(project=config.trackio_project, name=name, config_dict=config_dict,
                                               resume=config.trackio_resume, space_id=config.trackio_space_id, tag=tag))
        except Exception as e:  # never fail a training job on the tracker
            logger.error(f"Failed to create Trackio logger: {e}")
        return container
