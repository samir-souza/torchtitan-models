"""torchtitan ``Profiler`` with Neuron device/runtime capture (``torch_neuronx.profiling``).

torchtitan's profiler records the CPU + PrivateUse1 activities (host op dispatch, with Python
stacks). On ranks listed in ``neuron_ranks`` this subclass also passes a
``torch_neuronx.profiling.NeuronConfig`` as ``experimental_config``. The Neuron runtime then
writes, per profiled window, a session directory holding the NEFFs, device traces (NTFF) and the
system trace (``ntrace.pb``). The Chrome trace is exported into that same directory, so
``neuron-explorer view -d <session dir> --ingest-only`` ingests framework, runtime and device
events together. Every profiled rank also writes ``rank<r>_ops.txt``: the op table sorted by
device time (``correlate_device_time``) and by host self-time.

Device profiling reserves about 3.4 GiB of HBM plus a 128 MiB notification buffer per profiled
core. If that allocation fails, the job keeps running but no NTFF is written. So profile one or
two ranks, and keep the active window to 1-2 steps.
"""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass

import torch

from torchtitan.observability.profiler import PROFILE_DIR, PROFILE_ITER_DIR, Profiler

logger = logging.getLogger(__name__)


def _ranks(spec: str) -> set[int]:
    out: set[int] = set()
    for part in filter(None, (p.strip() for p in spec.split(","))):
        a, _, b = part.partition("-")
        out.update(range(int(a), int(b or a) + 1))
    return out


class NeuronTraceProfiler(Profiler):
    @dataclass(kw_only=True, slots=True)
    class Config(Profiler.Config):
        neuron_ranks: str = "0"
        """Global ranks that also capture Neuron runtime/device traces ("" = none), e.g. "0,7"."""

        neuron_device: bool = True
        """Capture device traces (NTFF); ``False`` keeps only the runtime system trace."""

        neuron_max_events_per_nc: int | None = None
        """Cap on runtime trace events per NeuronCore (``None`` = runtime default)."""

        export_ranks: str = "0"
        """Ranks without Neuron capture that still export their host Chrome trace."""

    def build_torch_profiler(self, *, global_step: int, base_folder: str, leaf_folder: str):
        cfg = self._config
        if not cfg.enable_profiling:
            return None
        from torch_neuronx.profiling import NeuronConfig, NeuronProfiler, ProfileMode, correlate_device_time

        rank = torch.distributed.get_rank()
        trace_dir = os.path.join(base_folder, cfg.save_traces_folder or PROFILE_DIR)
        os.makedirs(trace_dir, exist_ok=True)
        neuron = rank in _ranks(cfg.neuron_ranks)
        export = neuron or rank in _ranks(cfg.export_ranks)
        nconf = None
        if neuron:
            modes = [ProfileMode.RUNTIME] + ([ProfileMode.DEVICE] if cfg.neuron_device else [])
            nconf = NeuronConfig(modes=modes, max_events_per_nc=cfg.neuron_max_events_per_nc,
                                 profile_output_dir=os.path.join(trace_dir, "neuron", f"rank{rank}"),
                                 correlate_device_time=True)

        def trace_handler(prof) -> None:
            out_dir = os.path.join(trace_dir, PROFILE_ITER_DIR.format(step=prof.step_num), leaf_folder)
            os.makedirs(out_dir, exist_ok=True)
            begin = time.monotonic()
            if nconf is not None:
                correlate_device_time(prof)
            ka = prof.key_averages()
            with open(os.path.join(out_dir, f"rank{rank}_ops.txt"), "w") as f:
                if nconf is not None:
                    f.write("== sorted by device time ==\n")
                    f.write(ka.table(sort_by="device_time_total", row_limit=80, max_name_column_width=90))
                f.write("\n== sorted by host self time ==\n")
                f.write(ka.table(sort_by="self_cpu_time_total", row_limit=80, max_name_column_width=90))
            if nconf is not None:
                NeuronProfiler(nconf).export_trace(prof)
                with open(os.path.join(out_dir, f"rank{rank}_session_dir.txt"), "w") as f:
                    f.write(nconf.get_session_dir() + "\n")
            elif export:
                prof.export_chrome_trace(os.path.join(out_dir, f"rank{rank}_trace.json.gz"))
            logger.info(f"profiler: step {prof.step_num} traces written in {time.monotonic() - begin:.1f}s "
                        f"({out_dir})")

        wait = cfg.profile_freq - (cfg.profiler_active + cfg.profiler_warmup)
        extra = {k: v for k, v in [("repeat", cfg.profiler_repeat), ("skip_first", cfg.profiler_skip_first),
                                   ("skip_first_wait", cfg.profiler_skip_first_wait)] if v is not None}
        prof = torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.PrivateUse1],
            schedule=torch.profiler.schedule(wait=wait, warmup=cfg.profiler_warmup,
                                             active=cfg.profiler_active, **extra),
            on_trace_ready=trace_handler,
            record_shapes=True,
            with_stack=export,
            experimental_config=nconf,
        )
        prof.__enter__()
        prof.step_num = global_step
        logger.info(f"profiler: rank {rank} neuron_capture={neuron} -> {trace_dir}")
        return prof
