"""Performance benchmark in torchtitan's benchmark submission format (docs/benchmarks/README.md).

    PYTHONPATH=<repo> python -m torchtitan_models.models.gr00t_n1_7.scripts.benchmark --entity <name> [--steps 100] [--only NAME]

For each configuration: dump the resolved config (``--print-config``), run ``--steps`` training
steps, and report the median step time over the second half (steady state), samples/s (total and
per NeuronCore), TFLOPs/core and peak HBM per core. Writes
``benchmarks/gr00t-n1.7_<hardware>_<YYYYMM>_<entity>.md`` plus the resolved configs.
"""

from __future__ import annotations

import argparse
import datetime
import os

from torchtitan_models.paths import REPO_ROOT
import re
import statistics
import subprocess
from dataclasses import dataclass, field
from importlib.metadata import version

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
REPO = REPO_ROOT
ANSI = re.compile(r"\x1b\[[0-9;]*m")
LINE = re.compile(r"(\d\d):(\d\d):(\d\d),(\d+) .*step:\s+(\d+)\s+loss:\s+([\d.]+).*?memory:\s+([\d.]+)GiB.*?tflops:\s+([\d.]+)")


@dataclass
class Bench:
    name: str
    ranks: int
    batch: int
    env: dict[str, str] = field(default_factory=dict)
    notes: str = ""


MATRIX = [
    Bench("fsdp8_eager", 8, 8, {"GR00T_COMPILE_MODE": "none"}, "eager"),
    Bench("fsdp8_compiled", 8, 8, {"GR00T_COMPILE_MODE": "auto"}, "default: frozen backbone compiled as one graph"),
    Bench("fsdp16_compiled", 16, 8, {"GR00T_COMPILE_MODE": "auto"}),
    Bench("fsdp32_compiled", 32, 8, {"GR00T_COMPILE_MODE": "auto"}),
    Bench("fsdp64_compiled", 64, 8, {"GR00T_COMPILE_MODE": "auto"}, "all 64 logical NeuronCores"),
    Bench("fsdp8_compiled_bf16reduce", 8, 8, {"GR00T_COMPILE_MODE": "auto", "GR00T_REDUCE_DTYPE": "bfloat16"},
          "bf16 gradient reduce-scatter"),
]


def run(b: Bench, steps: int, out_root: str) -> dict:
    env = {**os.environ, **b.env, "NPROC": str(b.ranks), "CONFIG": "gr00t_n1_7_libero10", "GR00T_BATCH": str(b.batch),
           "GR00T_STEPS": str(steps), "GR00T_LOG_FREQ": "1", "GR00T_SAVE_EVERY": "0", "GR00T_TENSORBOARD": "0",
           "OUTPUT_DIR": os.path.join(out_root, b.name), "NEURON_RT_VISIBLE_CORES": f"0-{b.ranks - 1}"}
    cfg_dir = os.path.join(PKG, "benchmarks", "configs")
    os.makedirs(cfg_dir, exist_ok=True)
    cfg = subprocess.run(
        [os.path.join(REPO, "venv", "bin", "python"), "-m", "torchtitan_models.train", "--module", "torchtitan_models.models.gr00t_n1_7.recipes",
         "--config", "gr00t_n1_7_libero10", "--print-config"],
        env={**env, "WORLD_SIZE": str(b.ranks), "PYTHONPATH": REPO}, capture_output=True, text=True)
    with open(os.path.join(cfg_dir, f"{b.name}.txt"), "w") as f:
        f.write(cfg.stdout)
    os.makedirs(out_root, exist_ok=True)
    log_path = os.path.join(out_root, f"{b.name}.log")
    with open(log_path, "w") as log:
        rc = subprocess.run(["bash", os.path.join(REPO_ROOT, "torchtitan_models", "scripts", "train.sh")], env=env, stdout=log, stderr=subprocess.STDOUT).returncode
    rows = {}
    for m in LINE.finditer(ANSI.sub("", open(log_path, errors="ignore").read())):
        h, mi, s, ms, st, lo, mem, tf = m.groups()
        rows.setdefault(int(st), (int(h) * 3600 + int(mi) * 60 + int(s) + int(ms) / 1000, float(lo), float(mem), float(tf)))
    st = sorted(rows)
    half = [s for s in st if s > steps // 2]
    dts = [rows[s][0] - rows[p][0] for p, s in zip(half, half[1:])]
    step_s = statistics.median(dts) if dts else float("nan")
    return {
        "rc": rc, "step_s": step_s, "samples_s": b.ranks * b.batch / step_s, "samples_s_core": b.batch / step_s,
        "tflops_core": statistics.median(rows[s][3] for s in half) if half else float("nan"),
        "mem_gib": max((rows[s][2] for s in st), default=float("nan")), "last_loss": rows[st[-1]][1] if st else None,
    }


def hardware() -> str:
    try:
        out = subprocess.run(["neuron-ls"], capture_output=True, text=True).stdout
        inst = re.search(r"instance-type:\s*(\S+)", out)
        lnc = re.search(r"logical-neuroncore-config:\s*(\d+)", out)
        return f"{inst.group(1) if inst else 'unknown'} (logical NeuronCore config {lnc.group(1) if lnc else '?'})"
    except FileNotFoundError:
        return "unknown"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--entity", required=True)
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--only", nargs="*", default=None)
    p.add_argument("--out", default=os.path.join(REPO, "outputs", "benchmark"))
    a = p.parse_args()
    results = []
    for b in MATRIX:
        if a.only and b.name not in a.only:
            continue
        r = run(b, a.steps, a.out)
        print(f"{b.name}: {r}", flush=True)
        results.append((b, r))
    hw = hardware()
    now = datetime.datetime.now(datetime.timezone.utc)
    vers = {k: version(k) for k in ("torch", "torch-neuronx", "neuronx-cc", "torchtitan", "transformers")}
    name = f"gr00t-n1.7_{hw.split()[0].replace('.', '')}_{now:%Y%m}_{a.entity}.md"
    lines = [
        f"# GR00T N1.7 fine-tuning throughput on {hw.split()[0]}",
        "",
        f"1. **Entity:** {a.entity}",
        "2. **Model:** GR00T N1.7 3B (`gr00t-n1.7-3b` flavor): frozen bf16 Qwen3-VL backbone (1.52B params), "
        "trainable action head (1.62B params, fp32 master weights, bf16 compute via FSDP2 mixed precision).",
        f"3. **Hardware:** {hw}. 16 Trainium2 devices × 4 logical NeuronCores, 24 GiB HBM per logical core. "
        "One rank per logical core.",
        f"4. **Performance** ({a.steps} steps per run; median step time over steps {a.steps // 2 + 1}-{a.steps}). "
        "Training recipe: `torchtitan_models.models.gr00t_n1_7.recipes:gr00t_n1_7_libero10` (LIBERO-10 sample, 40 episodes; 2 views at 256², "
        "16-step action chunks); resolved configs in `configs/<name>.txt` (`--print-config`).",
        "",
        "| Config | Ranks | Batch/rank | Step (s) | Samples/s | Samples/s/core | TFLOPs/core | Peak HBM/core (GiB) | Notes |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for b, r in results:
        ok = "" if r["rc"] == 0 else " (FAILED)"
        lines.append(f"| `{b.name}`{ok} | {b.ranks} | {b.batch} | {r['step_s']:.2f} | {r['samples_s']:.1f} | "
                     f"{r['samples_s_core']:.2f} | {r['tflops_core']:.2f} | {r['mem_gib']:.1f} | {b.notes} |")
    lines += [
        "",
        f"5. **Versions / date:** {now:%Y-%m-%d %H:%M} UTC; " + ", ".join(f"{k} {v}" for k, v in vers.items()) + ".",
        "6. **Notes:**",
        "   - TFLOPs are model FLOPs from `Gr00tN1d7Model.Config.get_nparams_and_flops`: 2× params × tokens for the frozen "
        "backbone forward, 6× for the trained head. Attention and elementwise FLOPs are not counted. One sample is one "
        "\"token\" in torchtitan's metrics.",
        "   - Data loading is not a bottleneck (~5 ms per step).",
        "   - Exact reproduction: `requirements.txt` (pip freeze) and `python -m torchtitan_models.models.gr00t_n1_7.scripts.benchmark`.",
    ]
    out = os.path.join(PKG, "benchmarks", name)
    with open(out, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"report: {out}")


if __name__ == "__main__":
    main()
