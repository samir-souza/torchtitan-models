"""Compare loss curves of torchtitan runs (and NVIDIA's published GR00T run), as in torchtitan's
debugging guide ("Validating a Distributed Training Technique").

    python -m torchtitan_models.tools.loss_compare \
        control=outputs/run_a  test=outputs/run_b  nvidia=assets/hf/GR00T-N1.7-LIBERO/libero_10/trainer_state.json \
        [--bitwise control test] [--plot loss.png] [--steps 1 10 100 500] [--smooth 20]

A run is a torchtitan output dir (full-precision TensorBoard scalars from ``tb/``; falls back to
parsing a ``*.log`` file) or an HF ``trainer_state.json``. ``--bitwise A B`` checks that loss and
grad-norm are identical step by step (refactors, activation checkpointing). Otherwise the report
gives per-step values, smoothed values and the mean absolute / relative difference to the first
run over the overlapping steps (convergence comparison).
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re

import numpy as np

ANSI = re.compile(r"\x1b\[[0-9;]*m")
STEP = re.compile(r"step:\s+(\d+)\s+loss:\s+([\d.]+)\s+grad_norm:\s+([\d.]+)")


def load_run(path: str) -> dict[str, dict[int, float]]:
    if path.endswith(".json"):
        log = json.load(open(path))["log_history"]
        loss = {int(x["step"]): float(x["train/loss"]) for x in log if "train/loss" in x}
        gn = {int(x["step"]): float(x["grad_norm"]) for x in log if "grad_norm" in x}
        return {"loss": {k + 1: v for k, v in loss.items()}, "grad_norm": {k + 1: v for k, v in gn.items()}}
    events = glob.glob(os.path.join(path, "**", "events.out.tfevents.*"), recursive=True)
    if events:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

        out: dict[str, dict[int, float]] = {"loss": {}, "grad_norm": {}}
        for ev in sorted(events):
            acc = EventAccumulator(ev, size_guidance={"scalars": 0})
            acc.Reload()
            tags = acc.Tags()["scalars"]
            for key, tag in (("loss", "loss_metrics/global_avg_loss"), ("grad_norm", "grad_norm")):
                if tag in tags:
                    out[key].update({int(e.step): float(e.value) for e in acc.Scalars(tag)})
        if out["loss"]:
            return out
    logs = [path] if os.path.isfile(path) else sorted(glob.glob(os.path.join(path, "*.log")))
    out = {"loss": {}, "grad_norm": {}}
    for lp in logs:
        for s, lo, gn in STEP.findall(ANSI.sub("", open(lp, errors="ignore").read())):
            out["loss"].setdefault(int(s), float(lo))
            out["grad_norm"].setdefault(int(s), float(gn))
    if not out["loss"]:
        raise ValueError(f"no loss values found in {path}")
    return out


def smooth(curve: dict[int, float], window: int) -> dict[int, float]:
    steps = sorted(curve)
    vals = np.array([curve[s] for s in steps])
    out = {}
    for i, s in enumerate(steps):
        lo = max(0, i - window // 2)
        out[s] = float(vals[lo : i + window // 2 + 1].mean())
    return out


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+", help="name=path")
    p.add_argument("--bitwise", nargs=2, metavar=("A", "B"))
    p.add_argument("--steps", nargs="*", type=int, default=[1, 10, 50, 100, 200, 300, 500, 1000])
    p.add_argument("--smooth", type=int, default=20, help="moving-average window for the report/plot")
    p.add_argument("--plot", default=None)
    p.add_argument("--xmax", type=int, default=None, help="plot steps <= xmax (default: all)")
    p.add_argument("--json", default=None, help="write the summary as JSON")
    a = p.parse_args()
    runs = {}
    for spec in a.runs:
        name, path = spec.split("=", 1)
        runs[name] = load_run(path)
    summary: dict = {"runs": {}}
    if a.bitwise:
        x, y = (runs[n] for n in a.bitwise)
        common = sorted(set(x["loss"]) & set(y["loss"]))
        diff_l = [s for s in common if x["loss"][s] != y["loss"][s]]
        diff_g = [s for s in common if x["grad_norm"].get(s) != y["grad_norm"].get(s)]
        print(f"bitwise {a.bitwise[0]} vs {a.bitwise[1]}: {len(common)} common steps, "
              f"loss differs at {len(diff_l)}, grad_norm differs at {len(diff_g)}")
        summary["bitwise"] = {"steps": len(common), "loss_diff_steps": diff_l[:20], "grad_norm_diff_steps": diff_g[:20]}
        if diff_l:
            s = diff_l[0]
            print(f"  first difference at step {s}: {x['loss'][s]!r} vs {y['loss'][s]!r}")
    names = list(runs)
    sm = {n: smooth(runs[n]["loss"], a.smooth) for n in names}
    print(f"\nloss (raw | {a.smooth}-step moving average)")
    print(f"{'step':>6s}" + "".join(f"{n:>26s}" for n in names))
    for s in a.steps:
        row = f"{s:6d}"
        for n in names:
            v, m = runs[n]["loss"].get(s), sm[n].get(s)
            row += f"{'-' if v is None else f'{v:.4f}':>12s} | {'-' if m is None else f'{m:.4f}':>11s}"
        print(row)
    base = names[0]
    for n in names[1:]:
        common = sorted(set(sm[base]) & set(sm[n]))
        if not common:
            continue
        d = np.array([sm[n][s] - sm[base][s] for s in common])
        rel = d / np.array([sm[base][s] for s in common])
        summary["runs"][n] = {"vs": base, "steps": [common[0], common[-1]], "mean_abs_diff": float(np.abs(d).mean()),
                              "mean_rel_diff": float(np.abs(rel).mean()), "final_rel_diff": float(rel[-1])}
        print(f"\n{n} vs {base} (smoothed, steps {common[0]}-{common[-1]}): mean |diff| {np.abs(d).mean():.4f}, "
              f"mean rel {np.abs(rel).mean():.2%}, at last common step {rel[-1]:+.2%}")
    if a.plot:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(8, 4.5))
        for n in names:
            xs = [x for x in sorted(sm[n]) if a.xmax is None or x <= a.xmax]
            ax.plot(xs, [sm[n][s] for s in xs], label=n, linewidth=1.5)
        ax.set_xlabel("step")
        ax.set_ylabel(f"flow-matching loss ({a.smooth}-step avg)")
        ax.set_yscale("log")
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(a.plot, dpi=120)
        print(f"\nplot saved to {a.plot}")
    if a.json:
        json.dump(summary, open(a.json, "w"), indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
