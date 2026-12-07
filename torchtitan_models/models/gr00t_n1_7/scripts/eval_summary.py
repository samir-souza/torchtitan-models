"""Summarize LIBERO closed-loop evaluation JSONs (``eval/libero_client.py --out``).

    python -m torchtitan_models.models.gr00t_n1_7.scripts.eval_summary outputs/eval/run_seed*.json [--out combined.json]

Prints one row per evaluation (success rate + per-task rates) and the mean / std / min / max over
all files. Simulator success varies by several points between evaluation seeds of the *same*
checkpoint (e.g. 91.5% vs 95.5%), so compare checkpoints and runs on >= 3 seeds.
"""

from __future__ import annotations

import argparse
import json
import math
import os


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("files", nargs="+")
    p.add_argument("--out", default=None, help="write a combined JSON (per-seed + aggregate)")
    a = p.parse_args()
    rows = []
    for f in a.files:
        d = json.load(open(f))
        tasks = [d["per_task"][k]["rate"] for k in sorted(d["per_task"], key=int)]
        rows.append({"file": os.path.basename(f), "seed": d.get("protocol", {}).get("seed"), "episodes": d["episodes"],
                     "successes": d["successes"], "success_rate": d["success_rate"], "per_task": tasks})
    n = len(rows)
    rates = [r["success_rate"] for r in rows]
    mean = sum(rates) / n
    std = math.sqrt(sum((x - mean) ** 2 for x in rates) / (n - 1)) if n > 1 else 0.0
    ntask = max(len(r["per_task"]) for r in rows)
    task_mean = [sum(r["per_task"][i] for r in rows if i < len(r["per_task"])) / n for i in range(ntask)]
    print("| evaluation | seed | success | " + " | ".join(f"t{i}" for i in range(ntask)) + " |")
    print("|---|---:|---:|" + "---:|" * ntask)
    for r in rows:
        print(f"| {r['file']} | {r['seed']} | {r['successes']}/{r['episodes']} = {r['success_rate'] * 100:.1f}% | "
              + " | ".join(f"{x:.2f}" for x in r["per_task"]) + " |")
    print(f"| **mean of {n}** | | **{mean * 100:.1f}%** (std {std * 100:.1f}, range {min(rates) * 100:.1f}–"
          f"{max(rates) * 100:.1f}) | " + " | ".join(f"{x:.2f}" for x in task_mean) + " |")
    if a.out:
        json.dump({"evaluations": rows, "mean_success_rate": mean, "std_success_rate": std,
                   "min_success_rate": min(rates), "max_success_rate": max(rates), "per_task_mean": task_mean},
                  open(a.out, "w"), indent=2)


if __name__ == "__main__":
    main()
