"""Integration tests: real torchrun training jobs on small configs (one rank per device).

Mirrors torchtitan's ``tests/integration_tests`` (``IntegrationTestDefinition`` + ``run_tests``),
which is not shipped in the torchtitan wheel.

    PYTHONPATH=<repo> python -m torchtitan_models.models.gr00t_n1_7.tests.integration_tests <empty_output_dir> [--test_name NAME] [--ngpu 8]

Each test runs ``scripts/train.sh`` with the given env and checks: exit code 0, finite loss on
every logged step, and the expected artifacts (checkpoints / HF export / resumed step).
"""

from __future__ import annotations

import argparse
import math
import os

from torchtitan_models.paths import REPO_ROOT
import re
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field

HERE = os.path.dirname(os.path.abspath(__file__))
TRAIN_SH = os.path.join(REPO_ROOT, "torchtitan_models", "scripts", "train.sh")
ANSI = re.compile(r"\x1b\[[0-9;]*m")
STEP = re.compile(r"step:\s+(\d+)\s+loss:\s+([-\w.]+)")


@dataclass
class IntegrationTestDefinition:
    test_name: str
    test_descr: str
    config: str
    ngpu: int = 1
    env: dict[str, str] = field(default_factory=dict)
    expect_steps: int | None = None
    expect_files: tuple[str, ...] = ()
    """Paths relative to the run's output dir that must exist afterwards."""
    then: "IntegrationTestDefinition | None" = None
    """Follow-up run in the same output dir (e.g. resume)."""
    expect_resume_from: int | None = None
    check: "Callable[[str], str | None] | None" = None
    """Extra check on the output dir; returns an error message or None."""


def check_hf_export(out_dir: str, step: int = 4, layers: int = 2) -> str | None:
    """Exported HF checkpoint: index consistent with stored tensors, and loads back through the adapter."""
    import json

    from safetensors import safe_open

    from torchtitan_models.models.gr00t_n1_7.model import build_model_config, load_pretrained

    d = os.path.join(out_dir, "checkpoint", f"step-{step}")
    idx = json.load(open(os.path.join(d, "model.safetensors.index.json")))["weight_map"]
    stored = set()
    for f in sorted(set(idx.values())):
        with safe_open(os.path.join(d, f), "pt") as h:
            stored |= set(h.keys())
    if set(idx) != stored:
        return f"index/tensor mismatch: {len(set(idx) - stored)} indexed but missing, {len(stored - set(idx))} unindexed"
    model = build_model_config("gr00t-n1.7-3b", layers=layers).build()
    missing = load_pretrained(model, d, strict=False)
    return f"missing after reload: {missing[:5]}" if missing else None


def build_test_list() -> list[IntegrationTestDefinition]:
    small = {"MODULE": "torchtitan_models.models.gr00t_n1_7.tests.recipes", "GR00T_STEPS": "6", "GR00T_LOG_FREQ": "1"}
    return [
        IntegrationTestDefinition(
            test_name="debugmodel_eager", test_descr="tiny model, 1 rank, eager", config="gr00t_n1_7_debugmodel",
            env={**small, "GR00T_COMPILE_MODE": "none"}, expect_steps=6),
        IntegrationTestDefinition(
            test_name="debugmodel_fsdp2", test_descr="tiny model, FSDP over 2 ranks", config="gr00t_n1_7_debugmodel",
            ngpu=2, env={**small, "GR00T_COMPILE_MODE": "none"}, expect_steps=6),
        IntegrationTestDefinition(
            test_name="debugmodel_compile_regions", test_descr="tiny model, backbone+head compiled",
            config="gr00t_n1_7_debugmodel", env={**small, "GR00T_COMPILE_MODE": "regions"}, expect_steps=6),
        IntegrationTestDefinition(
            test_name="debugmodel_compile_head_blocks", test_descr="tiny model, backbone graph + each head block compiled, aligned lengths",
            config="gr00t_n1_7_debugmodel", ngpu=2, env={**small, "GR00T_COMPILE_MODE": "head_blocks"}, expect_steps=6),
        IntegrationTestDefinition(
            test_name="pretrained_hf_load_and_export",
            test_descr="2-layer model: HF load through the adapter, FSDP x2, final checkpoint in HF format",
            config="gr00t_n1_7_2layer_pretrained", ngpu=2,
            env={**small, "GR00T_STEPS": "4", "GR00T_SAVE_EVERY": "100"}, expect_steps=4,
            expect_files=("checkpoint/step-4/model.safetensors.index.json",), check=check_hf_export),
        IntegrationTestDefinition(
            test_name="dcp_save_and_resume",
            test_descr="2-layer model: DCP checkpoints every 3 steps, then resume 6 -> 9",
            config="gr00t_n1_7_2layer_pretrained", ngpu=2,
            env={**small, "GR00T_SAVE_EVERY": "3", "GR00T_LAST_SAVE_MODEL_ONLY": "0"}, expect_steps=6,
            expect_files=("checkpoint/step-3/.metadata", "checkpoint/step-6/.metadata"),
            then=IntegrationTestDefinition(
                test_name="dcp_resume", test_descr="resume to step 9", config="gr00t_n1_7_2layer_pretrained", ngpu=2,
                env={**small, "GR00T_SAVE_EVERY": "3", "GR00T_LAST_SAVE_MODEL_ONLY": "0", "GR00T_STEPS": "9"},
                expect_steps=9, expect_files=("checkpoint/step-9/.metadata",), expect_resume_from=6)),
    ]


def _run(t: IntegrationTestDefinition, out_dir: str) -> tuple[bool, str]:
    env = {**os.environ, **t.env, "NPROC": str(t.ngpu), "CONFIG": t.config, "OUTPUT_DIR": out_dir}
    log_path = os.path.join(out_dir, f"{t.test_name}.log")
    os.makedirs(out_dir, exist_ok=True)
    start = time.time()
    with open(log_path, "w") as log:
        rc = subprocess.run(["bash", TRAIN_SH], env=env, stdout=log, stderr=subprocess.STDOUT).returncode
    text = ANSI.sub("", open(log_path, errors="ignore").read())
    steps = {int(s): float(v) if v.replace(".", "", 1).isdigit() else float("nan") for s, v in STEP.findall(text)}
    problems = []
    if rc != 0:
        problems.append(f"exit code {rc}")
    if not steps or any(not math.isfinite(v) for v in steps.values()):
        problems.append(f"non-finite or missing losses: {steps}")
    if t.expect_steps is not None and max(steps, default=0) != t.expect_steps:
        problems.append(f"last step {max(steps, default=0)} != {t.expect_steps}")
    for f in t.expect_files:
        if not os.path.exists(os.path.join(out_dir, f)):
            problems.append(f"missing {f}")
    if t.check is not None and not problems:
        try:
            err = t.check(out_dir)
        except Exception as e:  # noqa: BLE001
            err = f"{type(e).__name__}: {e}"
        if err:
            problems.append(err)
    if t.expect_resume_from is not None and min(steps, default=0) != t.expect_resume_from + 1:
        problems.append(f"did not resume from step {t.expect_resume_from} (first step {min(steps, default=0)})")
    msg = f"{t.test_name}: {'PASS' if not problems else 'FAIL ' + '; '.join(problems)} ({time.time() - start:.0f}s, log {log_path})"
    ok = not problems
    if ok and t.then is not None:
        ok2, msg2 = _run(t.then, out_dir)
        return ok2, msg + "\n  " + msg2
    return ok, msg


def run_tests(args, test_list: list[IntegrationTestDefinition]) -> int:
    failures = 0
    for t in test_list:
        if args.test_name != "all" and t.test_name != args.test_name:
            continue
        if t.ngpu > args.ngpu:
            print(f"{t.test_name}: SKIP (needs {t.ngpu} devices)")
            continue
        ok, msg = _run(t, os.path.join(args.output_dir, t.test_name))
        print(msg, flush=True)
        failures += not ok
    return failures


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("output_dir")
    p.add_argument("--test_name", default="all")
    p.add_argument("--ngpu", default=8, type=int)
    args = p.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    if os.listdir(args.output_dir):
        raise RuntimeError("Please provide an empty output directory.")
    return 1 if run_tests(args, build_test_list()) else 0


if __name__ == "__main__":
    sys.exit(main())
