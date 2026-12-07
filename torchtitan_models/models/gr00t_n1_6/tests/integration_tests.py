"""GR00T N1.6 integration tests: real torchrun training jobs on small configs (one rank per device).

Uses the N1.7 runner (``gr00t_n1_7/tests/integration_tests.py``) with the N1.6 test list.

    PYTHONPATH=<repo> python -m torchtitan_models.models.gr00t_n1_6.tests.integration_tests <empty_output_dir> [--test_name NAME]
"""

from __future__ import annotations

import argparse
import os
import sys

from torchtitan_models.models.gr00t_n1_7.tests.integration_tests import IntegrationTestDefinition, run_tests


def check_hf_export(out_dir: str, step: int = 4, layers: int = 2) -> str | None:
    """Exported HF checkpoint: index consistent with the stored tensors (incl. ``mask_token``) and
    loads back through the adapter with nothing missing."""
    import json

    from safetensors import safe_open

    from torchtitan_models.models.gr00t_n1_6.model import build_model_config, load_pretrained

    d = os.path.join(out_dir, "checkpoint", f"step-{step}")
    idx = json.load(open(os.path.join(d, "model.safetensors.index.json")))["weight_map"]
    stored = set()
    for f in sorted(set(idx.values())):
        with safe_open(os.path.join(d, f), "pt") as h:
            stored |= set(h.keys())
    if set(idx) != stored:
        return f"index/tensor mismatch: {len(set(idx) - stored)} indexed but missing, {len(stored - set(idx))} unindexed"
    if "action_head.mask_token" not in stored:
        return "mask_token not exported"
    model = build_model_config("gr00t-n1.6-3b", layers=layers).build()
    missing = load_pretrained(model, d, strict=False)
    return f"missing after reload: {missing[:5]}" if missing else None


def build_test_list() -> list[IntegrationTestDefinition]:
    small = {"MODULE": "torchtitan_models.models.gr00t_n1_6.tests.recipes", "GR00T_STEPS": "6", "GR00T_LOG_FREQ": "1"}
    return [
        IntegrationTestDefinition(
            test_name="debugmodel_eager", test_descr="tiny model, 1 rank, eager", config="gr00t_n1_6_debugmodel",
            env={**small, "GR00T_COMPILE_MODE": "none"}, expect_steps=6),
        IntegrationTestDefinition(
            test_name="debugmodel_fsdp2", test_descr="tiny model, FSDP over 2 ranks", config="gr00t_n1_6_debugmodel",
            ngpu=2, env={**small, "GR00T_COMPILE_MODE": "none"}, expect_steps=6),
        IntegrationTestDefinition(
            test_name="debugmodel_compile_head_blocks",
            test_descr="tiny model, frozen backbone prefix graph + trainable LLM layers + head blocks compiled",
            config="gr00t_n1_6_debugmodel", ngpu=2, env={**small, "GR00T_COMPILE_MODE": "head_blocks"}, expect_steps=6),
        IntegrationTestDefinition(
            test_name="pretrained_hf_load_and_export",
            test_descr="2-layer model: HF load (no mask_token in the base ckpt), FSDP x2, final HF checkpoint",
            config="gr00t_n1_6_2layer_pretrained", ngpu=2,
            env={**small, "GR00T_STEPS": "4", "GR00T_SAVE_EVERY": "100"}, expect_steps=4,
            expect_files=("checkpoint/step-4/model.safetensors.index.json",), check=check_hf_export),
        IntegrationTestDefinition(
            test_name="dcp_save_and_resume",
            test_descr="2-layer model: DCP checkpoints every 3 steps, then resume 6 -> 9",
            config="gr00t_n1_6_2layer_pretrained", ngpu=2,
            env={**small, "GR00T_SAVE_EVERY": "3", "GR00T_LAST_SAVE_MODEL_ONLY": "0"}, expect_steps=6,
            expect_files=("checkpoint/step-3/.metadata", "checkpoint/step-6/.metadata"),
            then=IntegrationTestDefinition(
                test_name="dcp_resume", test_descr="resume to step 9", config="gr00t_n1_6_2layer_pretrained", ngpu=2,
                env={**small, "GR00T_SAVE_EVERY": "3", "GR00T_LAST_SAVE_MODEL_ONLY": "0", "GR00T_STEPS": "9"},
                expect_steps=9, expect_files=("checkpoint/step-9/.metadata",), expect_resume_from=6)),
    ]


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
