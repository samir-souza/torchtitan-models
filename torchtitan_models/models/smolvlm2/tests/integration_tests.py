"""SmolVLM2 integration tests: real torchrun training jobs on small configs (N1.7 runner, SmolVLM2 test list).

    PYTHONPATH=<repo> python -m torchtitan_models.models.smolvlm2.tests.integration_tests <empty_output_dir> [--test_name NAME]
"""

from __future__ import annotations

import argparse
import os
import sys

from torchtitan_models.models.gr00t_n1_7.tests.integration_tests import IntegrationTestDefinition, run_tests


def check_hf_export(out_dir: str, step: int = 4, layers: int = 2) -> str | None:
    """The final HF export loads back through the adapter with nothing missing."""
    from torchtitan_models.models.smolvlm2.model import build_model_config, load_pretrained

    d = os.path.join(out_dir, "checkpoint", f"step-{step}")
    missing = load_pretrained(build_model_config("256m", layers=layers).build(), d, strict=False)
    return f"missing after reload: {missing[:5]}" if missing else None


def build_test_list() -> list[IntegrationTestDefinition]:
    small = {"MODULE": "torchtitan_models.models.smolvlm2.tests.recipes", "SMOLVLM2_STEPS": "6", "SMOLVLM2_LOG_FREQ": "1"}
    return [
        IntegrationTestDefinition(test_name="debugmodel_eager", test_descr="tiny model, 1 rank, eager, validation",
                                  config="smolvlm2_debugmodel", env={**small, "SMOLVLM2_COMPILE_MODE": "none"},
                                  expect_steps=6),
        IntegrationTestDefinition(test_name="debugmodel_fsdp2_compile", test_descr="tiny model, FSDP x2, blocks compiled",
                                  config="smolvlm2_debugmodel", ngpu=2, env={**small, "SMOLVLM2_COMPILE_MODE": "blocks"},
                                  expect_steps=6),
        IntegrationTestDefinition(
            test_name="pretrained_hf_load_and_export", test_descr="2-layer model: HF load, FSDP x2, HF export",
            config="smolvlm2_2layer_pretrained", ngpu=2, env={**small, "SMOLVLM2_STEPS": "4"}, expect_steps=4,
            check=check_hf_export),
        IntegrationTestDefinition(
            test_name="dcp_save_and_resume", test_descr="2-layer model: DCP (model + optimizer) every 3 steps, resume 6 -> 9",
            config="smolvlm2_2layer_pretrained", ngpu=2,
            env={**small, "SMOLVLM2_SAVE_EVERY": "3", "SMOLVLM2_LAST_SAVE_MODEL_ONLY": "0"}, expect_steps=6,
            expect_files=("checkpoint/step-3/.metadata", "checkpoint/step-6/.metadata"),
            then=IntegrationTestDefinition(
                test_name="dcp_resume", test_descr="resume to step 9", config="smolvlm2_2layer_pretrained", ngpu=2,
                env={**small, "SMOLVLM2_SAVE_EVERY": "3", "SMOLVLM2_LAST_SAVE_MODEL_ONLY": "0", "SMOLVLM2_STEPS": "9"},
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
