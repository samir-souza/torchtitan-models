"""Shared pytest fixtures for Qwen3.5. Asset-dependent tests skip when the assets are not present.

    PYTHONPATH=<repo> TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m pytest torchtitan_models/models/qwen3_5/tests -m "not slow and not neuron"
    PYTHONPATH=<repo> TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m pytest torchtitan_models/models/qwen3_5/tests -m slow -s   # parity vs HF

The ``slow`` parity tests need the checkpoint and the reference venv (``tests/reference/setup_reference_env.sh``).
"""

from __future__ import annotations

import os

import pytest

from torchtitan_models.paths import ASSETS, OUTPUTS

PATHS = {
    "ckpt": os.environ.get("QWEN35_CKPT", os.path.join(ASSETS, "hf", "Qwen3.5-35B-A3B-Base")),
    "ref_python": os.environ.get("QWEN35_REF_PYTHON", os.path.join(ASSETS, "ref", "venv-qwen35", "bin", "python")),
    "fixtures": os.environ.get("QWEN35_FIXTURES", os.path.join(OUTPUTS, "fixtures", "qwen3_5")),
}


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: CPU numerics against Hugging Face transformers (minutes)")
    config.addinivalue_line("markers", "neuron: needs an AWS Neuron device")


def _need(key: str) -> str:
    if not os.path.exists(PATHS[key]):
        pytest.skip(f"asset not found: {PATHS[key]}")
    return PATHS[key]


@pytest.fixture(scope="session")
def ckpt_dir() -> str:
    return _need("ckpt")


@pytest.fixture(scope="session")
def ref_python() -> str:
    return _need("ref_python")


@pytest.fixture(scope="session")
def fixtures_dir() -> str:
    os.makedirs(PATHS["fixtures"], exist_ok=True)
    return PATHS["fixtures"]
