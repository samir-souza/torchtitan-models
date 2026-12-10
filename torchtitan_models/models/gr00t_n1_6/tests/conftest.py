"""Shared pytest fixtures for GR00T N1.6. Asset-dependent tests skip when the assets are not present.

    PYTHONPATH=<repo> python -m pytest torchtitan_models/models/gr00t_n1_6/tests -m "not slow and not neuron"   # CPU unit tests
    PYTHONPATH=<repo> python -m pytest torchtitan_models/models/gr00t_n1_6/tests -m slow                         # parity vs Isaac-GR00T n1d6
    PYTHONPATH=<repo> python -m pytest torchtitan_models/models/gr00t_n1_6/tests -m neuron                       # Trainium

The ``slow`` parity tests need the reference venv (``tests/reference/setup_reference_env.sh``).
"""

from __future__ import annotations

import os

import pytest

from torchtitan_models.paths import ASSETS, OUTPUTS

PATHS = {
    "ckpt": os.environ.get("GR00T_N16_CKPT", os.path.join(ASSETS, "hf", "GR00T-N1.6-3B")),
    "tokenizer": os.environ.get("GR00T_N16_TOKENIZER", os.path.join(ASSETS, "hf", "Eagle-Block2A-2B-v2")),
    "data": os.environ.get("GR00T_DATA", os.path.join(ASSETS, "data", "libero_10_no_noops_1.0.0_lerobot")),
    "ref_src": os.environ.get("GR00T_N16_REF_SRC", os.path.join(ASSETS, "ref", "Isaac-GR00T-n1d6")),
    "ref_python": os.environ.get("GR00T_N16_REF_PYTHON", os.path.join(ASSETS, "ref", "venv-gr00t-n1d6", "bin", "python")),
    "fixtures": os.environ.get("GR00T_N16_FIXTURES", os.path.join(OUTPUTS, "fixtures", "gr00t_n1_6")),
}


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: CPU numerics against the Isaac-GR00T n1d6 reference (minutes)")
    config.addinivalue_line("markers", "neuron: needs an AWS Neuron device")


def _need(key: str, marker: str) -> str:
    path = PATHS[key]
    if not os.path.exists(os.path.join(path, marker)):
        pytest.skip(f"asset not found: {os.path.join(path, marker)}")
    return path


@pytest.fixture(scope="session")
def ckpt_dir() -> str:
    return _need("ckpt", "model.safetensors.index.json")


@pytest.fixture(scope="session")
def tokenizer_dir() -> str:
    return _need("tokenizer", "vocab.json")


@pytest.fixture(scope="session")
def data_dir() -> str:
    return _need("data", "meta/gr00t_statistics.json")


@pytest.fixture(scope="session")
def ref_src() -> str:
    return _need("ref_src", "gr00t/model/gr00t_n1d6/gr00t_n1d6.py")


@pytest.fixture(scope="session")
def ref_python() -> str:
    if not os.path.exists(PATHS["ref_python"]):
        pytest.skip(f"reference venv not found: {PATHS['ref_python']} (tests/reference/setup_reference_env.sh)")
    return PATHS["ref_python"]
