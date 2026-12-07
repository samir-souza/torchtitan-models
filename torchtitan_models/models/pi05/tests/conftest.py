"""Shared pytest fixtures for π0.5. Asset-dependent tests skip when the assets are not present.

    PYTHONPATH=<repo> python -m pytest torchtitan_models/models/pi05/tests -m "not slow and not neuron"   # CPU unit tests
    PYTHONPATH=<repo> python -m pytest torchtitan_models/models/pi05/tests -m slow                         # parity vs openpi

The ``slow`` parity tests need the reference venv (``tests/reference/setup_reference_env.sh``).
"""

from __future__ import annotations

import os

import pytest

from torchtitan_models.paths import ASSETS, OUTPUTS

PATHS = {
    "ckpt": os.environ.get("PI05_CKPT", os.path.join(ASSETS, "hf", "pi05_libero")),
    "base_ckpt": os.environ.get("PI05_BASE_CKPT", os.path.join(ASSETS, "hf", "pi05_base")),
    "norm_stats": os.environ.get("PI05_OPENPI_NORM_STATS", os.path.join(
        ASSETS, "hf", "pi05_libero_openpi_assets", "assets", "physical-intelligence", "libero", "norm_stats.json")),
    "tokenizer": os.environ.get("PI05_TOKENIZER", os.path.join(ASSETS, "hf", "paligemma_tokenizer", "paligemma_tokenizer.model")),
    "data": os.environ.get("PI05_DATA", os.path.join(ASSETS, "data", "libero_10_no_noops_1.0.0_lerobot")),
    "ref_python": os.environ.get("PI05_REF_PYTHON", os.path.join(ASSETS, "ref", "venv-openpi", "bin", "python")),
    "ref_cache": os.environ.get("OPENPI_DATA_HOME", os.path.join(ASSETS, "ref", "openpi_cache")),
    "fixtures": os.environ.get("PI05_FIXTURES", os.path.join(OUTPUTS, "fixtures", "pi05")),
}


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: CPU numerics against the openpi reference (minutes)")
    config.addinivalue_line("markers", "neuron: needs an AWS Neuron device")


def _need(key: str) -> str:
    if not os.path.exists(PATHS[key]):
        pytest.skip(f"asset not found: {PATHS[key]}")
    return PATHS[key]


@pytest.fixture(scope="session")
def ckpt_dir() -> str:
    return _need("ckpt")


@pytest.fixture(scope="session")
def tokenizer_path() -> str:
    return _need("tokenizer")


@pytest.fixture(scope="session")
def norm_stats_path() -> str:
    return _need("norm_stats")


@pytest.fixture(scope="session")
def data_dir() -> str:
    return _need("data")


@pytest.fixture(scope="session")
def ref_python() -> str:
    return _need("ref_python")
