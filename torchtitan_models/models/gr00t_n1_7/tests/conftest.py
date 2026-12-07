"""Shared pytest fixtures. Asset-dependent tests skip when the assets are not present.

    PYTHONPATH=<repo> python -m pytest torchtitan_models/models/gr00t_n1_7/tests -m "not slow and not neuron"   # fast CPU unit tests
    PYTHONPATH=<repo> python -m pytest torchtitan_models/models/gr00t_n1_7/tests -m slow                         # numerics vs HF (CPU, ~3 min)
    PYTHONPATH=<repo> python -m pytest torchtitan_models/models/gr00t_n1_7/tests -m neuron                       # device accuracy (Trainium)
"""

from __future__ import annotations

import os

from torchtitan_models.paths import REPO_ROOT

import pytest

ROOT = REPO_ROOT
ASSETS = os.environ.get("GR00T_ASSETS", os.path.join(ROOT, "assets"))
PATHS = {
    "ckpt": os.environ.get("GR00T_CKPT", os.path.join(ASSETS, "hf", "GR00T-N1.7-3B")),
    "tokenizer": os.environ.get("GR00T_TOKENIZER", os.path.join(ASSETS, "hf", "Qwen3-VL-2B-Instruct")),
    "data": os.environ.get("GR00T_DATA", os.path.join(ASSETS, "data", "libero_10_no_noops_1.0.0_lerobot")),
    "ref_src": os.environ.get("GR00T_REF_SRC", os.path.join(ASSETS, "ref", "Isaac-GR00T")),
}


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: CPU numerics against the HF / Isaac-GR00T reference (minutes)")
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
    return _need("tokenizer", "tokenizer.json")


@pytest.fixture(scope="session")
def data_dir() -> str:
    return _need("data", "meta/gr00t_statistics.json")


@pytest.fixture(scope="session")
def ref_src() -> str:
    return _need("ref_src", "gr00t/model/gr00t_n1d7/gr00t_n1d7.py")
