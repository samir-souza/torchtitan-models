"""Shared pytest fixtures for SmolVLM2. Asset-dependent tests skip when the assets are not present.

    PYTHONPATH=<repo> python -m pytest torchtitan_models/models/smolvlm2/tests -m "not slow"   # CPU unit tests
    PYTHONPATH=<repo> python -m pytest torchtitan_models/models/smolvlm2/tests -m slow         # parity vs transformers
"""

from __future__ import annotations

import os

import pytest

from torchtitan_models.paths import ASSETS

PATHS = {
    "ckpt": os.environ.get("SMOLVLM2_CKPT", os.path.join(ASSETS, "hf", "SmolVLM2-256M-Video-Instruct")),
    "data": os.environ.get("SMOLVLM2_DATA", os.path.join(ASSETS, "data", "the_cauldron")),
}


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: CPU numerics against Hugging Face transformers (minutes)")


def _need(key: str) -> str:
    if not os.path.exists(PATHS[key]):
        pytest.skip(f"asset not found: {PATHS[key]}")
    return PATHS[key]


@pytest.fixture(scope="session")
def ckpt_dir() -> str:
    return _need("ckpt")


@pytest.fixture(scope="session")
def data_dir() -> str:
    return _need("data")


@pytest.fixture(scope="session")
def processor(ckpt_dir):
    from torchtitan_models.models.smolvlm2.data.processor import ProcessorConfig, SmolVLM2SampleProcessor

    return SmolVLM2SampleProcessor(ProcessorConfig(), ckpt_dir)
