"""Repository paths shared by models, datasets and tools."""

from __future__ import annotations

import os

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
"""Folder that contains ``torchtitan_models/`` (also holds ``assets/``, ``outputs/``, ``venv/``)."""

ASSETS = os.environ.get("TORCHTITAN_MODELS_ASSETS", os.path.join(REPO_ROOT, "assets"))
OUTPUTS = os.path.join(REPO_ROOT, "outputs")
