"""Qwen3.5 model package: torchtitan's Qwen35Model with Neuron / CPU seams (see flavors.py)."""

from torchtitan_models._compat import ensure_torchtitan_importable

ensure_torchtitan_importable()

from torchtitan_models.models.qwen3_5.model.flavors import build_model_config, FLAVORS  # noqa: E402

__all__ = ["FLAVORS", "build_model_config"]
