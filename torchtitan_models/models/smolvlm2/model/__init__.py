"""SmolVLM2 torchtitan model package."""

from torchtitan_models._compat import ensure_torchtitan_importable

ensure_torchtitan_importable()

from torchtitan_models.models.smolvlm2.model.flavors import build_model_config, MODEL_FLAVORS  # noqa: E402
from torchtitan_models.models.smolvlm2.model.model import SmolVLM2Model  # noqa: E402
from torchtitan_models.models.smolvlm2.model.state_dict_adapter import (  # noqa: E402
    load_pretrained,
    SmolVLM2StateDictAdapter,
)

__all__ = ["MODEL_FLAVORS", "SmolVLM2Model", "SmolVLM2StateDictAdapter", "build_model_config", "load_pretrained"]
