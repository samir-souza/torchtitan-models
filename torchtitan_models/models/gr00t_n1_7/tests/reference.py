"""Load the *original* GR00T N1.7 / Qwen3-VL reference implementations for parity tests.

Requires an Isaac-GR00T source checkout (env ``GR00T_REF_SRC``, default
``assets/ref/Isaac-GR00T``: ``git clone --depth 1 https://github.com/NVIDIA/Isaac-GR00T``) plus
``transformers`` / ``diffusers`` from requirements.txt.

The ``gr00t`` package itself is not installed: its package ``__init__`` pulls the whole training
stack (and pins its own torch), so only the pure-model source files are loaded by path.
"""

from __future__ import annotations

import importlib.util
import os

from torchtitan_models.paths import REPO_ROOT
import sys
import types

ROOT = REPO_ROOT
REF_SRC = os.environ.get("GR00T_REF_SRC", os.path.join(ROOT, "assets", "ref", "Isaac-GR00T"))


def _load(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(name, os.path.join(REF_SRC, rel_path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _stub(name: str, **attrs):
    if name in sys.modules:
        return sys.modules[name]
    mod = types.ModuleType(name)
    mod.__path__ = []  # mark as package
    for k, v in attrs.items():
        setattr(mod, k, v)
    sys.modules[name] = mod
    return mod


def load_reference_modules():
    """Returns (Gr00tN1d7Config, Gr00tN1d7ActionHead)."""
    if "gr00t.model.gr00t_n1d7.gr00t_n1d7" in sys.modules:
        m = sys.modules["gr00t.model.gr00t_n1d7.gr00t_n1d7"]
        return sys.modules["gr00t.configs.model.gr00t_n1d7"].Gr00tN1d7Config, m.Gr00tN1d7ActionHead
    _stub("tree", map_structure=lambda f, x: {k: f(v) for k, v in x.items()})
    for pkg in ("gr00t", "gr00t.configs", "gr00t.model", "gr00t.model.modules", "gr00t.model.gr00t_n1d7"):
        _stub(pkg)
    _stub("gr00t.configs.model", register_model_config=lambda *a, **k: None)
    cfg_mod = _load("gr00t.configs.model.gr00t_n1d7", "gr00t/configs/model/gr00t_n1d7.py")
    _load("gr00t.model.modules.dit", "gr00t/model/modules/dit.py")
    _load("gr00t.model.modules.embodiment_conditioned_mlp", "gr00t/model/modules/embodiment_conditioned_mlp.py")
    head_mod = _load("gr00t.model.gr00t_n1d7.gr00t_n1d7", "gr00t/model/gr00t_n1d7/gr00t_n1d7.py")
    return cfg_mod.Gr00tN1d7Config, head_mod.Gr00tN1d7ActionHead


def load_reference_processor_class():
    """Returns Isaac-GR00T's ``Gr00tN1d7Processor`` (plus the data types needed to call it)."""
    key = "gr00t.model.gr00t_n1d7.processing_gr00t_n1d7"
    if key not in sys.modules:
        for pkg in ("gr00t", "gr00t.configs", "gr00t.configs.data", "gr00t.data", "gr00t.data.state_action",
                    "gr00t.model", "gr00t.model.gr00t_n1d7"):
            _stub(pkg)
        _load("gr00t.data.embodiment_tags", "gr00t/data/embodiment_tags.py")
        _load("gr00t.data.types", "gr00t/data/types.py")
        _load("gr00t.configs.data.embodiment_configs", "gr00t/configs/data/embodiment_configs.py")
        _load("gr00t.data.utils", "gr00t/data/utils.py")
        _load("gr00t.data.state_action.pose", "gr00t/data/state_action/pose.py")
        _load("gr00t.data.state_action.action_chunking", "gr00t/data/state_action/action_chunking.py")
        _load("gr00t.data.state_action.state_action_processor", "gr00t/data/state_action/state_action_processor.py")
        _load("gr00t.data.interfaces", "gr00t/data/interfaces.py")
        _load("gr00t.model.gr00t_n1d7.image_augmentations", "gr00t/model/gr00t_n1d7/image_augmentations.py")
        _load(key, "gr00t/model/gr00t_n1d7/processing_gr00t_n1d7.py")
    return sys.modules[key].Gr00tN1d7Processor, sys.modules["gr00t.data.types"], sys.modules["gr00t.data.embodiment_tags"]
