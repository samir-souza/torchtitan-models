"""Load the *original* Isaac-GR00T n1d6 action head in the training venv (it needs only diffusers).

The Eagle backbone and the data processor need transformers 4.51 and run in the reference venv
instead (``tests/reference/make_fixtures.py``). The ``gr00t`` package is not imported as a package
(its ``__init__`` pulls the training stack); the needed source files are loaded by path under a
private top-level name so they cannot clash with the N1.7 reference (also called ``gr00t``).
"""

from __future__ import annotations

import importlib.util
import os
import sys
import types

PKG = "gr00t_n1d6_ref"


def _stub(name: str, **attrs):
    if name in sys.modules:
        return sys.modules[name]
    mod = types.ModuleType(name)
    mod.__path__ = []
    for k, v in attrs.items():
        setattr(mod, k, v)
    sys.modules[name] = mod
    return mod


def _load(src: str, name: str, rel_path: str, text_subs: tuple[tuple[str, str], ...] = ()):
    path = os.path.join(src, rel_path)
    code = open(path).read()
    for a, b in text_subs:
        code = code.replace(a, b)
    spec = importlib.util.spec_from_loader(name, loader=None, origin=path)
    mod = importlib.util.module_from_spec(spec)
    mod.__file__ = path
    sys.modules[name] = mod
    exec(compile(code, path, "exec"), mod.__dict__)
    return mod


def load_reference_head(src: str):
    """Returns (Gr00tN1d6Config, Gr00tN1d6ActionHead) from the n1d6 checkout at ``src``."""
    key = f"{PKG}.model.gr00t_n1d6.gr00t_n1d6"
    if key in sys.modules:
        return sys.modules[f"{PKG}.configs.model.gr00t_n1d6"].Gr00tN1d6Config, sys.modules[key].Gr00tN1d6ActionHead
    _stub("tree", map_structure=lambda f, x: {k: f(v) for k, v in x.items()})
    for pkg in ("", ".configs", ".model", ".model.modules", ".model.gr00t_n1d6"):
        _stub(PKG + pkg)
    _stub(f"{PKG}.configs.model", register_model_config=lambda *a, **k: None)
    subs = (("from gr00t.", f"from {PKG}."), ("from . import register_model_config",
                                              f"from {PKG}.configs.model import register_model_config"))
    cfg = _load(src, f"{PKG}.configs.model.gr00t_n1d6", "gr00t/configs/model/gr00t_n1d6.py", subs)
    _load(src, f"{PKG}.model.modules.dit", "gr00t/model/modules/dit.py", subs)
    _load(src, f"{PKG}.model.modules.embodiment_conditioned_mlp", "gr00t/model/modules/embodiment_conditioned_mlp.py", subs)
    _load(src, f"{PKG}.model.modules.eagle_backbone", "gr00t/model/modules/eagle_backbone.py", subs)
    # the model file registers its config with transformers' Auto classes at import; skip that
    head = _load(src, key, "gr00t/model/gr00t_n1d6/gr00t_n1d6.py",
                 subs + (('AutoConfig.register("Gr00tN1d6", Gr00tN1d6Config)', ""),
                         ("AutoModel.register(Gr00tN1d6Config, Gr00tN1d6)", "")))
    return cfg.Gr00tN1d6Config, head.Gr00tN1d6ActionHead
