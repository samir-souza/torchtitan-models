"""Import-time compatibility for torchtitan 0.4.0 on torch 2.14.

torchtitan 0.4.0 targets the PyTorch 2.15 RC. With torch 2.14 its import chain
(``torchtitan.components.data`` -> ... -> ``models/common/dist_moe/runtime.py``) does
``from torch.distributed.pipelining import analyze_pipeline_activation_liveness,
PipelineStageInfo``. Those names only exist in torch >= 2.15 and are used solely by
the distributed-MoE + pipeline-parallel runtime, which GR00T never executes.

``ensure_torchtitan_importable()`` defines *placeholders* for exactly those missing
names (nothing is defined if torch already has them, no existing behaviour changes,
no file is modified). Calling the placeholder raises, so an accidental use is loud.
"""

from __future__ import annotations

_MISSING_PIPELINING_NAMES = ("analyze_pipeline_activation_liveness", "PipelineStageInfo")


def _placeholder(name: str):
    def fn(*args, **kwargs):
        raise NotImplementedError(
            f"torch.distributed.pipelining.{name} requires torch>=2.15 (placeholder installed by gr00t_n1_7)"
        )

    fn.__name__ = name
    return fn


def ensure_torchtitan_importable() -> list[str]:
    import torch.distributed.pipelining as pipelining

    added = []
    for name in _MISSING_PIPELINING_NAMES:
        if not hasattr(pipelining, name):
            if name == "PipelineStageInfo":
                placeholder = type(name, (), {"__doc__": "placeholder (torch<2.15)"})
            else:
                placeholder = _placeholder(name)
            setattr(pipelining, name, placeholder)
            added.append(name)
    return added
