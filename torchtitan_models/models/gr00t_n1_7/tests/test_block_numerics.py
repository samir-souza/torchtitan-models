"""Per-block numerics (CPU vs Neuron eager vs Neuron compiled, forward + backward); see block_battery.py.

    pytest -m neuron torchtitan_models/models/gr00t_n1_7/tests/test_block_numerics.py            # all blocks, one core
    pytest -m neuron torchtitan_models/models/gr00t_n1_7/tests/test_block_numerics.py -k dit     # a subset

The whole battery in parallel with a consolidated report: ``python -m torchtitan_models.models.gr00t_n1_7.tests.block_battery all``.
"""

from __future__ import annotations

import os

import pytest

from torchtitan_models.models.gr00t_n1_7.tests import block_battery as bb

OUT = os.environ.get("GR00T_BLOCK_BATTERY_DIR", os.path.join(bb.ROOT, "outputs", "block_battery"))


@pytest.fixture(scope="module")
def captures(ckpt_dir, tokenizer_dir, data_dir):
    import torch

    path = os.path.join(OUT, "captures.pt")
    if not os.path.exists(path):
        bb.capture(OUT, batch_size=4)
    return torch.load(path, weights_only=False)


@pytest.fixture(scope="module")
def model(captures):
    return bb.load_model()


@pytest.mark.neuron
@pytest.mark.parametrize("name", [n for n, _, _ in bb.BLOCKS])
def test_block_matches_cpu(name, model, captures):
    res = bb.run_block(name, model, captures)
    bad = {c: v for c, v in res.items() if v.get("verdict") == "FAIL"}
    assert not bad, f"{name}: {bad}"


@pytest.mark.neuron
@pytest.mark.parametrize("compiled", [False, True], ids=["eager", "compiled"])
def test_dropout_statistics(compiled):
    r = bb.dropout_check("neuron", compiled)
    assert r["verdict"] == "PASS", r
