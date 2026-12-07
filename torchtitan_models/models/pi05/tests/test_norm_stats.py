"""``data/norm_stats.RunningStats`` vs openpi's ``shared/normalize.RunningStats`` (reference venv).

Batches with a growing range exercise the histogram re-binning.

    PYTHONPATH=<repo> python -m pytest torchtitan_models/models/pi05/tests/test_norm_stats.py -m slow -s
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile

import numpy as np
import pytest

from torchtitan_models.models.pi05.tests.conftest import PATHS

pytestmark = pytest.mark.slow


def test_running_stats_match_openpi(ref_python):
    from torchtitan_models.models.pi05.data.norm_stats import RunningStats

    rng = np.random.default_rng(0)
    batches = [rng.normal(size=(256, 10, 7)).astype(np.float32) * (1 + 0.3 * i) + 0.1 * i for i in range(12)]
    ours = RunningStats()
    for b in batches:
        ours.update(b)
    mine = ours.get_statistics()
    with tempfile.TemporaryDirectory() as d:
        np.save(os.path.join(d, "b.npy"), np.stack(batches))
        code = ("import json, sys, numpy as np\nfrom openpi.shared.normalize import RunningStats\n"
                "b = np.load(sys.argv[1]); s = RunningStats()\n[s.update(x) for x in b]\n"
                "r = s.get_statistics(); print(json.dumps({k: np.asarray(getattr(r, k)).tolist() for k in ('mean','std','q01','q99')}))")
        env = dict(os.environ, JAX_PLATFORMS="cpu", OPENPI_DATA_HOME=PATHS["ref_cache"])
        env.pop("PYTHONPATH", None)
        out = subprocess.run([ref_python, "-c", code, os.path.join(d, "b.npy")], check=True, capture_output=True,
                             text=True, env=env, cwd=d).stdout.strip().splitlines()[-1]
    ref = json.loads(out)
    for k in ("mean", "std", "q01", "q99"):
        np.testing.assert_allclose(mine[k], ref[k], rtol=1e-6, atol=1e-7, err_msg=k)
    print("\nRunningStats: mean / std / q01 / q99 equal to openpi's")
