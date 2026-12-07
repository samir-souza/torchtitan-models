"""Copy a torchtitan run's TensorBoard scalars into Trackio (e.g. history from before Trackio was on).

    TRACKIO_DIR=<repo>/outputs/trackio python -m torchtitan_models.tools.tb_to_trackio outputs/<run> \
        [--project gr00t-n1.7] [--name <run>] [--max-step N]

Reads every ``<run>/tb/<timestamp>`` event dir in time order. When a job restarted from a
checkpoint and re-logged steps, the later attempt wins (that is the history that continued).
Steps above ``--max-step`` are dropped (e.g. an attempt that was stopped and resumed from earlier).
"""

from __future__ import annotations

import argparse
import glob
import os
from collections import defaultdict

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("--project", default="gr00t-n1.7")
    p.add_argument("--name", default=None)
    p.add_argument("--max-step", type=int, default=None)
    a = p.parse_args()
    steps: dict[int, dict[str, float]] = defaultdict(dict)
    for d in sorted(glob.glob(os.path.join(a.run, "tb", "*"))):
        acc = EventAccumulator(d, size_guidance={"scalars": 0})
        acc.Reload()
        for tag in acc.Tags()["scalars"]:
            for ev in acc.Scalars(tag):
                if a.max_step is None or ev.step <= a.max_step:
                    steps[ev.step][tag] = ev.value  # later attempts overwrite
    import trackio

    name = a.name or os.path.basename(os.path.normpath(a.run))
    trackio.init(project=a.project, name=name, resume="allow")
    for s in sorted(steps):
        trackio.log(steps[s], step=s)
    trackio.finish()
    print(f"logged {len(steps)} steps ({min(steps)}..{max(steps)}) of {name} to Trackio project {a.project}")


if __name__ == "__main__":
    main()
