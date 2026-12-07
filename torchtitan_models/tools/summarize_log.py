"""Summarize a torchtitan training log: per-logged-step loss, grad-norm and s/step.

    python -m torchtitan_models.tools.summarize_log outputs/.../train.log [--every 50]
"""

import re
import sys

ANSI = re.compile(r"\x1b\[[0-9;]*m")
PAT = re.compile(r"(\d\d):(\d\d):(\d\d),(\d+) .*step:\s+(\d+)\s+loss:\s+([\d.]+)\s+grad_norm:\s+([\d.]+)")


def main() -> None:
    path = sys.argv[1]
    every = int(sys.argv[sys.argv.index("--every") + 1]) if "--every" in sys.argv else 1
    seen: dict[int, tuple[float, float, float]] = {}
    for line in open(path, errors="ignore"):
        m = PAT.search(ANSI.sub("", line))
        if m:
            h, mi, s, ms, st, lo, gn = m.groups()
            st = int(st)
            if st not in seen:
                seen[st] = (int(h) * 3600 + int(mi) * 60 + int(s) + int(ms) / 1000, float(lo), float(gn))
    steps = sorted(seen)
    prev = None
    for st in steps:
        t, lo, gn = seen[st]
        rate = "" if prev is None else f"{(t - seen[prev][0]) / (st - prev):6.2f} s/step"
        if st % every == 0 or st == steps[-1] or st == steps[0]:
            print(f"step {st:5d}  loss {lo:.5f}  grad_norm {gn:.4f}  {rate}")
        prev = st


if __name__ == "__main__":
    main()
