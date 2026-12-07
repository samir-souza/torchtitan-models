"""Step breakdown of a profiled GR00T training run (``GR00T_PROFILE=...``, see components/profiler.py).

    python -m torchtitan_models.tools.profile_report outputs/<run> [--rank 0] [--top 25]

1. Ingests the rank's Neuron system trace with ``neuron-explorer view --ingest-only
   --ignore-device-profile`` (once; cached under ``<run>/profiling/ne``).
2. For the last profiled step it reports:
   - wall time vs device busy time (``nc_exec_running``, interval-merged, one physical core);
   - how many NEFFs ran, their median length and the gaps between them (eager dispatch cost);
   - device time and host window per training phase: pre-forward, forward regions
     (``<model>::<region>`` record_function labels, e.g. ``gr00t::dit``), backward, optimizer;
   - device time per framework op, joined from NEFF executions through the runtime's
     ``nrta_execute_schedule`` flow ids (FIFO per NEFF).

The per-op device times in ``rank<r>_ops.txt`` (``correlate_device_time``) are queue-to-completion
latencies; under eager async dispatch they overlap and over-count. Use this report for device time.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import shutil
import subprocess

import numpy as np
import pandas as pd


def _merge(iv) -> int:
    tot, cs, ce = 0, None, None
    for s, t in sorted(iv):
        if cs is None or s > ce:
            if cs is not None:
                tot += ce - cs
            cs, ce = s, t
        else:
            ce = max(ce, t)
    return tot + (ce - cs if cs is not None else 0)


def _attr(s: str, key: str, default):
    try:
        return json.loads(s).get(key, default)
    except (TypeError, ValueError):
        return default


def ingest(run: str, rank: int) -> str:
    session = glob.glob(os.path.join(run, "profiling", "traces", "neuron", f"rank{rank}", "i-*", "*"))
    if not session:
        raise SystemExit(f"no Neuron session for rank {rank} under {run}/profiling/traces/neuron")
    data = os.path.join(run, "profiling", "ne")
    name = f"sys_rank{rank}"
    out = os.path.join(data, "profiles", "global", f"{name}@latest")
    if not os.path.exists(os.path.join(out, "SystemProfileEvents.parquet")):
        exe = shutil.which("neuron-explorer") or "/opt/aws/neuron/bin/neuron-explorer"
        subprocess.run([exe, "view", "-d", sorted(session)[-1], "--data-path", os.path.abspath(data),
                        "--display-name", name, "--ingest-only", "--ignore-device-profile", "-f"],
                       check=True, stdout=subprocess.DEVNULL)
    warn = os.path.join(out, "Warning.parquet")
    if os.path.exists(warn):
        for msg in pd.read_parquet(warn).message:
            print("WARNING:", msg[:240])
    return out


def report(tables: str, top: int) -> None:
    e = pd.read_parquet(os.path.join(tables, "SystemProfileEvents.parquet"))
    e["n"] = e.name.str.replace(" [trace.json]", "", regex=False)
    steps = e[e.n.str.startswith("ProfilerStep")].sort_values("start_ts")
    st = steps.iloc[-1]
    w0, w1 = st.start_ts, st.end_ts
    wall = w1 - w0
    f = e[e.trace_event_source == "framework"]

    x = e[e.n == "nc_exec_running"]
    x = x[x.pcore_idx == x.pcore_idx.min()].copy()
    x["mid"] = x.extra_attributes_json.map(lambda s: _attr(s, "model_id", -1))
    sch = e[e.n == "nrta_execute_schedule"].copy()
    sch["mid"] = sch.extra_attributes_json.map(lambda s: _attr(s, "model_id", -1))
    sch["neff"] = sch.extra_attributes_json.map(lambda s: _attr(s, "model_name", "?"))
    x, sch = x.sort_values("start_ts"), sch.sort_values("start_ts")
    x["k"] = x.groupby("mid").cumcount()
    sch["k"] = sch.groupby("mid").cumcount()
    # Dropped events (full ring buffer) lose the oldest records: align each NEFF's queue from the end.
    sch["k"] = sch.k - sch.mid.map(sch.groupby("mid").size()) + sch.mid.map(x.groupby("mid").size()).fillna(0)
    m = x.drop(columns=["flow_id"]).merge(sch[["mid", "k", "flow_id", "neff"]], on=["mid", "k"], how="left")

    flow: dict[str, tuple[str, int, int]] = {}
    ff = f[f.flow_id.map(lambda v: v is not None and not isinstance(v, float) and len(v) > 0)]
    for n, ids, dur, t0 in zip(ff.n, ff.flow_id, ff.duration_ns, ff.start_ts):
        for i in ids:
            if i not in flow or dur < flow[i][1]:
                flow[i] = (n, dur, t0)

    def lookup(ids, j):
        if ids is None or isinstance(ids, float):
            return None
        for i in ids:
            if i in flow:
                return flow[i][j]
        return None

    m["op"] = m.flow_id.map(lambda v: lookup(v, 0) or "?")
    m["host_ts"] = m.flow_id.map(lambda v: lookup(v, 2))
    m = m[(m.start_ts >= w0) & (m.end_ts <= w1)].sort_values("start_ts")
    m["op"] = m.op.str.replace(r"\.(Tensor|Scalar|default|out|Tensor_Scalar|ScalarList)$", "", regex=True)

    def windows(pattern):
        r = f[f.n.str.contains(pattern, regex=True) & (f.start_ts >= w0) & (f.end_ts <= w1)]
        return list(zip(r.start_ts, r.end_ts))

    fsdp = windows(r"^nn\.Module: FSDP\w+$")  # FSDP-wrapped modules; the root's forward is the longest
    fwd = [max(fsdp, key=lambda w: w[1] - w[0])] if fsdp else []
    opt = windows(r"^Optimizer\.step#")
    # record_function labels "<model>::<region>" (e.g. gr00t::backbone) issued inside the forward
    labels = sorted({n for n in f.n.unique() if re.fullmatch(r"[a-z0-9_]+::[a-z0-9_]+", n)
                     and not n.startswith(("aten::", "c10d::", "fsdp::", "neuron::", "_c10d_functional::", "profiler::"))})
    regions = {k: windows("^" + re.escape(k) + "$") for k in labels}
    f_start, f_end = min(a for a, _ in fwd), max(b for _, b in fwd)
    o_start = min(a for a, _ in opt) if opt else w1
    o_end = max(b for _, b in opt) if opt else w1

    def inside(t, ws):
        return any(a <= t <= b for a, b in ws)

    def phase(t):
        if t is None or t != t:
            return "?"
        if inside(t, opt):
            return "optimizer"
        if inside(t, fwd):
            hits = [(b - a, k) for k, ws in regions.items() for a, b in ws if a <= t <= b]
            return "forward: " + min(hits)[1].split("::")[1] if hits else "forward: other"  # innermost region
        if f_end < t < o_start:
            return "backward (+ grad reduce, clip)"
        return "pre-forward" if t < f_start else "post-optimizer"

    m["phase"] = m.host_ts.map(phase)
    busy = _merge(zip(m.start_ts, m.end_ts))
    gaps = m.start_ts.values[1:] - m.end_ts.values[:-1]
    cc = e[(e.n == "cc_running") & (e.start_ts >= w0) & (e.end_ts <= w1)]
    print(f"\n== {st.n}: wall {wall / 1e6:.0f} ms | device busy {busy / 1e6:.0f} ms ({busy / wall:.0%}) | "
          f"cc_running {_merge(zip(cc.start_ts, cc.end_ts)) / 1e6:.0f} ms")
    print(f"   {len(m)} NEFF executions ({m.neff.nunique()} distinct) | median exec {m.duration_ns.median() / 1e3:.0f} us | "
          f"median gap {np.median(gaps) / 1e3:.0f} us | {(m.duration_ns < 1e5).mean():.0%} of execs < 100 us")

    print("\n== host phase windows vs device busy inside them")
    spans = {"pre-forward": [(w0, f_start)], "forward": fwd, "backward": [(f_end, o_start)],
             "optimizer": opt, "post-optimizer": [(o_end, w1)]}
    for k, ws in spans.items():
        host = sum(b - a for a, b in ws)
        dev = 0
        for a, b in ws:
            xs = m[(m.end_ts > a) & (m.start_ts < b)]
            dev += _merge((max(s, a), min(t, b)) for s, t in zip(xs.start_ts, xs.end_ts))
        print(f"   {k:16s} host {host / 1e6:7.1f} ms   device busy {dev / 1e6:7.1f} ms ({dev / max(host, 1):4.0%})")

    agg = dict(execs=("duration_ns", "size"), device_ms=("duration_ns", lambda s: s.sum() / 1e6),
               median_us=("duration_ns", lambda s: s.median() / 1e3))
    print("\n== device time by phase (by host submit time)")
    print(m.groupby("phase").agg(**agg).sort_values("device_ms", ascending=False).round(1).to_string())
    print(f"\n== device time by framework op (top {top}; 'model_default' = a torch.compile graph)")
    print(m.groupby("op").agg(**agg).sort_values("device_ms", ascending=False).head(top).round(1).to_string())
    comp = m[m.op == "model_default"]
    if len(comp):
        print("\n== compiled graphs")
        print(comp.groupby(["neff", "phase"]).agg(**agg).sort_values("device_ms", ascending=False).round(2).to_string())


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("run", help="training output dir (contains profiling/traces)")
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--top", type=int, default=25)
    a = p.parse_args()
    report(ingest(a.run, a.rank), a.top)


if __name__ == "__main__":
    main()
