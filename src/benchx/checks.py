"""Validation of ``results/`` that CI runs on every push (``benchx check``).

1. Every record parses against the contracts (done by the readers).
2. Every table row belongs to a known run and each run's rows are contiguous.
3. Serving self-consistency: percentiles recomputed from the per-request rows equal the run
   summary the producing tool wrote. This pins the importer to the producer's metric definitions.
4. Capacity searches reference existing probe runs.
5. No personal data (cluster usernames in paths) in any text file.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from benchx.build import _row_ranges
from benchx.contracts import Dist, RunRecord
from benchx.scrub import find_leaks, scrub_users
from benchx.store import read_capacity, read_runs, read_table, studies

REL_TOL = 1e-4  # float32 storage of millisecond values
ABS_TOL_MS = 1e-3
CHECKED = (50.0, 90.0, 99.0)


def _close(a: float, b: float) -> bool:
    return abs(a - b) <= max(ABS_TOL_MS, REL_TOL * abs(b))


def serving_consistency(run: RunRecord, cols: dict[str, np.ndarray]) -> list[str]:
    s = run.serving
    assert s is not None
    problems = []
    ok = cols["error"] == 0
    if int(ok.sum()) != s.ok or len(ok) != s.requests:
        problems.append(
            f"{run.run_id}: {len(ok)} rows / {int(ok.sum())} ok vs summary {s.requests} / {s.ok}"
        )
    for name, dist in (("ttft_ms", s.ttft_ms), ("tpot_ms", s.tpot_ms), ("e2e_ms", s.e2e_ms)):
        x = cols[name][ok].astype(np.float64)
        x = x[~np.isnan(x)]
        if x.size != dist.n:
            problems.append(f"{run.run_id}: {name} n={x.size}, summary n={dist.n}")
            continue
        if x.size == 0:
            continue
        for p in CHECKED:
            want = getattr(dist, f"p{p:g}")
            got = float(np.percentile(x, p))
            if want is not None and not _close(got, want):
                problems.append(
                    f"{run.run_id}: {name} p{p:g} recomputed {got:.6g} vs summary {want:.6g}"
                )
    return problems


def check_results(root: Path) -> list[str]:
    problems: list[str] = []
    runs = {r.run_id: r for r in read_runs(root)}
    for study in studies(root):
        req = read_table(root, "requests", study)
        if req is not None:
            ranges = _row_ranges(req)
            unknown = set(ranges) - set(runs)
            problems += [f"{study}/requests: rows for unknown run {u}" for u in sorted(unknown)]
            columns = {
                c: req.column(c).to_numpy() for c in ("ttft_ms", "tpot_ms", "e2e_ms", "error")
            }
            for rid, (a, b) in ranges.items():
                run = runs.get(rid)
                if run is not None and run.serving is not None:
                    problems += serving_consistency(run, {k: v[a:b] for k, v in columns.items()})
        for tname in ("steps", "engine_ts", "gpu_ts"):
            t = read_table(root, tname, study)
            if t is not None:
                unknown = set(_row_ranges(t)) - set(runs)
                problems += [f"{study}/{tname}: rows for unknown run {u}" for u in sorted(unknown)]
    for cap in read_capacity(root):
        missing = [p for p in cap.probe_run_ids if p not in runs]
        if missing:
            problems.append(f"{cap.search_id}: unknown probe runs {missing[:3]}")
        if cap.at_capacity_run_id and cap.at_capacity_run_id not in runs:
            problems.append(f"{cap.search_id}: unknown at-capacity run {cap.at_capacity_run_id}")
    problems += [f"personal data in {p}" for p in find_leaks(root, scrub_users())]
    return problems


__all__ = ["Dist", "check_results", "serving_consistency"]
