"""Quantities derived from several runs: training scaling efficiency.

Scaling efficiency = tokens/s on N GPUs / (N x tokens/s on 1 GPU), comparing runs that differ only
in GPU count: same experiment, model, activation checkpointing, gradient-sync mode and precision.
Medians are taken over repeats. The 1-GPU baseline uses the same backend when such a run exists
(FSDP2 on one GPU keeps FSDP2's BF16 parameter casts); otherwise it falls back to the plain
single-GPU run, and ``base_backend`` records that the two runs also differ in backend. This is
the rule of distributed-llm-training's report. Runs under a profiler are excluded.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from benchx.contracts import RunRecord

ScalingKey = tuple[str, str, str, str, str]

# Experiments designed as scaling studies (1 vs 2 GPUs with everything else fixed). Other
# experiments (tuning sweeps, fault tolerance, determinism) report throughput but no efficiency.
SCALING_EXPERIMENTS = {
    "p3": "Qwen2.5 0.5B-14B full-parameter scaling and memory sweep",
    "p7": "Qwen2.5-72B QLoRA, replicated (DDP) vs sharded (FSDP1)",
}


@dataclass(frozen=True)
class ScalingPair:
    experiment: str
    model: str
    entry: str
    backend: str
    gpus: int
    tokens_per_s: float
    base_entry: str | None
    base_tokens_per_s: float | None
    efficiency: float | None
    base_backend: str | None
    repeats: int
    base_repeats: int
    run_ids: tuple[str, ...]
    base_run_ids: tuple[str, ...]
    mfu: float | None

    def to_json(self) -> dict[str, object]:
        return asdict(self)


def median(xs: list[float]) -> float:
    s = sorted(xs)
    n = len(s)
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2


def _key(r: RunRecord) -> ScalingKey:
    lab = r.labels
    return (
        lab["experiment"],
        lab["model"],
        lab["ac"],
        lab.get("accum_sync", "last"),
        lab["precision"],
    )


def scaling_pairs(runs: Iterable[RunRecord]) -> list[ScalingPair]:
    """One pair per multi-GPU sweep entry with measured throughput."""
    entries: dict[tuple[str, str], list[RunRecord]] = defaultdict(list)
    for r in runs:
        t = r.training
        if (
            r.kind != "training"
            or t is None
            or t.status != "ok"
            or t.tokens_per_s is None
            or "stopped_by" in r.labels
            or "superseded" in r.labels
            or "nsys" in r.labels["entry"]
            or r.experiment not in SCALING_EXPERIMENTS
        ):
            continue
        entries[(r.experiment, r.labels["entry"])].append(r)

    def first(recs: list[RunRecord]) -> RunRecord:
        return recs[0]

    singles: dict[ScalingKey, dict[str, list[RunRecord]]] = defaultdict(dict)
    for (_, entry), recs in entries.items():
        r0 = first(recs)
        if r0.training is not None and r0.training.world_size == 1:
            singles[_key(r0)][entry] = recs

    pairs: list[ScalingPair] = []
    for (exp, entry), recs in sorted(entries.items()):
        r0 = first(recs)
        assert r0.training is not None
        n = r0.training.world_size
        if n == 1:
            continue
        candidates = singles.get(_key(r0), {})
        want = r0.training.backend if r0.training.backend.startswith("fsdp") else "single"
        exact = [
            e for e, v in candidates.items() if v[0].training and v[0].training.backend == want
        ]
        fallback = [
            e for e, v in candidates.items() if v[0].training and v[0].training.backend == "single"
        ]
        base_entry = exact[0] if exact else (fallback[0] if fallback else None)
        tps = median(
            [r.training.tokens_per_s for r in recs if r.training and r.training.tokens_per_s]
        )
        mfus = [r.training.mfu for r in recs if r.training and r.training.mfu is not None]
        base_tps = None
        base_ids: tuple[str, ...] = ()
        if base_entry is not None:
            base = candidates[base_entry]
            base_tps = median(
                [r.training.tokens_per_s for r in base if r.training and r.training.tokens_per_s]
            )
            base_ids = tuple(r.run_id for r in base)
        pairs.append(
            ScalingPair(
                experiment=exp,
                model=r0.labels["model"],
                entry=entry,
                backend=r0.training.backend,
                gpus=n,
                tokens_per_s=tps,
                base_entry=base_entry,
                base_tokens_per_s=base_tps,
                efficiency=tps / (n * base_tps) if base_tps else None,
                base_backend=(
                    candidates[base_entry][0].training.backend  # type: ignore[union-attr]
                    if base_entry
                    else None
                ),
                repeats=len(recs),
                base_repeats=len(base_ids),
                run_ids=tuple(r.run_id for r in recs),
                base_run_ids=base_ids,
                mfu=median(mfus) if mfus else None,
            )
        )
    return pairs
