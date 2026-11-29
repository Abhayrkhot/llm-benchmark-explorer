"""Import distributed-llm-training records (repository Abhayrkhot/distributed-llm-training).

Sources are the committed result files of that repository (``results/train/*.json`` and
``results/smoke_train/*.json``, schema_version 1). Each training job becomes a ``training``
RunRecord plus one ``steps`` row per optimizer step. Rules follow that repository's own report
generator so the numbers it published are reproduced here (see tests/test_dlt_golden.py):

- records with status ``failed`` carry no measurements and are skipped;
- an OOM writes one record per rank; one OOM record per sweep entry is kept;
- records written before the status field existed are successful runs.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np

from benchx.contracts import (
    Hardware,
    ModelRef,
    Provenance,
    RunRecord,
    TrainingSummary,
    config_hash,
)
from benchx.importers.llmbench import ImportReport
from benchx.scrub import scrub
from benchx.store import StudyWriter

IMPORTER = "distributed-llm-training/1"
REPO = "Abhayrkhot/distributed-llm-training"
NAN = float("nan")
STEP_SERIES = ("loss", "grad_norm", "lr", "step_time_s", "fwd_s", "bwd_s", "opt_s")
_RE_EXP = re.compile(r"^(p\d+[a-z]?|parity|det)")


def experiment_of(run_name: str) -> str:
    m = _RE_EXP.match(run_name)
    if not m:
        return "other"
    return {"det": "determinism"}.get(m.group(1), m.group(1))


_RE_SIZE = re.compile(r"(?<![\d.])(\d+(?:\.\d+)?)b(?![a-z])")


def model_size(model_id: str) -> str:
    """'Qwen/Qwen2.5-0.5B' -> '0.5b'; '/scratch/$USER/dlt/models/qwen2.5-72b-nf4-bf16' -> '72b'."""
    m = _RE_SIZE.search(model_id.rsplit("/", 1)[-1].lower())
    return f"{m.group(1)}b" if m else "unknown"


def model_id(raw: str) -> str:
    """Hugging Face ids stay; local checkpoint paths become 'local/<directory name>'."""
    return f"local/{raw.rstrip('/').rsplit('/', 1)[-1]}" if raw.startswith("/") else raw


def _max(xs: list[float] | None) -> float | None:
    return max(xs) if xs else None


def _comm(summary: dict[str, Any], key: str) -> float | None:
    c = summary.get("comm_by_rank")
    return max(float(x[key]) for x in c) if c else None


def _predicted(summary: dict[str, Any]) -> float | None:
    """A float in most records; an itemized dict with a ``total`` in later predictor versions."""
    v = summary.get("predicted_gib")
    if isinstance(v, dict):
        v = v.get("total")
    return float(v) if v is not None else None


def _precision(summary: dict[str, Any], config: dict[str, Any]) -> str:
    quant = summary.get("quant") or config.get("quant")
    peft = summary.get("peft") or config.get("peft")
    base = str(quant) if quant else "bf16-autocast"
    if isinstance(peft, dict):
        peft = peft.get("method") or peft.get("type") or "lora"
    return f"{base}+{peft}" if peft else base


def _steps(metrics: dict[str, Any]) -> dict[str, np.ndarray] | None:
    loss = metrics.get("loss") or []
    n = len(loss)
    if n == 0:
        return None
    first = int(metrics.get("first_step") or 0)
    cols: dict[str, np.ndarray] = {"step": np.arange(first, first + n, dtype=np.uint32)}
    for name in STEP_SERIES:
        v = metrics.get(name)
        cols[name] = (
            np.asarray([NAN if x is None else x for x in v], dtype=np.float64)
            if isinstance(v, list) and len(v) == n
            else np.full(n, NAN)
        )
    return cols


def _summary(kind: str, s: dict[str, Any], c: dict[str, Any], world: int) -> TrainingSummary:
    status = s.get("status") or "ok"
    mem = s.get("memory") or {}
    start, end = s.get("start_step"), s.get("end_step")
    return TrainingSummary(
        status="oom" if status == "oom" else "ok",
        backend=str(s.get("backend") or s.get("mode") or c.get("backend") or "single"),
        world_size=int(s.get("world_size") or world),
        seq_len=c.get("seq_len"),
        global_batch=c.get("global_batch"),
        micro_batch=c.get("micro_batch"),
        accum_steps=s.get("accum_steps"),
        activation_checkpointing=s.get(
            "activation_checkpointing", c.get("activation_checkpointing")
        ),
        peft=_precision(s, c).partition("+")[2] or None,
        steps=(end - start)
        if isinstance(end, int) and isinstance(start, int)
        else s.get("steps_run"),
        timed_steps=s.get("timed_steps"),
        step_time_s_median=s.get("step_time_s_median"),
        fwd_s_median=s.get("fwd_s_median"),
        bwd_s_median=s.get("bwd_s_median"),
        opt_s_median=s.get("opt_s_median"),
        tokens_per_s=s.get("tokens_per_s"),
        mfu=s.get("mfu"),
        hfu=s.get("hfu"),
        peak_alloc_gib=_max(s.get("peak_alloc_gib_by_rank")) or mem.get("allocated_gib"),
        peak_reserved_gib=_max(s.get("peak_reserved_gib_by_rank")) or mem.get("reserved_gib"),
        predicted_gib=_predicted(s),
        comm_s=_comm(s, "comm_s"),
        exposed_comm_s=_comm(s, "exposed_comm_s"),
        loss_first=s.get("loss_first"),
        loss_last=s.get("loss_last"),
    )


def import_dlt(src: Path, study: str) -> tuple[StudyWriter, ImportReport]:
    """``src`` is the distributed-llm-training ``results`` directory."""
    writer = StudyWriter(study)
    report = ImportReport()
    oom_entries: set[str] = set()
    kept: list[tuple[str, Path, dict[str, Any], str]] = []
    for kind in ("train", "smoke_train"):
        for f in sorted((src / kind).glob("*.json")):
            d = json.loads(f.read_text())
            s, c = d.get("summary") or {}, d.get("config") or {}
            status = s.get("status") or "ok"
            name = str(s.get("run_name") or c.get("run_name") or d["run_id"])
            if status == "failed":
                report.skip(f, src, "failed run, no measurements")
                continue
            if kind == "smoke_train":
                name = f"smoke.{s.get('mode', 'single')}-{s.get('world_size', 1)}gpu.{d['run_id']}"
            if status == "oom":
                key = f"{name}@{(d.get('slurm') or {}).get('job_id')}"
                if key in oom_entries:
                    report.skip(f, src, "OOM already recorded for this attempt by another rank")
                    continue
                oom_entries.add(key)
            kept.append((kind, f, d, name))
    # A rerun under the same run name supersedes earlier attempts (the source report uses the
    # latest one).
    latest: dict[str, str] = {}
    for _, _, d, name in kept:
        if name not in latest or d["created_at"] > latest[name]:
            latest[name] = d["created_at"]
    for kind, f, d, name in kept:
        s, c = d.get("summary") or {}, d.get("config") or {}
        if True:
            hw = d.get("hardware") or {}
            world = int(s.get("world_size") or hw.get("gpu_count") or 1)
            summary = _summary(kind, s, c, world)
            parts = name.split(".")
            entry = parts[1] if len(parts) > 1 else name
            experiment = "smoke" if kind == "smoke_train" else experiment_of(name)
            labels = {
                "experiment": experiment,
                "entry": entry,
                "model": model_size(str(c.get("model") or s.get("model"))),
                "backend": summary.backend,
                "gpus": str(summary.world_size),
                "ac": "on" if summary.activation_checkpointing else "off",
                "precision": _precision(s, c),
                "status": summary.status,
                "gpu": str(hw.get("gpu_name", "unknown")).removeprefix("NVIDIA ").split()[0],
                "run_name": name,
            }
            if len(parts) > 2 and parts[2].startswith("r") and parts[2][1:].isdigit():
                labels["repeat"] = parts[2][1:]
            if s.get("accum_sync"):
                labels["accum_sync"] = str(s["accum_sync"])
            if s.get("stopped_by") or s.get("stopped_by_signal_at_step") is not None:
                labels["stopped_by"] = str(s.get("stopped_by") or "signal")
            if d["created_at"] != latest[name]:
                labels["superseded"] = "true"
            run_id = f"{study}/{kind}/{d['run_id']}"
            slurm = d.get("slurm") or {}
            rec = RunRecord(
                run_id=run_id,
                kind="training",
                study=study,
                experiment=experiment,
                repeat=int(labels["repeat"]) if "repeat" in labels else None,
                created_at=d["created_at"],
                labels=labels,
                hardware=Hardware(
                    gpu_name=str(hw.get("gpu_name", "unknown")),
                    gpu_count=int(hw.get("gpu_count") or world),
                    gpu_memory_gib=round(hw["gpu_total_bytes"] / 2**30, 1)
                    if hw.get("gpu_total_bytes")
                    else None,
                    driver=hw.get("driver"),
                    host=slurm.get("host"),
                ),
                software={k: str(v) for k, v in (d.get("env") or {}).items()},
                model=ModelRef(
                    id=model_id(str(c.get("model") or s.get("model"))),
                    revision=c.get("revision"),
                    precision=labels["precision"],
                ),
                config=scrub(c),
                config_hash=config_hash(
                    {k: v for k, v in c.items() if k not in ("run_name", "ckpt_dir", "data")}
                ),
                provenance=Provenance(
                    origin="distributed-llm-training",
                    repo=REPO,
                    commit=d.get("git_sha"),
                    path=str(f.relative_to(src)),
                    job_id=slurm.get("job_id"),
                    importer=IMPORTER,
                ),
                training=summary,
            )
            writer.add_run(rec)
            if (steps := _steps(d.get("metrics") or {})) is not None:
                writer.add_rows("steps", run_id, steps)
            report.imported.append(str(f.relative_to(src)))
    return writer, report
