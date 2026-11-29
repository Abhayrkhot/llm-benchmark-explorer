"""Import runs that benchx itself executed (``benchx run``) into the results store.

Layout written by :mod:`benchx.runner`::

    <raw>/<scenario>/<variant>/r<k>/run.json                    resolved config + fingerprint
    <raw>/<scenario>/<variant>/r<k>/sweep/<name>_rate<x>.json   llmbench run file per load point
    <raw>/<scenario>/<variant>/r<k>/sweep/<name>_rate<x>.records.jsonl.gz

Per-request metrics use the same code as the llmbench importer. Failed runs (a ``FAILED``
marker: engine never healthy, wrong version, llmbench error) are recorded in IMPORT.json with
their reason; they carry no measurements.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from benchx.contracts import Hardware, ModelRef, Provenance, RunRecord
from benchx.importers.llmbench import (
    ImportReport,
    add_serving_run,
    arrival_of,
    gpu_short,
    is_run_file,
    read_records,
    serving_summary,
    short_model,
)
from benchx.scrub import scrub
from benchx.store import StudyWriter

IMPORTER = "benchx/1"
REPO = "Abhayrkhot/llm-benchmark-explorer"


def _hardware(fp: dict[str, Any], gpus: int) -> Hardware:
    name, driver, mem = "unknown", None, None
    if fp.get("gpus"):
        parts = [p.strip() for p in fp["gpus"][0].split(",")]
        name = parts[0]
        driver = parts[1] if len(parts) > 1 else None
        if len(parts) > 2 and parts[2].endswith("MiB"):
            mem = round(float(parts[2].removesuffix("MiB")) / 1024, 1)
    return Hardware(
        gpu_name=name, gpu_count=gpus, gpu_memory_gib=mem, driver=driver, host=fp.get("host"),
        cpu=fp.get("cpu"),
    )  # fmt: skip


def tuning_labels(args: dict[str, Any]) -> dict[str, str]:
    """Facets describing what a variant changed: precision, speculation, KV-cache dtype."""
    quant = args.get("quantization")
    spec = "none"
    sc = args.get("speculative-config")
    if isinstance(sc, dict):
        spec = str(sc.get("method", "unknown")).lower()
    elif args.get("speculative-algorithm"):
        spec = str(args["speculative-algorithm"]).lower()
    return {
        "precision": str(quant) if quant else "bf16",
        "spec": spec,
        "kv_dtype": str(args.get("kv-cache-dtype", "auto")),
    }


def import_campaign(src: Path, study: str) -> tuple[StudyWriter, ImportReport]:
    writer = StudyWriter(study)
    report = ImportReport()
    for meta_path in sorted(src.glob("*/*/r*/run.json")):
        d = meta_path.parent
        meta = json.loads(meta_path.read_text())
        if (d / "FAILED").exists() or not (d / "DONE").exists():
            report.skip(meta_path, src, f"failed run: {meta.get('error', 'not finished')}")
            continue
        resolved = meta["resolved"]
        fp = meta.get("fingerprint") or {}
        eng = meta.get("engine") or {}
        scenario, variant, repeat = resolved["scenario"], resolved["variant"], resolved["repeat"]
        for f in sorted((d / "sweep").glob("*.json")):
            if f.name.endswith("_sweep.json"):
                continue
            data = json.loads(f.read_text())
            if not is_run_file(data):
                report.skip(f, src, "not an llmbench run file")
                continue
            recs = f.with_name(f.name.removesuffix(".json") + ".records.jsonl.gz")
            if not recs.exists():
                report.skip(f, src, "no per-request records")
                continue
            load = data["config"]["load"]
            rate = float(load.get("rate") or math.inf)
            rate_s = "inf" if math.isinf(rate) else f"{rate:g}"
            point = f"rate{rate_s}"
            if load.get("arrival") == "trace":
                rate_s = "trace"
                point = f"x{float(load.get('time_scale') or 1):g}"
            hw = _hardware(fp, int(resolved["gpus"]))
            labels = {
                "scenario": scenario,
                "variant": variant,
                "repeat": str(repeat),
                "engine": resolved["engine"],
                "model": short_model(resolved["model"]["id"]),
                "workload": resolved["workload"]["dataset"],
                "backend": resolved["workload"]["backend"],
                "arrival": arrival_of(load),
                "rate": rate_s,
                "experiment": "campaign",
                "gpu": gpu_short(hw.gpu_name),
                "gpus": str(resolved["gpus"]),
                **tuning_labels(resolved["engine_args"]),
            }
            if rate_s == "trace":
                labels["speed"] = point.removeprefix("x") + "x"
            records = read_records(recs)
            run_id = f"{study}/{scenario}/{variant}/r{repeat}/{point}"
            rec = RunRecord(
                run_id=run_id,
                kind="serving",
                study=study,
                experiment="campaign",
                scenario=scenario,
                variant=variant,
                repeat=int(repeat),
                created_at=data["environment"]["timestamp_utc"],
                labels=labels,
                hardware=hw,
                software={
                    "engine": resolved["engine"],
                    "engine_version": str(eng.get("version")),
                    "llmbench": str(fp.get("llmbench_version")),
                    "benchx": str(fp.get("benchx_version")),
                    "image_sha256": str(fp.get("image_sha256")),
                },
                model=ModelRef(
                    id=resolved["model"]["id"],
                    revision=resolved["model"]["revision"],
                    precision=labels["precision"],
                ),
                config=scrub({**resolved, "llmbench": data["config"]}),
                config_hash=meta["config_hash"],
                provenance=Provenance(
                    origin="benchx",
                    repo=REPO,
                    commit=fp.get("benchx_git_sha"),
                    path=str(f.relative_to(src)),
                    job_id=fp.get("slurm_job_id"),
                    importer=IMPORTER,
                ),
                serving=serving_summary(data, labels, eng.get("kv_capacity_tokens")),
            )
            add_serving_run(writer, rec, data, records)
            report.imported.append(str(f.relative_to(src)))
    return writer, report
