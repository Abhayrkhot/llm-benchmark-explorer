"""Import llmbench result directories into the results store.

Expected layout (what llmbench's Slurm jobs write)::

    <src>/<tag>/node.txt                        one block per Slurm job: host, GPU, CPU, KV capacity
    <src>/<tag>/<experiment>/<name>.json        config, environment, server, summary, telemetry
    <src>/<tag>/<experiment>/<name>.records.jsonl.gz   every request with every chunk timestamp
    <src>/<tag>/<experiment>/<name>_capacity.json      capacity-search conclusion

Per-request metrics are recomputed from the raw timestamps with llmbench's own definitions
(``llmbench.metrics.per_request``): TTFT from the scheduled arrival, TPOT from the first to the
last token chunk divided by the server-reported output tokens minus one. The store's
self-consistency test checks that percentiles recomputed from the imported rows equal the summary
llmbench wrote, so a definition drift fails CI.
"""

from __future__ import annotations

import gzip
import itertools
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import orjson

from benchx.contracts import (
    CapacitySearch,
    Dist,
    Hardware,
    ModelRef,
    Provenance,
    RunRecord,
    ServingSummary,
    config_hash,
)
from benchx.scrub import scrub
from benchx.store import StudyWriter
from benchx.tables import ERROR_CODES

IMPORTER = "llmbench/1"
REPO = "Abhayrkhot/LLM-inference-benchmark-suite"
NAN = float("nan")


@dataclass
class ImportReport:
    imported: list[str] = field(default_factory=list)
    skipped: list[tuple[str, str]] = field(default_factory=list)

    def skip(self, path: Path, root: Path, reason: str) -> None:
        self.skipped.append((str(path.relative_to(root)), reason))


@dataclass(frozen=True)
class JobInfo:
    host: str | None
    cpu: str | None
    kv_tokens: dict[str, int]


def parse_node_txt(text: str) -> dict[str, JobInfo]:
    """``node.txt`` is appended to by every job of a configuration; split it by job id."""
    jobs: dict[str, JobInfo] = {}
    job: str | None = None
    host: str | None = None
    cpu: str | None = None
    kv: dict[str, int] = {}
    for line in [*text.splitlines(), "host=_end job=_end"]:
        if line.startswith("host="):
            if job is not None:
                jobs[job] = JobInfo(host, cpu, kv)
            fields = dict(kv_.split("=", 1) for kv_ in line.split() if "=" in kv_)
            job, host, cpu, kv = fields.get("job"), fields.get("host"), None, {}
        elif line.startswith("Model name:"):
            cpu = line.split(":", 1)[1].strip()
        elif line.startswith("kv_tokens_"):
            key, _, val = line.partition("=")
            if val.strip().isdigit():
                kv[key.removeprefix("kv_tokens_")] = int(val)
    return jobs


def _dist(d: dict[str, Any] | None) -> Dist:
    if not d or not d.get("n"):
        return Dist(n=0)
    ci = d.get("ci95") or {}

    def pair(k: str) -> tuple[float, float] | None:
        v = ci.get(k)
        return (float(v[0]), float(v[1])) if v else None

    return Dist(
        n=int(d["n"]),
        mean=d.get("mean"),
        p50=d.get("p50"),
        p90=d.get("p90"),
        p95=d.get("p95"),
        p99=d.get("p99"),
        p999=d.get("p99.9"),
        ci95_p50=pair("p50"),
        ci95_p90=pair("p90"),
        ci95_p99=pair("p99"),
    )


def hardware_from_env(env: dict[str, Any], job: JobInfo | None) -> Hardware:
    gpus = env.get("gpus") or []
    name, driver, mem = "unknown", None, None
    if gpus:
        parts = [p.strip() for p in gpus[0].split(",")]
        name = parts[0]
        driver = parts[1] if len(parts) > 1 else None
        if len(parts) > 2 and parts[2].endswith("MiB"):
            mem = round(float(parts[2].removesuffix("MiB")) / 1024, 1)
    return Hardware(
        gpu_name=name,
        gpu_count=len(gpus),
        gpu_memory_gib=mem,
        driver=driver,
        host=(job.host if job else None) or env.get("hostname"),
        cpu=job.cpu if job else None,
    )


def arrival_of(load: dict[str, Any]) -> str:
    if load.get("concurrency"):
        return "closed"
    if load.get("arrival") == "trace":
        return "trace"
    if math.isinf(float(load.get("rate") or math.inf)):
        return "burst"
    return str(load.get("arrival", "poisson"))


def short_model(model_id: str) -> str:
    return model_id.split("/")[-1].lower().removesuffix("-instruct")


def gpu_short(name: str) -> str:
    return name.removeprefix("NVIDIA ").split()[0] if name else "unknown"


def scenario_for(labels: dict[str, str]) -> tuple[str, str]:
    """Scenario and variant ids for the llmbench H200 campaign (see scenarios/*.yaml).

    A scenario is model x workload x hardware x engine; variants are engine configurations.
    """
    gpu = labels["gpu"].lower()
    base = f"{gpu}-{labels['model']}-{labels['workload']}-{labels['engine']}"
    if labels["workload"] == "mooncake":
        return base, "baseline" if labels.get("cache", "on") == "on" else "no-prefix-cache"
    return base, "baseline" if labels["precision"] == "bf16" else labels["precision"]


_RE_REPEAT = re.compile(r"_rep(\d+)$")
_RE_PROBE = re.compile(r"_probe(\d+)_rate")


def _labels(
    tag: str, exp: str, short: str, cfg: dict[str, Any], server: dict[str, Any], hw: Hardware
) -> dict[str, str]:
    load = cfg["load"]
    tags = cfg.get("tags") or {}
    rate = float(load.get("rate") or math.inf)
    labels = {
        "engine": str(tags.get("engine") or server.get("engine", "")),
        "precision": str(tags.get("quant", "bf16")),
        "model": short_model(cfg["model"]),
        "workload": str(cfg["workload"]["dataset"]),
        "arrival": arrival_of(load),
        "rate": "inf" if math.isinf(rate) else f"{rate:g}",
        "experiment": exp,
        "gpu": gpu_short(hw.gpu_name),
        "config": tag,
    }
    if exp == "prefix":
        labels["cache"] = "on" if "cacheon" in short else "off"
        labels["speed"] = f"{float(load.get('time_scale') or 1):g}x"
    if m := _RE_REPEAT.search(short):
        labels["repeat"] = m.group(1)
    if exp.startswith("cap_"):
        labels["search"] = exp
        labels["role"] = "saturation" if short.endswith("_saturation") else "probe"
        if m := _RE_PROBE.search(short):
            labels["probe"] = m.group(1)
    if exp == "xval":
        labels["client"] = "llmbench"
    return labels


def _measurement_config(run: dict[str, Any]) -> dict[str, Any]:
    cfg = run["config"]
    workload = {k: v for k, v in cfg["workload"].items() if k not in ("path",)}
    load = {
        k: (str(v) if isinstance(v, float) and math.isinf(v) else v) for k, v in cfg["load"].items()
    }
    return {
        "engine": run["server"].get("engine"),
        "engine_version": run["server"].get("engine_version"),
        "max_model_len": run["server"].get("max_model_len"),
        "model": cfg["model"],
        "backend": cfg.get("backend"),
        "tags": cfg.get("tags"),
        "workload": workload,
        "load": load,
        "sampling": cfg.get("sampling"),
        "slo": cfg.get("slo"),
    }


def request_columns(records: list[dict[str, Any]]) -> dict[str, np.ndarray]:
    """Per-request columns from llmbench request records (warmup already removed)."""
    n = len(records)
    t0 = min(r["scheduled_ns"] for r in records) if records else 0
    cols: dict[str, np.ndarray] = {
        "idx": np.arange(n, dtype=np.uint32),
        "t_s": np.empty(n),
        "ttft_ms": np.full(n, NAN),
        "ttft_service_ms": np.full(n, NAN),
        "tpot_ms": np.full(n, NAN),
        "e2e_ms": np.full(n, NAN),
        "itl_max_ms": np.full(n, NAN),
        "dispatch_lag_ms": np.empty(n),
        "in_tok": np.empty(n, dtype=np.uint32),
        "out_tok": np.empty(n, dtype=np.uint32),
        "chunks": np.empty(n, dtype=np.uint32),
        "error": np.empty(n, dtype=np.uint8),
        "http_status": np.empty(n, dtype=np.uint16),
    }
    for i, r in enumerate(records):
        sched, sent, first, end = r["scheduled_ns"], r["sent_ns"], r["first_token_ns"], r["end_ns"]
        chunk = r["chunk_ns"]
        if r["usage_completion_tokens"] >= 0:
            out = r["usage_completion_tokens"]
        elif r.get("client_completion_tokens", -1) >= 0:
            out = r["client_completion_tokens"]
        else:
            out = len(chunk)
        up = r["usage_prompt_tokens"]
        cols["t_s"][i] = (sched - t0) / 1e9
        cols["dispatch_lag_ms"][i] = (sent - sched) / 1e6
        cols["in_tok"][i] = up if up >= 0 else r["prompt_tokens"]
        cols["out_tok"][i] = max(out, 0)
        cols["chunks"][i] = len(chunk)
        cols["http_status"][i] = r.get("status") or 0
        err = r.get("error", "")
        ok = err == "" and bool(first)
        cols["error"][i] = (
            ERROR_CODES.get(err, 255) if err else (0 if ok else ERROR_CODES["no_output"])
        )
        if not ok:
            continue
        cols["ttft_ms"][i] = (first - sched) / 1e6
        cols["ttft_service_ms"][i] = (first - sent) / 1e6
        cols["e2e_ms"][i] = (end - sched) / 1e6
        if out > 1 and len(chunk) > 1:
            cols["tpot_ms"][i] = (chunk[-1] - first) / 1e6 / (out - 1)
        if len(chunk) > 1:
            cols["itl_max_ms"][i] = max(b - a for a, b in itertools.pairwise(chunk)) / 1e6
    return cols


def _engine_ts(run: dict[str, Any], t0: int) -> dict[str, np.ndarray] | None:
    em = run.get("engine_metrics") or {}
    t = em.get("t_ns")
    if not t:
        return None
    s = em.get("series") or {}
    t_arr = np.asarray(t, dtype=np.float64)
    n = t_arr.size

    def series(name: str) -> np.ndarray:
        v = s.get(name)
        return np.asarray(v, dtype=np.float64) if v and len(v) == n else np.full(n, NAN)

    def rate(name: str) -> np.ndarray:
        v = series(name)
        out = np.full(n, NAN)
        if n > 1:
            dt = np.diff(t_arr) / 1e9
            with np.errstate(divide="ignore", invalid="ignore"):
                out[1:] = np.where(dt > 0, np.diff(v) / dt, NAN)
        return out

    return {
        "t_s": (t_arr - t0) / 1e9,
        "running": series("running"),
        "waiting": series("waiting"),
        "kv_usage": series("kv_usage"),
        "gen_tok_s": rate("generation_tokens_total"),
        "prompt_tok_s": rate("prompt_tokens_total"),
    }


def _gpu_ts(run: dict[str, Any], t0: int) -> dict[str, np.ndarray] | None:
    g = run.get("gpu") or {}
    t = g.get("t_ns")
    if not t:
        return None
    n = len(t)

    def series(name: str) -> np.ndarray:
        v = g.get(name)
        return np.asarray(v, dtype=np.float64) if v and len(v) == n else np.full(n, NAN)

    return {
        "t_s": (np.asarray(t, dtype=np.float64) - t0) / 1e9,
        "power_w": series("power_w"),
        "util_pct": series("util_pct"),
    }


def serving_summary(run: dict[str, Any], labels: dict[str, str], kv: int | None) -> ServingSummary:
    s = run["summary"]
    cfg = run["config"]
    load = cfg["load"]
    thr = s.get("throughput") or {}
    em = (run.get("engine_metrics") or {}).get("stats") or {}
    gpu = run.get("gpu") or {}
    rate = float(load.get("rate") or math.inf)
    arrival = labels["arrival"]
    return ServingSummary(
        engine=labels["engine"],
        engine_version=str(run["server"].get("engine_version", "unknown")),
        workload=labels["workload"],
        arrival=arrival,
        offered_rps=None if arrival in ("burst", "trace", "closed") or math.isinf(rate) else rate,
        concurrency=load.get("concurrency"),
        time_scale=float(load["time_scale"]) if arrival == "trace" else None,
        requests=int(s["requests"]["total"]),
        ok=int(s["requests"]["ok"]),
        failed=int(s["requests"]["failed"]),
        duration_s=float(s.get("duration_s", 0.0)),
        achieved_rps=float(thr.get("requests_per_s", 0.0)),
        output_tok_s=float(thr.get("output_tokens_per_s", 0.0)),
        input_tok_s=float(thr.get("input_tokens_per_s", 0.0)),
        goodput_rps=thr.get("goodput_requests_per_s"),
        slo=thr.get("slo"),
        ttft_ms=_dist(s.get("ttft_ms")),
        tpot_ms=_dist(s.get("tpot_ms")),
        itl_ms=_dist(s.get("itl_ms")),
        e2e_ms=_dist(s.get("e2e_ms")),
        prompt_tokens_mean=(run.get("workload") or {}).get("stats", {}).get("prompt_tokens_mean"),
        output_tokens_mean=(s.get("tokens") or {}).get("output_tokens_mean"),
        kv_capacity_tokens=kv,
        kv_usage_max=em.get("kv_usage_max"),
        running_mean=em.get("running_mean"),
        running_max=em.get("running_max"),
        waiting_max=em.get("waiting_max"),
        preemptions=em.get("preemptions_delta"),
        prefix_hit_rate=em.get("prefix_hit_rate"),
        gpu_power_w_mean=gpu.get("power_w_mean"),
        gpu_util_pct_mean=gpu.get("util_pct_mean"),
        joules_per_output_token=gpu.get("joules_per_output_token"),
        dispatch_lag_p99_ms=((s.get("client") or {}).get("dispatch_lag_ms") or {}).get("p99"),
    )


def read_records(path: Path) -> list[dict[str, Any]]:
    """Measured (non-warmup) request records of one llmbench run."""
    with gzip.open(path, "rb") as fh:
        return [r for line in fh if not (r := orjson.loads(line))["warmup"]]


def add_serving_run(
    writer: StudyWriter, rec: RunRecord, data: dict[str, Any], records: list[dict[str, Any]]
) -> None:
    """Add a serving run with its per-request rows and telemetry."""
    writer.add_run(rec)
    writer.add_rows("requests", rec.run_id, request_columns(records))
    t0 = min(r["scheduled_ns"] for r in records)
    if (ets := _engine_ts(data, t0)) is not None:
        writer.add_rows("engine_ts", rec.run_id, ets)
    if (gts := _gpu_ts(data, t0)) is not None:
        writer.add_rows("gpu_ts", rec.run_id, gts)


def is_run_file(d: dict[str, Any]) -> bool:
    return isinstance(d, dict) and {"config", "environment", "server", "summary"} <= d.keys()


def import_llmbench(src: Path, study: str) -> tuple[StudyWriter, ImportReport]:
    writer = StudyWriter(study)
    report = ImportReport()
    for tag_dir in sorted(p for p in src.iterdir() if p.is_dir()):
        tag = tag_dir.name
        if tag.startswith("_") or tag.startswith("smoke") or tag == "client_overhead":
            report.skip(
                tag_dir, src, "not a measurement configuration (failed, smoke or client test)"
            )
            continue
        node = tag_dir / "node.txt"
        jobs = parse_node_txt(node.read_text()) if node.exists() else {}
        for exp_dir in sorted(p for p in tag_dir.iterdir() if p.is_dir()):
            _import_experiment(writer, report, src, tag, exp_dir, jobs)
    return writer, report


def _import_experiment(
    writer: StudyWriter,
    report: ImportReport,
    src: Path,
    tag: str,
    exp_dir: Path,
    jobs: dict[str, JobInfo],
) -> None:
    exp = exp_dir.name
    study = writer.study
    probe_ids: list[str] = []
    capacity: dict[str, Any] | None = None
    for f in sorted(exp_dir.glob("*.json")):
        stem = f.name.removesuffix(".json")
        short = stem.removeprefix(f"{tag}_")
        data = json.loads(f.read_text())  # run files contain Infinity, which orjson rejects
        if stem.endswith("_capacity"):
            capacity = data
            continue
        if stem.endswith("_sweep") or not is_run_file(data):
            report.skip(f, src, "aggregate file or not an llmbench run file")
            continue
        recs_path = f.with_name(f"{stem}.records.jsonl.gz")
        if not recs_path.exists():
            report.skip(f, src, "no per-request records")
            continue
        run_id = f"{study}/{tag}/{exp}/{short}"
        env = data["environment"]
        job = jobs.get(str(env.get("slurm_job_id")))
        hw = hardware_from_env(env, job)
        labels = _labels(tag, exp, short, data["config"], data["server"], hw)
        scenario, variant = scenario_for(labels)
        kv_key = f"prefix_{labels['cache']}" if exp == "prefix" else "main"
        kv = job.kv_tokens.get(kv_key) if job else None
        records = read_records(recs_path)
        rec = RunRecord(
            run_id=run_id,
            kind="serving",
            study=study,
            experiment=exp,
            scenario=scenario,
            variant=variant,
            repeat=int(labels["repeat"]) if "repeat" in labels else None,
            created_at=env["timestamp_utc"],
            labels=labels,
            hardware=hw,
            software={
                "engine": labels["engine"],
                "engine_version": str(data["server"].get("engine_version")),
                "llmbench": str(env.get("llmbench_version")),
                "python": str(env.get("python")),
            },
            model=ModelRef(id=data["config"]["model"], precision=labels["precision"]),
            config=scrub(data["config"]),
            config_hash=config_hash(_measurement_config(data)),
            provenance=Provenance(
                origin="llmbench",
                repo=REPO,
                commit=env.get("git_sha"),
                path=str(f.relative_to(src)),
                job_id=str(env["slurm_job_id"]) if env.get("slurm_job_id") else None,
                importer=IMPORTER,
            ),
            serving=serving_summary(data, labels, kv),
        )
        add_serving_run(writer, rec, data, records)
        report.imported.append(str(f.relative_to(src)))
        if exp.startswith("cap_"):
            probe_ids.append(run_id)
    if capacity is not None:
        writer.capacity.append(_capacity(study, tag, exp, capacity, probe_ids))


def _capacity(
    study: str, tag: str, exp: str, data: dict[str, Any], probe_ids: list[str]
) -> CapacitySearch:
    cfg = data["config"]
    at = (data.get("at_capacity") or {}).get("name")
    br = data.get("bracket")
    return CapacitySearch(
        search_id=f"{study}/{tag}/{exp}",
        study=study,
        labels={
            "engine": str(cfg.get("tags", {}).get("engine", "")),
            "precision": str(cfg.get("tags", {}).get("quant", "bf16")),
            "model": short_model(cfg["model"]),
            "workload": str(cfg["workload"]["dataset"]),
            "search": exp,
            "config": tag,
        },
        constraints=list(data.get("constraints") or []),
        capacity_rps=data.get("capacity_rps"),
        bracket=(float(br[0]), float(br[1])) if br and len(br) == 2 else None,
        saturation_rps=data.get("saturation_rps"),
        at_capacity_run_id=f"{study}/{tag}/{exp}/{at.removeprefix(f'{tag}_')}" if at else None,
        probe_run_ids=sorted(probe_ids),
    )
