from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

MS = 1_000_000  # ns per ms


def make_record(
    i: int,
    sched_ms: float,
    *,
    queue_ms: float = 0.2,
    ttft_ms: float = 20.0,
    gap_ms: float = 5.0,
    out: int = 8,
    prompt: int = 100,
    error: str = "",
    warmup: bool = False,
) -> dict[str, Any]:
    base = 10**15
    sched = base + int(sched_ms * MS)
    sent = sched + int(queue_ms * MS)
    first = sched + int(ttft_ms * MS) if not error else 0
    chunks = [first + int(k * gap_ms * MS) for k in range(out)] if not error else []
    end = chunks[-1] + MS if chunks else sent + 3 * MS
    return {
        "id": i,
        "prompt_tokens": prompt,
        "max_tokens": out,
        "scheduled_ns": sched,
        "sent_ns": sent,
        "first_token_ns": first,
        "end_ns": end,
        "chunk_ns": chunks,
        "chunk_chars": [1] * len(chunks),
        "usage_prompt_tokens": prompt if not error else -1,
        "usage_completion_tokens": out if not error else -1,
        "client_completion_tokens": -1,
        "status": 200 if not error else 503,
        "error": error,
        "error_detail": "",
        "worker": 0,
        "warmup": warmup,
        "tags": {},
    }


def _describe(x: np.ndarray) -> dict[str, Any]:
    if x.size == 0:
        return {"n": 0}
    return {
        "n": int(x.size),
        "mean": float(x.mean()),
        **{f"p{p:g}": float(np.percentile(x, p)) for p in (50, 90, 95, 99, 99.9)},
        "ci95": {},
    }


def write_llmbench_run(
    exp_dir: Path, name: str, records: list[dict[str, Any]], *, rate: float, tag: str
) -> None:
    measured = [r for r in records if not r["warmup"]]
    ok = [r for r in measured if not r["error"]]
    ttft = np.array([(r["first_token_ns"] - r["scheduled_ns"]) / MS for r in ok])
    e2e = np.array([(r["end_ns"] - r["scheduled_ns"]) / MS for r in ok])
    tpot = np.array(
        [
            (r["chunk_ns"][-1] - r["first_token_ns"]) / MS / (r["usage_completion_tokens"] - 1)
            for r in ok
        ]
    )
    t0 = min(r["scheduled_ns"] for r in measured)
    run = {
        "schema_version": 1,
        "name": name,
        "config": {
            "base_url": "http://127.0.0.1:1",
            "model": "Qwen/Qwen2.5-7B-Instruct",
            "backend": "completions",
            "workload": {"dataset": "sharegpt", "path": "/scratch/someone/data.json", "seed": 1},
            "load": {"arrival": "poisson", "rate": rate, "time_scale": 1.0, "workers": 1},
            "sampling": {"temperature": 0.0},
            "slo": None,
            "name": name,
            "tags": {"engine": tag.split("_")[0], "quant": tag.rsplit("_", 1)[1]},
        },
        "environment": {
            "llmbench_version": "1.0.0",
            "git_sha": None,
            "timestamp_utc": "2026-11-22T08:00:00+00:00",
            "hostname": "node1",
            "python": "3.13.5",
            "gpus": ["NVIDIA H200, 570.86.15, 143771 MiB"],
            "slurm_job_id": "42",
        },
        "server": {"engine": tag.split("_")[0], "engine_version": "0.34.0", "max_model_len": 8192},
        "workload": {"stats": {"prompt_tokens_mean": 100.0}},
        "summary": {
            "requests": {"total": len(measured), "ok": len(ok), "failed": len(measured) - len(ok)},
            "duration_s": 1.0,
            "throughput": {
                "requests_per_s": 1.0,
                "output_tokens_per_s": 8.0,
                "input_tokens_per_s": 100.0,
            },
            "ttft_ms": _describe(ttft),
            "tpot_ms": _describe(tpot),
            "itl_ms": _describe(np.array([5.0])),
            "e2e_ms": _describe(e2e),
            "tokens": {"output_tokens_mean": 8.0},
        },
        "engine_metrics": {
            "t_ns": [t0, t0 + 10**9],
            "series": {
                "running": [1, 2],
                "waiting": [0, 0],
                "kv_usage": [0.1, 0.2],
                "generation_tokens_total": [0, 80],
                "prompt_tokens_total": [0, 1000],
            },
            "stats": {"kv_usage_max": 0.2},
        },
        "gpu": {"t_ns": [t0, t0 + 5 * 10**8], "power_w": [300.0, 310.0], "util_pct": [90.0, 95.0]},
    }
    exp_dir.mkdir(parents=True, exist_ok=True)
    (exp_dir / f"{name}.json").write_text(json.dumps(run))
    with gzip.open(exp_dir / f"{name}.records.jsonl.gz", "wt") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")


@pytest.fixture
def llmbench_src(tmp_path: Path) -> Path:
    """A small llmbench result tree: one configuration, two sweep points, a capacity search."""
    src = tmp_path / "llmbench"
    tag = "vllm_qwen2.5-7b_bf16"
    cfg = src / tag
    cfg.mkdir(parents=True)
    (cfg / "node.txt").write_text(
        "host=d1 job=42 engine=vllm model=Qwen/Qwen2.5-7B-Instruct quant=bf16\n"
        "engine_version=0.34.0\nNVIDIA H200, 570.86.15, 143771 MiB\n"
        "Model name:                         INTEL(R) XEON(R) GOLD 6548Y+\n"
        "kv_tokens_main=2241536\n"
    )
    recs = [make_record(0, 0, warmup=True)]
    recs += [make_record(i, 10.0 * i, ttft_ms=20 + i, out=4 + i % 5) for i in range(1, 41)]
    recs.append(make_record(41, 420.0, error="timeout"))
    write_llmbench_run(cfg / "sweep", f"{tag}_rate16", recs, rate=16.0, tag=tag)
    write_llmbench_run(
        cfg / "sweep",
        f"{tag}_rateinf",
        [make_record(i, 0.0) for i in range(30)],
        rate=float("inf"),
        tag=tag,
    )
    write_llmbench_run(
        cfg / "cap_interactive", f"{tag}_cap_interactive_probe00_rate70", recs, rate=70.0, tag=tag
    )
    (cfg / "cap_interactive" / f"{tag}_cap_interactive_capacity.json").write_text(
        json.dumps(
            {
                "name": f"{tag}_cap_interactive",
                "config": {
                    "model": "Qwen/Qwen2.5-7B-Instruct",
                    "workload": {"dataset": "sharegpt"},
                    "tags": {"engine": "vllm", "quant": "bf16"},
                },
                "constraints": ["ttft_p99<=500ms"],
                "capacity_rps": 70.0,
                "bracket": [70.0, 72.0],
                "saturation_rps": 65.0,
                "at_capacity": {"name": f"{tag}_cap_interactive_probe00_rate70"},
            }
        )
    )
    (cfg / "sweep" / f"{tag}_sweep.json").write_text(json.dumps({"name": tag, "points": []}))
    return src
