from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from benchx.checks import check_results
from benchx.importers.llmbench import import_llmbench, parse_node_txt, request_columns
from benchx.store import read_capacity, read_runs, read_table
from tests.conftest import make_record


def test_request_columns_follow_llmbench_definitions() -> None:
    r = make_record(0, 100.0, queue_ms=0.5, ttft_ms=30.0, gap_ms=4.0, out=6, prompt=77)
    cols = request_columns([r])
    assert cols["ttft_ms"][0] == pytest.approx(30.0)
    assert cols["ttft_service_ms"][0] == pytest.approx(29.5)
    # five gaps of 4 ms between six chunks, divided by (6 - 1) tokens
    assert cols["tpot_ms"][0] == pytest.approx(4.0)
    assert cols["e2e_ms"][0] == pytest.approx(30.0 + 5 * 4.0 + 1.0)
    assert cols["itl_max_ms"][0] == pytest.approx(4.0)
    assert cols["dispatch_lag_ms"][0] == pytest.approx(0.5)
    assert (cols["in_tok"][0], cols["out_tok"][0], cols["chunks"][0]) == (77, 6, 6)
    assert cols["error"][0] == 0
    assert cols["t_s"][0] == 0.0


def test_failed_requests_keep_a_row_without_latencies() -> None:
    cols = request_columns([make_record(0, 0.0), make_record(1, 50.0, error="timeout")])
    assert cols["error"].tolist() == [0, 3]
    assert math.isnan(cols["ttft_ms"][1]) and math.isnan(cols["tpot_ms"][1])
    assert cols["t_s"][1] == pytest.approx(0.05)


def test_single_token_reply_has_no_tpot() -> None:
    cols = request_columns([make_record(0, 0.0, out=1)])
    assert math.isnan(cols["tpot_ms"][0])
    assert cols["ttft_ms"][0] == pytest.approx(20.0)


def test_node_txt_is_split_by_job() -> None:
    text = (
        "host=a job=1 engine=vllm\nModel name:   CPU A\nkv_tokens_main=10\n"
        "host=b job=2 engine=vllm\nkv_tokens_prefix_on=20\nkv_tokens_prefix_off=21\n"
    )
    jobs = parse_node_txt(text)
    assert (
        jobs["1"].host == "a" and jobs["1"].cpu == "CPU A" and jobs["1"].kv_tokens == {"main": 10}
    )
    assert jobs["2"].kv_tokens == {"prefix_on": 20, "prefix_off": 21}


def test_import_round_trip(llmbench_src: Path, tmp_path: Path) -> None:
    writer, report = import_llmbench(llmbench_src, "t")
    out = tmp_path / "results"
    writer.write(out, provenance={"importer": "test"})
    runs = {r.run_id: r for r in read_runs(out)}
    assert set(runs) == {
        "t/vllm_qwen2.5-7b_bf16/sweep/rate16",
        "t/vllm_qwen2.5-7b_bf16/sweep/rateinf",
        "t/vllm_qwen2.5-7b_bf16/cap_interactive/cap_interactive_probe00_rate70",
    }
    r16 = runs["t/vllm_qwen2.5-7b_bf16/sweep/rate16"]
    assert r16.serving is not None
    assert r16.serving.offered_rps == 16.0 and r16.serving.arrival == "poisson"
    assert (r16.serving.requests, r16.serving.ok, r16.serving.failed) == (41, 40, 1)
    assert r16.serving.kv_capacity_tokens == 2241536
    assert r16.hardware.gpu_name == "NVIDIA H200" and r16.hardware.gpu_memory_gib == 140.4
    assert r16.hardware.cpu == "INTEL(R) XEON(R) GOLD 6548Y+"
    assert (r16.scenario, r16.variant) == ("h200-qwen2.5-7b-sharegpt-vllm", "baseline")
    assert r16.config["workload"]["path"] == "/scratch/$USER/data.json"
    burst = runs["t/vllm_qwen2.5-7b_bf16/sweep/rateinf"].serving
    assert burst is not None and burst.offered_rps is None and burst.arrival == "burst"

    req = read_table(out, "requests")
    assert req is not None and req.num_rows == 41 + 30 + 41  # warmup rows dropped
    eng = read_table(out, "engine_ts")
    assert eng is not None and np.isnan(eng.column("gen_tok_s").to_numpy()[0])
    assert eng.column("gen_tok_s").to_numpy()[1] == pytest.approx(80.0)

    (cap,) = read_capacity(out)
    assert cap.capacity_rps == 70.0 and cap.bracket == (70.0, 72.0)
    assert (
        cap.at_capacity_run_id
        == "t/vllm_qwen2.5-7b_bf16/cap_interactive/cap_interactive_probe00_rate70"
    )
    assert [p for p, _ in report.skipped] == [
        "vllm_qwen2.5-7b_bf16/sweep/vllm_qwen2.5-7b_bf16_sweep.json"
    ]
    assert check_results(out) == []


def test_check_catches_a_definition_drift(llmbench_src: Path, tmp_path: Path) -> None:
    """If the importer's TTFT disagreed with the producer's summary, the check must fail."""
    import benchx.importers.llmbench as mod

    original = mod.request_columns

    def drifted(records: list[dict[str, object]]) -> dict[str, np.ndarray]:
        cols = original(records)  # type: ignore[arg-type]
        cols["ttft_ms"] = cols["ttft_service_ms"]  # measure from send instead of arrival
        return cols

    mod.request_columns = drifted  # type: ignore[assignment]
    try:
        writer, _ = import_llmbench(llmbench_src, "t")
    finally:
        mod.request_columns = original  # type: ignore[assignment]
    out = tmp_path / "results"
    writer.write(out, provenance={})
    problems = check_results(out)
    assert any("ttft_ms p50" in p for p in problems)


def test_writes_are_deterministic(llmbench_src: Path, tmp_path: Path) -> None:
    def snapshot(d: Path) -> dict[str, bytes]:
        return {str(p.relative_to(d)): p.read_bytes() for p in sorted(d.rglob("*")) if p.is_file()}

    snaps = []
    for name in ("a", "b"):
        writer, _ = import_llmbench(llmbench_src, "t")
        writer.write(tmp_path / name, provenance={})
        snaps.append(snapshot(tmp_path / name))
    assert snaps[0] == snaps[1]
