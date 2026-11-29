from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np
import pyarrow.ipc as ipc
import pytest
from pydantic import ValidationError

from benchx.build import build
from benchx.checks import check_results
from benchx.contracts import RunRecord
from benchx.importers.llmbench import import_llmbench
from benchx.schemagen import write as write_schema
from benchx.scrub import find_leaks, scrub, scrub_str
from benchx.store import StudyWriter, read_runs
from tests.conftest import RESULTS, ROOT


@pytest.fixture
def results(llmbench_src: Path, tmp_path: Path) -> Path:
    writer, _ = import_llmbench(llmbench_src, "t")
    out = tmp_path / "results"
    writer.write(out, provenance={})
    return out


def _read_column(out: Path, entry: dict[str, str]) -> np.ndarray:
    data = (out / entry["path"]).read_bytes()
    assert data[:2] == b"\x1f\x8b"
    table = ipc.open_stream(gzip.decompress(data)).read_all()
    return table.column(0).to_numpy()


def test_build_slices_match_the_store(results: Path, tmp_path: Path) -> None:
    out = tmp_path / "data"
    manifest = build(results, out)
    assert manifest["counts"]["requests_rows"] == 112
    runs = json.loads(gzip.decompress((out / manifest["files"]["runs"]["path"]).read_bytes()))
    (part,) = manifest["tables"]["requests"]
    ttft = _read_column(out, part["columns"]["ttft_ms"])
    assert ttft.dtype == np.float32 and ttft.size == part["rows"]
    for run in runs:
        a, b = run["rows"]["requests"]
        rec = RunRecord.model_validate({k: v for k, v in run.items() if k != "rows"})
        assert rec.serving is not None and b - a == rec.serving.requests
        ok = ttft[a:b][~np.isnan(ttft[a:b])]
        assert np.percentile(ok.astype(np.float64), 50) == pytest.approx(
            rec.serving.ttft_ms.p50, rel=1e-5
        )


def test_build_is_deterministic(results: Path, tmp_path: Path) -> None:
    a = build(results, tmp_path / "a")
    b = build(results, tmp_path / "b")
    assert a == b
    files_a = {
        p.relative_to(tmp_path / "a"): p.read_bytes()
        for p in (tmp_path / "a").rglob("*")
        if p.is_file()
    }
    files_b = {
        p.relative_to(tmp_path / "b"): p.read_bytes()
        for p in (tmp_path / "b").rglob("*")
        if p.is_file()
    }
    assert files_a == files_b


def test_writer_rejects_bad_input(results: Path) -> None:
    run = next(read_runs(results))
    w = StudyWriter("t")
    w.add_run(run)
    with pytest.raises(ValueError, match=r"steps rows for .*: expected"):
        w.add_rows("steps", run.run_id, {"step": [1]})
    w.add_run(run)
    with pytest.raises(ValueError, match="duplicate run ids"):
        w.write(results.parent / "x", provenance={})
    with pytest.raises(ValueError, match="belongs to study"):
        StudyWriter("other").add_run(run)


def test_kind_and_summary_must_agree(results: Path) -> None:
    run = next(read_runs(results))
    doc = run.model_dump(mode="json")
    doc["kind"] = "training"
    with pytest.raises(ValidationError, match="training run needs"):
        RunRecord.model_validate(doc)


def test_scrub() -> None:
    assert scrub_str("/scratch/jdoe/x and /home/jdoe/y") == "/scratch/$USER/x and /home/$USER/y"
    assert scrub_str("/scratch/$USER/x") == "/scratch/$USER/x"
    assert scrub({"a": ["ran as jdoe"]}, users=["jdoe"]) == {"a": ["ran as $USER"]}


def test_find_leaks(tmp_path: Path) -> None:
    (tmp_path / "ok.json").write_text('{"p": "/scratch/$USER/x"}')
    (tmp_path / "bad.json").write_text('{"p": "/home/jdoe/x"}')
    assert find_leaks(tmp_path) == [str(tmp_path / "bad.json")]


def test_schema_files_are_current() -> None:
    assert write_schema(ROOT / "schema", check=True) == []


def test_committed_results_are_consistent() -> None:
    if not any(RESULTS.glob("*/runs.jsonl")):
        pytest.skip("no committed results")
    assert check_results(RESULTS) == []
