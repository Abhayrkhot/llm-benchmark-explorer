"""End to end on the fake engine: resolve, launch, measure, import, check, build."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from benchx.build import build
from benchx.checks import check_results
from benchx.importers.campaign import import_campaign
from benchx.runner import execute, smoke
from benchx.scenario import load_scenario, resolve
from benchx.site import load_site
from benchx.store import read_runs
from tests.conftest import ROOT

pytestmark = pytest.mark.skipif(shutil.which("llmbench") is None, reason="llmbench not installed")


def test_scenario_runs_end_to_end_on_the_fake_engine(tmp_path: Path) -> None:
    site = load_site(ROOT / "sites" / "fake.yaml")
    sc = load_scenario(ROOT / "scenarios" / "h200-qwen3-8b-chat-vllm.yaml")
    raw = tmp_path / "raw"
    for v in ("baseline", "fp8"):
        d = execute(smoke(resolve(sc, v, 1)), site, raw, gpu_monitor=False)
        assert (d / "DONE").exists(), (d / "FAILED").read_text() if (d / "FAILED").exists() else ""
        meta = json.loads((d / "run.json").read_text())
        assert meta["engine"]["version"] == "fake"
        assert meta["config_hash"] == smoke(resolve(sc, v, 1)).hash
    # rerunning a finished run is a no-op
    mtime = (raw / sc.id / "baseline" / "r1" / "DONE").stat().st_mtime
    execute(smoke(resolve(sc, "baseline", 1)), site, raw, gpu_monitor=False)
    assert (raw / sc.id / "baseline" / "r1" / "DONE").stat().st_mtime == mtime

    writer, _ = import_campaign(raw, "c")
    results = tmp_path / "results"
    writer.write(results, provenance={})
    runs = list(read_runs(results))
    assert {(r.variant, r.labels["rate"]) for r in runs} == {
        ("baseline", "4"),
        ("baseline", "8"),
        ("fp8", "4"),
        ("fp8", "8"),
    }
    assert all(r.scenario == sc.id and r.serving and r.serving.ok > 0 for r in runs)
    assert {r.labels["precision"] for r in runs} == {"bf16", "fp8"}
    assert check_results(results) == []
    manifest = build(results, tmp_path / "data")
    assert manifest["counts"]["serving_runs"] == 4


def test_engine_that_never_starts_is_recorded_as_failed(tmp_path: Path) -> None:
    from benchx.site import EngineImage, Site

    site = Site(
        name="broken",
        engines={"vllm": EngineImage(launcher="docker", image="no-such-image:0", engine="fake")},
        data_dir="/nonexistent",
    )
    sc = load_scenario(ROOT / "scenarios" / "h200-qwen3-8b-chat-vllm.yaml")
    import benchx.runner as runner

    old = runner.HEALTH_TIMEOUT_S
    runner.HEALTH_TIMEOUT_S = 5.0
    try:
        d = execute(smoke(resolve(sc, "baseline", 1)), site, tmp_path, gpu_monitor=False)
    finally:
        runner.HEALTH_TIMEOUT_S = old
    assert (d / "FAILED").exists() and not (d / "DONE").exists()
    writer, report = import_campaign(tmp_path, "c")
    assert writer.runs == [] and "failed run" in report.skipped[0][1]
