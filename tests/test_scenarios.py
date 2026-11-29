from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from benchx.engines import ENGINES, render_args
from benchx.scenario import Scenario, load_all, load_scenario, resolve
from benchx.site import load_site
from benchx.slurm import pack, render
from tests.conftest import ROOT

SCENARIOS = load_all(ROOT / "scenarios")


def test_twenty_scenarios_all_resolve() -> None:
    assert len(SCENARIOS) == 20
    assert sum(1 for s in SCENARIOS.values() if s.results is None) == 16
    for sc in SCENARIOS.values():
        hashes = {resolve(sc, v, 1).hash for v in sc.variants}
        assert len(hashes) == len(sc.variants), sc.id


def test_repeats_draw_fresh_prompts_and_hash_differently() -> None:
    sc = SCENARIOS["h200-qwen3-8b-chat-vllm"]
    r1, r2 = resolve(sc, "baseline", 1), resolve(sc, "baseline", 2)
    assert r1.workload["seed"] != r2.workload["seed"]
    assert r1.hash != r2.hash
    assert resolve(sc, "baseline", 1).hash == r1.hash


def test_variant_overlays_engine_args() -> None:
    sc = SCENARIOS["h200-qwen3-32b-chat-vllm"]
    fp8 = resolve(sc, "fp8-eagle3", 1)
    assert fp8.engine_args["quantization"] == "fp8"
    assert fp8.engine_args["speculative-config"]["method"] == "eagle3"
    assert fp8.engine_args["max-model-len"] == 8192
    tp2 = resolve(sc, "tp2", 1)
    assert tp2.gpus == 2
    assert "--tensor-parallel-size" in ENGINES["vllm"].command(tp2, 9000)


def test_engine_commands() -> None:
    v = resolve(SCENARIOS["h200-qwen3-8b-chat-vllm"], "eagle3", 1)
    cmd = ENGINES["vllm"].command(v, 9000)
    assert cmd[:3] == ["vllm", "serve", "Qwen/Qwen3-8B"]
    assert cmd[cmd.index("--revision") + 1] == v.model.revision
    spec = cmd[cmd.index("--speculative-config") + 1]
    assert spec.startswith("{") and '"method":"eagle3"' in spec
    s = resolve(SCENARIOS["h200-qwen3-8b-chat-sglang"], "baseline", 1)
    scmd = ENGINES["sglang"].command(s, 9000)
    assert "--enable-metrics" in scmd and "--context-length" in scmd


def test_render_args() -> None:
    assert render_args({"a": True, "b": False, "c": 3, "d": {"x": 1}}) == [
        "--a",
        "--c",
        "3",
        "--d",
        '{"x":1}',
    ]


def _base_doc() -> dict:
    return yaml.safe_load((ROOT / "scenarios" / "h200-qwen3-8b-chat-vllm.yaml").read_text())


def test_baseline_may_not_override() -> None:
    doc = _base_doc()
    doc["variants"]["baseline"]["engine_args"] = {"quantization": "fp8"}
    with pytest.raises(ValidationError, match="engine's defaults"):
        Scenario.model_validate(doc)


def test_chat_needs_text_and_trace_needs_speeds() -> None:
    doc = _base_doc()
    doc["workload"]["dataset"] = "random"
    with pytest.raises(ValidationError, match="text dataset"):
        Scenario.model_validate(doc)
    doc = _base_doc()
    doc["workload"]["arrival"] = "trace"
    with pytest.raises(ValidationError, match="time_scales"):
        Scenario.model_validate(doc)


def test_revision_must_be_pinned() -> None:
    doc = _base_doc()
    doc["model"]["revision"] = "main"
    with pytest.raises(ValidationError, match="40-character"):
        Scenario.model_validate(doc)


def test_file_name_must_match_id(tmp_path: Path) -> None:
    doc = _base_doc()
    (tmp_path / "other.yaml").write_text(yaml.safe_dump(doc))
    with pytest.raises(ValueError, match="must match the file name"):
        load_scenario(tmp_path / "other.yaml")


def test_slurm_jobs_fit_limits_and_split_gpu_counts() -> None:
    site = load_site(ROOT / "sites" / "explorer.yaml")
    sc = SCENARIOS["h200-qwen3-32b-chat-sglang"]
    runs = [resolve(sc, v, 1) for v in sc.variants]
    jobs = pack(runs, site)
    assert {j.gpus for j in jobs} == {1, 2}
    for j in jobs:
        cap = 8 * 60 if j.gpus == 1 else 2 * 60
        assert j.minutes <= cap
        text = render(j, site, scenario_file="s.yaml", site_file="x.yaml", out="/o", logs="/l")
        assert f"--gres=gpu:h200:{j.gpus}" in text
        assert ("--partition=gpu-short" in text) == (j.gpus == 2)
        assert text.count("benchx run") == len(j.runs)
