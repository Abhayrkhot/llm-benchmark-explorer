"""Golden tests: the imported training records reproduce numbers distributed-llm-training published.

Expected values are copied from that repository's README (generated tables "gen:scaling" and the
Phase 7 table, commit 6a07113). If the importer or the scaling rule drifts, these fail.
"""

from __future__ import annotations

import pytest

from benchx.derive import scaling_pairs
from benchx.importers.dlt import experiment_of, model_id, model_size
from benchx.store import read_runs
from tests.conftest import RESULTS

STUDY = "dlt-h200"

# (experiment, 2-GPU entry) -> (1-GPU entry, 1-GPU tokens/s, 2-GPU tokens/s, efficiency %)
PUBLISHED = {
    ("p3", "0p5b-ddp"): ("0p5b-single", 69_625, 134_817, 96.8),
    ("p3", "0p5b-fsdp2"): ("0p5b-fsdp2-1gpu", 69_579, 128_914, 92.6),
    ("p3", "1p5b-ddp"): ("1p5b-single", 33_744, 65_234, 96.7),
    ("p3", "1p5b-fsdp2"): ("1p5b-fsdp2-1gpu", 33_202, 66_534, 100.2),
    ("p3", "1p5b-fsdp2-ac"): ("1p5b-fsdp2-ac-1gpu", 28_191, 54_877, 97.3),
    ("p3", "3b-ddp"): ("3b-single", 17_216, 33_509, 97.3),
    ("p3", "3b-fsdp2"): ("3b-fsdp2-1gpu", 16_423, 33_188, 101.0),
    ("p3", "3b-fsdp2-ac"): ("3b-fsdp2-ac-1gpu", 13_693, 27_345, 99.9),
    ("p3", "7b-fsdp2-ac"): ("7b-fsdp2-ac-1gpu", 6_059, 12_558, 103.6),
    ("p7", "72b-ddp"): ("72b-single", 891, 1_735, 97.4),
    ("p7", "72b-fsdp1"): ("72b-single", 891, 1_226, 68.8),
}
NO_BASELINE = {("p3", "7b-fsdp2"), ("p3", "7b-fsdp2-ac-every"), ("p3", "14b-fsdp2-ac-every")}


@pytest.fixture(scope="module")
def pairs() -> dict[tuple[str, str], object]:
    if not (RESULTS / STUDY / "runs.jsonl").exists():
        pytest.skip("training results not imported")
    return {(p.experiment, p.entry): p for p in scaling_pairs(read_runs(RESULTS, STUDY))}


def test_published_scaling_table_is_reproduced(pairs: dict[tuple[str, str], object]) -> None:
    assert set(pairs) == set(PUBLISHED) | NO_BASELINE
    for key, (base, t1, t2, eff) in PUBLISHED.items():
        p = pairs[key]
        assert p.base_entry == base, key  # type: ignore[attr-defined]
        assert round(p.base_tokens_per_s) == t1, key  # type: ignore[attr-defined]
        assert round(p.tokens_per_s) == t2, key  # type: ignore[attr-defined]
        assert round(100 * p.efficiency, 1) == eff, key  # type: ignore[attr-defined]
    for key in NO_BASELINE:
        assert pairs[key].efficiency is None  # type: ignore[attr-defined]


def test_published_smoke_throughput() -> None:
    if not (RESULTS / STUDY / "runs.jsonl").exists():
        pytest.skip("training results not imported")
    smoke = sorted(
        round(r.training.tokens_per_s)
        for r in read_runs(RESULTS, STUDY)
        if r.experiment == "smoke" and r.training and r.training.tokens_per_s
    )
    assert smoke == [76_263, 143_924, 144_379]


@pytest.mark.parametrize(
    ("raw", "size"),
    [
        ("Qwen/Qwen2.5-0.5B", "0.5b"),
        ("Qwen/Qwen2.5-14B", "14b"),
        ("/scratch/$USER/dlt/models/qwen2.5-72b-nf4-bf16", "72b"),
        ("something-else", "unknown"),
    ],
)
def test_model_size(raw: str, size: str) -> None:
    assert model_size(raw) == size


def test_model_id_hides_local_paths() -> None:
    assert model_id("Qwen/Qwen2.5-7B") == "Qwen/Qwen2.5-7B"
    assert model_id("/scratch/$USER/dlt/models/qwen2.5-72b-nf4/") == "local/qwen2.5-72b-nf4"


@pytest.mark.parametrize(
    ("name", "exp"),
    [
        ("p3.0p5b-ddp.r0", "p3"),
        ("p4b.7b-hold.r1", "p4b"),
        ("det-ddp-full", "determinism"),
        ("x", "other"),
    ],
)
def test_experiment_of(name: str, exp: str) -> None:
    assert experiment_of(name) == exp
