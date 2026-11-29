"""Data contracts: the one definition of a benchmark run that every other component reads.

The Pydantic models here are the source of truth. ``benchx schema`` exports them as JSON Schema
(``schema/run.schema.json``) and the web app generates its TypeScript types from that file, so
the Python importers, the dataset builder and the browser cannot silently disagree. CI fails if
the generated files drift from these models.

A run is one measured unit: one load point against one serving engine configuration, or one
training job. Bulk per-request, per-step and telemetry data live in columnar tables
(``benchx.tables``) keyed by ``run_id``; a :class:`RunRecord` holds identity, provenance,
configuration and summary statistics.
"""

from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime
from typing import Any, Final, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

SCHEMA_VERSION: Final = 1

Origin = Literal["benchx", "llmbench", "distributed-llm-training"]
Kind = Literal["serving", "training"]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Provenance(_Strict):
    """Where a record came from, precisely enough to find the original file again."""

    origin: Origin
    repo: str = Field(description="GitHub owner/name of the repository that produced the result")
    commit: str | None = Field(description="Commit of that repository the run used, if recorded")
    path: str = Field(description="Source file, relative to the origin's results directory")
    job_id: str | None = Field(default=None, description="Slurm job id, if any")
    importer: str = Field(description="Importer name and version, e.g. 'llmbench/1'")


class Hardware(_Strict):
    gpu_name: str
    gpu_count: int = Field(ge=0)
    gpu_memory_gib: float | None = None
    driver: str | None = None
    host: str | None = None
    cpu: str | None = None


class ModelRef(_Strict):
    id: str = Field(description="Hugging Face repository id")
    revision: str | None = Field(default=None, description="Commit of the model repository")
    precision: str = Field(description="Weights/compute precision, e.g. bf16, fp8, nf4+lora")


class Dist(_Strict):
    """Summary of one latency distribution in milliseconds.

    Percentiles use linear interpolation (numpy's default). ``ci95_*`` are distribution-free 95%
    intervals from binomial order statistics; absent when there are too few samples.
    """

    n: int = Field(ge=0)
    mean: float | None = None
    p50: float | None = None
    p90: float | None = None
    p95: float | None = None
    p99: float | None = None
    p999: float | None = None
    ci95_p50: tuple[float, float] | None = None
    ci95_p90: tuple[float, float] | None = None
    ci95_p99: tuple[float, float] | None = None


class ServingSummary(_Strict):
    engine: Literal["vllm", "sglang", "fake"]
    engine_version: str
    workload: str = Field(description="Workload generator: sharegpt, random, prefix, mooncake, ...")
    arrival: str = Field(description="poisson, gamma, constant, trace, closed, or burst")
    offered_rps: float | None = Field(
        description="Offered request rate; null for a burst (all requests at t=0) or closed loop"
    )
    concurrency: int | None = None
    time_scale: float | None = Field(default=None, description="Trace replay speed-up")
    requests: int = Field(ge=0, description="Measured requests (warmup excluded)")
    ok: int = Field(ge=0)
    failed: int = Field(ge=0)
    duration_s: float
    achieved_rps: float
    output_tok_s: float
    input_tok_s: float
    goodput_rps: float | None = None
    slo: str | None = None
    ttft_ms: Dist
    tpot_ms: Dist
    itl_ms: Dist
    e2e_ms: Dist
    prompt_tokens_mean: float | None = None
    output_tokens_mean: float | None = None
    kv_capacity_tokens: int | None = None
    kv_usage_max: float | None = None
    running_mean: float | None = None
    running_max: float | None = None
    waiting_max: float | None = None
    preemptions: float | None = None
    prefix_hit_rate: float | None = None
    gpu_power_w_mean: float | None = None
    gpu_util_pct_mean: float | None = None
    joules_per_output_token: float | None = None
    dispatch_lag_p99_ms: float | None = Field(
        default=None, description="Client self-check: scheduled vs actual send time, p99"
    )


class TrainingSummary(_Strict):
    status: Literal["ok", "oom"]
    backend: str = Field(description="single, ddp, fsdp1 or fsdp2")
    world_size: int = Field(ge=1)
    seq_len: int | None = None
    global_batch: int | None = None
    micro_batch: int | None = None
    accum_steps: int | None = None
    activation_checkpointing: bool | None = None
    peft: str | None = None
    steps: int | None = None
    timed_steps: int | None = None
    step_time_s_median: float | None = None
    fwd_s_median: float | None = None
    bwd_s_median: float | None = None
    opt_s_median: float | None = None
    tokens_per_s: float | None = None
    mfu: float | None = Field(default=None, description="Model FLOPs utilization, 0-1")
    hfu: float | None = Field(default=None, description="Hardware FLOPs utilization, 0-1")
    peak_alloc_gib: float | None = Field(default=None, description="Max over ranks")
    peak_reserved_gib: float | None = Field(default=None, description="Max over ranks")
    predicted_gib: float | None = Field(
        default=None, description="Analytical peak-memory prediction"
    )
    comm_s: float | None = Field(
        default=None, description="NCCL kernel time per step, max over ranks"
    )
    exposed_comm_s: float | None = Field(
        default=None,
        description="NCCL time with no compute kernel running, per step, max over ranks",
    )
    loss_first: float | None = None
    loss_last: float | None = None


class RunRecord(_Strict):
    schema_version: Literal[1] = SCHEMA_VERSION
    run_id: str = Field(description="Stable unique id: '<study>/<path inside the study>'")
    kind: Kind
    study: str = Field(description="A campaign of runs from one source, e.g. llmbench-h200")
    experiment: str = Field(
        description="Experiment within the study, e.g. sweep, capacity, scaling"
    )
    scenario: str | None = Field(default=None, description="Serving scenario id (scenarios/*.yaml)")
    variant: str | None = Field(
        default=None, description="Scenario variant, e.g. baseline or tuned"
    )
    repeat: int | None = None
    created_at: datetime
    labels: dict[str, str] = Field(description="Facet dimensions for filtering and grouping")
    hardware: Hardware
    software: dict[str, str]
    model: ModelRef
    config: dict[str, Any] = Field(description="The producing tool's configuration, paths scrubbed")
    config_hash: str = Field(description="sha256 of the canonical measurement configuration")
    provenance: Provenance
    serving: ServingSummary | None = None
    training: TrainingSummary | None = None

    @model_validator(mode="after")
    def _summary_matches_kind(self) -> RunRecord:
        if self.kind == "serving" and (self.serving is None or self.training is not None):
            raise ValueError("a serving run needs a serving summary and no training summary")
        if self.kind == "training" and (self.training is None or self.serving is not None):
            raise ValueError("a training run needs a training summary and no serving summary")
        return self


class CapacitySearch(_Strict):
    """Result of a capacity search: the highest offered rate whose run met every constraint.

    The probes themselves are ordinary serving runs (``probe_run_ids``); this record keeps the
    search's conclusion so it is not re-derived differently in each consumer.
    """

    schema_version: Literal[1] = SCHEMA_VERSION
    search_id: str = Field(description="'<study>/<path of the search>'")
    study: str
    labels: dict[str, str]
    constraints: list[str] = Field(description="Run-level constraints, e.g. ttft_p99<=500ms")
    capacity_rps: float | None = Field(description="Highest passing rate; null if none passed")
    bracket: tuple[float, float] | None = Field(
        description="Highest passing and lowest failing rate"
    )
    saturation_rps: float | None = Field(description="Completion rate of the saturation burst")
    at_capacity_run_id: str | None
    probe_run_ids: list[str]


def finite(obj: Any) -> Any:
    """Replace NaN and infinities with None, recursively: JSON has no spelling for them."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: finite(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [finite(v) for v in obj]
    return obj


def canonical_json(obj: Any) -> str:
    """Deterministic, standard JSON: sorted keys, no whitespace; NaN or infinity is an error."""
    return json.dumps(
        obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str, allow_nan=False
    )


def config_hash(obj: Any) -> str:
    return hashlib.sha256(canonical_json(obj).encode()).hexdigest()


SCHEMAS: dict[str, type[BaseModel]] = {"run": RunRecord, "capacity": CapacitySearch}


def json_schema(name: str) -> dict[str, Any]:
    schema = SCHEMAS[name].model_json_schema(mode="serialization")
    schema["$id"] = (
        f"https://github.com/Abhayrkhot/llm-benchmark-explorer/schema/{name}.schema.json"
    )
    schema["$schema"] = "https://json-schema.org/draft/2020-12/schema"
    return schema
