"""Serving scenarios: declarative, versioned benchmark configurations (``scenarios/*.yaml``).

A scenario fixes the model (by revision), hardware, engine, workload, load ladder and analysis
protocol, and declares variants: the baseline (engine defaults) and the candidate tunings, each an
overlay on the engine configuration. :func:`resolve` turns (scenario, variant, repeat) into one
concrete :class:`ResolvedRun` whose canonical JSON is hashed; the hash is stored with every
result, so a published number always points at exactly one configuration.

Scenario files are site-independent. Where images, models and datasets live on a given machine
is a :class:`Site` (``sites/*.yaml``).
"""

from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from benchx.contracts import config_hash

DATASETS = ("random", "prefix", "sharegpt", "azure-code", "azure-conv", "mooncake-toolagent")
# llmbench's --dataset names for the scenario dataset ids above
LLMBENCH_DATASET = {
    "random": "random",
    "prefix": "prefix",
    "sharegpt": "sharegpt",
    "azure-code": "azure",
    "azure-conv": "azure",
    "mooncake-toolagent": "mooncake",
}
# Only real text makes speculative decoding meaningful: acceptance on random tokens is noise.
TEXT_DATASETS = ("sharegpt",)


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ModelSpec(_Strict):
    id: str = Field(description="Hugging Face repository id")
    revision: str = Field(description="Commit of the model repository (40 hex characters)")

    @field_validator("revision")
    @classmethod
    def _sha(cls, v: str) -> str:
        if len(v) != 40 or any(c not in "0123456789abcdef" for c in v):
            raise ValueError("pin the model to a full 40-character commit")
        return v


class HardwareSpec(_Strict):
    gpu: Literal["H200", "A100-80GB", "A100-40GB", "fake"]
    count: int = Field(default=1, ge=1, le=2, description="GPUs for the baseline")


class EngineSpec(_Strict):
    name: Literal["vllm", "sglang"]
    version: str = Field(description="Expected engine version; a run fails on mismatch")
    args: dict[str, Any] = Field(default_factory=dict, description="CLI flags without leading --")
    env: dict[str, str] = Field(default_factory=dict)


class WorkloadSpec(_Strict):
    dataset: Literal[
        "random", "prefix", "sharegpt", "azure-code", "azure-conv", "mooncake-toolagent"
    ]
    backend: Literal["completions", "chat"] = "completions"
    max_requests: int = Field(default=2000, ge=1, description="Cap per load point")
    input_len: str | None = None
    output_len: str | None = None
    max_input_len: int | None = None
    max_output_len: int | None = None
    num_prefixes: int | None = None
    prefix_len: int | None = None
    suffix_len: str | None = None
    arrival: Literal["poisson", "gamma", "trace"] = "poisson"
    cv: float = 1.0
    extra_body: dict[str, Any] = Field(default_factory=dict)
    seed: int = 0

    @model_validator(mode="after")
    def _chat_needs_text(self) -> WorkloadSpec:
        if self.backend == "chat" and self.dataset not in TEXT_DATASETS:
            raise ValueError("the chat backend needs a text dataset (sharegpt)")
        return self


class LoadSpec(_Strict):
    """A ladder of offered rates (open-loop arrivals), or of replay speeds for a trace."""

    rates: list[float] = Field(default_factory=list, description="Offered req/s; .inf = burst")
    time_scales: list[float] = Field(
        default_factory=list, description="Trace replay speed-ups (trace arrivals only)"
    )
    point_duration_s: float = 60.0
    min_requests: int = 100
    warmup_requests: int = 32
    workers: int = 4

    @field_validator("rates", "time_scales")
    @classmethod
    def _sorted(cls, v: list[float]) -> list[float]:
        if v != sorted(v) or len(set(v)) != len(v):
            raise ValueError("load points must be strictly increasing")
        return v

    @model_validator(mode="after")
    def _one_ladder(self) -> LoadSpec:
        if bool(self.rates) == bool(self.time_scales):
            raise ValueError("give exactly one of rates or time_scales")
        return self


class ProtocolSpec(_Strict):
    """How the baseline-versus-tuned comparison is made, fixed before any run.

    Two operating points: ``low`` is the lowest ladder rate (latency for a lightly loaded
    server); ``high`` is the highest ladder rate at which the baseline meets every
    ``slo_constraints`` term on the selection repeat (the most load it serves acceptably). At each
    point the tuned variant is the one with the lowest ``metric`` on the selection repeat; the
    reported reduction comes from the held-out repeat(s), with fresh prompts and a fresh engine,
    so picking the best of several variants does not inflate the result.
    """

    slo: str = Field(description="Per-request SLO, e.g. 'ttft<=500ms,tpot<=50ms'")
    slo_constraints: list[str] = Field(
        description="Run-level constraints defining 'meets the SLO', e.g. ['ttft_p99<=2s']"
    )
    metric: Literal["e2e_p50", "e2e_p90", "tpot_p50", "ttft_p50"] = "e2e_p50"
    selection_repeat: int = 1
    report_repeat: int = 2
    headline: bool = Field(default=True, description="Counts toward the cross-scenario headline")


class VariantSpec(_Strict):
    description: str
    engine_args: dict[str, Any] = Field(
        default_factory=dict, description="Merged into engine.args; a null value removes a flag"
    )
    engine_env: dict[str, str] = Field(default_factory=dict)
    gpus: int | None = Field(default=None, ge=1, le=2)
    workload: dict[str, Any] = Field(default_factory=dict)


class Scenario(_Strict):
    schema_version: Literal[1] = 1
    id: str
    title: str
    description: str
    hardware: HardwareSpec
    model: ModelSpec
    engine: EngineSpec
    workload: WorkloadSpec
    load: LoadSpec
    protocol: ProtocolSpec
    variants: dict[str, VariantSpec]
    results: str | None = Field(
        default=None, description="Study that holds this scenario's results, if imported"
    )

    @model_validator(mode="after")
    def _check(self) -> Scenario:
        if (self.workload.arrival == "trace") != bool(self.load.time_scales):
            raise ValueError("trace arrivals use load.time_scales; other arrivals use load.rates")
        base = self.variants.get("baseline")
        if base is None:
            raise ValueError("every scenario needs a 'baseline' variant")
        if base.engine_args or base.engine_env or base.workload or base.gpus:
            raise ValueError("the baseline is the engine's defaults: it may not override anything")
        return self


class ResolvedRun(_Strict):
    """Everything needed to execute one (scenario, variant, repeat), site-independent."""

    scenario: str
    variant: str
    repeat: int
    gpu: str
    gpus: int
    model: ModelSpec
    engine: str
    engine_version: str
    engine_args: dict[str, Any]
    engine_env: dict[str, str]
    workload: dict[str, Any]
    load: dict[str, Any]
    slo: str

    @property
    def hash(self) -> str:
        return config_hash(self.model_dump(mode="json"))

    @property
    def tag(self) -> str:
        return f"{self.scenario}/{self.variant}/r{self.repeat}"


def load_scenario(path: Path) -> Scenario:
    data = yaml.safe_load(path.read_text())
    sc = Scenario.model_validate(data)
    if sc.id != path.stem:
        raise ValueError(f"{path}: id {sc.id!r} must match the file name")
    return sc


def load_all(root: Path) -> dict[str, Scenario]:
    return {p.stem: load_scenario(p) for p in sorted(root.glob("*.yaml"))}


def _merge_args(base: dict[str, Any], over: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in over.items():
        if v is None:
            out.pop(k, None)
        else:
            out[k] = copy.deepcopy(v)
    return out


def resolve(sc: Scenario, variant: str, repeat: int) -> ResolvedRun:
    if variant not in sc.variants:
        raise KeyError(f"{sc.id} has no variant {variant!r}; have {sorted(sc.variants)}")
    v = sc.variants[variant]
    workload = sc.workload.model_dump(mode="json")
    for k, val in v.workload.items():
        if k not in workload:
            raise KeyError(f"{sc.id}/{variant}: unknown workload field {k!r}")
        workload[k] = val
    WorkloadSpec.model_validate(workload)
    # Repeat k > 1 draws fresh prompts and arrival times: an independent sample, not a replay.
    workload["seed"] = sc.workload.seed + 100 * (repeat - 1)
    load = sc.load.model_dump(mode="json")
    load["rates"] = ["inf" if math.isinf(r) else r for r in sc.load.rates]
    if v.workload.get("arrival") == "trace" and not sc.load.time_scales:
        raise ValueError(f"{sc.id}/{variant}: trace arrivals need load.time_scales")
    return ResolvedRun(
        scenario=sc.id,
        variant=variant,
        repeat=repeat,
        gpu=sc.hardware.gpu,
        gpus=v.gpus or sc.hardware.count,
        model=sc.model,
        engine=sc.engine.name,
        engine_version=sc.engine.version,
        engine_args=_merge_args(sc.engine.args, v.engine_args),
        engine_env={**sc.engine.env, **v.engine_env},
        workload=workload,
        load=load,
        slo=sc.protocol.slo,
    )
