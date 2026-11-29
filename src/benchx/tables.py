"""Columnar tables keyed by ``run_id``: per-request records, training steps and telemetry.

Each table is declared once here. The declaration produces the Arrow schema used for the Parquet
files in ``results/`` and for the browser's Arrow IPC partitions, and it is exported to
``schema/tables.json`` so the web app's column definitions are generated, not retyped.

Floating-point columns are float32: per-request latencies are milliseconds with 7 significant
digits, far finer than the clocks they come from. Missing values are NaN (floats) rather than
nulls so the browser can read columns as plain typed arrays.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pyarrow as pa

RUN_COLUMN = "run"  # dictionary-encoded run_id in every table


@dataclass(frozen=True)
class Column:
    name: str
    type: pa.DataType
    unit: str
    description: str

    def to_json(self) -> dict[str, str]:
        return {
            "name": self.name,
            "type": str(self.type),
            "unit": self.unit,
            "description": self.description,
        }


@dataclass(frozen=True)
class Table:
    name: str
    description: str
    columns: tuple[Column, ...]

    @property
    def schema(self) -> pa.Schema:
        return pa.schema(
            [pa.field(RUN_COLUMN, pa.dictionary(pa.int32(), pa.string()), nullable=False)]
            + [pa.field(c.name, c.type, nullable=False) for c in self.columns]
        )

    def to_json(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "columns": [
                {
                    "name": RUN_COLUMN,
                    "type": "dictionary<values=string, indices=int32>",
                    "unit": "",
                    "description": "run_id of the RunRecord this row belongs to",
                }
            ]
            + [c.to_json() for c in self.columns],
        }


F32 = pa.float32()

# Error codes for the ``error`` column of ``requests``; 0 means success.
ERROR_CODES: dict[str, int] = {
    "": 0,
    "http_status": 1,
    "connection_error": 2,
    "timeout": 3,
    "stream_incomplete": 4,
    "server_error_event": 5,
    "protocol_error": 6,
    "no_output": 7,
}

REQUESTS = Table(
    "requests",
    "One row per measured request (warmup excluded). Times are relative to the run's first "
    "scheduled arrival.",
    (
        Column("idx", pa.uint32(), "", "Request index within the run"),
        Column("t_s", F32, "s", "Scheduled arrival time"),
        Column("ttft_ms", F32, "ms", "Arrival to first output token (includes queueing)"),
        Column("ttft_service_ms", F32, "ms", "Request sent to first output token"),
        Column("tpot_ms", F32, "ms", "(last token - first token) / (output tokens - 1)"),
        Column("e2e_ms", F32, "ms", "Arrival to end of stream"),
        Column("itl_max_ms", F32, "ms", "Longest gap between consecutive token chunks"),
        Column("dispatch_lag_ms", F32, "ms", "Client send delay behind the schedule"),
        Column("in_tok", pa.uint32(), "tokens", "Prompt tokens (server-reported when available)"),
        Column("out_tok", pa.uint32(), "tokens", "Output tokens (server-reported when available)"),
        Column("chunks", pa.uint32(), "", "Streamed chunks carrying output"),
        Column("error", pa.uint8(), "", "0 = ok; see ERROR_CODES"),
        Column("http_status", pa.uint16(), "", "HTTP status code"),
    ),
)

STEPS = Table(
    "steps",
    "One row per optimizer step of a training run.",
    (
        Column("step", pa.uint32(), "", "Optimizer step"),
        Column("loss", F32, "", "Training loss"),
        Column("grad_norm", F32, "", "Gradient norm before clipping"),
        Column("lr", F32, "", "Learning rate"),
        Column("step_time_s", F32, "s", "Wall time of the step"),
        Column("fwd_s", F32, "s", "Forward time"),
        Column("bwd_s", F32, "s", "Backward time"),
        Column("opt_s", F32, "s", "Optimizer time"),
    ),
)

ENGINE_TS = Table(
    "engine_ts",
    "Serving engine telemetry scraped from /metrics, about once per second.",
    (
        Column("t_s", F32, "s", "Time since the run's first scheduled arrival"),
        Column("running", F32, "requests", "Requests in the running batch"),
        Column("waiting", F32, "requests", "Requests queued in the engine"),
        Column("kv_usage", F32, "fraction", "KV-cache blocks in use"),
        Column("gen_tok_s", F32, "tokens/s", "Generation throughput over the last interval"),
        Column("prompt_tok_s", F32, "tokens/s", "Prefill throughput over the last interval"),
    ),
)

GPU_TS = Table(
    "gpu_ts",
    "GPU power and utilization sampled with nvidia-smi during serving runs.",
    (
        Column("t_s", F32, "s", "Time since the run's first scheduled arrival"),
        Column("power_w", F32, "W", "Board power"),
        Column("util_pct", F32, "%", "GPU utilization"),
    ),
)

TABLES: dict[str, Table] = {t.name: t for t in (REQUESTS, STEPS, ENGINE_TS, GPU_TS)}


def tables_json() -> dict[str, Any]:
    return {
        "error_codes": ERROR_CODES,
        "tables": [t.to_json() for t in TABLES.values()],
    }
