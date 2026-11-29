"""Engine adapters: how to start, probe and identify vLLM, SGLang and the fake engine.

The command an adapter builds is the whole engine configuration: scenario args become CLI flags
(``{"max-model-len": 8192}`` -> ``--max-model-len 8192``; ``true`` -> a bare flag; dicts and
lists -> JSON). Tensor parallelism follows the run's GPU count unless the args set it.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    from benchx.scenario import ResolvedRun


def render_args(args: dict[str, Any]) -> list[str]:
    out: list[str] = []
    for key, val in sorted(args.items()):
        flag = f"--{key}"
        if val is True:
            out.append(flag)
        elif val is False or val is None:
            continue
        elif isinstance(val, (dict, list)):
            out += [flag, json.dumps(val, separators=(",", ":"), sort_keys=True)]
        else:
            out += [flag, str(val)]
    return out


class Engine(Protocol):
    @property
    def name(self) -> str: ...

    @property
    def health_path(self) -> str: ...

    @property
    def version_path(self) -> str: ...

    def command(self, run: ResolvedRun, port: int) -> list[str]: ...

    def parse_version(self, body: dict[str, Any]) -> str | None: ...

    def kv_capacity(self, log: str) -> int | None: ...


_KV_VLLM = re.compile(r"GPU KV cache size: ([0-9,]+) tokens")
_KV_SGLANG = re.compile(r"max_total_num_tokens=(\d+)")


@dataclass(frozen=True)
class Vllm:
    name: str = "vllm"
    health_path: str = "/health"
    version_path: str = "/version"

    def command(self, run: ResolvedRun, port: int) -> list[str]:
        args = dict(run.engine_args)
        if run.gpus > 1:
            args.setdefault("tensor-parallel-size", run.gpus)
        return [
            "vllm", "serve", run.model.id,
            "--revision", run.model.revision,
            "--host", "127.0.0.1", "--port", str(port),
            "--served-model-name", run.model.id,
            *render_args(args),
        ]  # fmt: skip

    def parse_version(self, body: dict[str, Any]) -> str | None:
        v = body.get("version")
        return str(v) if v else None

    def kv_capacity(self, log: str) -> int | None:
        m = _KV_VLLM.findall(log)
        return int(m[-1].replace(",", "")) if m else None


@dataclass(frozen=True)
class Sglang:
    name: str = "sglang"
    health_path: str = "/health"
    version_path: str = "/get_server_info"

    def command(self, run: ResolvedRun, port: int) -> list[str]:
        args = dict(run.engine_args)
        if run.gpus > 1:
            args.setdefault("tp-size", run.gpus)
        args.setdefault("enable-metrics", True)
        return [
            "python3", "-m", "sglang.launch_server",
            "--model-path", run.model.id,
            "--revision", run.model.revision,
            "--host", "127.0.0.1", "--port", str(port),
            "--served-model-name", run.model.id,
            *render_args(args),
        ]  # fmt: skip

    def parse_version(self, body: dict[str, Any]) -> str | None:
        v = body.get("version")
        return str(v) if v else None

    def kv_capacity(self, log: str) -> int | None:
        m = _KV_SGLANG.findall(log)
        return int(m[-1]) if m else None


@dataclass(frozen=True)
class Fake:
    """llmbench's continuous-batching simulator, for CI and for testing the harness itself."""

    name: str = "fake"
    health_path: str = "/v1/models"
    version_path: str = "/v1/models"

    def command(self, run: ResolvedRun, port: int) -> list[str]:
        return [
            "llmbench", "fake-server", "--mode", "batch",
            "--host", "127.0.0.1", "--port", str(port),
            "--model-name", run.model.id,
        ]  # fmt: skip

    def parse_version(self, body: dict[str, Any]) -> str | None:
        return "fake"

    def kv_capacity(self, log: str) -> int | None:
        return None


ENGINES: dict[str, Engine] = {"vllm": Vllm(), "sglang": Sglang(), "fake": Fake()}
