"""Execute resolved runs here: start the engine, measure with llmbench, record provenance.

One run is one (scenario, variant, repeat) on a fresh engine process. Its directory holds::

    run.json     resolved configuration, its hash, environment fingerprint, engine facts, timings
    engine.log   the engine's stdout and stderr
    sweep/       llmbench's per-load-point run files and per-request records
    DONE         written last; a run with DONE is skipped on rerun (jobs are resumable)
    FAILED       reason, if the engine never became healthy or llmbench failed

The engine runs in its own session (process group) so teardown kills exactly its processes and
nothing else on a shared node.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import platform
import shutil
import signal
import socket
import subprocess
import time
import urllib.error
import urllib.request
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from benchx import __version__
from benchx.engines import ENGINES, Engine
from benchx.scenario import LLMBENCH_DATASET, ResolvedRun

if TYPE_CHECKING:
    from benchx.site import Site

HEALTH_TIMEOUT_S = 1800.0


class RunError(RuntimeError):
    pass


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _get_json(url: str, timeout: float = 5.0) -> dict[str, Any] | None:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            body = r.read()
        data = json.loads(body) if body else {}
        return data if isinstance(data, dict) else {"data": data}
    except (urllib.error.URLError, OSError, ValueError):
        return None


def _healthy(url: str) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=5.0) as r:
            return bool(200 <= r.status < 300)
    except (urllib.error.URLError, OSError):
        return False


def engine_for(run: ResolvedRun, site: Site) -> Engine:
    img = site.engines.get(run.engine)
    if img is None:
        raise RunError(f"site {site.name} has no image for engine {run.engine}")
    return ENGINES[img.engine or run.engine]


def wrap_command(cmd: list[str], run: ResolvedRun, site: Site) -> list[str]:
    """Prefix the engine command with the site's launcher (Apptainer, Docker, or nothing)."""
    img = site.engines[run.engine]
    if img.launcher == "none":
        return cmd
    if img.image is None:
        raise RunError(f"site {site.name}: engine {run.engine} needs an image")
    image = str(site.path(img.image))
    inner = 'exec "$@"'
    if img.cuda_compat:
        inner = (
            "export LD_LIBRARY_PATH=/usr/local/cuda/compat${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}; "
            + inner
        )
    if img.launcher == "apptainer":
        binds = [x for b in site.binds for x in ("--bind", os.path.expandvars(b))]
        return ["apptainer", "exec", "--nv", *binds, image, "bash", "-c", inner, "_", *cmd]
    mounts = [
        x for b in site.binds for x in ("-v", f"{os.path.expandvars(b)}:{os.path.expandvars(b)}")
    ]
    return [
        "docker", "run", "--rm", "--gpus", "all", "--network", "host", "--ipc", "host",
        *mounts, image, "bash", "-c", inner, "_", *cmd,
    ]  # fmt: skip


@dataclass
class EngineHandle:
    base_url: str
    version: str | None
    startup_s: float
    command: list[str]
    log_path: Path
    proc: subprocess.Popen[bytes]


@contextlib.contextmanager
def engine_process(run: ResolvedRun, site: Site, log_path: Path) -> Iterator[EngineHandle]:
    engine = engine_for(run, site)
    port = free_port()
    cmd = wrap_command(engine.command(run, port), run, site)
    env = {
        **os.environ,
        **{k: os.path.expandvars(v) for k, v in site.env.items()},
        **run.engine_env,
    }
    env.setdefault("VLLM_SERVER_DEV_MODE", "1")  # exposes /reset_prefix_cache for llmbench
    if site.hf_home:
        env["HF_HOME"] = str(site.path(site.hf_home))
    base = f"http://127.0.0.1:{port}"
    t0 = time.monotonic()
    with log_path.open("wb") as log:
        try:
            proc = subprocess.Popen(
                cmd, stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True
            )
        except OSError as e:
            raise RunError(f"could not start the engine: {e}") from e
    try:
        while not _healthy(base + engine.health_path):
            if proc.poll() is not None:
                raise RunError(f"engine exited with {proc.returncode} during startup")
            if time.monotonic() - t0 > HEALTH_TIMEOUT_S:
                raise RunError(f"engine not healthy after {HEALTH_TIMEOUT_S:.0f} s")
            time.sleep(2.0)
        info = _get_json(base + engine.version_path) or {}
        yield EngineHandle(
            base, engine.parse_version(info), time.monotonic() - t0, cmd, log_path, proc
        )
    finally:
        stop_group(proc)


def stop_group(proc: subprocess.Popen[bytes], grace_s: float = 30.0) -> None:
    if proc.poll() is not None:
        return
    with contextlib.suppress(ProcessLookupError):
        os.killpg(proc.pid, signal.SIGTERM)
    try:
        proc.wait(timeout=grace_s)
    except subprocess.TimeoutExpired:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()
    time.sleep(3.0)  # let the driver release GPU memory before the next engine starts


def tokenizer_path(run: ResolvedRun, site: Site) -> str:
    """The pinned snapshot directory when cached (exact tokenizer), else the repository id."""
    if site.hf_home:
        snap = (
            site.path(site.hf_home)
            / "hub"
            / f"models--{run.model.id.replace('/', '--')}"
            / "snapshots"
            / run.model.revision
        )
        if (snap / "tokenizer.json").exists():
            return str(snap)
    return run.model.id


def llmbench_argvs(
    run: ResolvedRun, site: Site, base_url: str, out: Path, *, gpu_monitor: bool
) -> list[list[str]]:
    """One ``llmbench sweep`` over the rate ladder, or one ``llmbench run`` per trace speed."""
    if not run.load["time_scales"]:
        return [llmbench_argv(run, site, base_url, out, gpu_monitor=gpu_monitor)]
    argvs = []
    for x in run.load["time_scales"]:
        argv = llmbench_argv(run, site, base_url, out, gpu_monitor=gpu_monitor)
        cut = argv.index("--rates")
        del argv[cut : cut + 6]  # --rates, --point-duration, --min-requests and their values
        argv[1] = "run"
        name = argv.index("--name") + 1
        argv[name] = f"{argv[name]}_x{x:g}"
        argvs.append([*argv, "--time-scale", f"{x:g}"])
    return argvs


def llmbench_argv(
    run: ResolvedRun, site: Site, base_url: str, out: Path, *, gpu_monitor: bool
) -> list[str]:
    w, ld = run.workload, run.load
    ds = w["dataset"]
    argv = [
        "llmbench", "sweep",
        "--base-url", base_url,
        "--model", run.model.id,
        "--backend", w["backend"],
        "--dataset", LLMBENCH_DATASET[ds],
        "--num-requests", str(w["max_requests"]),
        "--arrival", w["arrival"],
        "--cv", str(w["cv"]),
        "--seed", str(w["seed"]),
        "--rates", ",".join(str(r) for r in ld["rates"]) or "inf",
        "--point-duration", str(ld["point_duration_s"]),
        "--min-requests", str(ld["min_requests"]),
        "--warmup", str(ld["warmup_requests"]),
        "--workers", str(ld["workers"]),
        "--slo", run.slo,
        "--name", f"{run.scenario}_{run.variant}_r{run.repeat}",
        "--tag", f"scenario={run.scenario}",
        "--tag", f"variant={run.variant}",
        "--tag", f"repeat={run.repeat}",
        "--tag", f"engine={run.engine}",
        "--out", str(out),
    ]  # fmt: skip
    if (path := site.dataset_path(ds)) is not None:
        argv += ["--dataset-path", str(path)]
    if ds == "random" and site.engines[run.engine].engine == "fake":
        argv += ["--vocab-size", "32000"]
    else:
        argv += ["--tokenizer", tokenizer_path(run, site)]
    for key in ("input_len", "output_len", "suffix_len"):
        if w.get(key) is not None:
            argv += [f"--{key.replace('_', '-')}", str(w[key])]
    for key in ("max_input_len", "max_output_len", "num_prefixes", "prefix_len"):
        if w.get(key) is not None:
            argv += [f"--{key.replace('_', '-')}", str(w[key])]
    if w.get("extra_body"):
        argv += ["--extra-body", json.dumps(w["extra_body"], sort_keys=True)]
    if gpu_monitor:
        argv.append("--gpu-monitor")
    return argv


def smoke(run: ResolvedRun) -> ResolvedRun:
    """A seconds-long version of a run for CI: same pipeline, synthetic prompts, tiny load."""
    w = dict(run.workload)
    w.update(dataset="random", backend="completions", input_len="64", output_len="16",
             max_requests=40, extra_body={})  # fmt: skip
    ld = {**run.load, "rates": [4.0, 8.0], "time_scales": [], "point_duration_s": 2.0,
          "min_requests": 8, "warmup_requests": 2, "workers": 1}  # fmt: skip
    w["arrival"] = "poisson" if w["arrival"] == "trace" else w["arrival"]
    return run.model_copy(update={"workload": w, "load": ld})


_IMAGE_HASH_CACHE = ".benchx-sha256"


def image_digest(path: Path) -> str | None:
    """sha256 of a container image file, cached next to it by (size, mtime)."""
    if not path.is_file():
        return None
    st = path.stat()
    key = f"{st.st_size}:{int(st.st_mtime)}"
    cache = path.with_name(path.name + _IMAGE_HASH_CACHE)
    with contextlib.suppress(OSError):
        k, _, digest = cache.read_text().strip().partition(" ")
        if k == key:
            return digest
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    digest = h.hexdigest()
    with contextlib.suppress(OSError):
        cache.write_text(f"{key} {digest}\n")
    return digest


def fingerprint(run: ResolvedRun, site: Site) -> dict[str, Any]:
    gpus: list[str] = []
    if shutil.which("nvidia-smi"):
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
            capture_output=True, text=True, check=False,
        )  # fmt: skip
        gpus = [line.strip() for line in out.stdout.splitlines() if line.strip()]
    cpu = None
    with contextlib.suppress(OSError):
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    img = site.engines[run.engine]
    image = site.path(img.image) if img.image else None
    llmbench_version = None
    with contextlib.suppress(Exception):
        from importlib.metadata import version

        llmbench_version = version("llmbench")
    return {
        "host": socket.gethostname(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "cpu": cpu,
        "gpus": gpus,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "site": site.name,
        "launcher": img.launcher,
        "image": img.image,
        "image_sha256": image_digest(image) if image else None,
        "benchx_version": __version__,
        "benchx_git_sha": os.environ.get("BENCHX_GIT_SHA"),
        "llmbench_version": llmbench_version,
    }


def run_dir(root: Path, run: ResolvedRun) -> Path:
    return root / run.scenario / run.variant / f"r{run.repeat}"


def execute(run: ResolvedRun, site: Site, root: Path, *, gpu_monitor: bool = True) -> Path:
    """Run one resolved run unless it is already DONE; return its directory."""
    d = run_dir(root, run)
    if (d / "DONE").exists():
        return d
    if d.exists():
        shutil.rmtree(d)  # a partial earlier attempt: start clean
    d.mkdir(parents=True)
    meta: dict[str, Any] = {
        "schema_version": 1,
        "resolved": run.model_dump(mode="json"),
        "config_hash": run.hash,
        "started_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "fingerprint": fingerprint(run, site),
    }
    try:
        with engine_process(run, site, d / "engine.log") as eng:
            log_text = (d / "engine.log").read_text(errors="replace")
            meta["engine"] = {
                "version": eng.version,
                "startup_s": round(eng.startup_s, 1),
                "command": eng.command,
                "kv_capacity_tokens": engine_for(run, site).kv_capacity(log_text),
            }
            expected = run.engine_version
            if site.engines[run.engine].engine != "fake" and eng.version != expected:
                raise RunError(f"engine reports version {eng.version}, scenario expects {expected}")
            argvs = llmbench_argvs(run, site, eng.base_url, d / "sweep", gpu_monitor=gpu_monitor)
            meta["llmbench_argv"] = argvs
            t0 = time.monotonic()
            with (d / "llmbench.log").open("w") as log:
                for argv in argvs:
                    res = subprocess.run(argv, stdout=log, stderr=subprocess.STDOUT, check=False)
                    if res.returncode != 0:
                        raise RunError(f"llmbench exited with {res.returncode}")
            meta["llmbench_s"] = round(time.monotonic() - t0, 1)
    except RunError as e:
        meta["error"] = str(e)
        meta["finished_at"] = datetime.now(UTC).isoformat(timespec="seconds")
        (d / "run.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
        (d / "FAILED").write_text(str(e) + "\n")
        return d
    meta["finished_at"] = datetime.now(UTC).isoformat(timespec="seconds")
    (d / "run.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
    (d / "DONE").write_text("")
    return d


def estimate_minutes(run: ResolvedRun, startup_min: float = 6.0) -> float:
    """Wall time of one run: engine startup plus each load point (requests are rate x duration)."""
    ld = run.load
    if ld["time_scales"]:  # trace replay: the trace's duration divided by the speed-up
        trace_min = 15.0
        return startup_min + sum(trace_min / float(x) + 1.0 for x in ld["time_scales"])
    per_point = [
        180.0 if isinstance(r, str) or math.isinf(float(r)) else ld["point_duration_s"] + 30.0
        for r in ld["rates"]
    ]
    return startup_min + sum(per_point) / 60.0
