"""Render Slurm batch scripts that execute resolved runs on a site's GPU nodes.

Runs are packed into jobs by GPU count, in order, so each job stays under the partition's time
limit with a safety margin. A job never holds more GPUs than its runs use: two-GPU variants go to
their own jobs, because idle GPUs on a shared cluster get flagged and cancelled.
"""

from __future__ import annotations

import math
import shlex
from dataclasses import dataclass
from typing import TYPE_CHECKING

from benchx.runner import estimate_minutes

if TYPE_CHECKING:
    from benchx.scenario import ResolvedRun
    from benchx.site import Site

MARGIN = 1.3  # wall-time allowance over the estimate
OVERHEAD_MIN = 10.0  # job setup, image hash on first use, teardown


@dataclass(frozen=True)
class Job:
    scenario: str
    gpus: int
    gpu: str
    runs: tuple[ResolvedRun, ...]
    minutes: int

    @property
    def name(self) -> str:
        variants = sorted({r.variant for r in self.runs})
        repeats = sorted({r.repeat for r in self.runs})
        return f"{self.scenario}.{'+'.join(variants)}.r{'+'.join(map(str, repeats))}"


def pack(runs: list[ResolvedRun], site: Site) -> list[Job]:
    if site.slurm is None:
        raise ValueError(f"site {site.name} has no Slurm configuration")
    jobs: list[Job] = []
    groups: dict[tuple[str, int], list[ResolvedRun]] = {}
    for r in runs:
        groups.setdefault((r.scenario, r.gpus), []).append(r)
    for (scenario, gpus), rs in groups.items():
        cap_h = site.slurm.max_hours_1gpu if gpus == 1 else site.slurm.max_hours_2gpu
        cap = cap_h * 60.0
        cur: list[ResolvedRun] = []
        cur_min = OVERHEAD_MIN
        for r in rs:
            m = estimate_minutes(r) * MARGIN
            if OVERHEAD_MIN + m > cap:
                raise ValueError(f"{r.tag}: estimated {m:.0f} min exceeds the {cap_h} h limit")
            if cur and cur_min + m > cap:
                jobs.append(Job(scenario, gpus, rs[0].gpu, tuple(cur), math.ceil(cur_min)))
                cur, cur_min = [], OVERHEAD_MIN
            cur.append(r)
            cur_min += m
        if cur:
            jobs.append(Job(scenario, gpus, rs[0].gpu, tuple(cur), math.ceil(cur_min)))
    return jobs


def render(
    job: Job,
    site: Site,
    *,
    scenario_file: str,
    site_file: str,
    out: str,
    logs: str,
    code_dir: str | None = None,
) -> str:
    s = site.slurm
    assert s is not None
    gpu = s.gpus.get(job.gpu)
    if gpu is None:
        raise ValueError(f"site {site.name} has no Slurm mapping for {job.gpu}")
    partition = s.partition_1gpu if job.gpus == 1 else s.partition_2gpu
    hh, mm = divmod(job.minutes, 60)
    lines = [
        "#!/bin/bash",
        f"#SBATCH --job-name=bx-{job.scenario}",
        f"#SBATCH --partition={partition}",
        f"#SBATCH --gres={gpu.gres.format(n=job.gpus)}",
        *([f"#SBATCH --constraint={gpu.constraint}"] if gpu.constraint else []),
        f"#SBATCH --cpus-per-task={s.cpus_per_gpu * job.gpus}",
        f"#SBATCH --mem={s.mem_per_gpu_gb * job.gpus}G",
        f"#SBATCH --time={hh:02d}:{mm:02d}:00",
        f"#SBATCH --output={logs}/%x-%j.out",
        "set -euo pipefail",
        f"# {job.name}: {len(job.runs)} runs, estimated {job.minutes} min",
        *([f"export BENCHX_CODE={shlex.quote(code_dir)}"] if code_dir else []),
        *s.setup,
    ]
    for r in job.runs:
        cmd = [
            "benchx", "run", scenario_file,
            "--variants", r.variant,
            "--repeats", str(r.repeat),
            "--site", site_file,
            "--out", out,
        ]  # fmt: skip
        # A failed run is recorded (FAILED marker) and the job moves on to the next one.
        lines.append(" ".join(shlex.quote(c) for c in cmd) + " || true")
    return "\n".join(lines) + "\n"
