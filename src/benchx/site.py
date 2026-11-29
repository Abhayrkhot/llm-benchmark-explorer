"""Sites: where engines, models and datasets live on one machine (``sites/*.yaml``).

A scenario says *what* to run; a site says *where*: the container image of each engine and how to
launch it, the Hugging Face cache, the dataset directory, and how GPU types map to Slurm
partitions. ``$USER`` and other environment variables in paths are expanded at run time, so site
files hold no personal paths.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class EngineImage(_Strict):
    launcher: Literal["apptainer", "docker", "none"]
    image: str | None = Field(default=None, description="SIF path or docker reference")
    cuda_compat: bool = Field(
        default=False, description="Put the image's CUDA forward-compat libraries first"
    )
    engine: str | None = Field(
        default=None, description="Run this engine instead (the fake site maps vllm -> fake)"
    )


class SlurmGpu(_Strict):
    gres: str = Field(description="gres with {n} for the GPU count, e.g. 'gpu:h200:{n}'")
    constraint: str | None = None


class SlurmSpec(_Strict):
    partition_1gpu: str = Field(description="Partition for single-GPU jobs")
    partition_2gpu: str = Field(description="Partition that allows 2 GPUs per job")
    max_hours_1gpu: float
    max_hours_2gpu: float
    gpus: dict[str, SlurmGpu]
    cpus_per_gpu: int = 16
    mem_per_gpu_gb: int = 64
    setup: list[str] = Field(default_factory=list, description="Shell lines run before benchx")


class Site(_Strict):
    name: str
    engines: dict[str, EngineImage]
    hf_home: str | None = None
    data_dir: str
    env: dict[str, str] = Field(default_factory=dict)
    binds: list[str] = Field(default_factory=list)
    slurm: SlurmSpec | None = None

    def path(self, p: str) -> Path:
        return Path(os.path.expandvars(p))

    def dataset_path(self, dataset: str) -> Path | None:
        name = DATASET_FILES.get(dataset)
        return self.path(self.data_dir) / name if name else None


# Files under a site's data_dir; checksums and sources are in datasets.yaml.
DATASET_FILES = {
    "sharegpt": "ShareGPT_V3_unfiltered_cleaned_split.json",
    "azure-code": "AzureLLMInferenceTrace_code.csv",
    "azure-conv": "AzureLLMInferenceTrace_conv.csv",
    "mooncake-toolagent": "mooncake_toolagent_trace.jsonl",
}


def load_site(path: Path) -> Site:
    return Site.model_validate(yaml.safe_load(path.read_text()))
