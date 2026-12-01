from __future__ import annotations

import atexit
import json
import math
import os
import queue
import signal
import shutil
import subprocess
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, ClassVar, Iterable, Literal

from fastapi import APIRouter, Header, HTTPException
from fastapi.responses import JSONResponse
from omegaconf import OmegaConf
from pydantic import BaseModel, Field, field_validator

from fastfib.outputs import OutputNotReplaceable, remove_for_replacement, replace_problem
from fastfib_server import alignment_settings, fastfib_env, fs_roots, records
from fastfib_server.align_api import secondary_mismatch_reason
from fastfib_server.denoise_models import BUNDLED_MODELS, get_bundled_model, get_denoise_run_spec
from fastfib_server.fs_roots import outputs_overlap_problem, require_path
from fastfib_server.intensity import DEFAULT_QUANTILES, quantiles_problem
from fastfib_server.job_progress import ENV as PROGRESS_ENV
from fastfib_server.job_progress import Stage, StageProgress, parse_progress_line
from fastfib_server.masking import check_mask_cval_for_tiff, format_mask_cval, parse_mask_cval
from fastfib_server.roi_save import (
    RoiBounds,
    build_save_plans,
    is_safe_save_to_name,
    save_roi_fast,
    write_roi_metadata_txt,
)
from fastfib_server.status import get_nvidia_gpu_memory
from fastfib_server.validate_datasets import Consumer, list_top_level_tiffs, validate_datasets

router = APIRouter(prefix="/jobs")

# Finished jobs stay listed this long.
JOB_RETENTION_MS = 24 * 60 * 60 * 1000
# A stopped job process gets this long to exit after SIGTERM, and then this long after SIGKILL.
_STOP_GRACE_SECONDS = 8.0
_KILL_WAIT_SECONDS = 5.0
# After a job process exits, its output pipe may stay open in a process it left behind.
_OUTPUT_GRACE_SECONDS = 5.0
# Output lines of a job's current stage kept for the Activity panel and for failure messages.
_LOG_TAIL_LINES = 50
_CHECKPOINT_INSPECTION_TIMEOUT_SECONDS = 120


# The most GPUs one job may name; which GPUs exist is checked against the machine when the job starts.
MAX_GPUS = 64


def require_client_id(value: str | None) -> str:
    text = (value or "").strip()
    if len(text) < 8 or len(text) > 128:
        raise HTTPException(status_code=400, detail="Missing X-FastFIB-ClientId header.")
    if "\x00" in text:
        raise HTTPException(status_code=400, detail="Invalid client id.")
    return text


def _roots() -> list[Path]:
    return fs_roots.configured_fs_roots().roots


def _resolve_output_dir(save_dir: Path, name: str, *, label: str) -> Path:
    """Resolve ``save_dir / name`` after rejecting escaping paths and symbolic links at the output path."""
    raw = save_dir / name
    resolved = raw.resolve()
    if not resolved.is_relative_to(save_dir):
        raise HTTPException(status_code=400, detail=f"Invalid {label}: {name!r}.")
    if raw.is_symlink():
        raise HTTPException(status_code=400, detail=f"{raw} is a symbolic link; FastFIB does not replace it.")
    return resolved


def _align_replace_problem(target: Path) -> str | None:
    """Why an alignment cannot replace ``target``; None when absent, empty, or marked by an alignment run."""
    if target.is_symlink():
        return f"{target} is a symbolic link; FastFIB does not replace it."
    if not target.exists():
        return None
    if not target.is_dir():
        return f"{target} is a file, not an alignment output folder; FastFIB does not replace it."
    if not any(target.iterdir()):
        return None
    if not (target / ALIGNMENT_MARKER).is_file():
        return (
            f"{target} was not written by an alignment run; FastFIB does not replace it. "
            "Choose another name, or delete the folder yourself."
        )
    return None


def _pretrain_replace_problem(run_dir: Path) -> str | None:
    """Why Pretrain cannot replace ``run_dir``; None when absent, empty, or marked by ``pretrain_config.yaml``."""
    if run_dir.is_symlink():
        return f"{run_dir} is a symbolic link; it is not replaced."
    if not run_dir.exists():
        return None
    if not run_dir.is_dir():
        return f"{run_dir} is a file, not a Pretrain run folder; it is not replaced."
    if not any(run_dir.iterdir()):
        return None
    if not (run_dir / _PRETRAIN_CONFIG).is_file():
        return f"{run_dir} is not a Pretrain run folder; it is not replaced."
    return None


def _require_replaceable(outputs: Iterable[Path], kind: str) -> None:
    """Refuse, before any overwrite question, an existing output this job type did not write: FastFIB
    deletes only its own folders (see ``fastfib.outputs``)."""
    for output in outputs:
        problem = replace_problem(output, kind)
        if problem:
            raise HTTPException(status_code=400, detail=problem)


def _require_records_root(save_dir: Path) -> None:
    """Refuse a save folder whose ``fastfib/`` cannot hold the records of its outputs."""
    problem = records.root_problem(save_dir)
    if problem:
        raise HTTPException(status_code=400, detail=problem)


def _require_replaceable_records(save_dir: Path, output_names: Iterable[str]) -> None:
    """Refuse, before any overwrite question, an existing record folder FastFIB did not write."""
    problem = records.replace_records_problem(save_dir, output_names)
    if problem:
        raise HTTPException(status_code=400, detail=problem)


def _record_conflicts(save_dir: Path, output_names: Iterable[str]) -> list[Path]:
    """The existing records of ``output_names`` whose output folder is gone (the overwrite question lists
    them too: a new output replaces them)."""
    return [
        record
        for record in records.existing_records(save_dir, output_names)
        if not ((save_dir / record.name).exists() or (save_dir / record.name).is_symlink())
    ]


def _require_outputs_apart(outputs: list[Path], inputs: list[Path]) -> None:
    """Refuse outputs that are, contain or lie inside an input folder: overwrite would delete the input."""
    problem = outputs_overlap_problem(outputs, inputs)
    if problem:
        raise HTTPException(status_code=400, detail=problem)


def _require_quantiles(quantiles: tuple[float, float]) -> None:
    problem = quantiles_problem(quantiles)
    if problem:
        raise HTTPException(status_code=400, detail=problem)


def _require_valid_datasets(directories: list[Path], roots: list[Path], consumer: Consumer, label: str) -> None:
    """Refuse folders that ``consumer`` cannot read together, with every reason the validation gives."""
    validation = validate_datasets(
        [str(directory) for directory in directories], allowed_roots=roots, round_down_shapes=False, consumer=consumer
    )
    if validation.get("valid"):
        return
    reasons = list(validation.get("reasons") or [])
    for dataset in validation.get("datasets", []):
        reasons.extend(dataset.get("reasons") or [])
    reason_text = "; ".join(str(reason) for reason in reasons if reason) or "Dataset validation failed."
    raise HTTPException(status_code=400, detail=f"{label}: {reason_text}")


class RoiSaveDatasetSpec(BaseModel):
    source_dir: str = Field(..., min_length=1)
    save_to: str = Field(..., min_length=1)


class AlignPairSpec(BaseModel):
    primary_dir: str = Field(..., min_length=1)
    secondary_dir: str | None = None
    # A detector is written when it has an output name.
    primary_output_name: str | None = None
    secondary_output_name: str | None = None


class AlignOptions(BaseModel):
    # Square XY pixel size and Z step (milling thickness) in nm; validated at 1 and 5 nm pixels.
    xy_nm: float = Field(1.0, gt=0, le=100_000)
    z_nm: float | None = Field(None, gt=0)
    # None: on for pixels of at most 2 nm.
    fine_fit: bool | None = None
    even: bool = True
    compress: bool = False
    # Saved bit depth: "keep" each set's input bit depth, or 8 / 16 for every set.
    output_bits: Literal["keep", 8, 16] = "keep"
    # 16-bit input: quantiles of each detector's valid pixels stretched to 0–254 for measuring and 8-bit output.
    window_quantiles: tuple[float, float] = DEFAULT_QUANTILES
    # "both": every detector of the set; one detector takes both roles of the method.
    align_with: Literal["both", "primary", "secondary"] = "both"
    deformations: bool = True
    multi_separation: bool = True
    band_correction: bool = True
    remove_lean: bool = False
    # Rigid proposals use clipped pixels (<=1 or >=254) instead of treating them as padding.
    keep_clipped: bool = False
    # The aligner always runs on the GPU and chooses its own number of workers.
    gpu_indices: list[int] | None = Field(None, min_length=1, max_length=MAX_GPUS)
    settings: dict[str, int | float | list[int]] = Field(default_factory=dict)


class StartAlignJobRequest(BaseModel):
    save_dir: str = Field(..., min_length=1)
    pairs: list[AlignPairSpec] = Field(..., min_length=1)
    options: AlignOptions = Field(default_factory=AlignOptions)
    overwrite: bool = False


class DenoisePairSpec(BaseModel):
    primary_dir: str = Field(..., min_length=1)
    # Without one, the set can only be denoised with an existing model (no fine-tuning).
    secondary_dir: str | None = None
    output_name: str = Field(..., min_length=1)


class StartRoiSaveJobRequest(BaseModel):
    save_dir: str = Field(..., min_length=1)
    datasets: list[RoiSaveDatasetSpec] = Field(..., min_length=1)
    x0: int
    x1: int
    y0: int
    y1: int
    z0: int
    z1: int
    # A number, "NaN" (float data), or null for "No mask".
    mask_cval: float | str | None = 0
    added_padding: int = Field(0, ge=0, le=100000)
    # 8 or 16; null keeps the input's bit depth (16 for float32 input).
    output_bits: Literal[8, 16] | None = None
    # Quantiles of the intensity window, used when the conversion stretches one.
    window_quantiles: tuple[float, float] = DEFAULT_QUANTILES
    interpolate_x: float = Field(1.0, gt=0, le=10)
    interpolate_y: float = Field(1.0, gt=0, le=10)
    invert_lut: bool = True
    copy_metadata_risky: bool = False
    overwrite: bool = False
    round_down_shapes: bool = False


class StartDenoiseJobRequest(BaseModel):
    save_dir: str = Field(..., min_length=1)
    pairs: list[DenoisePairSpec] = Field(..., min_length=1)
    # A bundled model (its id, see denoise_models.BUNDLED_MODELS) or a saved checkpoint file.
    model_source: Literal["bundled", "saved"] = "bundled"
    bundled_model: str | None = None
    checkpoint_path: str | None = None
    finetune: bool = True
    deblur: bool = True
    # Deblur strength per axis (inference sigma in pixels: Z, Y, X for 3D; Y, X for 2D), each at most the
    # model's sigma_max on that axis; 0 is no deblur along that axis. Null: the model's sigma_max.
    deblur_strength: list[float] | None = Field(None, min_length=2, max_length=3)
    # Saved planes: 8-bit or 16-bit, whatever the (8-bit) input.
    output_bits: Literal[8, 16] = 8
    compress: bool = False
    gpu_indices: list[int] = Field(..., min_length=1, max_length=MAX_GPUS)
    use_compile: bool = True
    # Settings left out take the Denoise template of the model's 2D/3D (see ``_denoise_defaults``).
    base_finetune_batch_size: int | None = Field(None, ge=1, le=65536)
    # At least 1000, so that the deblur sigma ramp (500 steps) reaches sigma_max for half the run.
    base_finetune_iterations: int | None = Field(None, ge=1000, le=10_000_000)
    deblur_finetune_batch_size: int | None = Field(None, ge=1, le=65536)
    deblur_finetune_iterations: int | None = Field(None, ge=1000, le=10_000_000)
    inference_batch_size: int | None = Field(None, ge=1, le=65536)
    inference_quantiles: tuple[float, float] | None = None
    # Delete the prepared data (the record's denoise/dataset/) once every output is written.
    delete_dataset: bool = True
    overwrite: bool = False

    @field_validator("inference_quantiles")
    @classmethod
    def _check_inference_quantiles(cls, value: tuple[float, float] | None) -> tuple[float, float] | None:
        if value is None:
            return None
        problem = quantiles_problem(value, "Inference quantiles")
        if problem:
            raise ValueError(problem)
        return value


class PretrainSetSpec(BaseModel):
    primary_dir: str = Field(..., min_length=1)
    secondary_dir: str = Field(..., min_length=1)


class StartPretrainJobRequest(BaseModel):
    """A new model trained from scratch (base, deblur, or both) in ``save_dir/model_name``.

    Settings left out take the packaged recipe of the chosen 2D/3D (``config_default*.yaml``).
    """

    save_dir: str = Field(..., min_length=1)
    model_name: str = Field(..., min_length=1)
    training_sets: list[PretrainSetSpec] = Field(..., min_length=1)
    validation_sets: list[PretrainSetSpec] = Field(default_factory=list)
    dimension: Literal["2d", "3d"]
    base: bool = True
    deblur: bool = True
    # Deblur only: the base model the deblur model is trained on (a base checkpoint with a record).
    base_checkpoint: str | None = None
    # The largest blur per axis (pixels: Z, Y, X for 3D; Y, X for 2D) the deblur model learns to undo;
    # required with deblur. 0 on an axis: no blur along it.
    sigma_max: list[float] | None = Field(None, min_length=2, max_length=3)
    base_steps: int | None = Field(None, ge=1000, le=10_000_000)
    deblur_steps: int | None = Field(None, ge=1000, le=10_000_000)
    learning_rate: float | None = Field(None, gt=0, le=1)
    warmup_steps: int | None = Field(None, ge=0)
    base_batch_size: int | None = Field(None, ge=1, le=65536)
    deblur_batch_size: int | None = Field(None, ge=1, le=65536)
    patch_shape: tuple[int, int, int] | None = None
    patch_overlap: tuple[int, int, int] | None = None
    save_interval: int | None = Field(None, ge=1)
    chs_hidden: int | None = Field(None, ge=1, le=1024)
    depth: int | None = Field(None, ge=1, le=8)
    kernel_size: int | None = Field(None, ge=1, le=15)
    lambda_anchor: float | None = Field(None, ge=0)
    lambda_zero_consistency: float | None = Field(None, ge=0)
    sigma_ramp_steps: int | None = Field(None, ge=0)
    use_compile: bool = True
    mixed_precision: bool = True
    gpu_indices: list[int] = Field(..., min_length=1, max_length=MAX_GPUS)
    overwrite: bool = False


class ResumePretrainJobRequest(BaseModel):
    job_id: str = Field(..., min_length=1)


class CancelJobRequest(BaseModel):
    job_id: str = Field(..., min_length=1)


class RemoveJobRequest(BaseModel):
    job_id: str = Field(..., min_length=1)


def _now_ms() -> int:
    return int(time.time() * 1000)


def _new_job_id(prefix: str) -> str:
    return f"{prefix}_{_now_ms()}_{uuid.uuid4().hex[:12]}"


@dataclass(kw_only=True)
class JobBase:
    """What every job has: owner, status, progress counts, and the means to stop and queue it."""

    # The job's "type" in the listing.
    kind: ClassVar[str]

    job_id: str
    owner_client_id: str
    status: str = "running"
    created_at_ms: int = field(default_factory=_now_ms)
    started_at_ms: int | None = None
    finished_at_ms: int | None = None
    processed: int = 0
    total: int = 0
    error: str | None = None
    current: str | None = "Starting…"
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)
    # Set only when the owner stops the job.
    stop_event: threading.Event = field(default_factory=threading.Event, repr=False, compare=False)
    thread: threading.Thread | None = field(default=None, repr=False, compare=False)
    queued_runner: Callable[[], None] | None = field(default=None, repr=False, compare=False)
    queued_thread_name: str | None = field(default=None, repr=False, compare=False)

    def details(self) -> dict[str, Any]:
        """The listing's fields of this kind of job; called under ``lock``."""
        return {}


@dataclass(kw_only=True)
class StagedJob(JobBase):
    """A job run as FastFIB processes, one per stage, whose output tail and progress are kept."""

    log_tail: list[str] = field(default_factory=list)
    progress: StageProgress | None = field(default=None, repr=False, compare=False)

    def details(self) -> dict[str, Any]:
        return {"logTail": self.log_tail, **_progress_summary(self)}


@dataclass(kw_only=True)
class RoiSaveJobState(JobBase):
    kind: ClassVar[str] = "roi-save"

    save_dir: str
    datasets: list[dict[str, Any]]
    roi: dict[str, int]
    mask_cval: float | None
    added_padding: int
    output_bits: int | None
    window_quantiles: tuple[float, float]
    interpolate_x: float
    interpolate_y: float
    invert_lut: bool
    copy_metadata_risky: bool
    round_down_shapes: bool
    overwrite: bool
    # Per dataset, once the slices are written: the conversion applied (see roi.txt).
    conversions: list[dict] | None = None

    def details(self) -> dict[str, Any]:
        return {
            "saveDir": self.save_dir,
            "datasets": self.datasets,
            "roi": self.roi,
            "maskCval": format_mask_cval(self.mask_cval),
            "addedPadding": self.added_padding,
            "outputBits": self.output_bits,
            "windowQuantiles": list(self.window_quantiles),
            "conversions": self.conversions,
            "interpolateScaleX": self.interpolate_x,
            "interpolateScaleY": self.interpolate_y,
            "invertLut": self.invert_lut,
            "copyMetadataRisky": self.copy_metadata_risky,
            "roundDownShapes": self.round_down_shapes,
            "overwrite": self.overwrite,
        }


@dataclass(kw_only=True)
class NeuroglancerConvertJobState(JobBase):
    kind: ClassVar[str] = "neuroglancer-convert"

    dataset_id: str
    display_name: str
    library_root: str
    output_dir: str
    layers: list[dict[str, Any]]
    manifest: dict[str, Any] | None = None
    eta_seconds: float | None = None
    phase: str | None = None
    # The export also holds a copy of each layer's source TIFFs (<name>_tiff/).
    include_tiffs: bool = False
    # Labelled boxes with no data: name, offset_xyz and size_xyz in voxels.
    boxes: list[dict[str, Any]] = field(default_factory=list)

    def details(self) -> dict[str, Any]:
        return {
            "etaSeconds": self.eta_seconds,
            "phase": self.phase,
            "datasetId": self.dataset_id,
            "displayName": self.display_name,
            "libraryRoot": self.library_root,
            "outputDir": self.output_dir,
            "includeTiffs": self.include_tiffs,
            "layers": self.layers,
            "boxes": self.boxes,
        }


@dataclass(kw_only=True)
class AlignJobState(StagedJob):
    kind: ClassVar[str] = "align"

    save_dir: str
    # Each pair's run_dir is <record of its first written output>/alignment; record_dirs lists the records
    # of its written outputs, that one first.
    pairs: list[dict[str, Any]]
    overwrite: bool
    options: dict[str, Any] = field(default_factory=dict)
    # The run's non-zero warning counts (status.json "warnings"), such as unmatched slice pairs.
    warnings: dict[str, int] = field(default_factory=dict)
    # One submission with several pairs becomes one job per pair: this is pair batch_index of batch_size.
    batch_index: int = 1
    batch_size: int = 1

    def details(self) -> dict[str, Any]:
        return {
            "saveDir": self.save_dir,
            "options": self.options,
            "warnings": dict(self.warnings),
            "pairs": self.pairs,
            "overwrite": self.overwrite,
            "batchIndex": self.batch_index,
            "batchSize": self.batch_size,
            **super().details(),
        }


@dataclass(kw_only=True)
class DenoiseJobState(StagedJob):
    kind: ClassVar[str] = "denoise"

    save_dir: str
    # The files the outputs share: denoise/ in the record of the first output, linked from the others.
    work_dir: str
    config_path: str
    manifest_path: str
    pairs: list[dict[str, str]]
    # 2D/3D of the model (from its record); its name (a bundled model's label or the file path).
    dimension: str
    model_name: str
    model_source: str
    checkpoint_path: str
    checkpoint_metadata: dict[str, Any]
    # What fine-tuning and inference start from: the base (or a deblur file holding it) and the deblur model.
    start_base_checkpoint: str
    start_deblur_checkpoint: str
    final_checkpoint_path: str
    finetune: bool
    deblur: bool
    gpu_indices: list[int]
    use_compile: bool
    base_finetune_batch_size: int
    base_finetune_iterations: int
    deblur_finetune_batch_size: int
    deblur_finetune_iterations: int
    inference_batch_size: int
    inference_quantiles: list[float]
    overwrite: bool
    # The deblur model's sigma_max (per axis) and the inference sigma; None without deblur.
    sigma_max: list[float] | None = None
    deblur_strength: list[float] | None = None
    output_bits: int = 8
    compress: bool = False
    delete_dataset: bool = True
    dataset_deleted: bool = False
    # Set once the job has replaced the records: before that, work_dir may belong to an earlier run.
    records_written: bool = False
    # Problems that did not fail the job, such as prepared data that could not be deleted.
    warnings: list[str] = field(default_factory=list)

    def details(self) -> dict[str, Any]:
        return {
            "saveDir": self.save_dir,
            "workDir": self.work_dir,
            "configPath": self.config_path,
            "manifestPath": self.manifest_path,
            "pairs": self.pairs,
            "dimension": self.dimension,
            "modelName": self.model_name,
            "modelSource": self.model_source,
            "checkpointPath": self.checkpoint_path,
            "checkpointMetadata": self.checkpoint_metadata,
            "finalCheckpointPath": self.final_checkpoint_path,
            "finetune": self.finetune,
            "deblur": self.deblur,
            "gpuIndices": self.gpu_indices,
            "useCompile": self.use_compile,
            "baseFinetuneBatchSize": self.base_finetune_batch_size,
            "baseFinetuneIterations": self.base_finetune_iterations,
            "deblurFinetuneBatchSize": self.deblur_finetune_batch_size,
            "deblurFinetuneIterations": self.deblur_finetune_iterations,
            "inferenceBatchSize": self.inference_batch_size,
            "inferenceQuantiles": self.inference_quantiles,
            "sigmaMax": self.sigma_max,
            "deblurStrength": self.deblur_strength,
            "outputBits": self.output_bits,
            "compress": self.compress,
            "deleteDataset": self.delete_dataset,
            "datasetDeleted": self.dataset_deleted,
            "warnings": list(self.warnings),
            "overwrite": self.overwrite,
            **super().details(),
        }


@dataclass(kw_only=True)
class PretrainJobState(StagedJob):
    kind: ClassVar[str] = "pretrain"

    save_dir: str
    model_name: str
    run_dir: str
    config_path: str
    training_sets: list[dict[str, str]]
    validation_sets: list[dict[str, str]]
    dimension: str
    base: bool
    deblur: bool
    base_checkpoint: str
    sigma_max: list[float] | None
    # The recipe's values as used (the template's, changed by the request); see _pretrain_settings.
    settings: dict[str, Any]
    gpu_indices: list[int]
    overwrite: bool
    final_checkpoint_path: str
    # A resumed job continues the stage it stopped in from its last save and skips the finished stages.
    resume: bool = False

    def details(self) -> dict[str, Any]:
        return {
            "saveDir": self.save_dir,
            "modelName": self.model_name,
            "runDir": self.run_dir,
            "dimension": self.dimension,
            "base": self.base,
            "deblur": self.deblur,
            "baseCheckpoint": self.base_checkpoint or None,
            "sigmaMax": self.sigma_max,
            "settings": self.settings,
            "trainingSets": self.training_sets,
            "validationSets": self.validation_sets,
            "gpuIndices": self.gpu_indices,
            "finalCheckpointPath": self.final_checkpoint_path,
            "resumed": self.resume,
            **super().details(),
        }


_jobs_lock = threading.Lock()
_jobs: dict[str, JobBase] = {}
_queue_scheduler_lock = threading.Lock()


def _cleanup_jobs(now_ms: int) -> None:
    cutoff = now_ms - JOB_RETENTION_MS
    with _jobs_lock:
        stale = [
            job_id for job_id, job in _jobs.items() if job.finished_at_ms is not None and job.finished_at_ms < cutoff
        ]
        for job_id in stale:
            _jobs.pop(job_id, None)


def _plan_stages(job: StagedJob, stages: list[Stage]) -> None:
    with job.lock:
        job.progress = StageProgress(stages)
        job.total = len(stages)


def _start_stage(job: StagedJob, index: int) -> None:
    with job.lock:
        job.progress.start(index, time.monotonic())


def _finish_stage(job: StagedJob) -> None:
    with job.lock:
        job.progress.finish(time.monotonic())
        job.processed += 1


def _progress_summary(job: StagedJob) -> dict[str, Any]:
    """Overall fraction, current step and remaining-time estimates of a staged job; call under job.lock."""
    progress = job.progress
    if progress is None:
        return {"fraction": None, "step": None, "etaSeconds": None, "stageEtaSeconds": None}
    running = job.status == "running"
    now = time.monotonic()
    return {
        "fraction": 1.0 if job.status == "completed" else progress.fraction(),
        "step": progress.step if running else None,
        "etaSeconds": progress.eta_seconds(now) if running else None,
        "stageEtaSeconds": progress.stage_eta_seconds(now) if running else None,
    }


class JobStopped(RuntimeError):
    """Raised inside a job when its owner stopped it."""

    def __init__(self) -> None:
        super().__init__("Job stopped.")


def _raise_if_stopped(job: JobBase) -> None:
    if job.stop_event.is_set():
        raise JobStopped()


def finish_job(job: JobBase, exc: Exception | None, *, done_label: str = "Done") -> None:
    """End a job: completed without ``exc``; with one, stopped when its owner stopped it, else failed."""
    with job.lock:
        if exc is None:
            job.status = "completed"
            job.current = done_label
        elif job.stop_event.is_set():
            job.status = "halted"
            job.current = "Stopped"
            job.error = None
        else:
            job.status = "failed"
            job.current = "Failed"
            job.error = str(exc)
        job.finished_at_ms = _now_ms()


def _run_job_thread(job: JobBase, runner: Callable[[], None]) -> None:
    try:
        runner()
    finally:
        _maybe_launch_next_queued_job(job.owner_client_id)


def _start_job_thread(job: JobBase, runner: Callable[[], None], thread_name_prefix: str) -> None:
    thread = threading.Thread(
        target=_run_job_thread,
        args=(job, runner),
        daemon=True,
        name=f"{thread_name_prefix}-{job.job_id}",
    )
    with job.lock:
        job.thread = thread
    thread.start()


def _mark_job_launch_failed(job: JobBase, message: str) -> None:
    with job.lock:
        job.status = "failed"
        job.current = "Failed"
        job.error = message
        job.finished_at_ms = _now_ms()
        job.thread = None
        job.queued_runner = None
        job.queued_thread_name = None


def _prepare_next_queued_job_for_client(
    client_id: str,
) -> tuple[JobBase, Callable[[], None], str] | None:
    with _queue_scheduler_lock:
        with _jobs_lock:
            client_jobs = [job for job in _jobs.values() if job.owner_client_id == client_id]
            queued_jobs: list[JobBase] = []
            for job in client_jobs:
                with job.lock:
                    if job.status == "running":
                        return None
                    if job.status == "queued":
                        queued_jobs.append(job)

            queued_jobs.sort(key=lambda item: (item.created_at_ms, item.job_id))
            for job in queued_jobs:
                with job.lock:
                    if job.status != "queued":
                        continue
                    runner = job.queued_runner
                    thread_name = job.queued_thread_name
                    if runner is None or thread_name is None:
                        job.status = "failed"
                        job.current = "Failed"
                        job.error = "Queued job is missing launch metadata."
                        job.finished_at_ms = _now_ms()
                        job.queued_runner = None
                        job.queued_thread_name = None
                        continue

                    job.status = "running"
                    job.current = "Starting…"
                    job.started_at_ms = _now_ms()
                    job.queued_runner = None
                    job.queued_thread_name = None
                    return job, runner, thread_name
    return None


def _maybe_launch_next_queued_job(client_id: str) -> None:
    while True:
        next_job = _prepare_next_queued_job_for_client(client_id)
        if next_job is None:
            return

        job, runner, thread_name = next_job
        try:
            _start_job_thread(job, runner, thread_name)
        except Exception as exc:
            _mark_job_launch_failed(job, f"Could not start queued job: {exc}")
            continue
        return


def launch_or_queue_job(
    job: JobBase,
    *,
    runner: Callable[[], None],
    thread_name: str,
    queue: bool,
) -> None:
    """Register ``job`` and run ``runner`` now, or after the owner's earlier queued jobs when ``queue``."""
    with job.lock:
        job.status = "queued" if queue else "running"
        job.current = "Queued" if queue else "Starting…"
        job.started_at_ms = None if queue else _now_ms()
        job.queued_runner = runner if queue else None
        job.queued_thread_name = thread_name if queue else None

    _cleanup_jobs(_now_ms())
    with _jobs_lock:
        _jobs[job.job_id] = job

    if queue:
        _maybe_launch_next_queued_job(job.owner_client_id)
        return

    try:
        _start_job_thread(job, runner, thread_name)
    except Exception as exc:
        _mark_job_launch_failed(job, f"Could not start job: {exc}")
        _maybe_launch_next_queued_job(job.owner_client_id)
        raise


def _require_available_gpus(indices: list[int]) -> None:
    """Reject GPU indices this machine does not have; the stages would otherwise run on the CPU."""
    status = get_nvidia_gpu_memory()
    if not status.get("nvidiaSmiAvailable") or status.get("error"):
        reason = status.get("error") or "nvidia-smi is not available"
        raise HTTPException(status_code=400, detail=f"Cannot confirm the requested GPUs: {reason}.")
    available = {int(gpu["index"]) for gpu in status.get("gpus", [])}
    missing = sorted(set(indices) - available)
    if missing:
        listed = ", ".join(str(index) for index in sorted(available)) or "none"
        raise HTTPException(
            status_code=400,
            detail=f"GPU {', '.join(str(index) for index in missing)} not found; available GPUs: {listed}.",
        )


def _require_gpus(indices: list[int]) -> None:
    if any(index < 0 for index in indices):
        raise HTTPException(status_code=400, detail="GPU indices must be non-negative integers.")
    if len(set(indices)) != len(indices):
        raise HTTPException(status_code=400, detail="GPU indices must be unique.")
    _require_available_gpus(indices)


_inspected_checkpoints: dict[tuple[str, int, int], dict[str, Any]] = {}


def _inspect_denoise_checkpoint(checkpoint_path: Path) -> dict[str, Any]:
    """The record of a checkpoint (kind, dimension, sigma_max), read by the fastfib environment."""
    stat = checkpoint_path.stat()
    key = (str(checkpoint_path), stat.st_mtime_ns, stat.st_size)
    if key in _inspected_checkpoints:
        return dict(_inspected_checkpoints[key])
    inspector = Path(__file__).resolve().with_name("denoise_models.py")
    try:
        result = subprocess.run(
            [fastfib_env.python_executable(), str(inspector), "--inspect", str(checkpoint_path)],
            cwd=str(fastfib_env.repo_root()),
            env=fastfib_env.subprocess_env(),
            capture_output=True,
            text=True,
            timeout=_CHECKPOINT_INSPECTION_TIMEOUT_SECONDS,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise ValueError(f"Timed out while inspecting checkpoint {checkpoint_path}.") from exc
    if result.returncode != 0:
        detail = (result.stderr or result.stdout).strip()
        raise ValueError(detail or f"Unable to inspect checkpoint {checkpoint_path}.")
    try:
        payload = json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Checkpoint inspector returned invalid output for {checkpoint_path}.") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"Checkpoint inspector returned invalid output for {checkpoint_path}.")
    _inspected_checkpoints[key] = payload
    return dict(payload)


_AXES = {2: "Y, X", 3: "Z, Y, X"}


def _per_axis_problem(values: list[float], ndim: int, label: str, limits: list[float] | None = None) -> str | None:
    """Why per-axis blur values (pixels) cannot be used: one per axis, none negative, not all 0, each within
    ``limits`` (the model's sigma_max) when given."""
    if len(values) != ndim:
        return f"{label} needs {ndim} values ({_AXES[ndim]})."
    if any(not math.isfinite(v) or v < 0 for v in values):
        return f"{label} values must be 0 or more."
    if not any(v > 0 for v in values):
        return f"{label} must be above 0 on at least one axis."
    if limits is not None and any(v > limit for v, limit in zip(values, limits, strict=True)):
        return f"{label} must be at most this model's sigma_max ({', '.join(_number(v) for v in limits)}) on each axis."
    return None


def _denoise_template_config_path(dimension: str) -> Path:
    return get_denoise_run_spec(dimension).template_path(fastfib_env.fastfib_root())


_DENOISE_SETTINGS = (
    "base_finetune_batch_size",
    "base_finetune_iterations",
    "deblur_finetune_batch_size",
    "deblur_finetune_iterations",
    "inference_batch_size",
    "inference_quantiles",
)


def _denoise_defaults(dimension: str) -> dict[str, Any]:
    """The run settings of the 2D or 3D Denoise template: what the page shows and a request left out."""
    template_path = _denoise_template_config_path(dimension)
    if not template_path.is_file():
        raise HTTPException(status_code=500, detail=f"Missing Denoise configuration template: {template_path}")
    cfg = OmegaConf.load(template_path)
    return {
        "base_finetune_batch_size": int(cfg.finetune.base.batch_size),
        "base_finetune_iterations": int(cfg.finetune.base.optim.total_steps),
        "deblur_finetune_batch_size": int(cfg.finetune.deblur.batch_size),
        "deblur_finetune_iterations": int(cfg.finetune.deblur.optim.total_steps),
        "inference_batch_size": int(cfg.inference.batch_size),
        "inference_quantiles": [float(value) for value in cfg.inference.quantiles],
    }


def _bundled_checkpoint_path(model_id: str, variant: Literal["base", "deblur"]) -> Path:
    return get_bundled_model(model_id).checkpoint_path(fastfib_env.fastfib_root(), variant)


def _build_denoise_config(job: DenoiseJobState) -> None:
    """The job's config: the template of its 2D/3D (how to run) with its paths and choices. The network
    and sigma_max are not set here: every stage reads them from the checkpoint it starts from."""
    work_dir = Path(job.work_dir)
    spec = get_denoise_run_spec(job.dimension)
    base_ckpt = Path(job.start_base_checkpoint)
    deblur_ckpt = Path(job.start_deblur_checkpoint) if job.start_deblur_checkpoint else None
    if not base_ckpt.is_file():
        raise FileNotFoundError(f"Missing checkpoint: {base_ckpt}")
    if deblur_ckpt is not None and not deblur_ckpt.is_file():
        raise FileNotFoundError(f"Missing checkpoint: {deblur_ckpt}")

    template_path = _denoise_template_config_path(job.dimension)
    cfg = OmegaConf.load(template_path)
    if int(cfg.model_ndim) != spec.model_ndim:
        raise ValueError(
            f"Denoise template {template_path} has model_ndim={cfg.model_ndim}; expected {spec.model_ndim}."
        )
    template_inference_sigma = OmegaConf.to_container(cfg.inference.sigma, resolve=True)
    if not isinstance(template_inference_sigma, list) or len(template_inference_sigma) != spec.model_ndim:
        raise ValueError(f"Denoise template {template_path} must provide {spec.model_ndim} inference sigma values.")
    cfg.exp_dir = str(work_dir)
    cfg.dashboard = "disabled"
    cfg.non_interactive = True

    cfg.data.dataset_dir = str(work_dir / "dataset")
    cfg.data.train_load_dir_list = [[pair["primary_dir"], pair["secondary_dir"]] for pair in job.pairs]
    cfg.data.validation_load_dir_list = []
    cfg.data.test_load_dir_list = []

    cfg.finetune.train_dir = str(work_dir / "finetune")
    cfg.finetune.baseline_base_ckpt = str(base_ckpt)
    cfg.finetune.baseline_deblur_ckpt = str(deblur_ckpt or "")

    cfg.finetune.base.enabled = True
    cfg.finetune.base.detector_order = [0, 1]
    cfg.finetune.base.dataset_dir = str(work_dir / "dataset")
    cfg.finetune.base.train_dir = str(work_dir / "finetune" / "base")
    cfg.finetune.base.init_ckpt = str(base_ckpt)
    cfg.finetune.base.load_ckpt = ""
    cfg.finetune.base.batch_size = int(job.base_finetune_batch_size)
    cfg.finetune.base.compile = bool(job.use_compile)
    cfg.finetune.base.channels_last_3d = spec.channels_last_3d
    cfg.finetune.base.megacache_dir = str(work_dir / "megacache")
    cfg.finetune.base.optim.total_steps = int(job.base_finetune_iterations)

    cfg.finetune.deblur.enabled = bool(job.deblur)
    cfg.finetune.deblur.dataset_dir = str(work_dir / "dataset")
    cfg.finetune.deblur.train_dir = str(work_dir / "finetune" / "deblur")
    cfg.finetune.deblur.base_ckpt = ""
    cfg.finetune.deblur.init_deblur_ckpt = str(deblur_ckpt or "")
    cfg.finetune.deblur.load_ckpt = ""
    cfg.finetune.deblur.batch_size = int(job.deblur_finetune_batch_size)
    cfg.finetune.deblur.compile = bool(job.use_compile)
    cfg.finetune.deblur.channels_last_3d = spec.channels_last_3d
    cfg.finetune.deblur.megacache_dir = str(work_dir / "megacache")
    cfg.finetune.deblur.optim.total_steps = int(job.deblur_finetune_iterations)

    cfg.inference.detector_order = [0, 1]
    cfg.inference.experiment_index = 0
    cfg.inference.dataset_dir = str(work_dir / "dataset" / "train")
    cfg.inference.inference_dir = job.pairs[0]["run_dir"] if job.pairs else str(work_dir / "inference")
    cfg.inference.output_dir = job.pairs[0]["output_dir"] if job.pairs else ""
    cfg.inference.load_ckpt = job.final_checkpoint_path
    if job.deblur:
        cfg.inference.sigma = [float(v) for v in job.deblur_strength]
    else:
        cfg.inference.sigma = [0] * spec.model_ndim
    cfg.inference.output_bits = int(job.output_bits)
    cfg.inference.compress = bool(job.compress)
    cfg.inference.batch_size = int(job.inference_batch_size)
    cfg.inference.quantiles = [float(value) for value in job.inference_quantiles]
    cfg.inference.compile = bool(job.use_compile)
    cfg.inference.megacache_dir = str(work_dir / "megacache")

    work_dir.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(config=cfg, f=Path(job.config_path))

    for idx, pair in enumerate(job.pairs):
        inference_cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=False))
        inference_cfg.inference.experiment_index = idx
        inference_cfg.inference.inference_dir = pair["run_dir"]
        inference_cfg.inference.output_dir = pair["output_dir"]
        OmegaConf.save(config=inference_cfg, f=Path(pair["config_path"]))

    _write_denoise_run_manifest(job)


# The folder in the record of a Denoise run's first output that holds what its outputs share.
_DENOISE_SHARED = "denoise"


def _write_denoise_run_manifest(job: DenoiseJobState) -> None:
    spec = get_denoise_run_spec(job.dimension)
    final_variant: Literal["base", "deblur"] = "deblur" if job.deblur else "base"
    payload = {
        "schema_version": 1,
        "job_id": job.job_id,
        "status": job.status,
        "created_at_ms": job.created_at_ms,
        "finished_at_ms": job.finished_at_ms,
        **fastfib_env.source_version(),
        "dimension": job.dimension,
        "model_ndim": spec.model_ndim,
        "model_name": job.model_name,
        "model_source": job.model_source,
        "finetune": job.finetune,
        "deblur": job.deblur,
        "start_base_checkpoint": job.start_base_checkpoint,
        "start_deblur_checkpoint": job.start_deblur_checkpoint or None,
        "selected_checkpoint": job.checkpoint_path or None,
        "selected_checkpoint_metadata": job.checkpoint_metadata or None,
        "final_checkpoint": job.final_checkpoint_path,
        "final_checkpoint_kind": final_variant,
        "final_checkpoint_source": "fine_tuned" if job.finetune else job.model_source,
        "template_path": str(spec.template_path(fastfib_env.fastfib_root())),
        "inference_quantiles": [float(value) for value in job.inference_quantiles],
        "sigma_max": job.sigma_max,
        "deblur_strength": job.deblur_strength,
        "output_bits": job.output_bits,
        "compress": job.compress,
        "delete_dataset": job.delete_dataset,
        "dataset_deleted": job.dataset_deleted,
        "config_path": job.config_path,
        "work_dir": job.work_dir,
        "pairs": job.pairs,
        "error": job.error,
    }
    manifest_path = Path(job.manifest_path)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(config=OmegaConf.create(payload), f=manifest_path)


# --- Pretrain: a new model trained from scratch -------------------------------------------------------

# The run's config in its folder; also what marks a folder as a Pretrain run (only those are replaced).
_PRETRAIN_CONFIG = "pretrain_config.yaml"
# Each step of a run that has started ("started") or finished ("done"), so that a resumed run continues
# the step it stopped in and skips the finished ones.
_PRETRAIN_PROGRESS = "pretrain_progress.json"
# The trained steps: their folder in the run (where they save last.pt) and their name.
_PRETRAIN_TRAINED = {"base": ("train", "Base"), "deblur": ("train_deblur", "Deblur")}


def _pretrain_template_path(dimension: str) -> Path:
    """The packaged recipe of a 2D or 3D model, the Pretrain page's template."""
    name = "config_default.yaml" if dimension == "3d" else "config_default_2d.yaml"
    return fastfib_env.fastfib_root() / "src" / "fastfib" / "config" / name


def _pretrain_settings(template: Any, payload: StartPretrainJobRequest) -> dict[str, Any]:
    """The recipe as used: each setting from the request, else the template's."""

    def pick(value: Any, default: Any) -> Any:
        return default if value is None else value

    return {
        "base_steps": int(pick(payload.base_steps, template.train.optim.total_steps)),
        "deblur_steps": int(pick(payload.deblur_steps, template.train_deblur.optim.total_steps)),
        "learning_rate": float(pick(payload.learning_rate, template.train.optim.base_lr)),
        "warmup_steps": int(pick(payload.warmup_steps, template.train.optim.warmup_steps)),
        "base_batch_size": int(pick(payload.base_batch_size, template.train.batch_size)),
        "deblur_batch_size": int(pick(payload.deblur_batch_size, template.train_deblur.batch_size)),
        "patch_shape": [int(v) for v in pick(payload.patch_shape, template.data.patch_shape)],
        "patch_overlap": [int(v) for v in pick(payload.patch_overlap, template.data.patch_overlap)],
        "save_interval": int(pick(payload.save_interval, template.train.save_freq)),
        "chs_hidden": int(pick(payload.chs_hidden, template.model.chs_hidden)),
        "depth": int(pick(payload.depth, template.model.depth)),
        "kernel_size": int(pick(payload.kernel_size, template.model.kernel_size)),
        "lambda_anchor": float(pick(payload.lambda_anchor, template.train_deblur.lambda_anchor)),
        "lambda_zero_consistency": float(
            pick(payload.lambda_zero_consistency, template.train_deblur.lambda_zero_consistency)
        ),
        "sigma_ramp_steps": int(pick(payload.sigma_ramp_steps, template.train_deblur.sigma_ramp_steps)),
        "compile": bool(payload.use_compile),
        "mixed_precision": bool(payload.mixed_precision),
    }


def _pretrain_settings_problem(
    settings: dict[str, Any], dimension: str, *, base: bool = True, deblur: bool = True
) -> str | None:
    shape, overlap = settings["patch_shape"], settings["patch_overlap"]
    if any(v <= 0 for v in shape) or any(v < 0 for v in overlap):
        return "Patch sizes must be positive and overlaps not negative."
    if any(o >= p for o, p in zip(overlap, shape, strict=True)):
        return "Each patch overlap must be smaller than the patch size."
    if dimension == "2d" and (shape[0] != 1 or overlap[0] != 0):
        return "A 2D model works on single planes: the patch's Z size must be 1 and its Z overlap 0."
    if (base and settings["warmup_steps"] >= settings["base_steps"]) or (
        deblur and settings["warmup_steps"] >= settings["deblur_steps"]
    ):
        return "The warmup must be shorter than every trained stage."
    if deblur and settings["sigma_ramp_steps"] >= settings["deblur_steps"]:
        return "The deblur sigma ramp must be shorter than the deblur training."
    return None


def _patch_depth_problem(patch_shape: list[int], extra_pad: list[int], depth: int, dimension: str) -> str | None:
    """Why the network cannot take these patches. It halves its input ``depth`` times, so every size it
    is given must be a multiple of 2**depth: the patch in training, and the patch with its padding on
    both sides in validation and when the model is applied."""
    factor = 2**depth
    axes = range(3) if dimension == "3d" else range(1, 3)
    names = "ZYX"
    bad = [f"{names[axis]} {patch_shape[axis]}" for axis in axes if patch_shape[axis] % factor]
    if bad:
        return (
            f"With network depth {depth}, each patch size must be a multiple of {factor}; "
            f"these are not: {', '.join(bad)}."
        )
    bad = [f"{names[axis]} {extra_pad[axis]}" for axis in axes if (2 * extra_pad[axis]) % factor]
    if bad:
        return (
            f"Network depth {depth} needs patches padded by a multiple of {factor // 2} pixels per side; "
            f"the recipe pads by {', '.join(bad)}. Use a smaller depth."
        )
    return None


def _pretrain_progress(run: Path) -> dict[str, str]:
    path = run / _PRETRAIN_PROGRESS
    return json.loads(path.read_text()) if path.is_file() else {}


def _resume_checkpoints(job: PretrainJobState) -> dict[str, Path]:
    """The save each trained step of a resumed job continues from.

    A step that started and did not finish continues from its ``last.pt``; one that finished or never
    started needs none. Raises ValueError when a needed save (or the finished base model the deblur
    step trains on) is missing.
    """
    run = Path(job.run_dir)
    progress = _pretrain_progress(run)
    checkpoints: dict[str, Path] = {}
    for key, (folder, label) in _PRETRAIN_TRAINED.items():
        if not getattr(job, key) or progress.get(key) != "started":
            continue
        checkpoint = run / folder / "last.pt"
        if not checkpoint.is_file():
            raise ValueError(
                f"{label} training stopped before its first save ({checkpoint} does not exist), so it cannot be "
                "resumed; start the training again."
            )
        checkpoints[key] = checkpoint
    base_model = run / _PRETRAIN_TRAINED["base"][0] / "last.pt"
    if job.base and job.deblur and progress.get("base") == "done" and progress.get("deblur") != "done":
        if not base_model.is_file():
            raise ValueError(f"The trained base model {base_model} is missing; start the training again.")
    return checkpoints


def _build_pretrain_config(job: PretrainJobState) -> None:
    """The run's config: the packaged recipe of its 2D/3D with the job's data, settings and paths."""
    run = Path(job.run_dir)
    settings = job.settings
    resume_from = _resume_checkpoints(job) if job.resume else {}
    cfg = OmegaConf.load(_pretrain_template_path(job.dimension))
    cfg.exp_dir = str(run)
    cfg.dashboard = "disabled"
    cfg.non_interactive = True

    cfg.data.train_load_dir_list = [[item["primary_dir"], item["secondary_dir"]] for item in job.training_sets]
    cfg.data.validation_load_dir_list = [[item["primary_dir"], item["secondary_dir"]] for item in job.validation_sets]
    cfg.data.test_load_dir_list = []
    cfg.data.patch_shape = settings["patch_shape"]
    cfg.data.patch_overlap = settings["patch_overlap"]
    for name in ("chs_hidden", "depth", "kernel_size"):
        cfg.model[name] = settings[name]

    # The deblur stage follows these through the template's interpolations.
    cfg.train.enable_validation = bool(job.validation_sets)
    cfg.train.save_freq = settings["save_interval"]
    cfg.train.val_freq = settings["save_interval"]
    cfg.train.compile = settings["compile"]
    cfg.train.mixed_precision = settings["mixed_precision"]
    cfg.train.batch_size = settings["base_batch_size"]
    cfg.train_deblur.batch_size = settings["deblur_batch_size"]
    for section, steps in ((cfg.train, settings["base_steps"]), (cfg.train_deblur, settings["deblur_steps"])):
        section.optim.total_steps = steps
        section.optim.base_lr = settings["learning_rate"]
        section.optim.warmup_steps = settings["warmup_steps"]
    cfg.train_deblur.base_ckpt = str(run / "train" / "last.pt") if job.base else job.base_checkpoint
    if job.sigma_max is not None:
        cfg.train_deblur.sigma_max = list(job.sigma_max)
    cfg.train_deblur.lambda_anchor = settings["lambda_anchor"]
    cfg.train_deblur.lambda_zero_consistency = settings["lambda_zero_consistency"]
    cfg.train_deblur.sigma_ramp_steps = settings["sigma_ramp_steps"]
    # A resumed step continues from its last save; a step that starts afresh has none.
    cfg.train.load_ckpt = str(resume_from.get("base", ""))
    cfg.train_deblur.load_ckpt = str(resume_from.get("deblur", ""))

    run.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(config=cfg, f=Path(job.config_path))


def _run_pretrain_job(job: PretrainJobState) -> None:
    try:
        run = Path(job.run_dir)
        problem = _pretrain_replace_problem(run)
        if problem:
            raise OutputNotReplaceable(problem)
        if not job.resume and (run.exists() or run.is_symlink()):
            if not job.overwrite:
                raise FileExistsError(str(run))
            shutil.rmtree(run)
        _build_pretrain_config(job)

        progress = _pretrain_progress(run) if job.resume else {}
        total_steps = (job.settings["base_steps"] if job.base else 0) + (
            job.settings["deblur_steps"] if job.deblur else 0
        )
        planned: list[tuple[str, str, str, bool, float]] = []
        if progress.get("preprocess") != "done":
            # Preparing the data takes far less than the training; a small share of the whole.
            planned.append(("Prepare data", "preprocess", "preprocess.py", False, 0.02 * total_steps))
        if job.base and progress.get("base") != "done":
            planned.append(("Base training", "base", "train.py", True, float(job.settings["base_steps"])))
        if job.deblur and progress.get("deblur") != "done":
            planned.append(("Deblur training", "deblur", "train_deblur.py", True, float(job.settings["deblur_steps"])))
        _plan_stages(job, [Stage(label, kind=key, weight=weight) for label, key, _, _, weight in planned])

        for index, (label, key, script, use_gpus, _) in enumerate(planned):
            _raise_if_stopped(job)
            _start_stage(job, index)
            progress[key] = "started"
            (run / _PRETRAIN_PROGRESS).write_text(json.dumps(progress))
            _run_fastfib_script(job, label, script, use_gpus=use_gpus)
            _finish_stage(job)
            progress[key] = "done"
            (run / _PRETRAIN_PROGRESS).write_text(json.dumps(progress))
    except Exception as exc:
        finish_job(job, exc)
    else:
        finish_job(job, None)


def _terminate_process_group(process: subprocess.Popen[str]) -> None:
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return


def _kill_process_group(process: subprocess.Popen[str]) -> None:
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        return


def _run_fastfib_script(
    job: DenoiseJobState | PretrainJobState,
    stage_label: str,
    script_name: str,
    *,
    use_gpus: bool,
    config_path: str | Path | None = None,
) -> None:
    """Run ``fastfib/scripts/<script_name> --config <config>`` as a stage of ``job``; on the job's GPUs
    when ``use_gpus``, with one process per GPU when there are several."""
    fastfib_root = fastfib_env.fastfib_root()
    script = fastfib_root / "scripts" / script_name
    resolved_config_path = Path(job.config_path if config_path is None else config_path)
    env = fastfib_env.subprocess_env()
    if use_gpus:
        env["CUDA_VISIBLE_DEVICES"] = ",".join(str(index) for index in job.gpu_indices)

    python_executable = fastfib_env.python_executable()
    if use_gpus and len(job.gpu_indices) > 1:
        cmd = [
            python_executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            f"--nproc_per_node={len(job.gpu_indices)}",
            str(script),
            "--config",
            str(resolved_config_path),
        ]
    else:
        cmd = [python_executable, str(script), "--config", str(resolved_config_path)]

    _run_job_process(job, stage_label, cmd, env, fastfib_root)


# Job processes run in their own sessions, so they would outlive the server; it stops them on exit.
_live_processes: set[subprocess.Popen[str]] = set()
_live_processes_lock = threading.Lock()


@atexit.register
def _stop_live_processes() -> None:
    with _live_processes_lock:
        processes = list(_live_processes)
    for process in processes:
        if process.poll() is None:
            _terminate_process_group(process)


def _run_job_process(job: StagedJob, stage_label: str, cmd: list[str], env: dict[str, str], cwd: Path) -> None:
    """Run ``cmd`` as one stage of ``job``: keep its output tail, stop it with the job, fail on a non-zero exit."""
    tail: deque[str] = deque(maxlen=_LOG_TAIL_LINES)
    with job.lock:
        job.current = stage_label
        job.log_tail = []
    env = {**env, PROGRESS_ENV: "1"}

    process = subprocess.Popen(
        cmd,
        cwd=str(cwd),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        start_new_session=True,
    )
    with _live_processes_lock:
        _live_processes.add(process)
    try:
        _follow_job_process(job, stage_label, process, tail)
    finally:
        with _live_processes_lock:
            _live_processes.discard(process)


def _follow_job_process(job: StagedJob, stage_label: str, process: subprocess.Popen[str], tail: deque[str]) -> None:
    assert process.stdout is not None
    output_queue: queue.Queue[str | None] = queue.Queue()

    def read_output() -> None:
        try:
            while True:
                output_line = process.stdout.readline()
                if output_line == "":
                    break
                output_queue.put(output_line)
        finally:
            output_queue.put(None)

    reader = threading.Thread(target=read_output, name=f"job-output-{process.pid}", daemon=True)
    reader.start()
    reader_done = False
    exited_at: float | None = None

    while True:
        try:
            queued_line = output_queue.get(timeout=0.2)
        except queue.Empty:
            queued_line = ""

        if queued_line is None:
            reader_done = True
        elif queued_line:
            line = queued_line.rstrip()
            record = parse_progress_line(line)
            if record is not None:
                with job.lock:
                    if job.progress is not None:
                        job.progress.update(record)
            else:
                tail.append(line)
                with job.lock:
                    job.log_tail = list(tail)

        if job.stop_event.is_set() and process.poll() is None:
            _terminate_process_group(process)
            try:
                process.wait(timeout=_STOP_GRACE_SECONDS)
            except subprocess.TimeoutExpired:
                _kill_process_group(process)
                process.wait(timeout=_KILL_WAIT_SECONDS)
            raise JobStopped()

        if process.poll() is not None and reader_done and output_queue.empty():
            break
        if process.poll() is not None and not reader_done:
            exited_at = exited_at or time.monotonic()
            if time.monotonic() - exited_at > _OUTPUT_GRACE_SECONDS:
                # Something the stage started still holds its output; stop it rather than wait forever.
                _kill_process_group(process)
                break

    returncode = process.wait()
    if returncode != 0:
        tail_text = "\n".join(tail)
        raise RuntimeError(
            f"{stage_label} failed with exit code {returncode}." + (f"\n{tail_text}" if tail_text else "")
        )


def _align_stage_label(job: AlignJobState, idx: int) -> str:
    if len(job.pairs) > 1:
        return f"Aligning pair {idx + 1}/{len(job.pairs)}"
    return f"Aligning set {job.batch_index}/{job.batch_size}" if job.batch_size > 1 else "Aligning"


def _number(value: float) -> str:
    """Exact command-line text of a number: 5 for 5.0, every digit otherwise."""
    return str(int(value)) if float(value).is_integer() else repr(float(value))


def _align_command(job: AlignJobState, pair: dict[str, Any]) -> list[str]:
    options = job.options
    cmd = [
        fastfib_env.python_executable(),
        "-m",
        "fastfib.commands.align",
        "--primary",
        pair["primary_dir"],
        "--output",
        pair["run_dir"],
        "--xy-nm",
        _number(options["xy_nm"]),
        "--no-report",
    ]
    if options.get("fine_fit") is not None:
        cmd.append("--fine-fit" if options["fine_fit"] else "--no-fine-fit")
    if pair["secondary_dir"]:
        cmd += ["--secondary", pair["secondary_dir"]]
    if options.get("align_with", "both") != "both":
        cmd += ["--align-with", options["align_with"]]
    written = [role for role in _DETECTORS if pair[f"{role}_output_dir"]]
    cmd += ["--write", ",".join(written)]
    for role in written:
        cmd += [f"--output-{role}", pair[f"{role}_output_dir"]]
    if options.get("z_nm") is not None:
        cmd += ["--z-nm", _number(options["z_nm"])]
    if not options.get("even", True):
        cmd.append("--no-even")
    if options.get("compress"):
        cmd.append("--compression")
    if options.get("output_bits", "keep") != "keep":
        cmd += ["--bits", str(options["output_bits"])]
    quantiles = options.get("window_quantiles") or DEFAULT_QUANTILES
    if tuple(quantiles) != tuple(DEFAULT_QUANTILES):
        cmd += ["--window-quantiles", _number(quantiles[0]), _number(quantiles[1])]
    if not options.get("deformations", True):
        cmd.append("--rigid-only")
    if not options.get("multi_separation", True):
        cmd.append("--no-multi-separation")
    if not options.get("band_correction", True):
        cmd.append("--no-band-correction")
    if options.get("remove_lean"):
        cmd.append("--remove-lean")
    if options.get("keep_clipped"):
        cmd.append("--keep-clipped")
    # Pairs that cannot be matched keep zero movement and mark the run with warnings.
    cmd.append("--allow-unresolved-rigid")
    for name, value in (options.get("settings") or {}).items():
        cmd += ["--setting", alignment_settings.setting_argument(name, value)]
    if job.overwrite:
        # The command replaces only folders written by an alignment run; anything else fails the job.
        cmd.append("--overwrite")
    return cmd


def _alignment_warnings(run_dir: Path) -> dict[str, int]:
    """The non-zero warning counts of a finished alignment run, from its status record."""
    status_path = run_dir / "status.json"
    try:
        status = json.loads(status_path.read_text())
    except (OSError, ValueError) as exc:
        raise RuntimeError(f"The alignment finished without a readable status record: {status_path}") from exc
    return {str(name): int(count) for name, count in (status.get("warnings") or {}).items() if count}


def _replace_align_records(job: AlignJobState, pair: dict[str, Any]) -> None:
    """New records for the set's outputs, the first holding the run and the other linking to it. The
    outputs are checked first as the alignment command will check them, so that a run refused there has
    not already replaced the records."""
    for role in _DETECTORS:
        target = pair[f"{role}_output_dir"]
        if not target or not (Path(target).exists() or Path(target).is_symlink()):
            continue
        problem = _align_replace_problem(Path(target))
        if problem:
            raise OutputNotReplaceable(problem)
        if not job.overwrite:
            raise FileExistsError(target)
    record_dirs = records.replace_records(Path(job.save_dir), _align_output_names(pair), overwrite=job.overwrite)
    records.share(record_dirs[0], _ALIGN_RUN, record_dirs)


def _run_align_job(job: AlignJobState) -> None:
    try:
        # The alignment runs many processes; each must stay single-threaded.
        env = fastfib_env.subprocess_env(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
        gpu_indices = job.options.get("gpu_indices")
        if gpu_indices:
            env["CUDA_VISIBLE_DEVICES"] = ",".join(str(index) for index in gpu_indices)

        _plan_stages(job, [Stage(_align_stage_label(job, idx), kind="align") for idx in range(len(job.pairs))])

        for idx, pair in enumerate(job.pairs):
            _raise_if_stopped(job)
            _start_stage(job, idx)
            _replace_align_records(job, pair)
            _run_job_process(
                job,
                _align_stage_label(job, idx),
                _align_command(job, pair),
                env,
                fastfib_env.fastfib_root(),
            )
            warnings = _alignment_warnings(Path(pair["run_dir"]))
            with job.lock:
                for name, count in warnings.items():
                    job.warnings[name] = job.warnings.get(name, 0) + count
            _finish_stage(job)
    except Exception as exc:
        finish_job(job, exc)
    else:
        finish_job(job, None)


def _run_denoise_stages(job: DenoiseJobState) -> None:
    # Every output and record is checked before any is deleted; only an earlier Denoise output is replaced.
    output_dirs = [Path(pair["output_dir"]) for pair in job.pairs]
    for output_dir in output_dirs:
        if (output_dir.exists() or output_dir.is_symlink()) and not job.overwrite:
            raise FileExistsError(str(output_dir))
        problem = replace_problem(output_dir, "denoise")
        if problem:
            raise OutputNotReplaceable(problem)
    record_dirs = records.replace_records(
        Path(job.save_dir), [pair["output_name"] for pair in job.pairs], overwrite=job.overwrite
    )
    job.records_written = True
    for output_dir in output_dirs:
        remove_for_replacement(output_dir, "denoise")

    Path(job.work_dir).mkdir()
    records.share(record_dirs[0], _DENOISE_SHARED, record_dirs)
    _build_denoise_config(job)

    stages: list[tuple[str, str, bool, str | None]] = [("Preprocess", "preprocess.py", False, None)]
    if job.finetune:
        stages.append(("Fine-tune", "finetune.py", True, None))
    inference_count = len(job.pairs)
    for idx, pair in enumerate(job.pairs):
        stages.append((f"Inference {idx + 1}/{inference_count}", "inference.py", True, pair["config_path"]))

    # The fine-tune runs its base and then its deblur steps in one process.
    finetune_steps = {"finetune.base": float(job.base_finetune_iterations)}
    if job.deblur:
        finetune_steps["finetune.deblur"] = float(job.deblur_finetune_iterations)
    _plan_stages(
        job,
        [
            Stage(label, kind=script_name, steps=finetune_steps if script_name == "finetune.py" else None)
            for label, script_name, *_ in stages
        ],
    )

    for index, (stage_label, script_name, use_gpus, config_path) in enumerate(stages):
        _raise_if_stopped(job)
        _start_stage(job, index)
        _run_fastfib_script(job, stage_label, script_name, use_gpus=use_gpus, config_path=config_path)
        _finish_stage(job)

    if job.delete_dataset:
        _delete_denoise_dataset(job)


def _delete_denoise_dataset(job: DenoiseJobState) -> None:
    """Delete the prepared data of a finished run; a failure is a warning, since every output is written."""
    dataset_dir = Path(job.work_dir) / "dataset"
    try:
        if dataset_dir.exists():
            shutil.rmtree(dataset_dir)
    except OSError as exc:
        with job.lock:
            job.warnings.append(f"The prepared data {dataset_dir} could not be deleted: {exc}")
        return
    with job.lock:
        job.dataset_deleted = True


def _run_denoise_job(job: DenoiseJobState) -> None:
    try:
        _run_denoise_stages(job)
        finish_job(job, None)
        _write_denoise_run_manifest(job)
    except Exception as exc:
        finish_job(job, exc)
        if job.records_written and Path(job.work_dir).exists():
            try:
                _write_denoise_run_manifest(job)
            except Exception as manifest_exc:
                with job.lock:
                    note = f"The run manifest {job.manifest_path} could not be written: {manifest_exc}"
                    job.error = f"{job.error}\n{note}" if job.error else note


def _run_roi_save_job(job: RoiSaveJobState) -> None:
    try:
        datasets = [(Path(item["source_dir"]), item["save_to"]) for item in job.datasets]
        save_dir = Path(job.save_dir)
        roi = RoiBounds(**job.roi)

        plans = build_save_plans(
            datasets,
            save_dir=save_dir,
            roi=roi,
            invert_lut=job.invert_lut,
            overwrite=job.overwrite,
            round_down_shapes=job.round_down_shapes,
            copy_metadata_risky=job.copy_metadata_risky,
            mask_cval=job.mask_cval,
            allowed_roots=_roots(),
        )
        # Every output is checked before the records are replaced; save_roi_fast replaces both together
        # only after validation and window measurement succeed.
        for plan in plans:
            problem = replace_problem(plan.output_dir, "roi")
            if problem:
                raise OutputNotReplaceable(problem)
        record_problem = records.replace_records_problem(save_dir, [plan.save_to for plan in plans])
        if record_problem:
            raise OutputNotReplaceable(record_problem)
        record_dirs: list[Path] = []

        def on_before_replace() -> None:
            record_dirs[:] = records.replace_records(
                save_dir, [plan.save_to for plan in plans], overwrite=job.overwrite
            )

        with job.lock:
            job.total = sum(len(p.tiff_paths) for p in plans)

        def on_progress(dataset_idx: int, delta: int, src_path: Path) -> None:
            if delta <= 0:
                return
            with job.lock:
                job.processed += int(delta)
                job.current = f"{dataset_idx + 1}/{len(plans)} · {src_path.name}"

        def on_stage(text: str) -> None:
            with job.lock:
                job.current = text

        result = save_roi_fast(
            plans,
            roi=roi,
            invert_lut=job.invert_lut,
            mask_cval=job.mask_cval,
            added_padding=job.added_padding,
            output_bits=job.output_bits,
            window_quantiles=job.window_quantiles,
            interpolate_x=job.interpolate_x,
            interpolate_y=job.interpolate_y,
            stop_event=job.stop_event,
            overwrite=job.overwrite,
            on_progress=on_progress,
            on_stage=on_stage,
            on_before_replace=on_before_replace,
        )
        with job.lock:
            job.conversions = result.conversions
        _raise_if_stopped(job)
        if not record_dirs and plans:
            on_before_replace()

        for plan, record_dir, conversion in zip(plans, record_dirs, result.conversions, strict=True):
            write_roi_metadata_txt(
                plan,
                record_dir,
                roi=roi,
                invert_lut=job.invert_lut,
                copy_metadata_risky=job.copy_metadata_risky,
                mask_cval=job.mask_cval,
                added_padding=job.added_padding,
                conversion=conversion,
                interpolate_x=job.interpolate_x,
                interpolate_y=job.interpolate_y,
                workers_used=result.workers,
                elapsed_ms=_now_ms() - int(plan.output_dir_created_at_ms),
            )
    except Exception as exc:
        finish_job(job, exc)
    else:
        finish_job(job, None)


@router.post("/roi-save/start")
def start_roi_save_job(
    payload: StartRoiSaveJobRequest,
    x_fastfib_clientid: str | None = Header(None),
    queue: bool = False,
) -> JSONResponse:
    client_id = require_client_id(x_fastfib_clientid)
    roots = _roots()
    save_dir = require_path(payload.save_dir, roots, "dir", "Save directory")

    try:
        mask_cval = parse_mask_cval(payload.mask_cval)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    _require_quantiles(payload.window_quantiles)

    seen: set[str] = set()
    datasets: list[dict[str, Any]] = []
    conflicts: list[dict[str, str]] = []
    sources: list[Path] = []
    outputs: list[Path] = []

    for idx, item in enumerate(payload.datasets):
        save_to = item.save_to.strip()
        if not is_safe_save_to_name(save_to):
            raise HTTPException(status_code=400, detail=f"Invalid save-to name: {save_to!r}.")
        if save_to in seen:
            raise HTTPException(status_code=400, detail=f"Duplicate save-to name: {save_to!r}.")
        seen.add(save_to)

        resolved = require_path(item.source_dir, roots, "dir", f"Dataset {idx + 1}")

        out_dir = _resolve_output_dir(save_dir, save_to, label="save-to folder")

        # A cval the data cannot hold is refused now; an empty folder fails when the job plans its slices.
        first_tiff = next(iter(list_top_level_tiffs(resolved, allowed_roots=roots)), None)
        if first_tiff is not None:
            try:
                check_mask_cval_for_tiff(mask_cval, first_tiff)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

        if (out_dir.exists() or out_dir.is_symlink()) and not payload.overwrite:
            conflicts.append({"sourceDir": str(resolved), "outputDir": str(out_dir), "saveTo": save_to})
        elif not payload.overwrite:
            conflicts.extend(
                {"sourceDir": str(resolved), "outputDir": str(record), "saveTo": save_to}
                for record in _record_conflicts(save_dir, [save_to])
            )

        sources.append(resolved)
        outputs.append(out_dir)
        datasets.append({"source_dir": str(resolved), "save_to": save_to})

    _require_records_root(save_dir)
    names = [item["save_to"] for item in datasets]
    _require_outputs_apart([*outputs, *(records.record_dir(save_dir, name) for name in names)], sources)
    _require_replaceable(outputs, "roi")
    _require_replaceable_records(save_dir, names)

    if conflicts and not payload.overwrite:
        return JSONResponse(
            status_code=409,
            content={
                "detail": "One or more output folders already exist.",
                "conflicts": conflicts,
            },
        )

    job = RoiSaveJobState(
        job_id=_new_job_id("roi"),
        owner_client_id=client_id,
        save_dir=str(save_dir),
        datasets=datasets,
        roi={
            "x0": int(payload.x0),
            "x1": int(payload.x1),
            "y0": int(payload.y0),
            "y1": int(payload.y1),
            "z0": int(payload.z0),
            "z1": int(payload.z1),
        },
        mask_cval=mask_cval,
        added_padding=int(payload.added_padding),
        output_bits=payload.output_bits,
        window_quantiles=(float(payload.window_quantiles[0]), float(payload.window_quantiles[1])),
        interpolate_x=float(payload.interpolate_x),
        interpolate_y=float(payload.interpolate_y),
        invert_lut=bool(payload.invert_lut),
        copy_metadata_risky=bool(payload.copy_metadata_risky),
        round_down_shapes=bool(payload.round_down_shapes),
        overwrite=bool(payload.overwrite),
    )

    launch_or_queue_job(
        job,
        runner=lambda: _run_roi_save_job(job),
        thread_name="roi-save",
        queue=queue,
    )

    return JSONResponse(status_code=200, content={"jobId": job.job_id})


_DETECTORS = ("primary", "secondary")
# The alignment run's folder in the record of a set's first written output.
_ALIGN_RUN = "alignment"
# fastfib.alignment.runner.MARKER, in each folder an alignment run wrote (not imported: the runner loads torch).
ALIGNMENT_MARKER = ".fastfib-alignment"


def _align_output_names(pair: dict[str, Any]) -> list[str]:
    """The written outputs of an alignment set, primary first."""
    return [pair[f"{role}_output_name"] for role in _DETECTORS if pair[f"{role}_output_name"]]


@router.post("/align/start")
def start_align_job(
    payload: StartAlignJobRequest,
    x_fastfib_clientid: str | None = Header(None),
    queue: bool = False,
) -> JSONResponse:
    """Queue one alignment (``fastfib.commands.align``) per detector set."""
    client_id = require_client_id(x_fastfib_clientid)
    roots = _roots()
    options = payload.options
    if not math.isfinite(options.xy_nm):
        raise HTTPException(status_code=400, detail="XY pixel size must be finite.")
    if options.z_nm is not None and not math.isfinite(options.z_nm):
        raise HTTPException(status_code=400, detail="Z step must be finite.")
    _require_quantiles(options.window_quantiles)
    if options.gpu_indices is not None:
        _require_gpus(options.gpu_indices)
    try:
        settings = alignment_settings.check_settings(
            options.settings,
            lambda message: HTTPException(status_code=400, detail=message),
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    save_dir = require_path(payload.save_dir, roots, "dir", "Save directory")
    _require_records_root(save_dir)

    secondary_reason = secondary_mismatch_reason(
        [bool(pair.secondary_dir and pair.secondary_dir.strip()) for pair in payload.pairs]
    )
    if secondary_reason:
        raise HTTPException(status_code=400, detail=secondary_reason)

    seen_names: set[str] = set()
    inputs: list[Path] = []
    pairs: list[dict[str, Any]] = []
    for idx, pair in enumerate(payload.pairs):
        label = f"Set {idx + 1}"
        primary_dir = require_path(pair.primary_dir, roots, "dir", f"Primary detector of set {idx + 1}")
        secondary_dir = (
            require_path(pair.secondary_dir, roots, "dir", f"Secondary detector of set {idx + 1}")
            if pair.secondary_dir and pair.secondary_dir.strip()
            else None
        )
        if primary_dir == secondary_dir:
            raise HTTPException(status_code=400, detail=f"{label}: detector directories must be different.")
        detectors = [primary_dir, *([secondary_dir] if secondary_dir else [])]
        if options.align_with == "secondary" and secondary_dir is None:
            raise HTTPException(status_code=400, detail=f"{label}: aligning on the secondary detector needs one.")
        _require_valid_datasets(detectors, roots, "align", label)
        inputs.extend(detectors)

        outputs: dict[str, str] = {}
        names: dict[str, str] = {}
        for role in _DETECTORS[: len(detectors)]:
            name = (getattr(pair, f"{role}_output_name") or "").strip()
            if not name:
                continue
            if not is_safe_save_to_name(name):
                raise HTTPException(status_code=400, detail=f"{label}: invalid output folder name {name!r}.")
            if name in seen_names:
                raise HTTPException(status_code=400, detail=f"Duplicate output folder name: {name!r}.")
            seen_names.add(name)
            names[role] = name
            output_dir = _resolve_output_dir(save_dir, name, label=f"{label} output folder name")
            outputs[role] = str(output_dir)
        if not outputs:
            raise HTTPException(status_code=400, detail=f"{label}: choose at least one detector to write.")
        record_dirs = [str(records.record_dir(save_dir, name)) for name in names.values()]
        pairs.append(
            {
                "primary_dir": str(primary_dir),
                "secondary_dir": str(secondary_dir) if secondary_dir else "",
                "primary_output_name": names.get("primary", ""),
                "primary_output_dir": outputs.get("primary", ""),
                "secondary_output_name": names.get("secondary", ""),
                "secondary_output_dir": outputs.get("secondary", ""),
                # The run's files, in the record of the first written output; the other one links to them.
                "run_dir": str(Path(record_dirs[0]) / _ALIGN_RUN),
                "record_dirs": record_dirs,
            }
        )

    all_names = [name for pair in pairs for name in _align_output_names(pair)]
    _require_outputs_apart(
        [
            Path(target)
            for pair in pairs
            for target in (*pair["record_dirs"], pair["primary_output_dir"], pair["secondary_output_dir"])
            if target
        ],
        inputs,
    )
    for pair in pairs:
        for target in (pair["primary_output_dir"], pair["secondary_output_dir"]):
            if not target:
                continue
            problem = _align_replace_problem(Path(target))
            if problem:
                raise HTTPException(status_code=400, detail=problem)
    _require_replaceable_records(save_dir, all_names)

    conflicts: list[dict[str, str]] = []
    for pair in pairs:
        for target in (pair["primary_output_dir"], pair["secondary_output_dir"]):
            if target and (Path(target).exists() or Path(target).is_symlink()):
                conflicts.append({"kind": "aligned", "outputDir": target, "outputName": Path(target).name})
        for record in _record_conflicts(save_dir, _align_output_names(pair)):
            conflicts.append(
                {"kind": "record", "outputDir": str(record), "outputName": str(record.relative_to(save_dir))}
            )
    if conflicts and not payload.overwrite:
        return JSONResponse(
            status_code=409,
            content={"detail": "One or more alignment output folders already exist.", "conflicts": conflicts},
        )

    job_options = {**options.model_dump(exclude={"settings"}), "settings": settings}
    base_id = _new_job_id("align")
    created_at_ms = _now_ms()
    job_ids: list[str] = []
    for idx, pair in enumerate(pairs):
        job = AlignJobState(
            job_id=f"{base_id}_{idx + 1:03d}",
            owner_client_id=client_id,
            created_at_ms=created_at_ms,
            total=1,
            save_dir=str(save_dir),
            pairs=[pair],
            overwrite=bool(payload.overwrite),
            options=job_options,
            batch_index=idx + 1,
            batch_size=len(pairs),
        )
        launch_or_queue_job(
            job,
            runner=lambda job=job: _run_align_job(job),
            thread_name="align",
            queue=queue or idx > 0,
        )
        job_ids.append(job.job_id)
    return JSONResponse(status_code=200, content={"jobId": job_ids[0], "jobIds": job_ids})


class InspectDenoiseCheckpointRequest(BaseModel):
    path: str = Field(..., min_length=1)


@router.post("/denoise/inspect-checkpoint")
def inspect_denoise_checkpoint_endpoint(payload: InspectDenoiseCheckpointRequest) -> dict:
    """What the Denoise page shows for a custom checkpoint, from its record: kind, 2D/3D, sigma_max."""
    path = require_path(payload.path, _roots(), "file", "Saved Denoise checkpoint")
    try:
        metadata = _inspect_denoise_checkpoint(path)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "path": str(path),
        "kind": metadata["kind"],
        "dimension": metadata["dimension"],
        "sigmaMax": metadata.get("sigma_max"),
    }


@router.get("/denoise/bundled-models")
def bundled_denoise_models() -> list[dict]:
    """The bundled models, each with its deblur model's sigma_max, or why it cannot be used."""
    models = []
    for model in BUNDLED_MODELS:
        entry: dict[str, Any] = {
            "id": model.id,
            "label": model.label,
            "dimension": model.dimension,
            "name": model.name,
            "direction": model.direction,
            "sigmaMax": None,
            "error": None,
        }
        try:
            for variant in ("base", "deblur"):
                path = _bundled_checkpoint_path(model.id, variant)
                if not path.is_file():
                    raise ValueError(f"Missing bundled checkpoint: {path}")
                metadata = _inspect_denoise_checkpoint(path)
                if metadata["kind"] != variant or metadata["dimension"] != model.dimension:
                    raise ValueError(f"{path} records a {metadata['dimension']} {metadata['kind']} model.")
                if variant == "deblur":
                    entry["sigmaMax"] = metadata["sigma_max"]
        except ValueError as exc:
            entry["error"] = str(exc)
        models.append(entry)
    return models


@router.get("/denoise/defaults")
def denoise_defaults(dimension: Literal["2d", "3d"]) -> dict:
    """The Denoise template's run settings of a 2D or 3D model, which the Denoise page starts from."""
    return _denoise_defaults(dimension)


@router.post("/denoise/start")
def start_denoise_job(
    payload: StartDenoiseJobRequest,
    x_fastfib_clientid: str | None = Header(None),
    queue: bool = False,
) -> JSONResponse:
    client_id = require_client_id(x_fastfib_clientid)
    roots = _roots()

    save_dir = require_path(payload.save_dir, roots, "dir", "Save directory")
    _require_records_root(save_dir)

    _require_gpus(payload.gpu_indices)

    secondary_reason = secondary_mismatch_reason(
        [bool(pair.secondary_dir and pair.secondary_dir.strip()) for pair in payload.pairs]
    )
    if secondary_reason:
        raise HTTPException(status_code=400, detail=secondary_reason)
    if payload.finetune and not all(pair.secondary_dir and pair.secondary_dir.strip() for pair in payload.pairs):
        raise HTTPException(
            status_code=400,
            detail="Fine-tuning learns from the pair of detectors; these sets have only one. Choose Inference only.",
        )

    # The model: a bundled one or a saved file. Its record says what it is (2D/3D, kind, sigma_max).
    def inspected(path: Path) -> dict[str, Any]:
        try:
            return _inspect_denoise_checkpoint(path)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    checkpoint_path = ""
    checkpoint_metadata: dict[str, Any] = {}
    deblur_metadata: dict[str, Any] | None = None
    if payload.model_source == "saved":
        if payload.bundled_model:
            raise HTTPException(
                status_code=400, detail="A bundled model can only be chosen when model_source is 'bundled'."
            )
        selected_text = (payload.checkpoint_path or "").strip()
        if not selected_text:
            raise HTTPException(status_code=400, detail="Choose a saved checkpoint.")
        selected_checkpoint = require_path(selected_text, roots, "file", "Saved Denoise checkpoint")
        checkpoint_metadata = inspected(selected_checkpoint)
        checkpoint_path = str(selected_checkpoint)
        model_name = checkpoint_path
        dimension = checkpoint_metadata["dimension"]
        # One file: a base model, or a deblur model that also holds its base.
        start_base_checkpoint = checkpoint_path
        is_deblur_file = checkpoint_metadata["kind"] == "deblur"
        start_deblur_checkpoint = checkpoint_path if payload.deblur and is_deblur_file else ""
        deblur_metadata = checkpoint_metadata if is_deblur_file else None
    else:
        if (payload.checkpoint_path or "").strip():
            raise HTTPException(
                status_code=400,
                detail="A checkpoint path can only be supplied when model_source is 'saved'.",
            )
        try:
            bundled = get_bundled_model(payload.bundled_model or "")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        base_ckpt = _bundled_checkpoint_path(bundled.id, "base")
        deblur_ckpt = _bundled_checkpoint_path(bundled.id, "deblur")
        if not base_ckpt.is_file():
            raise HTTPException(status_code=400, detail=f"Missing bundled base checkpoint: {base_ckpt}")
        dimension = inspected(base_ckpt)["dimension"]
        if payload.deblur:
            if not deblur_ckpt.is_file():
                raise HTTPException(status_code=400, detail=f"Missing bundled deblur checkpoint: {deblur_ckpt}")
            deblur_metadata = inspected(deblur_ckpt)
        model_name = bundled.label
        start_base_checkpoint = str(base_ckpt)
        start_deblur_checkpoint = str(deblur_ckpt) if payload.deblur else ""

    template_path = _denoise_template_config_path(dimension)
    if not template_path.is_file():
        raise HTTPException(status_code=400, detail=f"Missing Denoise configuration template: {template_path}")

    # The deblur strength is the inference sigma, at most the deblur model's (recorded) sigma_max.
    sigma_max: list[float] | None = None
    deblur_strength: list[float] | None = None
    if payload.deblur:
        if deblur_metadata is None or deblur_metadata.get("kind") != "deblur":
            raise HTTPException(status_code=400, detail="This model has no deblur model; turn Deblur off.")
        sigma_max = [float(v) for v in deblur_metadata["sigma_max"]]
        deblur_strength = (
            [float(v) for v in payload.deblur_strength] if payload.deblur_strength is not None else list(sigma_max)
        )
        problem = _per_axis_problem(deblur_strength, len(sigma_max), "Deblur strength", sigma_max)
        if problem:
            raise HTTPException(status_code=400, detail=problem)

    seen_names: set[str] = set()
    job_id = _new_job_id("denoise")
    inputs: list[Path] = []
    pairs: list[dict[str, str]] = []
    for idx, pair in enumerate(payload.pairs):
        primary_dir = require_path(pair.primary_dir, roots, "dir", f"Primary dataset for pair {idx + 1}")
        secondary_dir = (
            require_path(pair.secondary_dir, roots, "dir", f"Secondary dataset for pair {idx + 1}")
            if pair.secondary_dir and pair.secondary_dir.strip()
            else None
        )
        if primary_dir == secondary_dir:
            raise HTTPException(
                status_code=400, detail=f"Pair {idx + 1}: primary and secondary dataset directories must be different."
            )
        detectors = [primary_dir, *([secondary_dir] if secondary_dir else [])]
        _require_valid_datasets(detectors, roots, "denoise", f"Pair {idx + 1}")
        inputs.extend(detectors)

        output_name = pair.output_name.strip()
        if not is_safe_save_to_name(output_name):
            raise HTTPException(
                status_code=400, detail=f"Invalid denoised output folder name for pair {idx + 1}: {output_name!r}."
            )
        if output_name in seen_names:
            raise HTTPException(status_code=400, detail=f"Duplicate output folder name: {output_name!r}.")
        seen_names.add(output_name)

        output_dir = _resolve_output_dir(save_dir, output_name, label=f"denoised output folder name for pair {idx + 1}")

        record_dir = records.record_dir(save_dir, output_name)
        pairs.append(
            {
                "primary_dir": str(primary_dir),
                # Without a secondary detector the primary is given as both: inference uses only the first.
                "secondary_dir": str(secondary_dir or primary_dir),
                "output_name": output_name,
                "output_dir": str(output_dir),
                "record_dir": str(record_dir),
                # Config and log of this pair's inference; its planes go straight to output_dir.
                "run_dir": str(record_dir / "inference"),
                "config_path": str(record_dir / "inference_config.yaml"),
            }
        )

    output_names = [pair["output_name"] for pair in pairs]
    record_dirs = [Path(pair["record_dir"]) for pair in pairs]
    # The files every output shares (settings, prepared data, fine-tuned model) are in the first record.
    work_dir = record_dirs[0] / _DENOISE_SHARED
    _require_outputs_apart([*record_dirs, *(Path(pair["output_dir"]) for pair in pairs)], inputs)

    if checkpoint_path:
        selected_checkpoint = Path(checkpoint_path)
        for pair in pairs:
            for folder in (Path(pair["output_dir"]), Path(pair["record_dir"])):
                if selected_checkpoint.is_relative_to(folder) or selected_checkpoint.resolve().is_relative_to(
                    folder.resolve()
                ):
                    raise HTTPException(
                        status_code=400,
                        detail=(
                            f"Selected checkpoint {selected_checkpoint} is inside {folder}, which this run "
                            "replaces; copy the checkpoint elsewhere or write the output under another name."
                        ),
                    )
    _require_replaceable([Path(pair["output_dir"]) for pair in pairs], "denoise")
    _require_replaceable_records(save_dir, output_names)

    conflicts: list[dict[str, str]] = []
    for pair in pairs:
        output_dir = Path(pair["output_dir"])
        if output_dir.exists() or output_dir.is_symlink():
            conflicts.append(
                {
                    "kind": "denoised",
                    "outputDir": str(output_dir),
                    "outputName": pair["output_name"],
                }
            )
    for record in _record_conflicts(save_dir, output_names):
        conflicts.append({"kind": "record", "outputDir": str(record), "outputName": str(record.relative_to(save_dir))})

    if conflicts and not payload.overwrite:
        return JSONResponse(
            status_code=409,
            content={
                "detail": "One or more output folders already exist.",
                "conflicts": conflicts,
            },
        )

    # Each run setting from the request, else the template's of the model's 2D/3D.
    defaults = _denoise_defaults(dimension)
    run_settings = {
        name: defaults[name] if getattr(payload, name) is None else getattr(payload, name) for name in _DENOISE_SETTINGS
    }

    config_path = work_dir / "denoise_config.yaml"
    manifest_path = work_dir / "manifest.yaml"
    final_variant: Literal["base", "deblur"] = "deblur" if payload.deblur else "base"
    if payload.finetune:
        final_checkpoint_path = work_dir / "finetune" / final_variant / "last.pt"
    else:
        final_checkpoint_path = Path(start_deblur_checkpoint if payload.deblur else start_base_checkpoint)
    job = DenoiseJobState(
        job_id=job_id,
        owner_client_id=client_id,
        total=1 + (1 if payload.finetune else 0) + len(pairs),
        save_dir=str(save_dir),
        work_dir=str(work_dir),
        config_path=str(config_path),
        manifest_path=str(manifest_path),
        pairs=pairs,
        dimension=dimension,
        model_name=model_name,
        model_source=payload.model_source,
        checkpoint_path=checkpoint_path,
        checkpoint_metadata=checkpoint_metadata,
        start_base_checkpoint=start_base_checkpoint,
        start_deblur_checkpoint=start_deblur_checkpoint,
        final_checkpoint_path=str(final_checkpoint_path),
        finetune=bool(payload.finetune),
        deblur=bool(payload.deblur),
        gpu_indices=[int(index) for index in payload.gpu_indices],
        use_compile=bool(payload.use_compile),
        base_finetune_batch_size=int(run_settings["base_finetune_batch_size"]),
        base_finetune_iterations=int(run_settings["base_finetune_iterations"]),
        deblur_finetune_batch_size=int(run_settings["deblur_finetune_batch_size"]),
        deblur_finetune_iterations=int(run_settings["deblur_finetune_iterations"]),
        inference_batch_size=int(run_settings["inference_batch_size"]),
        inference_quantiles=[float(value) for value in run_settings["inference_quantiles"]],
        overwrite=bool(payload.overwrite),
        sigma_max=sigma_max,
        deblur_strength=deblur_strength,
        output_bits=int(payload.output_bits),
        compress=bool(payload.compress),
        delete_dataset=bool(payload.delete_dataset),
    )

    launch_or_queue_job(
        job,
        runner=lambda: _run_denoise_job(job),
        thread_name="denoise",
        queue=queue,
    )

    return JSONResponse(
        status_code=200,
        content={"jobId": job_id, "runDir": str(work_dir), "manifestPath": str(manifest_path)},
    )


@router.get("/pretrain/defaults")
def pretrain_defaults(dimension: Literal["2d", "3d"]) -> dict:
    """The packaged recipe's settings of a 2D or 3D model, which the Pretrain page starts from."""
    template_path = _pretrain_template_path(dimension)
    if not template_path.is_file():
        raise HTTPException(status_code=500, detail=f"Missing Pretrain configuration template: {template_path}")
    empty = StartPretrainJobRequest(
        save_dir="-",
        model_name="-",
        training_sets=[PretrainSetSpec(primary_dir="-", secondary_dir="-")],
        dimension=dimension,
        gpu_indices=[0],
    )
    return _pretrain_settings(OmegaConf.load(template_path), empty)


@router.post("/pretrain/start")
def start_pretrain_job(
    payload: StartPretrainJobRequest,
    x_fastfib_clientid: str | None = Header(None),
    queue: bool = False,
) -> JSONResponse:
    client_id = require_client_id(x_fastfib_clientid)
    roots = _roots()

    save_dir = require_path(payload.save_dir, roots, "dir", "Save directory")
    model_name = payload.model_name.strip()
    if not is_safe_save_to_name(model_name):
        raise HTTPException(status_code=400, detail=f"Invalid model folder name: {model_name!r}.")
    _require_gpus(payload.gpu_indices)
    if not (payload.base or payload.deblur):
        raise HTTPException(status_code=400, detail="Choose Base, Deblur or both.")

    template_path = _pretrain_template_path(payload.dimension)
    if not template_path.is_file():
        raise HTTPException(status_code=400, detail=f"Missing Pretrain configuration template: {template_path}")
    template = OmegaConf.load(template_path)
    settings = _pretrain_settings(template, payload)
    problem = _pretrain_settings_problem(
        settings, payload.dimension, base=bool(payload.base), deblur=bool(payload.deblur)
    )
    if problem:
        raise HTTPException(status_code=400, detail=problem)

    # Deblur alone builds on an existing base model; its record decides the network.
    base_checkpoint = ""
    if payload.deblur and not payload.base:
        if not (payload.base_checkpoint or "").strip():
            raise HTTPException(status_code=400, detail="Choose the base model the deblur model is trained on.")
        path = require_path(payload.base_checkpoint, roots, "file", "Base model")
        try:
            metadata = _inspect_denoise_checkpoint(path)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if metadata["kind"] != "base":
            raise HTTPException(status_code=400, detail=f"{path} is a deblur model; choose a base model.")
        if metadata["dimension"] != payload.dimension:
            raise HTTPException(
                status_code=400,
                detail=f"{path} is a {metadata['dimension'].upper()} model, but this is a {payload.dimension.upper()} training.",
            )
        base_checkpoint = str(path)
        # The deblur model takes the base model's network, whatever the form says.
        depth = int(metadata["network"]["depth"])
    elif (payload.base_checkpoint or "").strip():
        raise HTTPException(status_code=400, detail="A base model is chosen only when Deblur is trained without Base.")
    else:
        depth = int(settings["depth"])
    # Checked now: the training itself would fail only after the data are prepared.
    problem = _patch_depth_problem(
        settings["patch_shape"], [int(v) for v in template.data.patch_extra_pad], depth, payload.dimension
    )
    if problem:
        raise HTTPException(status_code=400, detail=problem)

    sigma_max: list[float] | None = None
    if payload.deblur:
        if payload.sigma_max is None:
            raise HTTPException(
                status_code=400, detail="Set sigma_max: the largest blur the deblur model learns to undo."
            )
        sigma_max = [float(v) for v in payload.sigma_max]
        problem = _per_axis_problem(sigma_max, 2 if payload.dimension == "2d" else 3, "sigma_max")
        if problem:
            raise HTTPException(status_code=400, detail=problem)
    elif payload.sigma_max is not None:
        raise HTTPException(status_code=400, detail="sigma_max applies only to deblur training.")

    inputs: list[Path] = []

    def checked_sets(items: list[PretrainSetSpec], kind: str) -> list[dict[str, str]]:
        out = []
        for idx, item in enumerate(items):
            label = f"{kind} set {idx + 1}"
            primary = require_path(item.primary_dir, roots, "dir", f"Primary dataset of {label}")
            secondary = require_path(item.secondary_dir, roots, "dir", f"Secondary dataset of {label}")
            if primary == secondary:
                raise HTTPException(
                    status_code=400, detail=f"{label}: primary and secondary must be different folders."
                )
            _require_valid_datasets([primary, secondary], roots, "denoise", label)
            inputs.extend([primary, secondary])
            out.append({"primary_dir": str(primary), "secondary_dir": str(secondary)})
        return out

    training_sets = checked_sets(payload.training_sets, "Training")
    validation_sets = checked_sets(payload.validation_sets, "Validation")

    run_dir = _resolve_output_dir(save_dir, model_name, label="model folder name")
    _require_outputs_apart([run_dir], inputs)
    if base_checkpoint and Path(base_checkpoint).is_relative_to(run_dir):
        raise HTTPException(
            status_code=400,
            detail=f"The base model {base_checkpoint} is inside {run_dir}, which this training replaces.",
        )
    problem = _pretrain_replace_problem(run_dir)
    if problem:
        raise HTTPException(status_code=400, detail=problem)
    if run_dir.exists() or run_dir.is_symlink():
        if not payload.overwrite:
            return JSONResponse(
                status_code=409,
                content={
                    "detail": "The model folder already exists.",
                    "conflicts": [{"kind": "pretrain", "outputDir": str(run_dir), "outputName": model_name}],
                },
            )

    job = PretrainJobState(
        job_id=_new_job_id("pretrain"),
        owner_client_id=client_id,
        save_dir=str(save_dir),
        model_name=model_name,
        run_dir=str(run_dir),
        config_path=str(run_dir / _PRETRAIN_CONFIG),
        training_sets=training_sets,
        validation_sets=validation_sets,
        dimension=payload.dimension,
        base=bool(payload.base),
        deblur=bool(payload.deblur),
        base_checkpoint=base_checkpoint,
        sigma_max=sigma_max,
        settings=settings,
        gpu_indices=[int(index) for index in payload.gpu_indices],
        overwrite=bool(payload.overwrite),
        final_checkpoint_path=str(run_dir / ("train_deblur" if payload.deblur else "train") / "last.pt"),
    )
    launch_or_queue_job(job, runner=lambda: _run_pretrain_job(job), thread_name="pretrain", queue=queue)
    return JSONResponse(status_code=200, content={"jobId": job.job_id, "runDir": str(run_dir)})


@router.post("/pretrain/resume")
def resume_pretrain_job(
    payload: ResumePretrainJobRequest,
    x_fastfib_clientid: str | None = Header(None),
    queue: bool = False,
) -> dict:
    """Continue a stopped or failed Pretrain job from its last save, skipping the finished steps."""
    client_id = require_client_id(x_fastfib_clientid)
    with _jobs_lock:
        job = _jobs.get(payload.job_id)
    if not isinstance(job, PretrainJobState) or job.owner_client_id != client_id:
        raise HTTPException(status_code=404, detail="Unknown Pretrain job id.")
    with job.lock:
        if job.status not in ("failed", "halted"):
            raise HTTPException(status_code=409, detail="Only a stopped or failed Pretrain job can be resumed.")
        problem = _pretrain_replace_problem(Path(job.run_dir))
        if problem:
            raise HTTPException(status_code=400, detail=problem)
        try:
            _resume_checkpoints(job)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        # Taken here, under the lock: a second request for the same job now finds it running.
        job.status = "running"
        job.current = "Starting…"
        job.resume = True
        job.error = None
        job.stop_event = threading.Event()
        job.finished_at_ms = None
        job.processed = 0
        job.progress = None
        job.log_tail = []
    launch_or_queue_job(job, runner=lambda: _run_pretrain_job(job), thread_name="pretrain", queue=queue)
    return {"ok": True, "jobId": job.job_id}


def _summary_base(job: JobBase) -> dict[str, Any]:
    """The listing's fields every job has; call under ``job.lock``."""
    return {
        "jobId": job.job_id,
        "type": job.kind,
        "status": job.status,
        "createdAtMs": job.created_at_ms,
        "startedAtMs": job.started_at_ms,
        "finishedAtMs": job.finished_at_ms,
        "processed": job.processed,
        "total": job.total,
        "error": job.error,
        "current": job.current,
    }


@router.get("/list")
def list_jobs(x_fastfib_clientid: str | None = Header(None)) -> dict:
    client_id = require_client_id(x_fastfib_clientid)
    now_ms = _now_ms()
    _cleanup_jobs(now_ms)

    with _jobs_lock:
        owned = [job for job in _jobs.values() if job.owner_client_id == client_id]
    jobs: list[dict[str, Any]] = []
    for job in owned:
        with job.lock:
            jobs.append({**_summary_base(job), **job.details()})
    jobs.sort(key=lambda j: j["createdAtMs"], reverse=True)
    return {"jobs": jobs, "nowMs": now_ms}


@router.post("/cancel")
def cancel_job(payload: CancelJobRequest, x_fastfib_clientid: str | None = Header(None)) -> dict:
    client_id = require_client_id(x_fastfib_clientid)
    with _jobs_lock:
        job = _jobs.get(payload.job_id)
    if not job or job.owner_client_id != client_id:
        raise HTTPException(status_code=404, detail="Unknown job id.")

    with job.lock:
        if job.status == "queued":
            # Never started: it leaves the queue as a stopped job. The scheduler takes only queued jobs.
            job.status = "halted"
            job.current = "Stopped"
            job.finished_at_ms = _now_ms()
            job.queued_runner = None
            job.queued_thread_name = None
            job.stop_event.set()
            return {"ok": True, "status": "halted"}
        if job.status != "running":
            return {"ok": True, "status": job.status}
        job.current = "Stopping…"
        job.stop_event.set()
    return {"ok": True, "status": "stopping"}


@router.post("/clear")
def clear_jobs(x_fastfib_clientid: str | None = Header(None)) -> dict:
    """Remove the owner's finished jobs; running and queued ones stay."""
    client_id = require_client_id(x_fastfib_clientid)
    removed = 0
    with _jobs_lock:
        for job_id, job in list(_jobs.items()):
            if job.owner_client_id != client_id:
                continue
            with job.lock:
                active = job.status in {"running", "queued"}
            if active:
                continue
            _jobs.pop(job_id, None)
            removed += 1
    return {"ok": True, "removed": removed}


@router.post("/remove")
def remove_job(payload: RemoveJobRequest, x_fastfib_clientid: str | None = Header(None)) -> dict:
    client_id = require_client_id(x_fastfib_clientid)
    with _queue_scheduler_lock:
        with _jobs_lock:
            job = _jobs.get(payload.job_id)
            if not job or job.owner_client_id != client_id:
                raise HTTPException(status_code=404, detail="Unknown job id.")

            with job.lock:
                if job.status == "running":
                    raise HTTPException(status_code=409, detail="Cannot remove a running job (stop it first).")

            _jobs.pop(payload.job_id, None)
    return {"ok": True}
