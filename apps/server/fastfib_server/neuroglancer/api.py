from __future__ import annotations

import base64
import os
import secrets
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, Header, HTTPException, Query, Request
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, Field

from fastfib_server import fs_roots, jobs_api
from fastfib_server.neuroglancer.catalog import (
    library_hashtags,
    load_dataset_manifest,
    read_dataset_manifests,
    select_dataset_manifests,
    update_dataset_description,
    update_dataset_hashtags,
)
from fastfib_server.neuroglancer.convert import (
    convert_dataset,
    estimate_conversion_work_units,
    merged_conversion_settings,
)
from fastfib_server.neuroglancer.manifest import (
    DESCRIPTION_MAX_LENGTH,
    default_conversion_settings,
    default_library_root,
    is_safe_slug,
    normalize_description,
    normalize_hashtags,
)
from fastfib_server.neuroglancer.serve import serve_dataset_file
from fastfib_server.neuroglancer.validation import (
    BoxInput,
    ConversionInput,
    LayerInput,
    ValidationResult,
    VoxelSizeNm,
    rebind_cached_validation,
    validate_conversion_input,
    validation_to_json,
)
from fastfib_server.neuroglancer.viewer import build_neuroglancer_url, build_viewer_state, public_base_url

router = APIRouter(prefix="/neuroglancer")


class VoxelSizeNmModel(BaseModel):
    x: float = Field(..., gt=0)
    y: float = Field(..., gt=0)
    z: float = Field(..., gt=0)


class LayerOffsetModel(BaseModel):
    """Position of a layer's first voxel in the dataset, in voxels (see validation.LayerInput)."""

    x: int = Field(0, ge=0)
    y: int = Field(0, ge=0)
    z: int = Field(0, ge=0)


class LayerRequestModel(BaseModel):
    name: str = Field(..., min_length=1)
    kind: Literal["image", "segmentation"]
    source_dir: str = Field(..., min_length=1)
    offset_xyz: LayerOffsetModel = Field(default_factory=LayerOffsetModel)
    # Segmentation layers only: "#RRGGBB" (see validation.LayerInput); empty or null: none.
    color: str | None = None


class BoxSizeModel(BaseModel):
    x: int = Field(..., ge=1)
    y: int = Field(..., ge=1)
    z: int = Field(..., ge=1)


class BoxRequestModel(BaseModel):
    """A labelled box with no data, in voxels (see validation.BoxInput)."""

    name: str = Field(..., min_length=1)
    offset_xyz: LayerOffsetModel = Field(default_factory=LayerOffsetModel)
    size_xyz: BoxSizeModel


class ConversionRequestModel(BaseModel):
    dataset_name: str = Field(..., min_length=1)
    output_slug: str = Field(..., min_length=1)
    voxel_size_nm_xyz: VoxelSizeNmModel
    layers: list[LayerRequestModel] = Field(..., min_length=1)
    boxes: list[BoxRequestModel] = Field(default_factory=list)
    library_root: str | None = None
    overwrite: bool = False
    chunk_shape_zyx: list[int] | None = None
    shard_shape_zyx: list[int] | None = None
    compressor: str | None = None
    compressor_level: int | None = Field(None, ge=0, le=9)
    verify_samples: int | None = Field(None, ge=0, le=1000)
    validation_id: str | None = None
    description: str = Field(default="", max_length=DESCRIPTION_MAX_LENGTH)
    hashtags: list[str] = Field(default_factory=list, max_length=64)
    # Also copy each layer's source TIFFs into <name>_tiff/<layer>/ (off: no _tiff folder).
    include_tiffs: bool = False


class OpenDatasetRequest(BaseModel):
    dataset_id: str = Field(..., min_length=1)
    layer_ids: list[str] | None = None
    library_root: str | None = None
    include_segmentation_volume: bool = False
    public_base_url: str | None = None


class HashtagsRequest(BaseModel):
    hashtags: list[str] = Field(default_factory=list, max_length=64)


class DescriptionRequest(BaseModel):
    description: str = Field(default="", max_length=DESCRIPTION_MAX_LENGTH)


@dataclass(frozen=True)
class _ValidationCacheEntry:
    owner_client_id: str
    expires_at: float
    result: ValidationResult


_VALIDATION_CACHE_TTL_SECONDS = 15 * 60
_VALIDATION_CACHE_MAX_ENTRIES = 128
_validation_cache: dict[str, _ValidationCacheEntry] = {}
_validation_cache_lock = threading.Lock()


def _cache_validation(client_id: str, result: ValidationResult) -> str:
    now = time.monotonic()
    token = secrets.token_urlsafe(24)
    with _validation_cache_lock:
        expired = [key for key, entry in _validation_cache.items() if entry.expires_at <= now]
        for key in expired:
            _validation_cache.pop(key, None)
        while len(_validation_cache) >= _VALIDATION_CACHE_MAX_ENTRIES:
            oldest = min(_validation_cache, key=lambda key: _validation_cache[key].expires_at)
            _validation_cache.pop(oldest, None)
        _validation_cache[token] = _ValidationCacheEntry(
            owner_client_id=client_id,
            expires_at=now + _VALIDATION_CACHE_TTL_SECONDS,
            result=result,
        )
    return token


def _get_cached_validation(token: str | None, client_id: str) -> ValidationResult | None:
    if not token:
        return None
    now = time.monotonic()
    with _validation_cache_lock:
        entry = _validation_cache.get(token)
        if entry is None or entry.owner_client_id != client_id or entry.expires_at <= now:
            if entry is not None and entry.expires_at <= now:
                _validation_cache.pop(token, None)
            return None
        return entry.result


def get_library_root(library_root: str | None = None) -> Path:
    is_request_override = library_root is not None
    raw = library_root if library_root is not None else os.environ.get("FASTFIB_NEUROGLANCER_ROOT")
    if raw:
        text = raw.strip()
        if "\x00" in text:
            raise HTTPException(status_code=400, detail="Invalid Neuroglancer library root.")
        if text:
            configured = Path(text).expanduser()
            if is_request_override and not configured.is_absolute():
                raise HTTPException(status_code=400, detail="Neuroglancer library root must be absolute.")
            return configured.resolve()
    return default_library_root().resolve()


def get_public_base_url() -> str | None:
    raw = (os.environ.get("FASTFIB_PUBLIC_BASE_URL") or "").strip()
    return raw or None


def _normalize_public_base_url(value: str | None) -> str | None:
    text = (value or "").strip()
    if not text:
        return None
    if "\x00" in text:
        raise HTTPException(status_code=400, detail="Invalid public base URL.")
    if not (text.startswith("http://") or text.startswith("https://")):
        raise HTTPException(status_code=400, detail="Public base URL must start with http:// or https://.")
    return text.rstrip("/")


def _conversion_input(payload: ConversionRequestModel) -> ConversionInput:
    def shape(value: list[int] | None) -> tuple[int, int, int] | None:
        if value is None:
            return None
        if len(value) != 3:
            raise HTTPException(status_code=400, detail="Shape settings must contain exactly three values.")
        return (int(value[0]), int(value[1]), int(value[2]))

    try:
        description = normalize_description(payload.description)
        hashtags = tuple(normalize_hashtags(payload.hashtags))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return ConversionInput(
        dataset_name=payload.dataset_name,
        output_slug=payload.output_slug,
        voxel_size_nm_xyz=VoxelSizeNm(
            x=float(payload.voxel_size_nm_xyz.x),
            y=float(payload.voxel_size_nm_xyz.y),
            z=float(payload.voxel_size_nm_xyz.z),
        ),
        layers=[
            LayerInput(
                name=layer.name,
                kind=layer.kind,
                source_dir=layer.source_dir,
                offset_xyz=(layer.offset_xyz.x, layer.offset_xyz.y, layer.offset_xyz.z),
                color=layer.color,
            )
            for layer in payload.layers
        ],
        boxes=tuple(
            BoxInput(
                name=box.name,
                offset_xyz=(box.offset_xyz.x, box.offset_xyz.y, box.offset_xyz.z),
                size_xyz=(box.size_xyz.x, box.size_xyz.y, box.size_xyz.z),
            )
            for box in payload.boxes
        ),
        overwrite=bool(payload.overwrite),
        chunk_shape_zyx=shape(payload.chunk_shape_zyx),
        shard_shape_zyx=shape(payload.shard_shape_zyx),
        compressor=payload.compressor,
        compressor_level=payload.compressor_level,
        verify_samples=payload.verify_samples,
        description=description,
        hashtags=hashtags,
        include_tiffs=bool(payload.include_tiffs),
    )


def _allowed_roots() -> list[Path]:
    return fs_roots.configured_fs_roots().roots


def _require_library_root_allowed(library_root: Path, roots: list[Path]) -> None:
    fs_roots.require_path(str(library_root), roots, "any", "Neuroglancer library root")


def _decode_library_root_token(token: str) -> str:
    try:
        padded = token + ("=" * (-len(token) % 4))
        return base64.urlsafe_b64decode(padded.encode("ascii")).decode("utf-8")
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Invalid Neuroglancer library root token.") from exc


@router.get("/config")
def config_endpoint() -> dict:
    return {"libraryRoot": str(get_library_root()), "defaults": default_conversion_settings()}


@router.post("/validate")
def validate_endpoint(
    payload: ConversionRequestModel,
    x_fastfib_clientid: str | None = Header(None),
) -> dict:
    client_id = jobs_api.require_client_id(x_fastfib_clientid)
    library_root = get_library_root(payload.library_root)
    roots = _allowed_roots()
    _require_library_root_allowed(library_root, roots)
    try:
        result = validate_conversion_input(_conversion_input(payload), library_root=library_root, allowed_roots=roots)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    body = validation_to_json(result)
    body["libraryRoot"] = str(library_root)
    body["settings"] = merged_conversion_settings(_conversion_input(payload))
    body["validationId"] = _cache_validation(client_id, result) if result.valid else None
    return body


def _run_conversion_job(
    job: jobs_api.NeuroglancerConvertJobState,
    request: ConversionInput,
    library_root: Path,
    roots: list[Path],
    validation: ValidationResult,
) -> None:
    try:
        if not validation.valid:
            raise ValueError("; ".join(validation.reasons))
        current_validation = rebind_cached_validation(
            request,
            validation,
            library_root=library_root,
            allowed_roots=roots,
        )
        if current_validation is None:
            raise ValueError("Source TIFF data changed after validation; validate again.")
        if not current_validation.valid:
            raise ValueError("; ".join(current_validation.reasons))
        validation = current_validation
        settings = merged_conversion_settings(request)
        total = estimate_conversion_work_units(validation.layers, settings, include_tiffs=request.include_tiffs)
        with job.lock:
            job.total = total
            job.current = "Starting conversion"
            job.phase = "starting"

        processed_lock = threading.Lock()
        progress_started = time.monotonic()

        def progress_phase(message: str) -> str:
            if "verification" in message:
                return "verification"
            if "level 0" in message:
                return "level-0"
            if ": level " in message:
                return "pyramid"
            return "conversion"

        def on_progress(_layer_idx: int, delta: int, message: str) -> None:
            if delta <= 0:
                return
            with processed_lock:
                with job.lock:
                    if job.total > 0:
                        job.processed = min(job.total, job.processed + int(delta))
                    else:
                        job.processed += int(delta)
                    job.current = message
                    job.phase = progress_phase(message)
                    elapsed = time.monotonic() - progress_started
                    if elapsed >= 2.0 and job.processed > 0 and job.total > job.processed:
                        rate = job.processed / elapsed
                        job.eta_seconds = (job.total - job.processed) / rate if rate > 0 else None

        manifest = convert_dataset(
            request,
            library_root=library_root,
            allowed_roots=roots,
            validation=validation,
            stop_event=job.stop_event,
            on_progress=on_progress,
        )
    except Exception as exc:
        # A cancelled conversion (ConversionCancelled) ends stopped: its stop event is set.
        with job.lock:
            job.eta_seconds = None
        jobs_api.finish_job(job, exc)
    else:
        with job.lock:
            job.processed = max(job.processed, job.total)
            job.manifest = manifest
            job.eta_seconds = 0.0
            job.phase = "complete"
        jobs_api.finish_job(job, None, done_label="Ready")


@router.post("/convert/start")
def start_conversion_endpoint(
    payload: ConversionRequestModel,
    x_fastfib_clientid: str | None = Header(None),
    queue: bool = False,
) -> JSONResponse:
    client_id = jobs_api.require_client_id(x_fastfib_clientid)
    library_root = get_library_root(payload.library_root)
    roots = _allowed_roots()
    _require_library_root_allowed(library_root, roots)
    request = _conversion_input(payload)
    validation = None
    cached = _get_cached_validation(payload.validation_id, client_id)
    if cached is not None:
        validation = rebind_cached_validation(
            request,
            cached,
            library_root=library_root,
            allowed_roots=roots,
        )
    if validation is None:
        validation = validate_conversion_input(request, library_root=library_root, allowed_roots=roots)
    if not validation.valid:
        raise HTTPException(status_code=400, detail="; ".join(validation.reasons))
    if validation.conflicts and not request.overwrite:
        return JSONResponse(
            status_code=409,
            content={"detail": "Output dataset already exists.", "conflicts": validation.conflicts},
        )

    settings = merged_conversion_settings(request)
    total = estimate_conversion_work_units(validation.layers, settings, include_tiffs=request.include_tiffs)
    job = jobs_api.NeuroglancerConvertJobState(
        job_id=jobs_api._new_job_id("neuroglancer"),
        owner_client_id=client_id,
        total=total,
        dataset_id=request.output_slug,
        display_name=request.dataset_name.strip(),
        library_root=str(library_root),
        output_dir=str(validation.output_dir),
        include_tiffs=bool(request.include_tiffs),
        layers=[
            {
                "name": layer.name,
                "kind": layer.kind,
                "source_dir": str(layer.source_dir),
                "offset_xyz": [layer.offset_zyx[2], layer.offset_zyx[1], layer.offset_zyx[0]],
                "color": layer.color,
            }
            for layer in validation.layers
        ],
        boxes=[
            {
                "name": box.name,
                "offset_xyz": [box.offset_zyx[2], box.offset_zyx[1], box.offset_zyx[0]],
                "size_xyz": [box.shape_zyx[2], box.shape_zyx[1], box.shape_zyx[0]],
            }
            for box in validation.boxes
        ],
    )
    jobs_api.launch_or_queue_job(
        job,
        runner=lambda: _run_conversion_job(job, request, library_root, roots, validation),
        thread_name="neuroglancer-convert",
        queue=queue,
    )
    return JSONResponse(status_code=200, content={"jobId": job.job_id})


@router.get("/datasets")
def datasets_endpoint(
    sort: str = Query("name"),
    order: str = Query("asc"),
    filter: str | None = Query(None),
    hashtag: list[str] = Query(default_factory=list),
    library_root: str | None = Query(None),
) -> dict:
    """The library's ready datasets that match, its hashtags, and the datasets whose manifest is unreadable."""
    library_root = get_library_root(library_root)
    roots = _allowed_roots()
    _require_library_root_allowed(library_root, roots)
    if sort not in {"created", "updated", "name", "status"}:
        raise HTTPException(status_code=400, detail="Invalid sort.")
    if order not in {"asc", "desc"}:
        raise HTTPException(status_code=400, detail="Invalid sort order.")
    manifests, unreadable = read_dataset_manifests(library_root)
    datasets = select_dataset_manifests(
        manifests,
        text_filter=filter,
        hashtags=hashtag,
        sort=sort,  # type: ignore[arg-type]
        order=order,  # type: ignore[arg-type]
    )
    # Hashtags of the whole library, so a filter can be widened again from the same list.
    return {
        "libraryRoot": str(library_root),
        "datasets": datasets,
        "hashtags": library_hashtags(manifests),
        "unreadable": unreadable,
    }


@router.patch("/datasets/{dataset_id}/hashtags")
def update_hashtags_endpoint(dataset_id: str, payload: HashtagsRequest, library_root: str | None = Query(None)) -> dict:
    if not is_safe_slug(dataset_id):
        raise HTTPException(status_code=400, detail="Invalid dataset id.")
    library_root = get_library_root(library_root)
    roots = _allowed_roots()
    _require_library_root_allowed(library_root, roots)
    try:
        return update_dataset_hashtags(library_root, dataset_id, payload.hashtags)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Dataset not found.") from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.patch("/datasets/{dataset_id}/description")
def update_description_endpoint(
    dataset_id: str, payload: DescriptionRequest, library_root: str | None = Query(None)
) -> dict:
    if not is_safe_slug(dataset_id):
        raise HTTPException(status_code=400, detail="Invalid dataset id.")
    library_root = get_library_root(library_root)
    roots = _allowed_roots()
    _require_library_root_allowed(library_root, roots)
    try:
        return update_dataset_description(library_root, dataset_id, payload.description)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Dataset not found.") from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/open")
def open_endpoint(payload: OpenDatasetRequest, request: Request) -> dict:
    if not is_safe_slug(payload.dataset_id):
        raise HTTPException(status_code=400, detail="Invalid dataset id.")
    library_root = get_library_root(payload.library_root)
    roots = _allowed_roots()
    _require_library_root_allowed(library_root, roots)
    try:
        manifest = load_dataset_manifest(library_root, payload.dataset_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Dataset not found.") from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    base = public_base_url(
        str(request.base_url),
        _normalize_public_base_url(payload.public_base_url) or get_public_base_url(),
    )
    try:
        state = build_viewer_state(
            manifest,
            base_url=base,
            layer_ids=payload.layer_ids,
            include_segmentation_volume=payload.include_segmentation_volume,
            library_root=str(library_root) if payload.library_root else None,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"Dataset {payload.dataset_id}: {exc}") from exc
    return {
        "url": build_neuroglancer_url(
            state,
            viewer_base_url=base,
            dataset_id=payload.dataset_id,
            layer_ids=payload.layer_ids,
            include_segmentation_volume=payload.include_segmentation_volume,
            library_root=str(library_root) if payload.library_root else None,
        ),
        "state": state,
    }


@router.api_route("/data-root/{library_root_token}/{dataset_id}/{path:path}", methods=["GET", "HEAD", "OPTIONS"])
def data_root_endpoint(library_root_token: str, dataset_id: str, path: str, request: Request) -> Response:
    library_root = get_library_root(_decode_library_root_token(library_root_token))
    roots = _allowed_roots()
    _require_library_root_allowed(library_root, roots)
    return serve_dataset_file(library_root, dataset_id, path, request)


@router.api_route("/data/{dataset_id}/{path:path}", methods=["GET", "HEAD", "OPTIONS"])
def data_endpoint(dataset_id: str, path: str, request: Request) -> Response:
    library_root = get_library_root()
    roots = _allowed_roots()
    _require_library_root_allowed(library_root, roots)
    return serve_dataset_file(library_root, dataset_id, path, request)
