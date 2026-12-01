from __future__ import annotations

import atexit
import math
import os
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Annotated

import numpy as np
from fastapi import APIRouter, Header, HTTPException, Query
from fastapi.responses import Response
from pydantic import BaseModel, Field

from fastfib_server.bbox_analysis import _bbox_for_tiff_chunk, _init_worker, compress_bboxes_to_runs
from fastfib_server.masking import (
    MaskCval,
    check_mask_cval_for_tiff,
    format_mask_cval,
    masked_pixels,
    parse_mask_cval,
)
from fastfib_server.tiff_inspection import inspect_stack_preprocess_capabilities, inspect_tiff_preprocess_info
from fastfib_server import fs_roots
from fastfib_server.jobs_api import require_client_id
from fastfib_server.validate_datasets import list_top_level_tiffs, validate_datasets

router = APIRouter(prefix="/preprocess")


def _now_ms() -> int:
    return int(time.time() * 1000)


class ValidateDatasetsRequest(BaseModel):
    paths: list[str] = Field(..., min_length=1)
    round_down_shapes: bool = False


@router.post("/validate-datasets")
def validate_datasets_endpoint(payload: ValidateDatasetsRequest) -> dict:
    configured = fs_roots.configured_fs_roots()
    roots = configured.roots

    result = validate_datasets(payload.paths, allowed_roots=roots, round_down_shapes=payload.round_down_shapes)
    result["fsRoots"] = [str(r) for r in roots]
    if configured.invalid:
        result["fsRootsInvalid"] = configured.invalid
    return result


@router.get("/preview-primary")
def preview_primary_endpoint(
    dir: str = Query(..., min_length=1),
    cval: str = Query("0", description="Masked pixel value to ignore for auto-contrast: a number, 'nan' or 'none'."),
    max_dim: int = Query(640, ge=64, le=4096),
    z: Annotated[int, Query(ge=0)] = 0,
    x0: Annotated[int | None, Query(ge=0)] = None,
    y0: Annotated[int | None, Query(ge=0)] = None,
    x1: Annotated[int | None, Query(ge=1)] = None,
    y1: Annotated[int | None, Query(ge=1)] = None,
) -> Response:
    roots = fs_roots.configured_fs_roots().roots
    resolved = fs_roots.require_path(dir, roots, "dir", "Path")

    tiff_files = list_top_level_tiffs(resolved, allowed_roots=roots)
    if not tiff_files:
        raise HTTPException(status_code=404, detail="Directory contains no .tif/.tiff files (top-level).")

    if z < 0 or z >= len(tiff_files):
        raise HTTPException(status_code=400, detail=f"Preview z={z} exceeds stack depth={len(tiff_files)}.")
    region_values = (x0, y0, x1, y1)
    if any(value is not None for value in region_values) and not all(value is not None for value in region_values):
        raise HTTPException(status_code=400, detail="Preview region requires x0, y0, x1, and y1 together.")
    region = None if x0 is None else (int(x0), int(y0), int(x1), int(y1))  # type: ignore[arg-type]

    tiff_path = tiff_files[z]
    try:
        mask_cval = parse_mask_cval(cval)
        check_mask_cval_for_tiff(mask_cval, tiff_path)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    try:
        stat = tiff_path.stat()
    except OSError as exc:
        raise HTTPException(status_code=500, detail=f"Failed to stat TIFF file: {exc}") from exc

    try:
        payload_bytes, width, height, source, source_bounds = _render_tiff_preview_source_cached(
            str(tiff_path),
            stat.st_mtime_ns,
            stat.st_size,
            format_mask_cval(mask_cval),
            int(max_dim),
            region,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to render preview: {exc}") from exc

    headers = {
        "X-FastFIB-Width": str(width),
        "X-FastFIB-Height": str(height),
        "X-FastFIB-Format": "u8-gray",
        "X-FastFIB-Source": source,
        "X-FastFIB-Source-X0": str(source_bounds[0]),
        "X-FastFIB-Source-Y0": str(source_bounds[1]),
        "X-FastFIB-Source-X1": str(source_bounds[2]),
        "X-FastFIB-Source-Y1": str(source_bounds[3]),
        "X-FastFIB-Z": str(z),
        "Cache-Control": "no-store",
    }
    return Response(content=payload_bytes, media_type="application/octet-stream", headers=headers)


@lru_cache(maxsize=128)
def _render_tiff_preview_source_cached(
    path_text: str,
    mtime_ns: int,
    size: int,
    cval: str,
    max_dim: int,
    region: tuple[int, int, int, int] | None,
) -> tuple[bytes, int, int, str, tuple[int, int, int, int]]:
    import tifffile

    info = inspect_tiff_preprocess_info(path_text)
    full_h, full_w = info.shape2d
    if full_h <= 0 or full_w <= 0:
        raise ValueError("Invalid TIFF shape.")

    if region is not None:
        x0, y0, x1, y1 = region
        if not (0 <= x0 < x1 <= full_w and 0 <= y0 < y1 <= full_h):
            raise ValueError(f"Preview region ({x0}, {y0})-({x1}, {y1}) exceeds image shape ({full_w}, {full_h}).")
        page_index = 0
        source = "full-region"
        source_bounds = region
        page_x0, page_y0, page_x1, page_y1 = region
    elif info.reduced_page_index is not None and info.reduced_shape2d is not None:
        page_index = info.reduced_page_index
        source = "reduced"
        source_bounds = (0, 0, full_w, full_h)
        reduced_h, reduced_w = info.reduced_shape2d
        page_x0, page_y0, page_x1, page_y1 = (0, 0, reduced_w, reduced_h)
    else:
        page_index = 0
        source = "full-sampled"
        source_bounds = (0, 0, full_w, full_h)
        page_x0, page_y0, page_x1, page_y1 = (0, 0, full_w, full_h)

    selection_h = page_y1 - page_y0
    selection_w = page_x1 - page_x0
    step = max(1, int(math.ceil(max(selection_h, selection_w) / max_dim)))
    data = tifffile.imread(
        path_text,
        key=page_index,
        selection=(slice(page_y0, page_y1, step), slice(page_x0, page_x1, step)),
        maxworkers=1,
        ioworkers=1,
    )

    array = np.asarray(data)
    if array.ndim != 2:
        raise ValueError(f"Expected 2D TIFF, got shape={array.shape}.")

    if array.shape[0] <= 0 or array.shape[1] <= 0:
        raise ValueError("Preview selection is empty.")
    preview = array

    masked = masked_pixels(preview, parse_mask_cval(cval))
    mask = masked if masked is not None else np.zeros(preview.shape, dtype=bool)
    unmasked = preview[~mask]
    if unmasked.size == 0:
        out = np.full(preview.shape, 255, dtype=np.uint8)
        return out.tobytes(), int(out.shape[1]), int(out.shape[0]), source, source_bounds

    low_p = 0.35
    high_p = 100.0 - low_p
    if unmasked.size < 32:
        low = float(np.min(unmasked))
        high = float(np.max(unmasked))
    else:
        low = float(np.percentile(unmasked, low_p))
        high = float(np.percentile(unmasked, high_p))

    if not np.isfinite(low) or not np.isfinite(high):
        low = float(np.min(unmasked))
        high = float(np.max(unmasked))

    if high <= low:
        scaled = np.zeros(preview.shape, dtype=np.uint8)
        scaled[mask] = 255
        return scaled.tobytes(), int(scaled.shape[1]), int(scaled.shape[0]), source, source_bounds

    scale = 255.0 / (high - low)
    values = (preview.astype(np.float32) - low) * scale
    values = np.clip(values, 0.0, 255.0)
    out = values.astype(np.uint8)
    out[mask] = 255
    return out.tobytes(), int(out.shape[1]), int(out.shape[0]), source, source_bounds


class StartBboxAnalysisRequest(BaseModel):
    dir: str = Field(..., min_length=1, description="Primary dataset directory path.")
    cval: float | str | None = Field(0, description="Mask cval: a number, 'NaN' (float data) or null for no mask.")
    workers: int | None = Field(None, ge=1, le=64, description="Worker process count (default: auto).")
    round_down_shapes: bool = Field(False, description="If true, clip each plane to the canonical 2D shape.")


@dataclass
class BboxJobState:
    job_id: str
    # The client that started the job (X-FastFIB-ClientId); only it sees and cancels the job.
    owner_client_id: str
    dir_path: str
    cval: MaskCval
    total: int
    round_down_shapes: bool = False
    canonical_shape2d: tuple[int, int] | None = None
    source: str = "detecting"  # detecting|reduced|full
    approximate: bool = False
    reduced_shape2d: tuple[int, int] | None = None
    safety_margin_reduced_px: int | None = None
    workers_used: int | None = None
    processed: int = 0
    status: str = "running"  # running|completed|failed|canceled
    error: str | None = None
    runs: list[dict] | None = None
    created_at_ms: int = field(default_factory=_now_ms)
    finished_at_ms: int | None = None
    cancel_requested: bool = False
    thread: threading.Thread | None = None
    pool: object | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)


# Finished bounding-box jobs stay available this long; running ones always.
BBOX_JOB_RETENTION_MS = 60 * 60 * 1000
# Memory the bounding-box workers may use together.
BBOX_MEMORY_BUDGET_BYTES = 2048 * 1024 * 1024

_bbox_jobs: dict[str, BboxJobState] = {}
_bbox_jobs_lock = threading.Lock()


def _bounded_bbox_worker_count(
    paths: list[Path],
    *,
    requested: int | None,
    reduced_page_index: int | None,
) -> int:
    import tifffile

    cpu = os.cpu_count() or 1
    desired = max(1, min(8, cpu)) if requested is None else max(1, int(requested))
    with tifffile.TiffFile(paths[0]) as tif:
        page = tif.pages[reduced_page_index] if reduced_page_index is not None else tif.pages[0]
        itemsize = int(np.dtype(page.dtype).itemsize)
        if reduced_page_index is not None:
            decoded_bytes = int(page.shape[-2]) * int(page.shape[-1]) * itemsize
        elif page.is_tiled:
            decoded_bytes = int(page.tilelength) * int(page.tilewidth) * itemsize
        else:
            rows_per_strip = int(page.rowsperstrip or page.shape[-2])
            decoded_bytes = rows_per_strip * int(page.shape[-1]) * itemsize

    # One decoded chunk/page plus the comparison mask and process overhead.
    per_worker_bytes = 64 * 1024 * 1024 + 2 * decoded_bytes
    memory_limit = max(1, BBOX_MEMORY_BUDGET_BYTES // max(1, per_worker_bytes))
    return max(1, min(desired, memory_limit, len(paths)))


def _cleanup_bbox_jobs(now_ms: int) -> None:
    with _bbox_jobs_lock:
        to_delete: list[str] = []
        for job_id, job in _bbox_jobs.items():
            if job.status == "running":
                continue
            finished = job.finished_at_ms or job.created_at_ms
            if now_ms - finished > BBOX_JOB_RETENTION_MS:
                to_delete.append(job_id)
        for job_id in to_delete:
            _bbox_jobs.pop(job_id, None)


def _run_bbox_job(job: BboxJobState, paths: list[Path], *, workers: int | None) -> None:
    import multiprocessing as mp

    ctx = mp.get_context("spawn")
    pool = None
    try:
        infos, capabilities = inspect_stack_preprocess_capabilities(paths)
        if capabilities.reduced_status == "inconsistent":
            raise ValueError(
                "Reduced TIFF pages are present on only part of the stack or have inconsistent layouts. "
                "Bounding box analysis was stopped to avoid an accidental full-resolution scan."
            )

        use_reduced = capabilities.reduced_status == "available"
        safety_margin = 2 if use_reduced else 0
        worker_count = _bounded_bbox_worker_count(
            paths,
            requested=workers,
            reduced_page_index=capabilities.reduced_page_index if use_reduced else None,
        )
        chunksize = max(1, min(64, int(math.ceil(len(paths) / (int(worker_count) * 6)))))
        with job.lock:
            if job.cancel_requested:
                job.status = "halted"
                job.finished_at_ms = _now_ms()
                return
            job.source = "reduced" if use_reduced else "full"
            job.approximate = use_reduced
            job.reduced_shape2d = capabilities.reduced_shape2d if use_reduced else None
            job.safety_margin_reduced_px = safety_margin if use_reduced else None
            job.workers_used = worker_count

        canonical_shape2d: tuple[int, int] | None = None
        if job.round_down_shapes:
            min_h = min(info.shape2d[0] for info in infos)
            min_w = min(info.shape2d[1] for info in infos)

            canonical_shape2d = (int(min_h), int(min_w))
            with job.lock:
                job.canonical_shape2d = canonical_shape2d

        initargs: tuple[int, int | None, int | None, int | None, int] = (
            job.cval,
            None,
            None,
            capabilities.reduced_page_index if use_reduced else None,
            safety_margin,
        )
        if canonical_shape2d is not None:
            initargs = (
                job.cval,
                int(canonical_shape2d[0]),
                int(canonical_shape2d[1]),
                capabilities.reduced_page_index if use_reduced else None,
                safety_margin,
            )

        pool = ctx.Pool(
            processes=int(worker_count),
            initializer=_init_worker,
            initargs=initargs,
            maxtasksperchild=250,
        )
        with job.lock:
            if job.cancel_requested:
                pool.terminate()
                pool.join()
                job.status = "halted"
                job.finished_at_ms = _now_ms()
                return
            job.pool = pool

        last_report = time.monotonic()
        bboxes: list[tuple[int, int, int, int] | None] = []
        path_chunks = [[str(p) for p in paths[start : start + chunksize]] for start in range(0, len(paths), chunksize)]
        max_in_flight = max(1, int(worker_count) * 2)
        pending: deque[tuple[int, object]] = deque()
        next_chunk = 0

        def submit_more() -> None:
            nonlocal next_chunk
            while next_chunk < len(path_chunks) and len(pending) < max_in_flight:
                chunk = path_chunks[next_chunk]
                pending.append((len(chunk), pool.apply_async(_bbox_for_tiff_chunk, (chunk,))))
                next_chunk += 1

        submit_more()
        while pending:
            _chunk_len, async_result = pending[0]
            while not async_result.ready():  # type: ignore[attr-defined]
                with job.lock:
                    cancelled = job.cancel_requested
                if cancelled:
                    pool.terminate()
                    pool.join()
                    return
                async_result.wait(timeout=0.05)  # type: ignore[attr-defined]

            with job.lock:
                cancelled = job.cancel_requested
            if cancelled:
                pool.terminate()
                pool.join()
                return

            pending.popleft()
            chunk_bboxes = async_result.get()  # type: ignore[attr-defined]
            bboxes.extend(chunk_bboxes)
            submit_more()

            now = time.monotonic()
            if len(bboxes) == len(paths) or now - last_report >= 0.35:
                with job.lock:
                    job.processed = len(bboxes)
                last_report = now

        pool.close()
        pool.join()

        runs = [run.to_dict() for run in compress_bboxes_to_runs(bboxes)]

        with job.lock:
            if job.cancel_requested:
                job.status = "halted"
                job.finished_at_ms = _now_ms()
                return
            job.processed = len(paths)
            job.runs = runs
            job.status = "completed"
            job.finished_at_ms = _now_ms()
    except Exception as exc:
        with job.lock:
            if job.cancel_requested:
                job.status = "halted"
                job.error = None
            else:
                job.status = "failed"
                job.error = str(exc)
            job.finished_at_ms = _now_ms()
        try:
            if pool is not None:
                pool.terminate()  # type: ignore[has-type]
                pool.join()  # type: ignore[has-type]
        except Exception:
            pass
    finally:
        with job.lock:
            job.pool = None
            if job.cancel_requested and job.status == "running":
                job.status = "halted"
                job.finished_at_ms = _now_ms()


def _shutdown_bbox_pools() -> None:
    with _bbox_jobs_lock:
        jobs = list(_bbox_jobs.values())
    for job in jobs:
        with job.lock:
            job.cancel_requested = True
            pool = job.pool
        if pool is not None:
            try:
                pool.terminate()
            except Exception:
                pass


atexit.register(_shutdown_bbox_pools)


@router.post("/bbox-analysis/start")
def start_bbox_analysis_endpoint(
    payload: StartBboxAnalysisRequest, x_fastfib_clientid: str | None = Header(None)
) -> dict:
    client_id = require_client_id(x_fastfib_clientid)
    roots = fs_roots.configured_fs_roots().roots
    resolved = fs_roots.require_path(payload.dir, roots, "dir", "Path")

    tiff_files = list_top_level_tiffs(resolved, allowed_roots=roots)
    if not tiff_files:
        raise HTTPException(status_code=404, detail="Directory contains no .tif/.tiff files (top-level).")

    try:
        mask_cval = parse_mask_cval(payload.cval)
        check_mask_cval_for_tiff(mask_cval, tiff_files[0])
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    job_id = f"bbox_{_now_ms()}_{uuid.uuid4().hex[:12]}"
    job = BboxJobState(
        job_id=job_id,
        owner_client_id=client_id,
        dir_path=str(resolved),
        cval=mask_cval,
        total=len(tiff_files),
        round_down_shapes=bool(payload.round_down_shapes),
    )

    _cleanup_bbox_jobs(_now_ms())
    with _bbox_jobs_lock:
        _bbox_jobs[job_id] = job

    thread = threading.Thread(
        target=_run_bbox_job,
        name=f"bbox-analysis-{job_id}",
        daemon=True,
        args=(job, tiff_files),
        kwargs={"workers": payload.workers},
    )
    job.thread = thread
    thread.start()

    return {"jobId": job_id, "total": job.total}


def _owned_bbox_job(job_id: str, client_id: str) -> BboxJobState:
    with _bbox_jobs_lock:
        job = _bbox_jobs.get(job_id)
    if job is None or job.owner_client_id != client_id:
        raise HTTPException(status_code=404, detail="Unknown job id.")
    return job


@router.get("/bbox-analysis/status")
def bbox_analysis_status_endpoint(
    job_id: str = Query(..., min_length=1), x_fastfib_clientid: str | None = Header(None)
) -> dict:
    job = _owned_bbox_job(job_id, require_client_id(x_fastfib_clientid))

    with job.lock:
        payload: dict = {
            "jobId": job.job_id,
            "dir": job.dir_path,
            "cval": format_mask_cval(job.cval),
            "roundDownShapes": job.round_down_shapes,
            "canonicalShape2d": list(job.canonical_shape2d) if job.canonical_shape2d is not None else None,
            "source": job.source,
            "approximate": job.approximate,
            "reducedShape2d": list(job.reduced_shape2d) if job.reduced_shape2d is not None else None,
            "safetyMarginReducedPx": job.safety_margin_reduced_px,
            "workersUsed": job.workers_used,
            "status": job.status,
            "processed": job.processed,
            "total": job.total,
            "createdAtMs": job.created_at_ms,
            "finishedAtMs": job.finished_at_ms,
            "nowMs": _now_ms(),
            "error": job.error,
            "runs": job.runs if job.status == "completed" else None,
        }
    return payload


class CancelBboxAnalysisRequest(BaseModel):
    job_id: str = Field(..., min_length=1)


@router.post("/bbox-analysis/cancel")
def cancel_bbox_analysis_endpoint(
    payload: CancelBboxAnalysisRequest, x_fastfib_clientid: str | None = Header(None)
) -> dict:
    job = _owned_bbox_job(payload.job_id, require_client_id(x_fastfib_clientid))

    with job.lock:
        if job.status != "running":
            return {"ok": True, "status": job.status}
        job.cancel_requested = True
        pool = job.pool

    if pool is not None:
        try:
            pool.terminate()
        except Exception:
            pass

    return {"ok": True, "status": "canceling"}
