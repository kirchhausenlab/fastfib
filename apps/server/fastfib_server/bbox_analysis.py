from __future__ import annotations

import argparse
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import tifffile

from fastfib_server.masking import MaskCval, masked_pixels, parse_mask_cval


_WORKER_READY = False
_WORKER_CVAL: MaskCval = None
_WORKER_CANONICAL_HW: tuple[int, int] | None = None
_WORKER_REDUCED_PAGE_INDEX: int | None = None
_WORKER_REDUCED_SAFETY_MARGIN = 0


def _init_worker(
    cval: MaskCval,
    canonical_h: int | None = None,
    canonical_w: int | None = None,
    reduced_page_index: int | None = None,
    reduced_safety_margin: int = 0,
) -> None:
    global _WORKER_READY
    global _WORKER_CVAL
    global _WORKER_CANONICAL_HW
    global _WORKER_REDUCED_PAGE_INDEX
    global _WORKER_REDUCED_SAFETY_MARGIN
    _WORKER_READY = True
    _WORKER_CVAL = cval
    if canonical_h is not None and canonical_w is not None:
        _WORKER_CANONICAL_HW = (int(canonical_h), int(canonical_w))
    else:
        _WORKER_CANONICAL_HW = None
    _WORKER_REDUCED_PAGE_INDEX = int(reduced_page_index) if reduced_page_index is not None else None
    _WORKER_REDUCED_SAFETY_MARGIN = max(0, int(reduced_safety_margin))


def _bbox_for_array(array: np.ndarray, cval: MaskCval) -> tuple[int, int, int, int] | None:
    if array.ndim != 2:
        raise ValueError(f"Expected 2D TIFF, got shape={array.shape}.")
    masked = masked_pixels(array, cval)
    if masked is None:
        return (0, 0, int(array.shape[1]), int(array.shape[0])) if array.size else None
    mask = ~masked
    rows = np.any(mask, axis=1)
    if not bool(rows.any()):
        return None

    cols = np.any(mask, axis=0)
    y0 = int(np.argmax(rows))
    y1 = int(rows.size - np.argmax(rows[::-1]))
    x0 = int(np.argmax(cols))
    x1 = int(cols.size - np.argmax(cols[::-1]))
    return (x0, y0, x1, y1)


def _bbox_for_full_page(
    page: tifffile.TiffPage,
    *,
    cval: MaskCval,
    canonical: tuple[int, int] | None,
) -> tuple[int, int, int, int] | None:
    """Find a bbox while keeping only one decoded strip/tile in memory."""
    if len(page.shape) != 2:
        raise ValueError(f"Expected 2D TIFF, got shape={page.shape}.")

    full_h, full_w = (int(page.shape[0]), int(page.shape[1]))
    limit_h, limit_w = canonical if canonical is not None else (full_h, full_w)
    limit_h = min(full_h, int(limit_h))
    limit_w = min(full_w, int(limit_w))

    bbox: tuple[int, int, int, int] | None = None
    for decoded, index, shape in page.segments(maxworkers=1):
        if decoded is None:
            continue
        y_start = int(index[2])
        x_start = int(index[3])
        segment_h = int(shape[1])
        segment_w = int(shape[2])
        y_stop = min(y_start + segment_h, limit_h)
        x_stop = min(x_start + segment_w, limit_w)
        if y_start >= y_stop or x_start >= x_stop:
            continue

        segment = np.asarray(decoded)
        if segment.ndim != 4 or segment.shape[0] != 1 or segment.shape[3] != 1:
            raise ValueError(f"Unsupported TIFF segment shape={segment.shape}.")
        plane = segment[0, : y_stop - y_start, : x_stop - x_start, 0]
        local = _bbox_for_array(plane, cval)
        if local is None:
            continue
        lx0, ly0, lx1, ly1 = local
        current = (x_start + lx0, y_start + ly0, x_start + lx1, y_start + ly1)
        if bbox is None:
            bbox = current
        else:
            bbox = (
                min(bbox[0], current[0]),
                min(bbox[1], current[1]),
                max(bbox[2], current[2]),
                max(bbox[3], current[3]),
            )
    return bbox


def _map_reduced_bbox_to_full(
    bbox: tuple[int, int, int, int] | None,
    *,
    reduced_shape: tuple[int, int],
    full_shape: tuple[int, int],
    safety_margin: int,
    canonical: tuple[int, int] | None,
) -> tuple[int, int, int, int] | None:
    if bbox is None:
        return None
    reduced_h, reduced_w = reduced_shape
    full_h, full_w = full_shape
    x0, y0, x1, y1 = bbox
    margin = max(0, int(safety_margin))
    x0 = int(math.floor(max(0, x0 - margin) * full_w / reduced_w))
    y0 = int(math.floor(max(0, y0 - margin) * full_h / reduced_h))
    x1 = int(math.ceil(min(reduced_w, x1 + margin) * full_w / reduced_w))
    y1 = int(math.ceil(min(reduced_h, y1 + margin) * full_h / reduced_h))
    if canonical is not None:
        canonical_h, canonical_w = canonical
        x0 = min(x0, canonical_w)
        x1 = min(x1, canonical_w)
        y0 = min(y0, canonical_h)
        y1 = min(y1, canonical_h)
    return (x0, y0, x1, y1) if x0 < x1 and y0 < y1 else None


def _bbox_for_tiff_path(path_text: str) -> tuple[int, int, int, int] | None:
    if not _WORKER_READY:
        raise RuntimeError("Worker not initialized with cval.")
    cval = _WORKER_CVAL

    canonical = _WORKER_CANONICAL_HW
    with tifffile.TiffFile(path_text) as tif:
        full_page = tif.pages[0]
        reduced_page_index = _WORKER_REDUCED_PAGE_INDEX
        if reduced_page_index is None:
            return _bbox_for_full_page(full_page, cval=cval, canonical=canonical)

        if reduced_page_index >= len(tif.pages):
            raise ValueError(f"Expected reduced TIFF page {reduced_page_index}, but it is missing.")
        reduced_page = tif.pages[reduced_page_index]
        reduced = np.asarray(reduced_page.asarray(maxworkers=1))
        if reduced.ndim != 2:
            raise ValueError(f"Expected 2D reduced TIFF page, got shape={reduced.shape}.")
        reduced_bbox = _bbox_for_array(reduced, cval)
        return _map_reduced_bbox_to_full(
            reduced_bbox,
            reduced_shape=(int(reduced.shape[0]), int(reduced.shape[1])),
            full_shape=(int(full_page.shape[0]), int(full_page.shape[1])),
            safety_margin=_WORKER_REDUCED_SAFETY_MARGIN,
            canonical=canonical,
        )


def _bbox_for_tiff_chunk(paths: Sequence[str]) -> list[tuple[int, int, int, int] | None]:
    return [_bbox_for_tiff_path(path) for path in paths]


@dataclass(frozen=True)
class BBoxRun:
    z0: int
    z1: int
    bbox: tuple[int, int, int, int] | None

    def to_dict(self) -> dict:
        if self.bbox is None:
            return {"kind": "empty", "z0": self.z0, "z1": self.z1, "x0": None, "y0": None, "x1": None, "y1": None}
        x0, y0, x1, y1 = self.bbox
        return {"kind": "bbox", "z0": self.z0, "z1": self.z1, "x0": x0, "y0": y0, "x1": x1, "y1": y1}


def compress_bboxes_to_runs(bboxes: Sequence[tuple[int, int, int, int] | None]) -> list[BBoxRun]:
    if not bboxes:
        return []

    runs: list[BBoxRun] = []
    current = bboxes[0]
    run_z0 = 0

    for z, bbox in enumerate(bboxes[1:], start=1):
        if bbox == current:
            continue
        runs.append(BBoxRun(z0=run_z0, z1=z, bbox=current))
        current = bbox
        run_z0 = z

    runs.append(BBoxRun(z0=run_z0, z1=len(bboxes), bbox=current))
    return runs


def analyze_tiff_stack(
    paths: Sequence[Path],
    *,
    cval: MaskCval,
    canonical_shape: tuple[int, int] | None = None,
    workers: int | None = None,
    chunksize: int | None = None,
) -> list[BBoxRun]:
    if not paths:
        return []

    worker_count = workers
    if worker_count is None:
        cpu = os.cpu_count() or 1
        worker_count = max(1, min(8, cpu))
    worker_count = int(worker_count)

    chunk = chunksize
    if chunk is None:
        chunk = max(1, min(64, int(math.ceil(len(paths) / (worker_count * 6)))))

    # Import here to keep module import lightweight for non-analysis paths.
    import multiprocessing as mp

    ctx = mp.get_context("spawn")
    initargs: tuple[MaskCval, int | None, int | None] = (cval, None, None)
    if canonical_shape is not None:
        initargs = (cval, int(canonical_shape[0]), int(canonical_shape[1]))
    with ctx.Pool(processes=worker_count, initializer=_init_worker, initargs=initargs, maxtasksperchild=250) as pool:
        results: list[tuple[int, int, int, int] | None] = list(
            pool.imap(_bbox_for_tiff_path, (str(p) for p in paths), chunksize=chunk)
        )
    return compress_bboxes_to_runs(results)


def _parse_paths_from_argv(values: Iterable[str]) -> list[Path]:
    paths: list[Path] = []
    for value in values:
        text = value.strip()
        if not text:
            continue
        paths.append(Path(text))
    return paths


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="fastfib-bbox-analysis",
        description="Compute per-plane unmasked bounding boxes and compress them to contiguous z runs.",
    )
    parser.add_argument("paths", nargs="+", help="TIFF file paths (ordered).")
    parser.add_argument(
        "--cval",
        type=parse_mask_cval,
        default=0.0,
        help="Mask cval: pixels equal to it are masked; 'nan' for float data, 'none' for no mask.",
    )
    parser.add_argument("--workers", type=int, default=None, help="Worker process count (default: auto).")
    parser.add_argument("--chunksize", type=int, default=None, help="Multiprocessing chunksize (default: auto).")
    parser.add_argument("--pretty", action="store_true", help="Pretty-print JSON output.")
    args = parser.parse_args(argv)

    paths = _parse_paths_from_argv(args.paths)
    runs = analyze_tiff_stack(paths, cval=args.cval, workers=args.workers, chunksize=args.chunksize)
    payload = {"runs": [r.to_dict() for r in runs], "count": len(runs)}
    indent = 2 if args.pretty else None
    print(json.dumps(payload, indent=indent, sort_keys=False))
