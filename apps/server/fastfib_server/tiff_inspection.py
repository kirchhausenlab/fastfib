from __future__ import annotations

import threading
import xml.etree.ElementTree as ET
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Sequence

import tifffile

from fastfib_server.bbox_analysis import compress_bboxes_to_runs


FIBICS_XML_TAG = 51023
REDUCED_IMAGE_BIT = 1
_STACK_CACHE_MAX = 16
_stack_cache_lock = threading.Lock()
_stack_cache: OrderedDict[
    tuple[str, int, tuple[str, ...]],
    tuple[list["TiffPreprocessInfo"], "StackPreprocessCapabilities"],
] = OrderedDict()


@dataclass(frozen=True)
class TiffPreprocessInfo:
    shape2d: tuple[int, int]
    # Pixel dtype of the full-resolution page, e.g. "uint8".
    dtype: str | None = None
    reduced_page_index: int | None = None
    reduced_shape2d: tuple[int, int] | None = None
    fibics_cval: int | None = None
    fibics_bbox: tuple[int, int, int, int] | None = None
    # Pages in the file, and those that are not reduced-resolution previews.
    page_count: int = 1
    full_page_count: int = 1
    # Values per pixel of the full-resolution page: 1 for grayscale, 3 or 4 for colour.
    samples_per_pixel: int = 1


@dataclass(frozen=True)
class StackPreprocessCapabilities:
    reduced_status: Literal["available", "absent", "inconsistent"]
    reduced_page_index: int | None
    reduced_shape2d: tuple[int, int] | None
    fibics_available: bool
    fibics_cval: int | None
    fibics_runs: list[dict] | None

    def to_dict(self) -> dict:
        return {
            "reducedPage": {
                "status": self.reduced_status,
                "pageIndex": self.reduced_page_index,
                "shape2d": list(self.reduced_shape2d) if self.reduced_shape2d is not None else None,
            },
            "fibicsBbox": {
                "available": self.fibics_available,
                "cval": self.fibics_cval,
                "runs": self.fibics_runs if self.fibics_available else None,
            },
        }


def _page_shape2d(page: tifffile.TiffPage) -> tuple[int, int]:
    height = getattr(page, "imagelength", None)
    width = getattr(page, "imagewidth", None)
    if height is None or width is None:
        shape = tuple(int(value) for value in page.shape)
        if len(shape) < 2:
            raise ValueError("Missing ImageLength/ImageWidth tags.")
        height, width = shape[-2], shape[-1]
    return int(height), int(width)


def _is_reduced_page(page: tifffile.TiffPage) -> bool:
    tag = page.tags.get("NewSubfileType")
    if tag is None:
        return False
    try:
        return bool(int(tag.value) & REDUCED_IMAGE_BIT)
    except (TypeError, ValueError):
        return False


def _reduced_page(tif: tifffile.TiffFile, full_shape: tuple[int, int]) -> tuple[int, tuple[int, int]] | None:
    full_h, full_w = full_shape
    candidates: list[tuple[int, int, tuple[int, int]]] = []
    for index, page in enumerate(tif.pages):
        if index == 0 or not _is_reduced_page(page):
            continue

        shape = _page_shape2d(page)
        height, width = shape
        if height <= 0 or width <= 0 or height >= full_h or width >= full_w:
            continue
        full_aspect = float(full_w) / float(full_h)
        reduced_aspect = float(width) / float(height)
        if abs(reduced_aspect - full_aspect) / max(full_aspect, 1e-12) > 0.02:
            continue
        candidates.append((height * width, index, shape))

    if not candidates:
        return None
    _, index, shape = max(candidates, key=lambda item: item[0])
    return int(index), shape


def _fibics_info(page: tifffile.TiffPage, shape2d: tuple[int, int]) -> tuple[int, tuple[int, int, int, int]] | None:
    tag = page.tags.get(FIBICS_XML_TAG)
    if tag is None:
        return None
    try:
        root = ET.fromstring(str(tag.value))
        supports = (root.findtext("./Application/SupportsTransparency") or "").strip().casefold()
        if supports not in {"true", "1", "yes"}:
            return None
        cval = int(root.findtext("./Application/TransparentPixelValue") or "")
        width = int(root.findtext("./Image/Width") or "")
        height = int(root.findtext("./Image/Height") or "")
        left = int(root.findtext("./Image/BoundingBox.Left") or "")
        right_inclusive = int(root.findtext("./Image/BoundingBox.Right") or "")
        top = int(root.findtext("./Image/BoundingBox.Top") or "")
        bottom_inclusive = int(root.findtext("./Image/BoundingBox.Bottom") or "")
    except (ET.ParseError, TypeError, ValueError):
        return None

    full_h, full_w = shape2d
    if (height, width) != shape2d:
        return None
    right = right_inclusive + 1
    bottom = bottom_inclusive + 1
    if not (0 <= left < right <= full_w and 0 <= top < bottom <= full_h):
        return None
    return cval, (left, top, right, bottom)


def inspect_tiff_preprocess_info(path: Path | str) -> TiffPreprocessInfo:
    with tifffile.TiffFile(path) as tif:
        if len(tif.pages) < 1:
            raise ValueError("TIFF contains no image pages.")
        full_page = tif.pages[0]
        shape2d = _page_shape2d(full_page)
        dtype = str(full_page.dtype) if full_page.dtype is not None else None
        reduced = _reduced_page(tif, shape2d)
        fibics = _fibics_info(full_page, shape2d)
        page_count = len(tif.pages)
        full_page_count = sum(1 for page in tif.pages if not _is_reduced_page(page))
        samples_per_pixel = int(getattr(full_page, "samplesperpixel", 1) or 1)

    reduced_page_index = reduced[0] if reduced is not None else None
    reduced_shape2d = reduced[1] if reduced is not None else None
    fibics_cval = fibics[0] if fibics is not None else None
    fibics_bbox = fibics[1] if fibics is not None else None
    return TiffPreprocessInfo(
        shape2d=shape2d,
        dtype=dtype,
        reduced_page_index=reduced_page_index,
        reduced_shape2d=reduced_shape2d,
        fibics_cval=fibics_cval,
        fibics_bbox=fibics_bbox,
        page_count=page_count,
        full_page_count=full_page_count,
        samples_per_pixel=samples_per_pixel,
    )


def summarize_preprocess_infos(infos: Sequence[TiffPreprocessInfo | None]) -> StackPreprocessCapabilities:
    present = [info for info in infos if info is not None]
    reduced_present = [
        (info.reduced_page_index, info.reduced_shape2d)
        for info in present
        if info.reduced_page_index is not None and info.reduced_shape2d is not None
    ]
    if not reduced_present:
        reduced_status: Literal["available", "absent", "inconsistent"] = "absent"
        reduced_page_index = None
        reduced_shape2d = None
    elif len(present) == len(infos) and len(reduced_present) == len(infos) and len(set(reduced_present)) == 1:
        reduced_status = "available"
        reduced_page_index, reduced_shape2d = reduced_present[0]
    else:
        reduced_status = "inconsistent"
        reduced_page_index = None
        reduced_shape2d = None

    fibics_entries = [
        (info.fibics_cval, info.fibics_bbox)
        for info in present
        if info.fibics_cval is not None and info.fibics_bbox is not None
    ]
    fibics_available = bool(infos) and (
        len(present) == len(infos)
        and len(fibics_entries) == len(infos)
        and len({entry[0] for entry in fibics_entries}) == 1
    )
    fibics_cval = int(fibics_entries[0][0]) if fibics_available else None
    fibics_bboxes = [bbox for _, bbox in fibics_entries if bbox is not None]
    fibics_runs = [run.to_dict() for run in compress_bboxes_to_runs(fibics_bboxes)] if fibics_available else None

    return StackPreprocessCapabilities(
        reduced_status=reduced_status,
        reduced_page_index=reduced_page_index,
        reduced_shape2d=reduced_shape2d,
        fibics_available=fibics_available,
        fibics_cval=fibics_cval,
        fibics_runs=fibics_runs,
    )


def inspect_stack_preprocess_capabilities(
    paths: Sequence[Path],
    *,
    max_workers: int = 16,
) -> tuple[list[TiffPreprocessInfo], StackPreprocessCapabilities]:
    if not paths:
        return [], summarize_preprocess_infos([])
    cache_key = _stack_cache_key(paths)
    if cache_key is not None:
        with _stack_cache_lock:
            cached = _stack_cache.get(cache_key)
            if cached is not None:
                _stack_cache.move_to_end(cache_key)
                return list(cached[0]), cached[1]
    workers = max(1, min(int(max_workers), len(paths)))
    with ThreadPoolExecutor(max_workers=workers) as executor:
        infos = list(executor.map(inspect_tiff_preprocess_info, paths))
    capabilities = summarize_preprocess_infos(infos)
    remember_stack_preprocess_capabilities(paths, infos, capabilities)
    return infos, capabilities


def _stack_cache_key(paths: Sequence[Path]) -> tuple[str, int, tuple[tuple[str, int, int], ...]] | None:
    if not paths:
        return None
    parent = paths[0].parent
    if any(path.parent != parent for path in paths):
        return None
    try:
        directory_mtime_ns = parent.stat().st_mtime_ns
        file_signatures = tuple(
            (path.name, int(st.st_mtime_ns), int(st.st_size)) for path in paths for st in (path.stat(),)
        )
    except OSError:
        return None
    return str(parent), int(directory_mtime_ns), file_signatures


def remember_stack_preprocess_capabilities(
    paths: Sequence[Path],
    infos: Sequence[TiffPreprocessInfo],
    capabilities: StackPreprocessCapabilities | None = None,
) -> None:
    cache_key = _stack_cache_key(paths)
    if cache_key is None or len(paths) != len(infos):
        return
    value = (list(infos), capabilities or summarize_preprocess_infos(infos))
    with _stack_cache_lock:
        stale = [key for key in _stack_cache if key[0] == cache_key[0] and key != cache_key]
        for key in stale:
            _stack_cache.pop(key, None)
        _stack_cache[cache_key] = value
        _stack_cache.move_to_end(cache_key)
        while len(_stack_cache) > _STACK_CACHE_MAX:
            _stack_cache.popitem(last=False)
