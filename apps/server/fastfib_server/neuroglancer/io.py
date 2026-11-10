from __future__ import annotations

import os
import struct
import zlib
from pathlib import Path
from typing import Iterable

import numpy as np
import tifffile
from scipy import ndimage

from fastfib.slices import list_slice_files


def list_top_level_tiffs_natural(dir_path: Path) -> list[Path]:
    """The slices of a source folder, in FastFIB's slice order (see ``fastfib.slices``)."""
    return list_slice_files(dir_path)


def read_tiff_2d(path: Path) -> np.ndarray:
    with tifffile.TiffFile(path) as tif:
        data = tif.pages[0].asarray()
    arr = np.asarray(data)
    if arr.ndim != 2:
        raise ValueError(f"Expected a 2D TIFF plane, got shape={arr.shape}.")
    return arr


def open_tiff_2d_memmap(path: Path) -> np.memmap | None:
    """Return a read-only mapping for directly stored TIFF data, or None when decoding is required."""
    try:
        mapped = tifffile.memmap(path, page=0, mode="r")
    except ValueError as exc:
        if "memory-mappable" in str(exc) or "memmappable" in str(exc):
            return None
        raise
    if not isinstance(mapped, np.memmap):
        return None
    if mapped.ndim != 2:
        close_tiff_memmap(mapped)
        raise ValueError(f"Expected a 2D TIFF plane, got shape={mapped.shape}.")
    return mapped


def close_tiff_memmap(mapped: np.ndarray) -> None:
    mmap = getattr(mapped, "_mmap", None)
    if mmap is not None:
        mmap.close()


def read_tiff_region(path: Path, y_slice: slice, x_slice: slice) -> np.ndarray:
    mapped = open_tiff_2d_memmap(path)
    if mapped is not None:
        try:
            return np.array(mapped[y_slice, x_slice], copy=True)
        finally:
            close_tiff_memmap(mapped)
    try:
        data = tifffile.imread(
            path,
            key=0,
            selection=(y_slice, x_slice),
            maxworkers=1,
            ioworkers=1,
        )
    except (TypeError, ValueError, NotImplementedError):
        data = read_tiff_2d(path)[y_slice, x_slice]
    arr = np.asarray(data)
    if arr.ndim != 2:
        raise ValueError(f"Expected a 2D TIFF region, got shape={arr.shape}.")
    return arr


def read_tiff_metadata(path: Path) -> tuple[tuple[int, int], np.dtype]:
    with tifffile.TiffFile(path) as tif:
        page = tif.pages[0]
        shape = tuple(int(dim) for dim in page.shape)
        dtype = np.dtype(page.dtype)
    if len(shape) != 2:
        raise ValueError(f"Expected a 2D TIFF plane, got shape={shape}.")
    return (shape[0], shape[1]), dtype


def png_chunk(kind: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(kind)
    crc = zlib.crc32(data, crc)
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", crc & 0xFFFFFFFF)


COVER_MAX_DIM = 768
# Pixels this close to the no-data mask are left out of the contrast statistics:
# averaged pyramid levels blend the mask into its neighbours.
COVER_MASK_MARGIN_PX = 2
# Content percentiles mapped to black and white. 1/99 rather than 0.5/99.5 keeps a thin bright
# band (such as the block surface at the top of a plane) from setting the white point.
COVER_PERCENTILES = (1.0, 99.0)


def cover_content_mask(array: np.ndarray) -> np.ndarray:
    """Pixels that carry image content: finite and, for integer data, not at the dtype limits.

    The no-data mask of an acquisition is filled with the dtype minimum or maximum (0 or 255 for uint8).
    """
    arr = np.asarray(array)
    if np.issubdtype(arr.dtype, np.floating):
        return np.isfinite(arr)
    info = np.iinfo(arr.dtype)
    masked = (arr == info.min) | (arr == info.max)
    if masked.any():
        masked = ndimage.binary_dilation(masked, iterations=COVER_MASK_MARGIN_PX)
    return ~masked


def normalize_u8(array: np.ndarray) -> np.ndarray:
    """Stretch a 2D plane to uint8 between the ``COVER_PERCENTILES`` of its content (mask excluded)."""
    arr = np.asarray(array)
    if arr.ndim != 2:
        raise ValueError("PNG cover input must be 2D.")
    content = arr[cover_content_mask(arr)]
    if content.size < 32:
        content = arr[np.isfinite(arr)] if np.issubdtype(arr.dtype, np.floating) else arr.reshape(-1)
    if content.size == 0:
        return np.zeros(arr.shape, dtype=np.uint8)
    low = float(np.percentile(content, COVER_PERCENTILES[0])) if content.size >= 32 else float(np.min(content))
    high = float(np.percentile(content, COVER_PERCENTILES[1])) if content.size >= 32 else float(np.max(content))
    if not np.isfinite(low) or not np.isfinite(high) or high <= low:
        return np.zeros(arr.shape, dtype=np.uint8)
    scaled = (arr.astype(np.float32) - low) * (255.0 / (high - low))
    return np.clip(np.nan_to_num(scaled, nan=0.0), 0, 255).astype(np.uint8)


def shrink_for_cover(data: np.ndarray, max_dim: int = COVER_MAX_DIM) -> np.ndarray:
    """Scale an 8-bit cover down smoothly so its long side is at most ``max_dim``."""
    long_side = max(int(data.shape[0]), int(data.shape[1]))
    if long_side <= max_dim:
        return data
    # Integer steps first for large planes, so the interpolation never skips more than every other pixel.
    step = max(1, long_side // (2 * max_dim))
    data = data[::step, ::step]
    factor = max_dim / max(int(data.shape[0]), int(data.shape[1]))
    zoomed = ndimage.zoom(data.astype(np.float32), factor, order=1, mode="nearest", grid_mode=True)
    return np.clip(np.rint(zoomed), 0, 255).astype(np.uint8)


def write_png_gray(path: Path, array: np.ndarray) -> None:
    # Contrast is measured at full size, where the no-data mask still holds exact values.
    data = shrink_for_cover(normalize_u8(array))
    height, width = int(data.shape[0]), int(data.shape[1])
    scanlines = b"".join(b"\x00" + data[y].tobytes() for y in range(height))
    payload = (
        b"\x89PNG\r\n\x1a\n"
        + png_chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0))
        + png_chunk(b"IDAT", zlib.compress(scanlines, level=6))
        + png_chunk(b"IEND", b"")
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    # Replace in one step so a served cover is never half written.
    tmp_path = path.with_name(f".{path.name}.tmp")
    tmp_path.write_bytes(payload)
    os.replace(tmp_path, path)


def iter_shard_regions(
    shape_zyx: tuple[int, int, int],
    shard_shape_zyx: tuple[int, int, int],
) -> Iterable[tuple[slice, slice, slice]]:
    z_size, y_size, x_size = shape_zyx
    sz, sy, sx = shard_shape_zyx
    for z0 in range(0, z_size, sz):
        z1 = min(z_size, z0 + sz)
        for y0 in range(0, y_size, sy):
            y1 = min(y_size, y0 + sy)
            for x0 in range(0, x_size, sx):
                x1 = min(x_size, x0 + sx)
                yield slice(z0, z1), slice(y0, y1), slice(x0, x1)
