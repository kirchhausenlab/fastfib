from __future__ import annotations

import argparse
import json
import os
import shutil
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from itertools import product
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np
import zarr
from zarr.codecs import BloscCname, BloscCodec, BloscShuffle

from fastfib_server.neuroglancer.covers import write_layer_cover
from fastfib_server.neuroglancer.shards import ShardWriter
from fastfib_server.neuroglancer.io import (
    close_tiff_memmap,
    open_tiff_2d_memmap,
    read_tiff_2d,
    read_tiff_region,
)
from fastfib_server.neuroglancer.manifest import (
    cover_relative_path,
    default_conversion_settings,
    make_base_manifest,
    manifest_path,
    normalize_description,
    normalize_hashtags,
    read_manifest,
    shape_xyz_dict,
    utc_now_iso,
    tiff_root,
    voxel_size_dict,
    write_manifest,
    write_root_group,
    zarr_root,
)
from fastfib_server.neuroglancer.validation import (
    BoxValidation,
    ConversionInput,
    LayerValidation,
    ValidationResult,
    replace_dataset_problem,
    validate_conversion_input,
)
from fastfib_server import fs_roots

ProgressCallback = Callable[[int, int, str], None]


class ConversionCancelled(RuntimeError):
    pass


def _env_flag(name: str) -> bool:
    """An on/off environment setting (unset: off); any other value is an error."""
    raw = (os.environ.get(name) or "").strip().lower()
    if raw in {"", "0", "false", "no", "off"}:
        return False
    if raw in {"1", "true", "yes", "on"}:
        return True
    raise ValueError(f"{name} must be 1/true/yes/on or 0/false/no/off, not {os.environ[name]!r}.")


def _env_int(name: str, default: int, *, minimum: int) -> int:
    """An integer environment setting of at least ``minimum`` (unset: ``default``); anything else is an error."""
    raw = (os.environ.get(name) or "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        value = None
    if value is None or value < minimum:
        raise ValueError(f"{name} must be an integer of at least {minimum}, not {raw!r}.")
    return value


def _staging_ttl_seconds() -> int:
    """Age after which a leftover staging folder is removed; 0 keeps them."""
    return _env_int("FASTFIB_NEUROGLANCER_STAGING_TTL_SECONDS", 24 * 60 * 60, minimum=0)


def _cleanup_stale_staging_dirs(library_root: Path, slug: str) -> None:
    ttl = _staging_ttl_seconds()
    if ttl <= 0:
        return
    cutoff = time.time() - ttl
    for candidate in library_root.glob(f".{slug}.converting.*"):
        try:
            if candidate.is_dir() and candidate.stat().st_mtime < cutoff:
                shutil.rmtree(candidate)
        except OSError:
            pass


_SLUG_LOCKS_GUARD = threading.Lock()
_SLUG_LOCKS: dict[tuple[Path, str], threading.Lock] = {}


def _slug_lock(library_root: Path, slug: str) -> threading.Lock:
    key = (library_root.resolve(), slug)
    with _SLUG_LOCKS_GUARD:
        lock = _SLUG_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _SLUG_LOCKS[key] = lock
        return lock


def _replaced_dir(library_root: Path, slug: str) -> Path:
    return library_root / f".{slug}.replaced.{os.getpid()}.{threading.get_ident()}"


def _recover_replaced_datasets(library_root: Path, slug: str, final_dir: Path) -> None:
    """Undo an overwrite that stopped between its two renames: the old dataset then sits under a
    ``.replaced`` name. It goes back when the dataset is missing; otherwise it is a leftover."""
    with _slug_lock(library_root, slug):
        for candidate in sorted(library_root.glob(f".{slug}.replaced.*")):
            try:
                if not candidate.is_dir() or candidate.is_symlink():
                    continue
                if final_dir.exists():
                    shutil.rmtree(candidate)
                else:
                    candidate.replace(final_dir)
            except OSError:
                pass


def _install_dataset(staging_dir: Path, final_dir: Path, *, library_root: Path, slug: str, overwrite: bool) -> None:
    """Move the finished conversion to its place. An existing dataset is replaced only on ``overwrite``
    and only when an earlier conversion wrote it; it is renamed aside first, the new one moved in, and
    only then deleted, so a failure at any point leaves a complete dataset."""
    with _slug_lock(library_root, slug):
        if not (final_dir.exists() or final_dir.is_symlink()):
            staging_dir.replace(final_dir)
            return
        if not overwrite:
            raise FileExistsError("Output dataset already exists.")
        problem = replace_dataset_problem(final_dir)
        if problem:
            raise ValueError(problem)
        old_dir = _replaced_dir(library_root, slug)
        if old_dir.exists():
            shutil.rmtree(old_dir)
        final_dir.replace(old_dir)
        try:
            staging_dir.replace(final_dir)
        except BaseException:
            old_dir.replace(final_dir)
            raise
        shutil.rmtree(old_dir, ignore_errors=True)


class _EitherEvent:
    """Set when either event is set; stands in for a stop event."""

    def __init__(self, first: threading.Event | None, second: threading.Event) -> None:
        self.first, self.second = first, second

    def is_set(self) -> bool:
        return self.second.is_set() or (self.first is not None and self.first.is_set())


def _check_cancel(stop_event: threading.Event | _EitherEvent | None) -> None:
    if stop_event is not None and stop_event.is_set():
        raise ConversionCancelled("Conversion was canceled.")


def merged_conversion_settings(request: ConversionInput) -> dict[str, Any]:
    settings = default_conversion_settings()
    if request.chunk_shape_zyx is not None:
        settings["chunk_shape_zyx"] = [int(v) for v in request.chunk_shape_zyx]
    if request.shard_shape_zyx is not None:
        settings["shard_shape_zyx"] = [int(v) for v in request.shard_shape_zyx]
    if request.compressor is not None:
        settings["compressor"] = request.compressor
    if request.compressor_level is not None:
        settings["compressor_level"] = int(request.compressor_level)
    if request.verify_samples is not None:
        settings["verify_samples"] = int(request.verify_samples)
    return settings


def _as_shape3(value: list[int] | tuple[int, int, int], *, name: str) -> tuple[int, int, int]:
    if len(value) != 3:
        raise ValueError(f"{name} must have exactly three values.")
    parsed = tuple(max(1, int(v)) for v in value)
    return parsed  # type: ignore[return-value]


def _normal_shard_shape(chunks: tuple[int, int, int], shards: tuple[int, int, int]) -> tuple[int, int, int]:
    normalized = []
    for chunk, shard in zip(chunks, shards, strict=True):
        if shard < chunk:
            shard = chunk
        remainder = shard % chunk
        if remainder:
            shard += chunk - remainder
        normalized.append(shard)
    return tuple(normalized)  # type: ignore[return-value]


def _normalized_chunk_and_shard_shapes(
    settings: dict[str, Any],
) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    chunks = _as_shape3(settings["chunk_shape_zyx"], name="chunk_shape_zyx")
    shards = _normal_shard_shape(chunks, _as_shape3(settings["shard_shape_zyx"], name="shard_shape_zyx"))
    return chunks, shards


def _slice_len(value: slice) -> int:
    return int(value.stop or 0) - int(value.start or 0)


def _iter_axis_slices(size: int, step: int) -> Iterable[slice]:
    for start in range(0, int(size), int(step)):
        yield slice(start, min(int(size), start + int(step)))


def _region_nbytes(z_slice: slice, y_slice: slice, x_slice: slice, dtype: np.dtype) -> int:
    return _slice_len(z_slice) * _slice_len(y_slice) * _slice_len(x_slice) * np.dtype(dtype).itemsize


# Threads that compress and write shards, and threads that read source planes and downsample;
# chosen from measurements on this lab's network filesystem (docs/reference/neuroglancer.md).
_DEFAULT_ENCODE_WORKERS = 16
_DEFAULT_READ_WORKERS = 8


def _worker_count(env_name: str, default: int) -> int:
    return _env_int(env_name, default, minimum=1)


def _verification_regions(
    shape_zyx: tuple[int, int, int],
    chunk_shape_zyx: tuple[int, int, int],
    samples: int,
) -> list[tuple[slice, slice, slice]]:
    if samples <= 0:
        return []
    grid = tuple((size + chunk - 1) // chunk for size, chunk in zip(shape_zyx, chunk_shape_zyx, strict=True))
    total = int(np.prod(grid, dtype=np.int64))
    count = min(int(samples), total)
    if count == 1:
        flat_indices = [total // 2]
    else:
        flat_indices = sorted({int(round(value)) for value in np.linspace(0, total - 1, count)})
    regions = []
    for flat in flat_indices:
        z_index, remainder = divmod(flat, grid[1] * grid[2])
        y_index, x_index = divmod(remainder, grid[2])
        starts = (z_index * chunk_shape_zyx[0], y_index * chunk_shape_zyx[1], x_index * chunk_shape_zyx[2])
        regions.append(
            tuple(
                slice(start, min(size, start + chunk))
                for start, size, chunk in zip(starts, shape_zyx, chunk_shape_zyx, strict=True)
            )
        )
    return regions  # type: ignore[return-value]


def estimate_conversion_work_units(
    layers: list[LayerValidation], settings: dict[str, Any], *, include_tiffs: bool = False
) -> int:
    chunks, _shards = _normalized_chunk_and_shard_shapes(settings)
    verify_samples = int(settings.get("verify_samples", 0) or 0)
    total = 0
    for layer in layers:
        itemsize = layer.dtype.itemsize
        shapes = _pyramid_shapes(layer.shape_zyx)
        total += int(np.prod(shapes[0], dtype=np.int64)) * itemsize
        for source_shape in shapes[:-1]:
            total += int(np.prod(source_shape, dtype=np.int64)) * itemsize
        for region in _verification_regions(layer.shape_zyx, chunks, verify_samples):
            total += 2 * _region_nbytes(*region, layer.dtype)
        if include_tiffs:
            total += sum(size for _mtime, size in layer.file_signatures)
    return max(1, total)


def _compressors(settings: dict[str, Any], dtype: np.dtype):
    compressor = str(settings.get("compressor") or "zstd").lower()
    if compressor in {"none", "raw", "uncompressed"}:
        return None
    if compressor != "zstd":
        raise ValueError(f"Unsupported compressor {compressor!r}.")
    shuffle = BloscShuffle.bitshuffle if np.dtype(dtype).itemsize > 1 else BloscShuffle.shuffle
    return [BloscCodec(cname=BloscCname.zstd, clevel=int(settings.get("compressor_level", 1)), shuffle=shuffle)]


def _scale_for_level(voxel_size_nm_xyz: dict[str, float], level: int) -> list[float]:
    factor = float(2**level)
    return [
        float(voxel_size_nm_xyz["z"]) * factor,
        float(voxel_size_nm_xyz["y"]) * factor,
        float(voxel_size_nm_xyz["x"]) * factor,
    ]


def _level_transformations(
    voxel_size_nm_xyz: dict[str, float], level: int, offset_zyx: tuple[int, int, int]
) -> list[dict[str, Any]]:
    """A pyramid level's scale and, for a layer placed at an offset, its translation: the offset in nm,
    the same on every level so all levels start where level 0 does. A layer at 0 keeps the scale only."""
    transformations: list[dict[str, Any]] = [{"type": "scale", "scale": _scale_for_level(voxel_size_nm_xyz, level)}]
    if any(offset_zyx):
        nm_zyx = (float(voxel_size_nm_xyz["z"]), float(voxel_size_nm_xyz["y"]), float(voxel_size_nm_xyz["x"]))
        transformations.append({"type": "translation", "translation": [o * s for o, s in zip(offset_zyx, nm_zyx)]})
    return transformations


def _ome_multiscales_metadata(
    *,
    layer_name: str,
    levels: int,
    voxel_size_nm_xyz: dict[str, float],
    offset_zyx: tuple[int, int, int] = (0, 0, 0),
) -> dict[str, Any]:
    return {
        "version": "0.5",
        "multiscales": [
            {
                "name": layer_name,
                "axes": [
                    {"name": "z", "type": "space", "unit": "nanometer"},
                    {"name": "y", "type": "space", "unit": "nanometer"},
                    {"name": "x", "type": "space", "unit": "nanometer"},
                ],
                "coordinateTransformations": [{"type": "identity"}],
                "datasets": [
                    {
                        "path": str(level),
                        "coordinateTransformations": _level_transformations(voxel_size_nm_xyz, level, offset_zyx),
                    }
                    for level in range(levels)
                ],
            }
        ],
    }


def _create_array(
    group: zarr.Group,
    name: str,
    *,
    shape: tuple[int, int, int],
    dtype: np.dtype,
    settings: dict[str, Any],
):
    chunks, shards = _normalized_chunk_and_shard_shapes(settings)
    return group.create_array(
        name,
        shape=shape,
        dtype=dtype,
        chunks=chunks,
        shards=shards,
        compressors=_compressors(settings, dtype),
        overwrite=True,
    )


def _validate_source_plane(layer: LayerValidation, plane: np.ndarray, path: Path) -> None:
    if tuple(plane.shape) != layer.shape_zyx[1:]:
        raise ValueError(
            f"Layer {layer.name!r}: TIFF shape changed after validation for {path.name!r}; "
            f"expected {layer.shape_zyx[1:]}, got {tuple(plane.shape)}."
        )
    if np.dtype(plane.dtype) != layer.dtype:
        raise ValueError(
            f"Layer {layer.name!r}: TIFF dtype changed after validation for {path.name!r}; "
            f"expected {layer.dtype.name}, got {np.dtype(plane.dtype).name}."
        )


def _open_layer_memmaps(layer: LayerValidation) -> list[np.memmap] | None:
    mapped_planes: list[np.memmap] = []
    try:
        for path in layer.tiff_paths:
            mapped = open_tiff_2d_memmap(path)
            if mapped is None:
                for opened in mapped_planes:
                    close_tiff_memmap(opened)
                return None
            try:
                _validate_source_plane(layer, mapped, path)
            except Exception:
                close_tiff_memmap(mapped)
                raise
            mapped_planes.append(mapped)
    except Exception:
        for mapped in mapped_planes:
            close_tiff_memmap(mapped)
        raise
    return mapped_planes


def _source_signatures_unchanged(layer: LayerValidation) -> bool:
    current: list[tuple[int, int]] = []
    try:
        for path in layer.tiff_paths:
            stat = path.stat()
            current.append((int(stat.st_mtime_ns), int(stat.st_size)))
    except OSError:
        return False
    return tuple(current) == layer.file_signatures


def _verify_level0_samples(
    array,
    layer: LayerValidation,
    *,
    settings: dict[str, Any],
    samples: int,
    stop_event: threading.Event | None,
    on_progress: ProgressCallback | None,
    layer_index: int,
    mapped_planes: list[np.memmap] | None,
) -> None:
    chunks, _shards = _normalized_chunk_and_shard_shapes(settings)
    regions = _verification_regions(layer.shape_zyx, chunks, samples)
    for sample_index, (z_slice, y_slice, x_slice) in enumerate(regions, start=1):
        _check_cancel(stop_event)
        z_indices = range(int(z_slice.start or 0), int(z_slice.stop or 0))
        expected = np.stack(
            [
                mapped_planes[z_index][y_slice, x_slice]
                if mapped_planes is not None
                else read_tiff_region(layer.tiff_paths[z_index], y_slice, x_slice)
                for z_index in z_indices
            ],
            axis=0,
        )
        actual = np.asarray(array[z_slice, y_slice, x_slice])
        if not np.array_equal(expected, actual):
            raise ValueError(f"Verification failed for layer {layer.name!r} in sample chunk #{sample_index}.")
        if on_progress is not None:
            on_progress(
                layer_index,
                int(expected.nbytes + actual.nbytes),
                f"{layer.name}: verification {sample_index}/{len(regions)}",
            )


# Integer image types whose 2x2x2 sums fit exactly in a wider integer.
_INTEGER_ACCUMULATORS = {
    np.dtype("uint8"): np.dtype("uint16"),
    np.dtype("int8"): np.dtype("int16"),
    np.dtype("uint16"): np.dtype("uint32"),
    np.dtype("int16"): np.dtype("int32"),
    np.dtype("uint32"): np.dtype("uint64"),
    np.dtype("int32"): np.dtype("int64"),
}


def _downsample_uint64_block(block: np.ndarray) -> np.ndarray:
    """Exact overflow-free round-half-to-even 2x2x2 mean for uint64 arrays."""
    out_z = (block.shape[0] + 1) // 2
    out_y = (block.shape[1] + 1) // 2
    out_x = (block.shape[2] + 1) // 2
    out = np.empty((out_z, out_y, out_x), dtype=np.uint64)
    axis_parts = [
        [(slice(0, size // 2), 1)] + ([(slice(size // 2, size // 2 + 1), 0)] if size % 2 else [])
        for size in block.shape
    ]
    for parts in product(*axis_parts):
        region = tuple(index for index, _bits in parts)
        shift = sum(bits for _index, bits in parts)
        src_region = tuple(
            slice(index.start * 2, index.stop * 2) if bits else slice(index.start * 2, index.start * 2 + 1)
            for index, bits in parts
        )
        sub = block[src_region]
        if sub.size == 0:
            continue
        if shift == 0:
            out[region] = sub
            continue
        mask = np.uint64((1 << shift) - 1)
        u_shift = np.uint64(shift)
        q_sum = np.zeros(out[region].shape, dtype=np.uint64)
        r_sum = np.zeros(out[region].shape, dtype=np.uint64)
        z_range = range(2) if parts[0][1] else range(1)
        y_range = range(2) if parts[1][1] else range(1)
        x_range = range(2) if parts[2][1] else range(1)
        for zoff in z_range:
            for yoff in y_range:
                for xoff in x_range:
                    part = sub[zoff::2, yoff::2, xoff::2]
                    q_sum += part >> u_shift
                    r_sum += part & mask
        quotient = q_sum + (r_sum >> u_shift)
        remainder = r_sum & mask
        half = np.uint64(1 << (shift - 1))
        round_up = (remainder > half) | ((remainder == half) & ((quotient & np.uint64(1)) == np.uint64(1)))
        out[region] = quotient + round_up.astype(np.uint64)
    return out


def _downsample_image_block(block: np.ndarray, dtype: np.dtype) -> np.ndarray:
    """Mean of each 2x2x2 group (fewer at odd edges), rounded half to even for integer types."""
    dtype = np.dtype(dtype)
    if dtype in _INTEGER_ACCUMULATORS:
        return _downsample_integer_block(block, dtype)
    if dtype == np.dtype("uint64"):
        return _downsample_uint64_block(block)
    out_z = (block.shape[0] + 1) // 2
    out_y = (block.shape[1] + 1) // 2
    out_x = (block.shape[2] + 1) // 2
    acc = np.zeros((out_z, out_y, out_x), dtype=np.float64)
    for zoff in range(2):
        for yoff in range(2):
            for xoff in range(2):
                part = block[zoff::2, yoff::2, xoff::2]
                if part.size == 0:
                    continue
                acc[: part.shape[0], : part.shape[1], : part.shape[2]] += part
    z_counts = np.minimum(2, block.shape[0] - np.arange(out_z) * 2)
    y_counts = np.minimum(2, block.shape[1] - np.arange(out_y) * 2)
    x_counts = np.minimum(2, block.shape[2] - np.arange(out_x) * 2)
    denominator = z_counts[:, None, None] * y_counts[None, :, None] * x_counts[None, None, :]
    out = acc / denominator
    if np.issubdtype(dtype, np.integer):
        info = np.iinfo(dtype)
        out = np.clip(np.rint(out), info.min, info.max)
    return out.astype(dtype, copy=False)


def _pair_sums(values: np.ndarray, axis: int, acc_dtype: np.dtype) -> np.ndarray:
    """Sums of neighbouring pairs along ``axis``; an odd last element stands alone."""
    size = values.shape[axis]

    def along(index: slice) -> tuple[slice, ...]:
        return tuple(index if dim == axis else slice(None) for dim in range(values.ndim))

    sums = np.add(values[along(slice(0, size - 1, 2))], values[along(slice(1, size, 2))], dtype=acc_dtype)
    if size % 2:
        sums = np.concatenate([sums, values[along(slice(size - 1, size))].astype(acc_dtype)], axis=axis)
    return sums


def _downsample_integer_block(block: np.ndarray, dtype: np.dtype) -> np.ndarray:
    """The float64 mean, ``np.rint`` and cast for integer images, in exact integer arithmetic.

    Sums are exact in the wider type, so their order does not matter. Every group holds a power
    of two of voxels, so the mean is ``sum >> shift`` plus round-half-to-even on the remainder,
    which is what ``np.rint`` does with the exact quotient; a mean never leaves the dtype range."""
    acc_dtype = _INTEGER_ACCUMULATORS[dtype]
    acc = _pair_sums(_pair_sums(_pair_sums(block, 0, acc_dtype), 1, acc_dtype), 2, acc_dtype)
    out = np.empty(acc.shape, dtype=dtype)
    # On each axis, outputs average two inputs except the last of an odd size, which has one.
    axis_parts = [
        [(slice(0, size // 2), 1)] + ([(slice(size // 2, size // 2 + 1), 0)] if size % 2 else [])
        for size in block.shape
    ]
    for parts in product(*axis_parts):
        region = tuple(index for index, _bits in parts)
        sums = acc[region]
        if sums.size == 0:
            continue
        out[region] = _rounded_shift(sums, sum(bits for _index, bits in parts))
    return out


def _rounded_shift(sums: np.ndarray, shift: int) -> np.ndarray:
    """``np.rint(sums / 2**shift)`` for integer ``sums``, exactly: the floor quotient, plus one when
    the remainder is over half, or exactly half with an odd quotient (round half to even)."""
    if shift == 0:
        return sums
    quotient = sums >> shift
    remainder = sums - (quotient << shift)
    half = 1 << (shift - 1)
    quotient += (remainder > half) | ((remainder == half) & ((quotient & 1) == 1))
    return quotient


def _downsample_segmentation_nearest_block(block: np.ndarray, dtype: np.dtype) -> np.ndarray:
    # Preserve label IDs by selecting a representative voxel instead of averaging.
    return block[::2, ::2, ::2].astype(dtype, copy=False)


# Source rows per downsampling task; even, so every task owns whole 2x2x2 groups.
_DOWNSAMPLE_BAND_ROWS = 64


def _load_slab(
    layer: LayerValidation,
    z_slice: slice,
    *,
    mapped_planes: list[np.memmap] | None,
    read_pool: ThreadPoolExecutor,
    stop_event: threading.Event | _EitherEvent | None,
) -> np.ndarray:
    """Planes ``z_slice`` of the source, read in parallel into one array."""
    z0 = int(z_slice.start or 0)
    slab = np.empty((_slice_len(z_slice), *layer.shape_zyx[1:]), dtype=layer.dtype)

    def load(index: int) -> None:
        _check_cancel(stop_event)
        if mapped_planes is not None:
            slab[index] = mapped_planes[z0 + index]
            return
        path = layer.tiff_paths[z0 + index]
        plane = read_tiff_2d(path)
        _validate_source_plane(layer, plane, path)
        slab[index] = plane

    list(read_pool.map(load, range(slab.shape[0])))
    return slab


def _downsample_block(block: np.ndarray, kind: str, pool: ThreadPoolExecutor) -> np.ndarray:
    """One 2x pyramid step of ``block``, whose first plane has an even Z index, computed in bands
    of whole 2x2x2 groups; each output voxel is the one the whole-block functions give."""
    dtype = np.dtype(block.dtype)
    out = np.empty(tuple((dim + 1) // 2 for dim in block.shape), dtype=dtype)

    def run(y0: int) -> None:
        part = block[:, y0 : y0 + _DOWNSAMPLE_BAND_ROWS]
        result = (
            _downsample_segmentation_nearest_block(part, dtype)
            if kind == "segmentation"
            else _downsample_image_block(part, dtype)
        )
        out[:, y0 // 2 : y0 // 2 + result.shape[1]] = result

    list(pool.map(run, range(0, block.shape[1], _DOWNSAMPLE_BAND_ROWS)))
    return out


class _PyramidSource:
    """Reads the source one Z-slab at a time and derives every pyramid level from it.

    Each level is computed from the stored values of the level below, as when it was read back
    from Zarr. A level's last plane without its Z partner waits for the next slab, so every 2x2x2
    group sees the same planes as a whole-array step; the final slab takes the odd remainder.
    Slabs must be produced in order."""

    def __init__(
        self,
        layer: LayerValidation,
        shapes: list[tuple[int, int, int]],
        *,
        mapped_planes: list[np.memmap] | None,
        read_pool: ThreadPoolExecutor,
        stop_event: threading.Event | _EitherEvent | None,
        on_progress: ProgressCallback | None,
        layer_index: int,
    ) -> None:
        self.layer = layer
        self.shapes = shapes
        self.mapped_planes = mapped_planes
        self.read_pool = read_pool
        self.stop_event = stop_event
        self.on_progress = on_progress
        self.layer_index = layer_index
        self.pending: list[np.ndarray | None] = [None] * len(shapes)
        self.produced = [0] * len(shapes)

    def produce(self, z_slice: slice, final: bool) -> list[np.ndarray]:
        """The new planes of every level that slab ``z_slice`` completes (level 0 first)."""
        current = _load_slab(
            self.layer,
            z_slice,
            mapped_planes=self.mapped_planes,
            read_pool=self.read_pool,
            stop_event=self.stop_event,
        )
        levels = [current]
        for level in range(1, len(self.shapes)):
            _check_cancel(self.stop_event)
            leftover = self.pending[level - 1]
            source = current if leftover is None else np.concatenate([leftover, current])
            count = source.shape[0] if final else source.shape[0] - source.shape[0] % 2
            self.pending[level - 1] = source[count:].copy() if count < source.shape[0] else None
            if count:
                current = _downsample_block(source[:count], self.layer.kind, self.read_pool)
                if self.on_progress is not None:
                    self.on_progress(
                        self.layer_index,
                        int(source[:count].nbytes),
                        f"{self.layer.name}: level {level} {self.produced[level] + current.shape[0]}"
                        f"/{self.shapes[level][0]}",
                    )
            else:
                current = np.empty((0, *self.shapes[level][1:]), dtype=self.layer.dtype)
            self.produced[level] += current.shape[0]
            levels.append(current)
        return levels


def _wait_all(futures: list[Future]) -> None:
    for future in futures:
        future.result()


def _write_pyramid(
    arrays: list,
    layer_dir: Path,
    layer: LayerValidation,
    *,
    settings: dict[str, Any],
    stop_event: threading.Event | None,
    on_progress: ProgressCallback | None,
    layer_index: int,
    mapped_planes: list[np.memmap] | None,
) -> None:
    """Write every pyramid level in one pass over the source.

    A producer thread reads slab k+1 (one shard deep) and derives its coarser planes while the
    encode pool compresses and writes the shards of slab k; at most two slabs are held. Each level
    collects planes until a full shard depth (or its end) and writes those shards whole."""
    _chunks, shard_shape = _normalized_chunk_and_shard_shapes(settings)
    shard_z = shard_shape[0]
    shapes = [tuple(int(dim) for dim in array.shape) for array in arrays]
    slabs = list(_iter_axis_slices(layer.shape_zyx[0], shard_z))
    abort = threading.Event()
    stop = _EitherEvent(stop_event, abort)
    buffers: list[list[np.ndarray]] = [[] for _ in arrays]
    written = [0] * len(arrays)

    encode_pool = ThreadPoolExecutor(
        max_workers=_worker_count("FASTFIB_NEUROGLANCER_ENCODE_WORKERS", _DEFAULT_ENCODE_WORKERS),
        thread_name_prefix="neuroglancer-encode",
    )
    read_pool = ThreadPoolExecutor(
        max_workers=_worker_count("FASTFIB_NEUROGLANCER_READ_WORKERS", _DEFAULT_READ_WORKERS),
        thread_name_prefix="neuroglancer-read",
    )
    producer_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="neuroglancer-slab")
    pools = (producer_pool, read_pool, encode_pool)
    try:
        writers = [ShardWriter(array, layer_dir / str(level), encode_pool) for level, array in enumerate(arrays)]
        source = _PyramidSource(
            layer,
            shapes,
            mapped_planes=mapped_planes,
            read_pool=read_pool,
            stop_event=stop,
            on_progress=on_progress,
            layer_index=layer_index,
        )

        def submit_ready(level: int, final: bool) -> list[Future]:
            pieces = buffers[level]
            total = sum(piece.shape[0] for piece in pieces)
            futures: list[Future] = []
            while total >= shard_z or (final and total > 0):
                block = pieces[0] if len(pieces) == 1 else np.concatenate(pieces)
                count = min(shard_z, total)
                futures.extend(writers[level].submit_slab(written[level], block[:count]))
                written[level] += count
                pieces = [block[count:]] if count < block.shape[0] else []
                total -= count
            buffers[level] = pieces
            return futures

        in_flight: list[Future] = []
        in_flight_report: tuple[int, str] | None = None
        next_levels = producer_pool.submit(source.produce, slabs[0], len(slabs) == 1)
        for index, z_slice in enumerate(slabs):
            _check_cancel(stop)
            final = index == len(slabs) - 1
            levels = next_levels.result()
            futures: list[Future] = []
            for level, planes in enumerate(levels):
                if planes.shape[0]:
                    buffers[level].append(planes)
                futures.extend(submit_ready(level, final))
            # The previous slab finishes before the next one is read, bounding memory to two slabs.
            _wait_all(in_flight)
            if in_flight_report is not None and on_progress is not None:
                on_progress(layer_index, *in_flight_report)
            if not final:
                next_levels = producer_pool.submit(source.produce, slabs[index + 1], index + 1 == len(slabs) - 1)
            in_flight = futures
            in_flight_report = (
                int(levels[0].nbytes),
                f"{layer.name}: level 0 {int(z_slice.stop)}/{layer.shape_zyx[0]}",
            )
            del levels
        _wait_all(in_flight)
        if in_flight_report is not None and on_progress is not None:
            on_progress(layer_index, *in_flight_report)
    except BaseException:
        abort.set()
        for pool in pools:
            pool.shutdown(wait=False, cancel_futures=True)
        raise
    finally:
        for pool in pools:
            pool.shutdown(wait=True)
    for level, shape in enumerate(shapes):
        if written[level] != shape[0]:
            raise RuntimeError(f"Layer {layer.name!r}: level {level} received {written[level]} of {shape[0]} planes.")


def _pyramid_shapes(shape: tuple[int, int, int]) -> list[tuple[int, int, int]]:
    shapes = [shape]
    current = shape
    while max(current) > 64 and len(shapes) < 12:
        next_shape = tuple(max(1, (dim + 1) // 2) for dim in current)
        if next_shape == current:
            break
        shapes.append(next_shape)  # type: ignore[arg-type]
        current = next_shape  # type: ignore[assignment]
    return shapes


def _write_layer(
    *,
    zarr_dir: Path,
    layer: LayerValidation,
    voxel_size_nm_xyz: dict[str, float],
    settings: dict[str, Any],
    stop_event: threading.Event | None,
    on_progress: ProgressCallback | None,
    layer_index: int,
) -> dict[str, Any]:
    layer_dir = zarr_dir / layer.name
    if layer_dir.exists():
        shutil.rmtree(layer_dir)
    layer_dir.parent.mkdir(parents=True, exist_ok=True)

    group = zarr.open_group(str(layer_dir), mode="w", zarr_format=3)
    shapes = _pyramid_shapes(layer.shape_zyx)
    arrays = []
    for level, shape in enumerate(shapes):
        arrays.append(_create_array(group, str(level), shape=shape, dtype=layer.dtype, settings=settings))

    ome_metadata = _ome_multiscales_metadata(
        layer_name=layer.name, levels=len(shapes), voxel_size_nm_xyz=voxel_size_nm_xyz, offset_zyx=layer.offset_zyx
    )
    group.attrs["ome"] = ome_metadata
    # Keep multiscales mirrored at the group root for tools that still expect
    # the pre-0.5 layout while Neuroglancer catches up across deployments.
    group.attrs["multiscales"] = ome_metadata["multiscales"]

    mapped_planes = _open_layer_memmaps(layer)
    try:
        _write_pyramid(
            arrays,
            layer_dir,
            layer,
            settings=settings,
            stop_event=stop_event,
            on_progress=on_progress,
            layer_index=layer_index,
            mapped_planes=mapped_planes,
        )
        _verify_level0_samples(
            arrays[0],
            layer,
            settings=settings,
            samples=int(settings.get("verify_samples", 0) or 0),
            stop_event=stop_event,
            on_progress=on_progress,
            layer_index=layer_index,
            mapped_planes=mapped_planes,
        )
        write_layer_cover(arrays, zarr_dir / cover_relative_path(layer.name))
        if not _source_signatures_unchanged(layer):
            raise ValueError(f"Layer {layer.name!r}: source TIFF data changed during conversion; validate again.")
    finally:
        if mapped_planes is not None:
            for mapped in mapped_planes:
                close_tiff_memmap(mapped)

    return _layer_manifest_entry(layer, multiscale_levels=len(shapes))


def _layer_manifest_entry(layer: LayerValidation, *, multiscale_levels: int) -> dict[str, Any]:
    return {
        "id": layer.name,
        "name": layer.name,
        "kind": layer.kind,
        "relative_path": layer.name,
        "dtype": layer.dtype.name,
        "shape_xyz": shape_xyz_dict(layer.shape_zyx),
        # Voxels from the dataset's origin to the layer's first voxel (see validation.LayerInput).
        "offset_xyz": shape_xyz_dict(layer.offset_zyx),
        "multiscale_levels": multiscale_levels,
        "rendering": {
            "default_visible": True,
            "volume_render": layer.kind == "segmentation",
            **({"hide_zero": True} if layer.kind == "segmentation" else {}),
            **({"color": layer.color} if layer.color else {}),
        },
    }


def _box_manifest_entry(box: BoxValidation) -> dict[str, Any]:
    return {
        "id": box.name,
        "name": box.name,
        # Voxels from the dataset's origin to the box's first voxel, and its size (see validation.BoxInput).
        "offset_xyz": shape_xyz_dict(box.offset_zyx),
        "shape_xyz": shape_xyz_dict(box.shape_zyx),
    }


def _copy_layer_tiffs(
    layer: LayerValidation,
    destination: Path,
    *,
    stop_event: threading.Event | None,
    on_progress: ProgressCallback | None,
    layer_index: int,
) -> None:
    """Copy the TIFF files the layer was converted from, with their names; real copies, never links."""
    destination.mkdir(parents=True, exist_ok=True)
    for count, source in enumerate(layer.tiff_paths, start=1):
        _check_cancel(stop_event)
        shutil.copyfile(source, destination / source.name)
        if on_progress is not None:
            on_progress(layer_index, int(source.stat().st_size), f"{layer.name}: TIFF {count}/{len(layer.tiff_paths)}")
    if not _source_signatures_unchanged(layer):
        raise ValueError(f"Layer {layer.name!r}: source TIFF data changed while it was copied; validate again.")


def convert_dataset(
    request: ConversionInput,
    *,
    library_root: Path,
    allowed_roots: list[Path],
    validation: ValidationResult | None = None,
    stop_event: threading.Event | None = None,
    on_progress: ProgressCallback | None = None,
) -> dict[str, Any]:
    keep_failed_staging = _env_flag("FASTFIB_KEEP_FAILED_NEUROGLANCER_STAGING")
    library_root = library_root.resolve()
    library_root.mkdir(parents=True, exist_ok=True)

    slug = request.output_slug.strip()
    if slug:
        raw_final = library_root / slug
        if not raw_final.is_symlink():
            _recover_replaced_datasets(library_root, slug, raw_final.resolve())

    if validation is None:
        validation = validate_conversion_input(request, library_root=library_root, allowed_roots=allowed_roots)
    if not validation.valid:
        raise ValueError("; ".join(validation.reasons))
    final_dir = validation.output_dir
    _recover_replaced_datasets(library_root, slug, final_dir)
    if (validation.conflicts or final_dir.exists()) and not request.overwrite:
        raise FileExistsError("Output dataset already exists.")
    if validation.shape_zyx is None:
        raise ValueError("Unable to determine dataset shape.")

    settings = merged_conversion_settings(request)
    _cleanup_stale_staging_dirs(library_root, slug)
    staging_dir = library_root / f".{slug}.converting.{os.getpid()}.{threading.get_ident()}"
    if staging_dir.exists():
        shutil.rmtree(staging_dir)
    staging_dir.mkdir(parents=True)

    created_at = utc_now_iso()
    zarr_dir = zarr_root(staging_dir, slug)
    write_root_group(zarr_dir)
    voxel = voxel_size_dict(request.voxel_size_nm_xyz.x, request.voxel_size_nm_xyz.y, request.voxel_size_nm_xyz.z)
    initial_layers = [_layer_manifest_entry(layer, multiscale_levels=0) for layer in validation.layers]
    boxes = [_box_manifest_entry(box) for box in validation.boxes]
    manifest = make_base_manifest(
        dataset_id=slug,
        slug=slug,
        display_name=request.dataset_name.strip(),
        voxel_size_nm_xyz=voxel,
        shape_zyx=validation.shape_zyx,
        layers=initial_layers,
        conversion=settings,
        status="converting",
        created_at=created_at,
        boxes=boxes,
    )
    write_manifest(manifest_path(staging_dir, slug), manifest)

    try:
        converted_layers: list[dict[str, Any] | None] = [None] * len(validation.layers)
        # A failed layer stops the others at their next check instead of letting them finish.
        layer_failed = threading.Event()
        layer_stop = _EitherEvent(stop_event, layer_failed)

        def write_indexed_layer(idx: int, layer: LayerValidation) -> tuple[int, dict[str, Any]]:
            _check_cancel(layer_stop)
            return idx, _write_layer(
                zarr_dir=zarr_dir,
                layer=layer,
                voxel_size_nm_xyz=voxel,
                settings=settings,
                stop_event=layer_stop,
                on_progress=on_progress,
                layer_index=idx,
            )

        layer_workers = min(
            len(validation.layers),
            _worker_count("FASTFIB_NEUROGLANCER_LAYER_WORKERS", 2),
        )
        with ThreadPoolExecutor(max_workers=layer_workers, thread_name_prefix="neuroglancer-layer") as executor:
            futures = [executor.submit(write_indexed_layer, idx, layer) for idx, layer in enumerate(validation.layers)]
            try:
                for future in as_completed(futures):
                    idx, converted = future.result()
                    converted_layers[idx] = converted
            except BaseException:
                layer_failed.set()
                raise

        complete_layers = [layer for layer in converted_layers if layer is not None]

        if request.include_tiffs:
            for idx, layer in enumerate(validation.layers):
                _copy_layer_tiffs(
                    layer,
                    tiff_root(staging_dir, slug) / layer.name,
                    stop_event=stop_event,
                    on_progress=on_progress,
                    layer_index=idx,
                )

        ready_manifest = make_base_manifest(
            dataset_id=slug,
            slug=slug,
            display_name=request.dataset_name.strip(),
            voxel_size_nm_xyz=voxel,
            shape_zyx=validation.shape_zyx,
            layers=complete_layers,
            conversion=settings,
            status="ready",
            created_at=created_at,
            boxes=boxes,
        )
        ready_manifest["cover_images"] = [
            {"layer_id": layer["id"], "relative_path": cover_relative_path(layer["id"])} for layer in complete_layers
        ]
        ready_manifest["description"] = request.description
        ready_manifest["hashtags"] = list(request.hashtags)

        if final_dir.exists() and request.overwrite:
            try:
                existing_manifest = read_manifest(manifest_path(final_dir))
            except (OSError, ValueError):
                pass
            else:
                # Metadata given with the conversion wins; what was left empty keeps the dataset's existing value.
                if not request.hashtags:
                    ready_manifest["hashtags"] = existing_manifest["hashtags"]
                if not request.description:
                    ready_manifest["description"] = existing_manifest["description"]
        # Written last: a ready manifest means everything else, TIFFs included, is complete.
        write_manifest(manifest_path(staging_dir, slug), ready_manifest)

        _install_dataset(staging_dir, final_dir, library_root=library_root, slug=slug, overwrite=request.overwrite)
        return ready_manifest
    except Exception as exc:
        if keep_failed_staging:
            failed = dict(manifest)
            failed["status"] = "failed"
            failed["updated_at"] = utc_now_iso()
            failed["error"] = str(exc)
            try:
                write_manifest(manifest_path(staging_dir, slug), failed)
            except Exception:
                pass
        else:
            shutil.rmtree(staging_dir, ignore_errors=True)
        raise


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="fastfib-neuroglancer-convert")
    parser.add_argument("--dataset-name", required=True)
    parser.add_argument("--output-slug", required=True)
    parser.add_argument("--voxel-size", required=True, help="Voxel size as x,y,z in nm.")
    parser.add_argument("--layer", action="append", required=True, help="Layer as name:kind:/absolute/source_dir")
    parser.add_argument(
        "--layer-offset",
        action="append",
        default=[],
        help="Place a smaller layer inside the first one, as name:x,y,z in voxels; repeatable. Default 0,0,0.",
    )
    parser.add_argument(
        "--layer-color",
        action="append",
        default=[],
        help="Color of a segmentation layer's labels in the viewer, as name:#RRGGBB; repeatable.",
    )
    parser.add_argument(
        "--box",
        action="append",
        default=[],
        help="A labelled box with no data, such as where a crop was cut, as name:x,y,z:w,h,d in voxels "
        "(offset, then size); repeatable.",
    )
    parser.add_argument("--library-root", default=os.environ.get("FASTFIB_NEUROGLANCER_ROOT"))
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--description", default="", help="Markdown description shown in the library.")
    parser.add_argument("--hashtag", action="append", default=[], help="Library hashtag, such as #mito; repeatable.")
    parser.add_argument(
        "--include-tiffs",
        action="store_true",
        help="Also copy each layer's source TIFFs into <name>_tiff/<layer>/ next to the .zarr folder.",
    )
    args = parser.parse_args(argv)

    try:
        x, y, z = [float(part) for part in args.voxel_size.split(",")]
    except Exception as exc:
        raise SystemExit("--voxel-size must be formatted as x,y,z") from exc

    from fastfib_server.neuroglancer.validation import BoxInput, LayerInput, VoxelSizeNm
    from fastfib_server.neuroglancer.manifest import default_library_root

    offsets: dict[str, tuple[int, int, int]] = {}
    for raw in args.layer_offset:
        try:
            name, values = raw.split(":", 1)
            ox, oy, oz = (int(part) for part in values.split(","))
        except ValueError as exc:
            raise SystemExit("--layer-offset must be formatted as name:x,y,z with whole numbers") from exc
        if name in offsets:
            raise SystemExit(f"--layer-offset given twice for layer {name!r}")
        offsets[name] = (ox, oy, oz)

    colors: dict[str, str] = {}
    for raw in args.layer_color:
        name, sep, color = raw.partition(":")
        if not sep or not name or not color:
            raise SystemExit("--layer-color must be formatted as name:#RRGGBB")
        if name in colors:
            raise SystemExit(f"--layer-color given twice for layer {name!r}")
        colors[name] = color

    boxes: list[BoxInput] = []
    for raw in args.box:
        try:
            name, offset, size = raw.split(":")
            bx, by, bz = (int(part) for part in offset.split(","))
            bw, bh, bd = (int(part) for part in size.split(","))
        except ValueError as exc:
            raise SystemExit("--box must be formatted as name:x,y,z:w,h,d with whole numbers") from exc
        if any(box.name == name for box in boxes):
            raise SystemExit(f"--box given twice for {name!r}")
        boxes.append(BoxInput(name=name, offset_xyz=(bx, by, bz), size_xyz=(bw, bh, bd)))

    layers = []
    for raw in args.layer:
        try:
            name, kind, source = raw.split(":", 2)
        except ValueError as exc:
            raise SystemExit("--layer must be formatted as name:kind:/absolute/source_dir") from exc
        layers.append(
            LayerInput(
                name=name,
                kind=kind,
                source_dir=source,
                offset_xyz=offsets.pop(name, (0, 0, 0)),
                color=colors.pop(name, None),
            )
        )
    if offsets:
        raise SystemExit(f"--layer-offset names no --layer: {', '.join(sorted(offsets))}")
    if colors:
        raise SystemExit(f"--layer-color names no --layer: {', '.join(sorted(colors))}")

    root = Path(args.library_root).expanduser().resolve() if args.library_root else default_library_root()
    result = convert_dataset(
        ConversionInput(
            dataset_name=args.dataset_name,
            output_slug=args.output_slug,
            voxel_size_nm_xyz=VoxelSizeNm(x=x, y=y, z=z),
            layers=layers,
            overwrite=bool(args.overwrite),
            description=normalize_description(args.description),
            hashtags=tuple(normalize_hashtags(args.hashtag)),
            include_tiffs=bool(args.include_tiffs),
            boxes=tuple(boxes),
        ),
        library_root=root,
        allowed_roots=fs_roots.configured_fs_roots().roots,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
