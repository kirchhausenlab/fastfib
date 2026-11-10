from __future__ import annotations

import argparse
import json
import os
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np
import zarr
from zarr.codecs import BloscCname, BloscCodec, BloscShuffle

from fastfib_server.neuroglancer.covers import write_layer_cover
from fastfib_server.neuroglancer.io import (
    close_tiff_memmap,
    iter_shard_regions,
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


def _replaced_dir(library_root: Path, slug: str) -> Path:
    return library_root / f".{slug}.replaced.{os.getpid()}.{threading.get_ident()}"


def _recover_replaced_datasets(library_root: Path, slug: str, final_dir: Path) -> None:
    """Undo an overwrite that stopped between its two renames: the old dataset then sits under a
    ``.replaced`` name. It goes back when the dataset is missing; otherwise it is a leftover."""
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


def _iter_yx_regions(
    shape_zyx: tuple[int, int, int],
    shard_shape_zyx: tuple[int, int, int],
) -> list[tuple[slice, slice]]:
    return [
        (y_slice, x_slice)
        for y_slice in _iter_axis_slices(shape_zyx[1], shard_shape_zyx[1])
        for x_slice in _iter_axis_slices(shape_zyx[2], shard_shape_zyx[2])
    ]


def _region_nbytes(z_slice: slice, y_slice: slice, x_slice: slice, dtype: np.dtype) -> int:
    return _slice_len(z_slice) * _slice_len(y_slice) * _slice_len(x_slice) * np.dtype(dtype).itemsize


def _source_slice_for_destination(destination: slice, previous_size: int) -> slice:
    return slice(int(destination.start or 0) * 2, min(int(previous_size), int(destination.stop or 0) * 2))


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


def _ome_multiscales_metadata(
    *,
    layer_name: str,
    levels: int,
    voxel_size_nm_xyz: dict[str, float],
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
                        "coordinateTransformations": [
                            {"type": "scale", "scale": _scale_for_level(voxel_size_nm_xyz, level)}
                        ],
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


def _write_level0(
    array,
    layer: LayerValidation,
    *,
    settings: dict[str, Any],
    stop_event: threading.Event | None,
    on_progress: ProgressCallback | None,
    layer_index: int,
    mapped_planes: list[np.memmap] | None,
) -> None:
    _chunks, shard_shape = _normalized_chunk_and_shard_shapes(settings)
    total_planes = len(layer.tiff_paths)
    yx_regions = _iter_yx_regions(layer.shape_zyx, shard_shape)
    workers = _worker_count("FASTFIB_NEUROGLANCER_WRITE_WORKERS", 4)

    for z_slice in _iter_axis_slices(layer.shape_zyx[0], shard_shape[0]):
        _check_cancel(stop_event)
        paths = layer.tiff_paths[int(z_slice.start or 0) : int(z_slice.stop or 0)]
        z_planes = (
            mapped_planes[int(z_slice.start or 0) : int(z_slice.stop or 0)] if mapped_planes is not None else None
        )

        slab: np.ndarray | None = None
        if z_planes is None:
            slab = np.empty((_slice_len(z_slice), *layer.shape_zyx[1:]), dtype=layer.dtype)

            def decode_plane(item: tuple[int, Path]) -> None:
                _check_cancel(stop_event)
                out_z, path = item
                plane = read_tiff_2d(path)
                _validate_source_plane(layer, plane, path)
                slab[out_z] = plane

            with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="neuroglancer-tiff") as executor:
                list(executor.map(decode_plane, enumerate(paths)))

        def write_region(region: tuple[slice, slice]) -> None:
            _check_cancel(stop_event)
            y_slice, x_slice = region
            if z_planes is not None:
                block = np.stack([plane[y_slice, x_slice] for plane in z_planes], axis=0)
            else:
                assert slab is not None
                block = np.ascontiguousarray(slab[:, y_slice, x_slice])
            array[z_slice, y_slice, x_slice] = block
            if on_progress is not None:
                on_progress(
                    layer_index,
                    int(block.nbytes),
                    f"{layer.name}: level 0 {z_slice.stop}/{total_planes}",
                )

        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="neuroglancer-write") as executor:
            list(executor.map(write_region, yx_regions))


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


def _downsample_image_block(block: np.ndarray, dtype: np.dtype) -> np.ndarray:
    out_z = (block.shape[0] + 1) // 2
    out_y = (block.shape[1] + 1) // 2
    out_x = (block.shape[2] + 1) // 2
    dtype = np.dtype(dtype)
    accumulator_dtypes = {
        np.dtype("uint8"): np.dtype("uint16"),
        np.dtype("int8"): np.dtype("int16"),
        np.dtype("uint16"): np.dtype("uint32"),
        np.dtype("int16"): np.dtype("int32"),
        np.dtype("uint32"): np.dtype("uint64"),
        np.dtype("int32"): np.dtype("int64"),
    }
    acc = np.zeros((out_z, out_y, out_x), dtype=accumulator_dtypes.get(dtype, np.dtype("float64")))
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


def _downsample_segmentation_nearest_block(block: np.ndarray, dtype: np.dtype) -> np.ndarray:
    # Preserve label IDs by selecting a representative voxel instead of averaging.
    return block[::2, ::2, ::2].astype(dtype, copy=False)


def _downsample_mapped_level0(
    mapped_planes: list[np.memmap],
    curr,
    *,
    kind: str,
    settings: dict[str, Any],
    stop_event: threading.Event | None,
    on_progress: ProgressCallback | None,
    layer_index: int,
    layer_name: str,
) -> None:
    dtype = np.dtype(curr.dtype)
    chunk_shape, shard_shape = _normalized_chunk_and_shard_shapes(settings)
    curr_shape = tuple(int(dim) for dim in curr.shape)
    previous_shape = (
        len(mapped_planes),
        int(mapped_planes[0].shape[0]),
        int(mapped_planes[0].shape[1]),
    )
    workers = _worker_count("FASTFIB_NEUROGLANCER_WRITE_WORKERS", 4)

    def downsample_region(region: tuple[slice, slice, slice]) -> None:
        _check_cancel(stop_event)
        dst_z, dst_y, dst_x = region
        src_z = _source_slice_for_destination(dst_z, previous_shape[0])
        src_y = _source_slice_for_destination(dst_y, previous_shape[1])
        src_x = _source_slice_for_destination(dst_x, previous_shape[2])
        out_block = np.empty(
            (_slice_len(dst_z), _slice_len(dst_y), _slice_len(dst_x)),
            dtype=dtype,
        )
        source_z_step = max(2, chunk_shape[0] * 2)
        for slab_src_z in _iter_axis_slices(_slice_len(src_z), source_z_step):
            _check_cancel(stop_event)
            global_z0 = int(src_z.start or 0) + int(slab_src_z.start or 0)
            global_z1 = int(src_z.start or 0) + int(slab_src_z.stop or 0)
            block = np.stack(
                [plane[src_y, src_x] for plane in mapped_planes[global_z0:global_z1]],
                axis=0,
            )
            downsampled = (
                _downsample_segmentation_nearest_block(block, dtype)
                if kind == "segmentation"
                else _downsample_image_block(block, dtype)
            )
            local_dst_z0 = int(slab_src_z.start or 0) // 2
            local_dst_z1 = local_dst_z0 + downsampled.shape[0]
            out_block[local_dst_z0:local_dst_z1] = downsampled
            if on_progress is not None:
                on_progress(
                    layer_index,
                    int(block.nbytes),
                    f"{layer_name}: level 1 {dst_z.stop}/{curr_shape[0]}",
                )
        curr[dst_z, dst_y, dst_x] = out_block

    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="neuroglancer-pyramid") as executor:
        list(executor.map(downsample_region, iter_shard_regions(curr_shape, shard_shape)))


def _downsample_level(
    prev,
    curr,
    *,
    kind: str,
    settings: dict[str, Any],
    stop_event: threading.Event | None,
    on_progress: ProgressCallback | None,
    layer_index: int,
    level: int,
    layer_name: str,
) -> None:
    dtype = np.dtype(curr.dtype)
    total = int(curr.shape[0])
    chunk_shape, shard_shape = _normalized_chunk_and_shard_shapes(settings)
    curr_shape = tuple(int(dim) for dim in curr.shape)
    prev_shape = tuple(int(dim) for dim in prev.shape)
    workers = _worker_count("FASTFIB_NEUROGLANCER_WRITE_WORKERS", 4)

    def downsample_region(region: tuple[slice, slice, slice]) -> None:
        _check_cancel(stop_event)
        dst_z, dst_y, dst_x = region
        src_z = _source_slice_for_destination(dst_z, prev_shape[0])
        src_y = _source_slice_for_destination(dst_y, prev_shape[1])
        src_x = _source_slice_for_destination(dst_x, prev_shape[2])
        out_block = np.empty(
            (_slice_len(dst_z), _slice_len(dst_y), _slice_len(dst_x)),
            dtype=dtype,
        )
        source_z_step = max(2, chunk_shape[0] * 2)
        for slab_src_z in _iter_axis_slices(_slice_len(src_z), source_z_step):
            _check_cancel(stop_event)
            global_src_z = slice(
                int(src_z.start or 0) + int(slab_src_z.start or 0),
                int(src_z.start or 0) + int(slab_src_z.stop or 0),
            )
            block = np.asarray(prev[global_src_z, src_y, src_x])
            downsampled = (
                _downsample_segmentation_nearest_block(block, dtype)
                if kind == "segmentation"
                else _downsample_image_block(block, dtype)
            )
            local_dst_z0 = int(slab_src_z.start or 0) // 2
            local_dst_z1 = local_dst_z0 + downsampled.shape[0]
            out_block[local_dst_z0:local_dst_z1] = downsampled
            if on_progress is not None:
                on_progress(
                    layer_index,
                    int(block.nbytes),
                    f"{layer_name}: level {level} {dst_z.stop}/{total}",
                )
        curr[dst_z, dst_y, dst_x] = out_block

    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="neuroglancer-pyramid") as executor:
        list(executor.map(downsample_region, iter_shard_regions(curr_shape, shard_shape)))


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
        layer_name=layer.name, levels=len(shapes), voxel_size_nm_xyz=voxel_size_nm_xyz
    )
    group.attrs["ome"] = ome_metadata
    # Keep multiscales mirrored at the group root for tools that still expect
    # the pre-0.5 layout while Neuroglancer catches up across deployments.
    group.attrs["multiscales"] = ome_metadata["multiscales"]

    mapped_planes = _open_layer_memmaps(layer)
    try:
        _write_level0(
            arrays[0],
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

        first_zarr_level = 1
        if len(arrays) > 1 and mapped_planes is not None:
            _downsample_mapped_level0(
                mapped_planes,
                arrays[1],
                kind=layer.kind,
                settings=settings,
                stop_event=stop_event,
                on_progress=on_progress,
                layer_index=layer_index,
                layer_name=layer.name,
            )
            first_zarr_level = 2
        for level in range(first_zarr_level, len(arrays)):
            _downsample_level(
                arrays[level - 1],
                arrays[level],
                kind=layer.kind,
                settings=settings,
                stop_event=stop_event,
                on_progress=on_progress,
                layer_index=layer_index,
                level=level,
                layer_name=layer.name,
            )

        write_layer_cover(arrays, zarr_dir / cover_relative_path(layer.name))
        if not _source_signatures_unchanged(layer):
            raise ValueError(f"Layer {layer.name!r}: source TIFF data changed during conversion; validate again.")
    finally:
        if mapped_planes is not None:
            for mapped in mapped_planes:
                close_tiff_memmap(mapped)

    return {
        "id": layer.name,
        "name": layer.name,
        "kind": layer.kind,
        "relative_path": layer.name,
        "dtype": layer.dtype.name,
        "shape_xyz": shape_xyz_dict(layer.shape_zyx),
        "multiscale_levels": len(shapes),
        "rendering": {
            "default_visible": True,
            "volume_render": layer.kind == "segmentation",
            **({"hide_zero": True} if layer.kind == "segmentation" else {}),
        },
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
    library_root = library_root.resolve()
    library_root.mkdir(parents=True, exist_ok=True)

    if validation is None:
        validation = validate_conversion_input(request, library_root=library_root, allowed_roots=allowed_roots)
    if not validation.valid:
        raise ValueError("; ".join(validation.reasons))
    if validation.conflicts and not request.overwrite:
        raise FileExistsError("Output dataset already exists.")
    if validation.shape_zyx is None:
        raise ValueError("Unable to determine dataset shape.")

    settings = merged_conversion_settings(request)
    slug = request.output_slug.strip()
    final_dir = validation.output_dir
    _cleanup_stale_staging_dirs(library_root, slug)
    _recover_replaced_datasets(library_root, slug, final_dir)
    staging_dir = library_root / f".{slug}.converting.{os.getpid()}.{threading.get_ident()}"
    if staging_dir.exists():
        shutil.rmtree(staging_dir)
    staging_dir.mkdir(parents=True)

    created_at = utc_now_iso()
    zarr_dir = zarr_root(staging_dir, slug)
    write_root_group(zarr_dir)
    voxel = voxel_size_dict(request.voxel_size_nm_xyz.x, request.voxel_size_nm_xyz.y, request.voxel_size_nm_xyz.z)
    initial_layers = [
        {
            "id": layer.name,
            "name": layer.name,
            "kind": layer.kind,
            "relative_path": layer.name,
            "dtype": layer.dtype.name,
            "shape_xyz": shape_xyz_dict(layer.shape_zyx),
            "multiscale_levels": 0,
            "rendering": {
                "default_visible": True,
                "volume_render": layer.kind == "segmentation",
                **({"hide_zero": True} if layer.kind == "segmentation" else {}),
            },
        }
        for layer in validation.layers
    ]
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
        if _env_flag("FASTFIB_KEEP_FAILED_NEUROGLANCER_STAGING"):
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

    from fastfib_server.neuroglancer.validation import LayerInput, VoxelSizeNm
    from fastfib_server.neuroglancer.manifest import default_library_root

    layers = []
    for raw in args.layer:
        try:
            name, kind, source = raw.split(":", 2)
        except ValueError as exc:
            raise SystemExit("--layer must be formatted as name:kind:/absolute/source_dir") from exc
        layers.append(LayerInput(name=name, kind=kind, source_dir=source))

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
        ),
        library_root=root,
        allowed_roots=fs_roots.configured_fs_roots().roots,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
