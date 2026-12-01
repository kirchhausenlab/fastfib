from __future__ import annotations

import math
import re
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np

from fastfib_server.neuroglancer.io import list_top_level_tiffs_natural, read_tiff_metadata
from fastfib_server.neuroglancer.manifest import (
    LAYER_KINDS,
    RESERVED_LAYER_IDS,
    SUPPORTED_DTYPES,
    is_safe_slug,
    manifest_path,
    read_manifest,
)
from fastfib_server.fs_roots import PathRejected, outputs_overlap_problem, require_path


@dataclass(frozen=True)
class LayerInput:
    name: str
    kind: str
    source_dir: str
    # Position of the layer's first voxel in the dataset, in voxels. The first layer sits at 0 and sets the
    # dataset's extent; every other layer must fit inside it at its offset.
    offset_xyz: tuple[int, int, int] = (0, 0, 0)
    # Segmentation layers only: the color Neuroglancer gives every label, "#rrggbb". None: the viewer's own.
    color: str | None = None


@dataclass(frozen=True)
class BoxInput:
    """A labelled box marking a region of the dataset, such as where a crop was cut; it holds no data.
    Offset and size are in voxels, XYZ, and the box must fit inside the first layer's extent."""

    name: str
    offset_xyz: tuple[int, int, int]
    size_xyz: tuple[int, int, int]


@dataclass(frozen=True)
class VoxelSizeNm:
    x: float
    y: float
    z: float


@dataclass(frozen=True)
class ConversionInput:
    dataset_name: str
    output_slug: str
    voxel_size_nm_xyz: VoxelSizeNm
    layers: list[LayerInput]
    overwrite: bool = False
    chunk_shape_zyx: tuple[int, int, int] | None = None
    shard_shape_zyx: tuple[int, int, int] | None = None
    compressor: str | None = None
    compressor_level: int | None = None
    verify_samples: int | None = None
    # Library metadata written to the manifest; on overwrite, an empty value keeps the existing one.
    description: str = ""
    hashtags: tuple[str, ...] = ()
    # Also copy each layer's source TIFFs into ``<name>_tiff/<layer id>/``.
    include_tiffs: bool = False
    boxes: tuple[BoxInput, ...] = ()


@dataclass(frozen=True)
class LayerValidation:
    name: str
    kind: str
    source_dir: Path
    tiff_paths: list[Path]
    dtype: np.dtype
    shape_zyx: tuple[int, int, int]
    file_signatures: tuple[tuple[int, int], ...]
    offset_zyx: tuple[int, int, int] = (0, 0, 0)
    color: str | None = None


@dataclass(frozen=True)
class BoxValidation:
    name: str
    offset_zyx: tuple[int, int, int]
    shape_zyx: tuple[int, int, int]


@dataclass(frozen=True)
class ValidationResult:
    valid: bool
    reasons: list[str]
    conflicts: list[dict[str, str]]
    output_dir: Path
    shape_zyx: tuple[int, int, int] | None
    layers: list[LayerValidation]
    boxes: list[BoxValidation] = field(default_factory=list)


COLOR_RE = re.compile(r"^#[0-9A-Fa-f]{6}$")
# A layer as the request checks resolve it: name, kind, source folder, offset ZYX, color.
ResolvedLayer = tuple[str, str, Path, tuple[int, int, int], str | None]


def _output_dir(library_root: Path, slug: str) -> Path:
    return (library_root / slug).resolve() if slug else library_root.resolve()


def replace_dataset_problem(output_dir: Path) -> str | None:
    """Why a conversion cannot take the place of what is at ``output_dir``; None when it can: nothing
    is there, the folder is empty, or it is a dataset an earlier conversion wrote, known by its manifest."""
    if output_dir.is_symlink():
        return f"{output_dir} is a symbolic link; a conversion does not replace it."
    if not output_dir.exists():
        return None
    if not output_dir.is_dir():
        return f"{output_dir} is a file, not a folder; a conversion does not replace it."
    if not any(output_dir.iterdir()):
        return None
    try:
        read_manifest(manifest_path(output_dir))
    except (OSError, ValueError):
        return (
            f"{output_dir} is not a FastFIB Neuroglancer dataset (it has no readable manifest); a conversion "
            "does not replace it. Choose another save name, or delete the folder yourself."
        )
    return None


def _invalid_result(library_root: Path, slug: str, reason: str) -> ValidationResult:
    return ValidationResult(
        valid=False,
        reasons=[reason],
        conflicts=[],
        output_dir=_output_dir(library_root, slug),
        shape_zyx=None,
        layers=[],
    )


def _offset_zyx(offset_xyz: Sequence[int]) -> tuple[int, int, int]:
    x, y, z = offset_xyz
    return (int(z), int(y), int(x))


def _whole_numbers(values: Sequence[int]) -> bool:
    return len(values) == 3 and all(isinstance(v, int) and not isinstance(v, bool) for v in values)


def _offset_problem(name: str, index: int, offset_xyz: Sequence[int]) -> str | None:
    if not _whole_numbers(offset_xyz):
        return f"Layer {name!r}: the offset must be three whole numbers of voxels (X, Y, Z)."
    if any(v < 0 for v in offset_xyz):
        return f"Layer {name!r}: offset values must not be negative."
    if index == 0 and any(offset_xyz):
        return f"Layer {name!r}: the first layer sets the dataset's extent and must have offset 0, 0, 0."
    return None


def _extent_problem(layers: Sequence[tuple[str, tuple[int, int, int], tuple[int, int, int]]]) -> str | None:
    """Why a layer does not fit inside the first layer's extent at its offset; None when every layer fits.
    ``layers`` holds (name, shape ZYX, offset ZYX) in request order."""
    extent = layers[0][1]
    for name, shape, offset in layers[1:]:
        end = tuple(o + s for o, s in zip(offset, shape))
        if any(e > limit for e, limit in zip(end, extent)):
            return (
                f"Layer {name!r}: XYZ shape [{shape[2]}, {shape[1]}, {shape[0]}] at offset "
                f"[{offset[2]}, {offset[1]}, {offset[0]}] ends at [{end[2]}, {end[1]}, {end[0]}], outside the "
                f"dataset's extent [{extent[2]}, {extent[1]}, {extent[0]}] (the first layer's shape)."
            )
    return None


def _color_problem(name: str, kind: str, color: str | None) -> tuple[str | None, str | None]:
    """The layer's color normalized to lowercase "#rrggbb" (None when not given), or why it is refused."""
    text = (color or "").strip()
    if not text:
        return None, None
    if kind != "segmentation":
        return None, f"Layer {name!r}: a color applies only to segmentation layers."
    if not COLOR_RE.fullmatch(text):
        return None, f"Layer {name!r}: the color must be written #RRGGBB, such as #f28c28, not {text!r}."
    return text.lower(), None


def _box_problem(box: BoxInput, index: int, taken: set[str]) -> str | None:
    name = box.name.strip()
    if not is_safe_slug(name):
        return f"Box #{index + 1} has an unsafe name."
    if name in RESERVED_LAYER_IDS:
        return f"Box #{index + 1} cannot be named {name!r}: the name is reserved."
    if name in taken:
        return f"Box {name!r}: the name is already used by a layer or another box."
    if not _whole_numbers(box.offset_xyz) or not _whole_numbers(box.size_xyz):
        return f"Box {name!r}: the offset and size must be three whole numbers of voxels each (X, Y, Z)."
    if any(v < 0 for v in box.offset_xyz):
        return f"Box {name!r}: offset values must not be negative."
    if any(v < 1 for v in box.size_xyz):
        return f"Box {name!r}: size values must be at least 1 voxel."
    return None


def _boxes_extent_problem(extent: tuple[int, int, int], boxes: Sequence[BoxValidation]) -> str | None:
    """Why a box does not fit inside the first layer's extent (ZYX); None when every box fits."""
    for box in boxes:
        end = tuple(o + s for o, s in zip(box.offset_zyx, box.shape_zyx))
        if any(e > limit for e, limit in zip(end, extent)):
            return (
                f"Box {box.name!r}: XYZ size [{box.shape_zyx[2]}, {box.shape_zyx[1]}, {box.shape_zyx[0]}] at offset "
                f"[{box.offset_zyx[2]}, {box.offset_zyx[1]}, {box.offset_zyx[0]}] ends at "
                f"[{end[2]}, {end[1]}, {end[0]}], outside the dataset's extent [{extent[2]}, {extent[1]}, {extent[0]}] "
                "(the first layer's shape)."
            )
    return None


def _validate_cheap_fields(
    request: ConversionInput,
    *,
    library_root: Path,
    allowed_roots: Sequence[Path],
) -> tuple[list[ResolvedLayer], list[BoxValidation], ValidationResult | None]:
    """Validate fields that do not require opening source TIFFs, returning the first error."""
    slug = request.output_slug.strip()

    def fail(reason: str) -> tuple[list[ResolvedLayer], list[BoxValidation], ValidationResult]:
        return [], [], _invalid_result(library_root, slug, reason)

    if not request.dataset_name.strip():
        return fail("Dataset display name is required.")
    if not is_safe_slug(slug):
        return fail("Save name must use only letters, numbers, '.', '_', or '-' and must not start with '.'.")

    voxel = request.voxel_size_nm_xyz
    if not all(math.isfinite(value) and value > 0 for value in (voxel.x, voxel.y, voxel.z)):
        return fail("Voxel size values must all be finite and greater than zero.")
    if not request.layers:
        return fail("At least one layer is required.")

    for field_name, shape in (
        ("Chunk shape", request.chunk_shape_zyx),
        ("Shard shape", request.shard_shape_zyx),
    ):
        if shape is not None and (len(shape) != 3 or any(int(value) <= 0 for value in shape)):
            return fail(f"{field_name} values must all be greater than zero.")
    compressor = (request.compressor or "zstd").strip().lower()
    if compressor not in {"zstd", "none", "raw", "uncompressed"}:
        return fail(f"Unsupported compressor {compressor!r}.")
    if request.compressor_level is not None and not 0 <= request.compressor_level <= 9:
        return fail("Compressor level must be between 0 and 9.")
    if request.verify_samples is not None and not 0 <= request.verify_samples <= 1000:
        return fail("Verification samples must be between 0 and 1000.")

    raw_output_dir = library_root.resolve() / slug
    if raw_output_dir.is_symlink():
        return fail(f"{raw_output_dir} is a symbolic link; a conversion does not replace it.")
    output_dir = _output_dir(library_root, slug)
    try:
        output_dir.relative_to(library_root.resolve())
    except ValueError:
        return fail("Save name resolves outside the Neuroglancer library root.")

    resolved_layers: list[ResolvedLayer] = []
    seen_names: set[str] = set()
    for idx, layer in enumerate(request.layers):
        name = layer.name.strip()
        if not is_safe_slug(name):
            return fail(f"Layer #{idx + 1} has an unsafe name.")
        if name in RESERVED_LAYER_IDS:
            return fail(f"Layer #{idx + 1} cannot be named {name!r}: the name is reserved.")
        if name in seen_names:
            return fail(f"Duplicate layer name: {name!r}.")
        seen_names.add(name)
        if layer.kind not in LAYER_KINDS:
            return fail(f"Layer {name!r} has invalid kind {layer.kind!r}.")
        problem = _offset_problem(name, idx, layer.offset_xyz)
        if problem:
            return fail(problem)
        color, problem = _color_problem(name, layer.kind, layer.color)
        if problem:
            return fail(problem)
        try:
            source_dir = require_path(layer.source_dir, allowed_roots, "dir", f"Layer {name!r} source")
        except PathRejected as exc:
            return fail(str(exc.detail))
        resolved_layers.append((name, layer.kind, source_dir, _offset_zyx(layer.offset_xyz), color))

    boxes: list[BoxValidation] = []
    for idx, box in enumerate(request.boxes):
        problem = _box_problem(box, idx, seen_names)
        if problem:
            return fail(problem)
        seen_names.add(box.name.strip())
        boxes.append(BoxValidation(box.name.strip(), _offset_zyx(box.offset_xyz), _offset_zyx(box.size_xyz)))

    # Overwriting deletes the dataset folder: it must not be, hold or lie inside a source folder, and
    # what is already there must be a dataset of an earlier conversion.
    sources = [source_dir for _name, _kind, source_dir, _offset, _color in resolved_layers]
    problem = outputs_overlap_problem([output_dir], sources) or replace_dataset_problem(output_dir)
    if problem:
        return fail(problem)
    return resolved_layers, boxes, None


def _file_signature(path: Path) -> tuple[int, int]:
    stat = path.stat()
    return (int(stat.st_mtime_ns), int(stat.st_size))


def _metadata_error(
    layer_name: str,
    path: Path,
    expected_shape: tuple[int, int],
    expected_dtype: np.dtype,
) -> str | None:
    try:
        current_shape, current_dtype = read_tiff_metadata(path)
    except Exception as exc:
        return f"Layer {layer_name!r}: failed to read TIFF metadata for {path.name!r}: {exc}"
    if current_shape != expected_shape:
        return (
            f"Layer {layer_name!r}: inconsistent TIFF shape, expected {expected_shape}, "
            f"got {current_shape} for {path.name!r}."
        )
    if np.dtype(current_dtype) != expected_dtype:
        return (
            f"Layer {layer_name!r}: inconsistent TIFF dtype, expected {expected_dtype.name}, "
            f"got {np.dtype(current_dtype).name} for {path.name!r}."
        )
    return None


def _result_from_layers(
    request: ConversionInput,
    library_root: Path,
    layers: list[LayerValidation],
    boxes: list[BoxValidation],
) -> ValidationResult:
    slug = request.output_slug.strip()
    output_dir = _output_dir(library_root, slug)
    conflicts = [{"outputDir": str(output_dir), "slug": slug}] if output_dir.exists() else []
    return ValidationResult(
        valid=True,
        reasons=[],
        conflicts=conflicts,
        output_dir=output_dir,
        shape_zyx=layers[0].shape_zyx,
        layers=layers,
        boxes=boxes,
    )


def validate_conversion_input(
    request: ConversionInput,
    *,
    library_root: Path,
    allowed_roots: Sequence[Path],
) -> ValidationResult:
    slug = request.output_slug.strip()
    resolved_layers, boxes, invalid = _validate_cheap_fields(
        request,
        library_root=library_root,
        allowed_roots=allowed_roots,
    )
    if invalid is not None:
        return invalid

    first_metadata: list[
        tuple[str, str, Path, list[Path], tuple[int, int], np.dtype, tuple[int, int, int], str | None]
    ] = []
    for name, kind, source_dir, offset_zyx, color in resolved_layers:
        try:
            tiff_paths = list_top_level_tiffs_natural(source_dir, allowed_roots=allowed_roots)
        except PermissionError:
            return _invalid_result(library_root, slug, f"Layer {name!r}: permission denied while scanning directory.")
        except OSError as exc:
            return _invalid_result(library_root, slug, f"Layer {name!r}: failed to scan directory: {exc}.")
        if not tiff_paths:
            return _invalid_result(
                library_root,
                slug,
                f"Layer {name!r}: directory contains no top-level .tif/.tiff files.",
            )
        try:
            shape2d, dtype = read_tiff_metadata(tiff_paths[0])
        except Exception as exc:
            return _invalid_result(library_root, slug, f"Layer {name!r}: failed to read first TIFF: {exc}")
        dtype = np.dtype(dtype)
        dtype_name = np.dtype(dtype).name
        if dtype == np.dtype("bool"):
            return _invalid_result(
                library_root,
                slug,
                f"Layer {name!r}: bool TIFF data is not supported by Neuroglancer Zarr; use uint8 masks.",
            )
        if dtype_name not in SUPPORTED_DTYPES:
            supported = ", ".join(SUPPORTED_DTYPES)
            return _invalid_result(
                library_root,
                slug,
                f"Layer {name!r}: dtype {dtype_name!r} is not supported. Supported dtypes: {supported}.",
            )
        if kind == "segmentation" and dtype.kind not in {"u", "i"}:
            return _invalid_result(
                library_root,
                slug,
                f"Layer {name!r}: segmentation layers must use an integer dtype, got {dtype_name!r}.",
            )
        first_metadata.append((name, kind, source_dir, tiff_paths, shape2d, dtype, offset_zyx, color))

    layer_extents = [
        (name, (len(paths), *shape2d), offset)
        for name, _kind, _dir, paths, shape2d, _dtype, offset, _ in first_metadata
    ]
    problem = _extent_problem(layer_extents) or _boxes_extent_problem(layer_extents[0][1], boxes)
    if problem:
        return _invalid_result(library_root, slug, problem)

    executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="neuroglancer-validate")
    futures: set[Future[str | None]] = set()
    # Interleaved across layers, slice by slice; each layer has its own slice count.
    metadata_tasks = (
        (name, paths[path_index], shape2d, dtype)
        for path_index in range(1, max(len(item[3]) for item in first_metadata))
        for name, _kind, _source_dir, paths, shape2d, dtype, _offset, _color in first_metadata
        if path_index < len(paths)
    )
    shutdown_early = False
    try:
        for task in metadata_tasks:
            futures.add(executor.submit(_metadata_error, *task))
            if len(futures) == 2:
                break
        while futures:
            done, pending = wait(futures, return_when=FIRST_COMPLETED)
            for future in done:
                error = future.result()
                if error is not None:
                    for pending_future in pending:
                        pending_future.cancel()
                    executor.shutdown(wait=False, cancel_futures=True)
                    shutdown_early = True
                    return _invalid_result(library_root, slug, error)
            futures = pending
            for _completed in done:
                try:
                    task = next(metadata_tasks)
                except StopIteration:
                    break
                futures.add(executor.submit(_metadata_error, *task))
    finally:
        if not shutdown_early:
            executor.shutdown(wait=True)

    validated_layers: list[LayerValidation] = []
    for name, kind, source_dir, paths, shape2d, dtype, offset_zyx, color in first_metadata:
        try:
            signatures = tuple(_file_signature(path) for path in paths)
        except OSError as exc:
            return _invalid_result(library_root, slug, f"Layer {name!r}: failed to stat source TIFFs: {exc}")
        validated_layers.append(
            LayerValidation(
                name=name,
                kind=kind,
                source_dir=source_dir,
                tiff_paths=paths,
                dtype=dtype,
                shape_zyx=(len(paths), int(shape2d[0]), int(shape2d[1])),
                file_signatures=signatures,
                offset_zyx=offset_zyx,
                color=color,
            )
        )
    return _result_from_layers(request, library_root, validated_layers, boxes)


def rebind_cached_validation(
    request: ConversionInput,
    cached: ValidationResult,
    *,
    library_root: Path,
    allowed_roots: Sequence[Path],
) -> ValidationResult | None:
    """Reuse TIFF inspection only when every selected source file is demonstrably unchanged."""
    resolved_layers, boxes, invalid = _validate_cheap_fields(
        request,
        library_root=library_root,
        allowed_roots=allowed_roots,
    )
    if invalid is not None:
        return invalid
    cached_by_source = {layer.source_dir: layer for layer in cached.layers}
    rebound: list[LayerValidation] = []
    for name, kind, source_dir, offset_zyx, color in resolved_layers:
        source = cached_by_source.get(source_dir)
        if source is None:
            return None
        try:
            current_paths = list_top_level_tiffs_natural(source_dir, allowed_roots=allowed_roots)
            if current_paths != source.tiff_paths:
                return None
            if tuple(_file_signature(path) for path in current_paths) != source.file_signatures:
                return None
        except OSError:
            return None
        if kind == "segmentation" and source.dtype.kind not in {"u", "i"}:
            return _invalid_result(
                library_root,
                request.output_slug.strip(),
                f"Layer {name!r}: segmentation layers must use an integer dtype, got {source.dtype.name!r}.",
            )
        rebound.append(
            LayerValidation(
                name=name,
                kind=kind,
                source_dir=source.source_dir,
                tiff_paths=source.tiff_paths,
                dtype=source.dtype,
                shape_zyx=source.shape_zyx,
                file_signatures=source.file_signatures,
                offset_zyx=offset_zyx,
                color=color,
            )
        )
    problem = _extent_problem([(layer.name, layer.shape_zyx, layer.offset_zyx) for layer in rebound])
    problem = problem or _boxes_extent_problem(rebound[0].shape_zyx, boxes)
    if problem:
        return _invalid_result(library_root, request.output_slug.strip(), problem)
    return _result_from_layers(request, library_root, rebound, boxes)


def validation_to_json(result: ValidationResult) -> dict:
    return {
        "valid": result.valid,
        "reasons": result.reasons,
        "conflicts": result.conflicts,
        "outputDir": str(result.output_dir),
        "xyzShape": [result.shape_zyx[2], result.shape_zyx[1], result.shape_zyx[0]] if result.shape_zyx else None,
        "layers": [
            {
                "name": layer.name,
                "kind": layer.kind,
                "sourceDir": str(layer.source_dir),
                "tifCount": len(layer.tiff_paths),
                "dtype": layer.dtype.name,
                "xyzShape": [layer.shape_zyx[2], layer.shape_zyx[1], layer.shape_zyx[0]],
                "xyzOffset": [layer.offset_zyx[2], layer.offset_zyx[1], layer.offset_zyx[0]],
                "color": layer.color,
            }
            for layer in result.layers
        ],
        "boxes": [
            {
                "name": box.name,
                "xyzOffset": [box.offset_zyx[2], box.offset_zyx[1], box.offset_zyx[0]],
                "xyzShape": [box.shape_zyx[2], box.shape_zyx[1], box.shape_zyx[0]],
            }
            for box in result.boxes
        ],
    }
