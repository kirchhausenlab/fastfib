"""TIFF-volume sampling, parallel execution, and exports for 3D transitions."""

from __future__ import annotations

from collections.abc import Mapping
from concurrent.futures import as_completed, ProcessPoolExecutor, ThreadPoolExecutor
import csv
from dataclasses import asdict, dataclass
import json
import math
from numbers import Integral
import os
from pathlib import Path
import re
from time import perf_counter
from typing import Sequence

import numpy as np
from numpy.typing import NDArray
import tifffile

from edge_transition_3d import (
    CropLayout,
    EdgeTransition3DParameters,
    EdgeTransition3DResult,
    FixedGeometry3DResult,
    UndefinedGradientDirectionError,
    analyze_edge_transitions_3d,
    analyze_edge_transitions_at_fixed_geometry_3d,
    combine_edge_transition_results_3d,
    fixed_geometry_valid_result_3d,
    select_result_rows_3d,
)


SECONDARY_LABEL_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")


@dataclass(frozen=True)
class CropSpec:
    """One deterministic outer-crop location in global volume coordinates."""

    crop_index: int
    x_start: int
    y_start: int
    z_start: int


@dataclass(frozen=True)
class CropAnalysisRecord:
    crop_index: int
    x_start: int
    y_start: int
    z_start: int
    initial_edge_count: int
    selected_edge_count: int
    analyzed_count: int
    primary_valid_candidate_count: int
    common_valid_count: int
    common_excluded_count: int
    gradient_threshold_absolute: float | None
    mean_transition_voxels: float | None
    std_transition_voxels: float | None
    mean_transition_nm: float | None
    std_transition_nm: float | None
    primary_read_seconds: float
    analysis_seconds: float

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class CropAttemptRecord:
    """Audit row for one deterministic crop proposal."""

    proposal_index: int
    x_start: int
    y_start: int
    z_start: int
    status: str
    accepted_crop_index: int | None
    undefined_direction_count: int
    replacement_for_proposal_index: int | None
    final_accepted_proposal_index: int | None
    primary_read_seconds: float
    analysis_seconds: float

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class SecondaryCropAnalysisRecord:
    dataset_label: str
    crop_index: int
    x_start: int
    y_start: int
    z_start: int
    reference_count: int
    individual_valid_count: int
    individual_failed_count: int
    common_valid_count: int
    common_excluded_count: int
    minimum_criterion_failure_count: int
    maximum_criterion_failure_count: int
    crossing_or_low_limit_failure_count: int
    high_limit_failure_count: int
    nan_failure_count: int
    mean_transition_voxels: float | None
    std_transition_voxels: float | None
    mean_transition_nm: float | None
    std_transition_nm: float | None
    read_seconds: float
    measurement_seconds: float

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class SecondaryVolumeAnalysisRecord:
    dataset_label: str
    input_folder: str
    output_folder: str
    crop_count: int
    reference_count: int
    individual_valid_count: int
    individual_failed_count: int
    common_valid_count: int
    common_excluded_count: int
    common_retention_fraction: float | None
    mean_transition_voxels: float | None
    std_transition_voxels: float | None
    min_transition_voxels: float | None
    max_transition_voxels: float | None
    mean_transition_nm: float | None
    std_transition_nm: float | None
    min_transition_nm: float | None
    max_transition_nm: float | None

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class VolumeAnalysisRecord:
    input_folder: str
    output_folder: str
    volume_shape_zyx: tuple[int, int, int]
    sampling_roi_xyzwhd: tuple[int, int, int, int, int, int]
    crop_size: int
    core_size: int
    crop_count: int
    crop_attempt_count: int
    rejected_crop_count: int
    max_crop_attempts: int
    random_seed: int
    worker_count: int
    primary_valid_candidate_count: int
    common_valid_count: int
    common_excluded_count: int
    common_retention_fraction: float | None
    mean_transition_voxels: float | None
    std_transition_voxels: float | None
    min_transition_voxels: float | None
    max_transition_voxels: float | None
    mean_transition_nm: float | None
    std_transition_nm: float | None
    min_transition_nm: float | None
    max_transition_nm: float | None
    timings_seconds: dict[str, float]
    secondary_results: dict[str, SecondaryVolumeAnalysisRecord]

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class _PlaneMetadata:
    shape_yx: tuple[int, int]
    dtype: str
    dtype_string: str
    memmap_offset: int | None


@dataclass(frozen=True)
class _Dataset:
    label: str
    input_folder: str
    paths: tuple[str, ...]
    shape_yx: tuple[int, int]
    dtype_strings: tuple[str, ...]
    memmap_offsets: tuple[int | None, ...]


@dataclass(frozen=True)
class _WorkerConfig:
    primary: _Dataset
    secondaries: tuple[_Dataset, ...]
    parameters: EdgeTransition3DParameters
    layout: CropLayout


@dataclass(frozen=True)
class _SecondaryCropResult:
    dataset_label: str
    result: EdgeTransition3DResult
    individual_valid_mask: NDArray[np.bool_]
    error_flags: NDArray[np.uint8]
    read_seconds: float
    measurement_seconds: float


@dataclass(frozen=True)
class _AnalyzedCrop:
    spec: CropSpec
    primary_result: EdgeTransition3DResult
    candidate_x: NDArray[np.int64]
    candidate_y: NDArray[np.int64]
    candidate_z: NDArray[np.int64]
    candidate_normal_x: NDArray[np.float64]
    candidate_normal_y: NDArray[np.float64]
    candidate_normal_z: NDArray[np.float64]
    common_valid_mask: NDArray[np.bool_]
    secondary_results: tuple[_SecondaryCropResult, ...]
    primary_read_seconds: float
    analysis_seconds: float


@dataclass(frozen=True)
class _RejectedCrop:
    spec: CropSpec
    undefined_direction_count: int
    primary_read_seconds: float
    analysis_seconds: float


_CropJobResult = _AnalyzedCrop | _RejectedCrop


_WORKER_CONFIG: _WorkerConfig | None = None


def discover_tiff_files(input_folder: str | Path) -> list[Path]:
    """Return lexically sorted .tif/.tiff files directly inside a folder."""

    folder = Path(input_folder).expanduser().resolve()
    if not folder.is_dir():
        raise NotADirectoryError(f"TIFF input folder does not exist: {folder}")
    return sorted(
        path.resolve() for path in folder.iterdir() if path.is_file() and path.suffix.lower() in {".tif", ".tiff"}
    )


def _inspect_plane(path: str) -> tuple[str, _PlaneMetadata]:
    source = Path(path)
    try:
        with tifffile.TiffFile(source) as tiff:
            if len(tiff.series) != 1:
                raise ValueError(f"expected one TIFF series, found {len(tiff.series)}")
            series = tiff.series[0]
            if len(series.pages) != 1:
                raise ValueError(f"expected one 2D page, found {len(series.pages)} pages")
            page = series.pages[0]
            raw_shape = tuple(int(value) for value in page.shape)
            shape = tuple(value for value in raw_shape if value != 1)
            if len(shape) != 2:
                raise ValueError(f"expected scalar 2D data, found shape {raw_shape}")
            if page.samplesperpixel != 1:
                raise ValueError(f"expected scalar data, found {page.samplesperpixel} samples/pixel")
            metadata = _PlaneMetadata(
                shape_yx=(int(shape[0]), int(shape[1])),
                dtype=str(page.dtype),
                # The byte order is the file's, not this computer's: the pixel block is later mapped
                # straight from the file, and tifffile reports the page's dtype in native order.
                dtype_string=page.dtype.newbyteorder(tiff.byteorder).str,
                memmap_offset=(
                    int(page.dataoffsets[0]) if page.is_memmappable and len(page.dataoffsets) == 1 else None
                ),
            )
    except (OSError, ValueError, tifffile.TiffFileError) as error:
        raise ValueError(f"Invalid 2D TIFF plane {source}: {error}") from error
    return str(source), metadata


def _inspect_planes(
    paths: Sequence[str],
    *,
    max_workers: int,
) -> dict[str, _PlaneMetadata]:
    unique_paths = list(dict.fromkeys(paths))
    worker_count = min(32, max(1, max_workers * 4), len(unique_paths))
    if worker_count == 1:
        return dict(_inspect_plane(path) for path in unique_paths)
    with ThreadPoolExecutor(max_workers=worker_count) as executor:
        return dict(executor.map(_inspect_plane, unique_paths))


def _normalize_secondary_folders(
    secondary_folders: Mapping[str, str | Path] | None,
) -> Mapping[str, str | Path]:
    if secondary_folders is None:
        return {}
    if not isinstance(secondary_folders, Mapping):
        raise TypeError("secondary_folders must be a mapping of label to folder")
    return secondary_folders


def _validate_datasets(
    input_folder: str | Path,
    secondary_folders: Mapping[str, str | Path] | None,
    *,
    max_workers: int,
) -> tuple[_Dataset, tuple[_Dataset, ...], tuple[int, int, int]]:
    primary_folder = Path(input_folder).expanduser().resolve()
    primary_paths = discover_tiff_files(primary_folder)
    if not primary_paths:
        raise FileNotFoundError(f"No .tif or .tiff files found in {primary_folder}")
    primary_names = [path.name for path in primary_paths]
    if len(set(primary_names)) != len(primary_names):
        raise ValueError("Primary TIFF filenames must be unique")
    primary_name_set = set(primary_names)

    requested_secondary = _normalize_secondary_folders(secondary_folders)
    secondary_paths_by_label: list[tuple[str, Path, list[Path]]] = []
    all_paths = [str(path) for path in primary_paths]
    for label, raw_folder in requested_secondary.items():
        if not isinstance(label, str) or not SECONDARY_LABEL_PATTERN.fullmatch(label):
            raise ValueError(
                "Secondary labels must begin with an alphanumeric character and "
                "contain only letters, numbers, '.', '_', or '-'"
            )
        folder = Path(raw_folder).expanduser().resolve()
        discovered = discover_tiff_files(folder)
        by_name = {path.name: path for path in discovered}
        names = set(by_name)
        missing = sorted(primary_name_set - names)
        extra = sorted(names - primary_name_set)
        if missing or extra:
            details: list[str] = []
            if missing:
                details.append(f"missing {len(missing)} ({', '.join(missing[:5])})")
            if extra:
                details.append(f"extra {len(extra)} ({', '.join(extra[:5])})")
            raise ValueError(f"Secondary dataset {label!r} does not match primary filenames: " + "; ".join(details))
        ordered = [by_name[name] for name in primary_names]
        secondary_paths_by_label.append((label, folder, ordered))
        all_paths.extend(str(path) for path in ordered)

    metadata = _inspect_planes(all_paths, max_workers=max_workers)
    primary_metadata = [metadata[str(path)] for path in primary_paths]
    primary_shapes = {item.shape_yx for item in primary_metadata}
    primary_dtypes = {item.dtype for item in primary_metadata}
    if len(primary_shapes) != 1:
        raise ValueError(f"Primary TIFFs do not have one consistent XY shape: {primary_shapes}")
    if len(primary_dtypes) != 1:
        raise ValueError(f"Primary TIFFs do not have one consistent dtype: {primary_dtypes}")
    shape_yx = next(iter(primary_shapes))
    primary = _Dataset(
        label="primary",
        input_folder=str(primary_folder),
        paths=tuple(str(path) for path in primary_paths),
        shape_yx=shape_yx,
        dtype_strings=tuple(item.dtype_string for item in primary_metadata),
        memmap_offsets=tuple(item.memmap_offset for item in primary_metadata),
    )

    secondaries: list[_Dataset] = []
    for label, folder, paths in secondary_paths_by_label:
        dataset_metadata = [metadata[str(path)] for path in paths]
        shapes = {item.shape_yx for item in dataset_metadata}
        dtypes = {item.dtype for item in dataset_metadata}
        if shapes != {shape_yx}:
            raise ValueError(f"Secondary dataset {label!r} has XY shapes {shapes}; primary shape is {shape_yx}")
        if len(dtypes) != 1:
            raise ValueError(f"Secondary dataset {label!r} does not have one consistent dtype: {dtypes}")
        secondaries.append(
            _Dataset(
                label=label,
                input_folder=str(folder),
                paths=tuple(str(path) for path in paths),
                shape_yx=shape_yx,
                dtype_strings=tuple(item.dtype_string for item in dataset_metadata),
                memmap_offsets=tuple(item.memmap_offset for item in dataset_metadata),
            )
        )

    volume_shape = (len(primary_paths), int(shape_yx[0]), int(shape_yx[1]))
    return primary, tuple(secondaries), volume_shape


def normalize_sampling_roi(
    sampling_roi: Sequence[int] | None,
    volume_shape_zyx: Sequence[int],
) -> tuple[int, int, int, int, int, int]:
    """Validate an ``(x, y, z, width, height, depth)`` sampling box."""

    depth, height, width = (int(value) for value in volume_shape_zyx)
    if sampling_roi is None:
        return (0, 0, 0, width, height, depth)
    if len(sampling_roi) != 6:
        raise ValueError("sampling_roi must be (x, y, z, width, height, depth)")
    values = tuple(int(value) for value in sampling_roi)
    if any(original != converted for original, converted in zip(sampling_roi, values)):
        raise TypeError("sampling_roi values must be integers")
    x, y, z, roi_width, roi_height, roi_depth = values
    if min(x, y, z) < 0:
        raise ValueError("sampling_roi origin must be nonnegative")
    if min(roi_width, roi_height, roi_depth) <= 0:
        raise ValueError("sampling_roi dimensions must be positive")
    if x + roi_width > width or y + roi_height > height or z + roi_depth > depth:
        raise ValueError(f"sampling_roi {values} exceeds volume shape {tuple(volume_shape_zyx)}")
    return values


def generate_random_crop_specs(
    *,
    sampling_roi_xyzwhd: Sequence[int],
    crop_size: int,
    number_of_crops: int,
    random_seed: int,
) -> list[CropSpec]:
    """Generate unique, reproducible crop starts entirely inside the ROI."""

    if isinstance(number_of_crops, bool) or not isinstance(number_of_crops, Integral):
        raise TypeError("number_of_crops must be a positive integer")
    count = int(number_of_crops)
    if count < 1:
        raise ValueError("number_of_crops must be a positive integer")
    x, y, z, width, height, depth = (int(v) for v in sampling_roi_xyzwhd)
    if min(width, height, depth) < crop_size:
        raise ValueError(f"Sampling ROI {tuple(sampling_roi_xyzwhd)} is too small for a {crop_size}^3 crop")
    possible_x = width - crop_size + 1
    possible_y = height - crop_size + 1
    possible_z = depth - crop_size + 1
    possible_count = possible_x * possible_y * possible_z
    if count > possible_count:
        raise ValueError(f"Requested {count} unique crops but only {possible_count} starts fit")

    rng = np.random.default_rng(int(random_seed))
    starts: list[tuple[int, int, int]] = []
    seen: set[tuple[int, int, int]] = set()
    while len(starts) < count:
        start = (
            int(rng.integers(x, x + possible_x)),
            int(rng.integers(y, y + possible_y)),
            int(rng.integers(z, z + possible_z)),
        )
        if start in seen:
            continue
        seen.add(start)
        starts.append(start)
    return [
        CropSpec(
            crop_index=index,
            x_start=start[0],
            y_start=start[1],
            z_start=start[2],
        )
        for index, start in enumerate(starts)
    ]


def _read_plane_region(
    path: str,
    *,
    shape_yx: tuple[int, int],
    dtype_string: str,
    memmap_offset: int | None,
    x_start: int,
    y_start: int,
    size: int,
) -> NDArray[np.float32]:
    if memmap_offset is not None:
        # Metadata validation already parsed this TIFF. Mapping the contiguous
        # pixel block directly avoids parsing 192 TIFF headers for every crop.
        plane = np.memmap(
            path,
            dtype=np.dtype(dtype_string),
            mode="r",
            offset=memmap_offset,
            shape=shape_yx,
        )
    else:
        plane = tifffile.imread(path, key=0, series=0, maxworkers=1)
    array = np.asarray(plane)
    if array.ndim > 2:
        array = np.squeeze(array)
    region = np.asarray(
        array[y_start : y_start + size, x_start : x_start + size],
        dtype=np.float32,
    )
    if region.shape != (size, size):
        raise ValueError(f"Could not read a complete {size}x{size} region from {path}")
    return region


def read_volume_crop(
    dataset: _Dataset,
    spec: CropSpec,
    crop_size: int,
) -> NDArray[np.float32]:
    """Read one float32 ``(z, y, x)`` crop without loading whole TIFF planes."""

    stop = spec.z_start + crop_size
    paths = dataset.paths[spec.z_start : stop]
    dtype_strings = dataset.dtype_strings[spec.z_start : stop]
    offsets = dataset.memmap_offsets[spec.z_start : stop]
    if len(paths) != crop_size:
        raise ValueError("Crop Z range exceeds the validated TIFF volume")
    crop = np.empty((crop_size, crop_size, crop_size), dtype=np.float32)
    for local_z, (path, dtype_string, memmap_offset) in enumerate(zip(paths, dtype_strings, offsets, strict=True)):
        crop[local_z] = _read_plane_region(
            path,
            shape_yx=dataset.shape_yx,
            dtype_string=dtype_string,
            memmap_offset=memmap_offset,
            x_start=spec.x_start,
            y_start=spec.y_start,
            size=crop_size,
        )
    return crop


def _initialize_worker(config: _WorkerConfig) -> None:
    global _WORKER_CONFIG
    _WORKER_CONFIG = config
    for variable in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "BLIS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[variable] = "1"


def _analyze_crop_job(spec: CropSpec) -> _CropJobResult:
    config = _WORKER_CONFIG
    if config is None:  # pragma: no cover - defensive worker guard
        raise RuntimeError("3D crop worker was not initialized")

    read_start = perf_counter()
    primary_volume = read_volume_crop(config.primary, spec, config.layout.crop_size)
    primary_read_seconds = perf_counter() - read_start
    analysis_start = perf_counter()
    try:
        primary_candidates = analyze_edge_transitions_3d(
            primary_volume,
            config.parameters,
            config.layout,
        )
    except UndefinedGradientDirectionError as error:
        analysis_seconds = perf_counter() - analysis_start
        del primary_volume
        return _RejectedCrop(
            spec=spec,
            undefined_direction_count=error.undefined_direction_count,
            primary_read_seconds=primary_read_seconds,
            analysis_seconds=analysis_seconds,
        )
    del primary_volume
    common_mask = np.ones(primary_candidates.valid_count, dtype=np.bool_)

    fixed_results: list[tuple[_Dataset, FixedGeometry3DResult, float, float]] = []
    for dataset in config.secondaries:
        secondary_read_start = perf_counter()
        secondary_volume = read_volume_crop(dataset, spec, config.layout.crop_size)
        read_seconds = perf_counter() - secondary_read_start
        measurement_start = perf_counter()
        fixed_result = analyze_edge_transitions_at_fixed_geometry_3d(
            secondary_volume,
            primary_candidates.x_selected,
            primary_candidates.y_selected,
            primary_candidates.z_selected,
            primary_candidates.normal_x,
            primary_candidates.normal_y,
            primary_candidates.normal_z,
            config.parameters,
        )
        measurement_seconds = perf_counter() - measurement_start
        del secondary_volume
        common_mask &= fixed_result.valid_mask
        fixed_results.append((dataset, fixed_result, read_seconds, measurement_seconds))

    primary_common = select_result_rows_3d(primary_candidates, common_mask)
    secondary_results: list[_SecondaryCropResult] = []
    for dataset, fixed_result, read_seconds, measurement_seconds in fixed_results:
        individual_result = fixed_geometry_valid_result_3d(
            fixed_result,
            primary_candidates,
        )
        common_within_individual = common_mask[fixed_result.valid_mask]
        common_result = select_result_rows_3d(
            individual_result,
            common_within_individual,
        )
        secondary_results.append(
            _SecondaryCropResult(
                dataset_label=dataset.label,
                result=common_result,
                individual_valid_mask=fixed_result.valid_mask,
                error_flags=np.asarray(fixed_result.error_flags, dtype=np.uint8),
                read_seconds=read_seconds,
                measurement_seconds=measurement_seconds,
            )
        )

    analysis_seconds = perf_counter() - analysis_start
    return _AnalyzedCrop(
        spec=spec,
        primary_result=primary_common,
        candidate_x=primary_candidates.x_selected,
        candidate_y=primary_candidates.y_selected,
        candidate_z=primary_candidates.z_selected,
        candidate_normal_x=primary_candidates.normal_x,
        candidate_normal_y=primary_candidates.normal_y,
        candidate_normal_z=primary_candidates.normal_z,
        common_valid_mask=common_mask,
        secondary_results=tuple(secondary_results),
        primary_read_seconds=primary_read_seconds,
        analysis_seconds=analysis_seconds,
    )


def _print_progress(completed: int, total: int, crop: _CropJobResult) -> None:
    interval = max(1, total // 100)
    if total <= 20 or completed in {1, total} or completed % interval == 0:
        location = f"(x={crop.spec.x_start}, y={crop.spec.y_start}, z={crop.spec.z_start})"
        if isinstance(crop, _RejectedCrop):
            print(
                f"[{completed}/{total}] rejected crop proposal "
                f"{crop.spec.crop_index}: {crop.undefined_direction_count} "
                f"undefined direction(s) at {location}"
            )
        else:
            print(
                f"[{completed}/{total}] crop {crop.spec.crop_index}: "
                f"common={crop.primary_result.valid_count}/"
                f"{crop.common_valid_mask.size} primary-valid at {location}"
            )


def _run_crop_jobs(
    specs: Sequence[CropSpec],
    config: _WorkerConfig,
    *,
    worker_count: int,
) -> list[_CropJobResult]:
    if worker_count == 1:
        _initialize_worker(config)
        crops: list[_CropJobResult] = []
        for completed, spec in enumerate(specs, start=1):
            crop = _analyze_crop_job(spec)
            crops.append(crop)
            _print_progress(completed, len(specs), crop)
        return crops

    ordered: dict[int, _CropJobResult] = {}
    executor = ProcessPoolExecutor(
        max_workers=worker_count,
        initializer=_initialize_worker,
        initargs=(config,),
    )
    futures = {}
    try:
        futures = {executor.submit(_analyze_crop_job, spec): spec for spec in specs}
        for completed, future in enumerate(as_completed(futures), start=1):
            spec = futures[future]
            try:
                crop = future.result()
            except Exception as error:
                raise RuntimeError(
                    f"Failed 3D analysis for crop {spec.crop_index} at "
                    f"(x={spec.x_start}, y={spec.y_start}, z={spec.z_start})"
                ) from error
            ordered[crop.spec.crop_index] = crop
            _print_progress(completed, len(specs), crop)
    except BaseException:
        for future in futures:
            future.cancel()
        executor.shutdown(wait=True, cancel_futures=True)
        raise
    else:
        executor.shutdown(wait=True)

    if len(ordered) != len(specs):  # pragma: no cover - defensive executor guard
        raise RuntimeError("Parallel analysis did not return every 3D crop")
    return [ordered[spec.crop_index] for spec in specs]


def _run_crop_jobs_with_replacements(
    *,
    sampling_roi_xyzwhd: Sequence[int],
    target_crop_count: int,
    random_seed: int,
    crop_size: int,
    max_crop_attempts: int,
    config: _WorkerConfig,
    worker_limit: int,
) -> tuple[list[_AnalyzedCrop], list[CropAttemptRecord]]:
    """Analyze deterministic proposals until ``target_crop_count`` are accepted."""

    accepted: list[_AnalyzedCrop] = []
    attempts: list[tuple[_CropJobResult, int | None, bool]] = []
    final_replacement_by_origin: dict[int, int] = {}
    open_replacement_origins: list[int] = []
    attempted_count = 0
    batch_size = target_crop_count

    while len(accepted) < target_crop_count:
        if attempted_count + batch_size > max_crop_attempts:
            raise RuntimeError(
                f"Could not accept {target_crop_count} crops within the configured "
                f"limit of {max_crop_attempts} deterministic proposals; accepted "
                f"{len(accepted)} and rejected {attempted_count - len(accepted)}"
            )
        all_specs = generate_random_crop_specs(
            sampling_roi_xyzwhd=sampling_roi_xyzwhd,
            crop_size=crop_size,
            number_of_crops=attempted_count + batch_size,
            random_seed=random_seed,
        )
        specs = all_specs[attempted_count:]
        if attempted_count == 0:
            origins: list[int | None] = [None] * batch_size
        else:
            if len(open_replacement_origins) != batch_size:
                raise RuntimeError("Crop replacement bookkeeping is inconsistent")
            origins = list(open_replacement_origins)

        results = _run_crop_jobs(
            specs,
            config,
            worker_count=min(worker_limit, len(specs)),
        )
        next_open_origins: list[int] = []
        for result, origin in zip(results, origins, strict=True):
            is_replacement = origin is not None
            if isinstance(result, _RejectedCrop):
                rejection_origin = result.spec.crop_index if origin is None else origin
                next_open_origins.append(rejection_origin)
                attempts.append((result, rejection_origin, is_replacement))
            else:
                accepted.append(result)
                if origin is not None:
                    final_replacement_by_origin[origin] = result.spec.crop_index
                attempts.append((result, origin, is_replacement))

        attempted_count += len(specs)
        open_replacement_origins = next_open_origins
        batch_size = target_crop_count - len(accepted)
        if batch_size:
            print(f"Resampling {batch_size} rejected crop(s) from the continuing seed-{random_seed} proposal sequence.")

    accepted_index_by_proposal = {crop.spec.crop_index: index for index, crop in enumerate(accepted)}
    records: list[CropAttemptRecord] = []
    for result, origin, is_replacement in attempts:
        proposal_index = result.spec.crop_index
        rejected = isinstance(result, _RejectedCrop)
        replacement_origin = origin if is_replacement else None
        if rejected:
            if origin is None:  # pragma: no cover - defensive bookkeeping guard
                raise RuntimeError("Rejected crop is missing its replacement origin")
            final_accepted = final_replacement_by_origin[origin]
            undefined_count = result.undefined_direction_count
            status = "rejected_undefined_gradient_direction"
        else:
            final_accepted = proposal_index if is_replacement else None
            undefined_count = 0
            status = "accepted"
        records.append(
            CropAttemptRecord(
                proposal_index=proposal_index,
                x_start=result.spec.x_start,
                y_start=result.spec.y_start,
                z_start=result.spec.z_start,
                status=status,
                accepted_crop_index=accepted_index_by_proposal.get(proposal_index),
                undefined_direction_count=undefined_count,
                replacement_for_proposal_index=replacement_origin,
                final_accepted_proposal_index=final_accepted,
                primary_read_seconds=result.primary_read_seconds,
                analysis_seconds=result.analysis_seconds,
            )
        )

    print(
        f"Accepted {len(accepted)} crop(s) from {len(records)} deterministic "
        f"proposal(s); rejected {len(records) - len(accepted)}."
    )
    return accepted, records


def _statistic(value: float, count: int) -> float | None:
    numeric = float(value)
    return numeric if count and math.isfinite(numeric) else None


def _result_statistics(
    result: EdgeTransition3DResult,
    voxel_size_nm: float,
) -> dict[str, float | None]:
    values = result.transition_distances_voxels
    count = int(values.size)
    if count == 0:
        return {
            "mean_transition_voxels": None,
            "std_transition_voxels": None,
            "min_transition_voxels": None,
            "max_transition_voxels": None,
            "mean_transition_nm": None,
            "std_transition_nm": None,
            "min_transition_nm": None,
            "max_transition_nm": None,
        }
    mean = float(np.mean(values, dtype=np.float64))
    standard_deviation = float(np.std(values, ddof=1)) if count > 1 else math.nan
    minimum = float(np.min(values))
    maximum = float(np.max(values))
    return {
        "mean_transition_voxels": mean,
        "std_transition_voxels": _statistic(standard_deviation, count),
        "min_transition_voxels": minimum,
        "max_transition_voxels": maximum,
        "mean_transition_nm": mean * voxel_size_nm,
        "std_transition_nm": _statistic(
            standard_deviation * voxel_size_nm,
            count,
        ),
        "min_transition_nm": minimum * voxel_size_nm,
        "max_transition_nm": maximum * voxel_size_nm,
    }


def _crop_records(
    crops: Sequence[_AnalyzedCrop],
    parameters: EdgeTransition3DParameters,
) -> list[CropAnalysisRecord]:
    records: list[CropAnalysisRecord] = []
    for crop in crops:
        stats = _result_statistics(crop.primary_result, parameters.voxel_size_nm)
        records.append(
            CropAnalysisRecord(
                crop_index=crop.spec.crop_index,
                x_start=crop.spec.x_start,
                y_start=crop.spec.y_start,
                z_start=crop.spec.z_start,
                initial_edge_count=crop.primary_result.initial_edge_count,
                selected_edge_count=crop.primary_result.selected_edge_count,
                analyzed_count=crop.primary_result.analyzed_count,
                primary_valid_candidate_count=int(crop.common_valid_mask.size),
                common_valid_count=crop.primary_result.valid_count,
                common_excluded_count=(int(crop.common_valid_mask.size) - crop.primary_result.valid_count),
                gradient_threshold_absolute=_statistic(
                    crop.primary_result.gradient_threshold_absolute,
                    1,
                ),
                mean_transition_voxels=stats["mean_transition_voxels"],
                std_transition_voxels=stats["std_transition_voxels"],
                mean_transition_nm=stats["mean_transition_nm"],
                std_transition_nm=stats["std_transition_nm"],
                primary_read_seconds=crop.primary_read_seconds,
                analysis_seconds=crop.analysis_seconds,
            )
        )
    return records


def _secondary_crop_records(
    crops: Sequence[_AnalyzedCrop],
    dataset_index: int,
    parameters: EdgeTransition3DParameters,
) -> list[SecondaryCropAnalysisRecord]:
    records: list[SecondaryCropAnalysisRecord] = []
    for crop in crops:
        secondary = crop.secondary_results[dataset_index]
        flags = secondary.error_flags
        reference_count = int(flags.size)
        individual_valid_count = int(np.count_nonzero(secondary.individual_valid_mask))
        common_count = secondary.result.valid_count
        stats = _result_statistics(secondary.result, parameters.voxel_size_nm)
        records.append(
            SecondaryCropAnalysisRecord(
                dataset_label=secondary.dataset_label,
                crop_index=crop.spec.crop_index,
                x_start=crop.spec.x_start,
                y_start=crop.spec.y_start,
                z_start=crop.spec.z_start,
                reference_count=reference_count,
                individual_valid_count=individual_valid_count,
                individual_failed_count=reference_count - individual_valid_count,
                common_valid_count=common_count,
                common_excluded_count=reference_count - common_count,
                minimum_criterion_failure_count=int(np.count_nonzero(flags & 1)),
                maximum_criterion_failure_count=int(np.count_nonzero(flags & 2)),
                crossing_or_low_limit_failure_count=int(np.count_nonzero(flags & 4)),
                high_limit_failure_count=int(np.count_nonzero(flags & 8)),
                nan_failure_count=int(np.count_nonzero(flags & 16)),
                mean_transition_voxels=stats["mean_transition_voxels"],
                std_transition_voxels=stats["std_transition_voxels"],
                mean_transition_nm=stats["mean_transition_nm"],
                std_transition_nm=stats["std_transition_nm"],
                read_seconds=secondary.read_seconds,
                measurement_seconds=secondary.measurement_seconds,
            )
        )
    return records


def _write_dataclass_csv(path: Path, records: Sequence[object]) -> None:
    if not records:
        raise ValueError("Cannot write an empty record table")
    fieldnames = list(records[0].__dataclass_fields__)  # type: ignore[attr-defined]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for record in records:
            writer.writerow(asdict(record))


def _write_crop_manifest(
    path: Path,
    specs: Sequence[CropSpec],
    layout: CropLayout,
) -> None:
    fieldnames = [
        "crop_index",
        "x_start",
        "y_start",
        "z_start",
        "crop_size",
        "core_x_start",
        "core_y_start",
        "core_z_start",
        "core_size",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for spec in specs:
            writer.writerow(
                {
                    **asdict(spec),
                    "crop_size": layout.crop_size,
                    "core_x_start": spec.x_start + layout.core_start,
                    "core_y_start": spec.y_start + layout.core_start,
                    "core_z_start": spec.z_start + layout.core_start,
                    "core_size": layout.core_size,
                }
            )


def _common_reference_indices(
    crops: Sequence[_AnalyzedCrop],
) -> NDArray[np.int64]:
    chunks: list[NDArray[np.int64]] = []
    offset = 0
    for crop in crops:
        chunks.append(offset + np.flatnonzero(crop.common_valid_mask))
        offset += int(crop.common_valid_mask.size)
    return np.concatenate(chunks)


def _save_selection_audit(
    output_path: Path,
    crops: Sequence[_AnalyzedCrop],
) -> None:
    candidate_counts = np.asarray(
        [crop.common_valid_mask.size for crop in crops],
        dtype=np.int64,
    )
    candidate_count = int(np.sum(candidate_counts))
    crop_indices = np.concatenate(
        [
            np.full(count, crop.spec.crop_index, dtype=np.int64)
            for crop, count in zip(crops, candidate_counts, strict=True)
        ]
    )
    local_indices = np.concatenate([np.arange(count, dtype=np.int64) for count in candidate_counts])
    x_crop = np.concatenate([crop.candidate_x for crop in crops])
    y_crop = np.concatenate([crop.candidate_y for crop in crops])
    z_crop = np.concatenate([crop.candidate_z for crop in crops])
    x_global = np.concatenate([crop.candidate_x + crop.spec.x_start for crop in crops])
    y_global = np.concatenate([crop.candidate_y + crop.spec.y_start for crop in crops])
    z_global = np.concatenate([crop.candidate_z + crop.spec.z_start for crop in crops])
    normal_x = np.concatenate([crop.candidate_normal_x for crop in crops])
    normal_y = np.concatenate([crop.candidate_normal_y for crop in crops])
    normal_z = np.concatenate([crop.candidate_normal_z for crop in crops])
    common_mask = np.concatenate([crop.common_valid_mask for crop in crops])

    if crops[0].secondary_results:
        labels = tuple(item.dataset_label for item in crops[0].secondary_results)
        validity_rows: list[NDArray[np.bool_]] = []
        flag_rows: list[NDArray[np.uint8]] = []
        for dataset_index, label in enumerate(labels):
            validity: list[NDArray[np.bool_]] = []
            flags: list[NDArray[np.uint8]] = []
            for crop in crops:
                secondary = crop.secondary_results[dataset_index]
                if secondary.dataset_label != label:
                    raise RuntimeError("Secondary ordering changed between crops")
                validity.append(secondary.individual_valid_mask)
                flags.append(secondary.error_flags)
            validity_rows.append(np.concatenate(validity))
            flag_rows.append(np.concatenate(flags))
        secondary_validity = np.stack(validity_rows, axis=0)
        secondary_flags = np.stack(flag_rows, axis=0)
    else:
        labels = ()
        secondary_validity = np.empty((0, candidate_count), dtype=np.bool_)
        secondary_flags = np.empty((0, candidate_count), dtype=np.uint8)

    np.savez_compressed(
        output_path,
        dataset_labels=np.asarray(labels, dtype=np.str_),
        primary_reference_index=np.arange(candidate_count, dtype=np.int64),
        reference_crop_index=crop_indices,
        reference_index_within_crop=local_indices,
        x_crop=x_crop,
        y_crop=y_crop,
        z_crop=z_crop,
        x_global=x_global,
        y_global=y_global,
        z_global=z_global,
        normal_x=normal_x,
        normal_y=normal_y,
        normal_z=normal_z,
        secondary_individual_valid_mask=secondary_validity,
        secondary_error_flags=secondary_flags,
        common_valid_mask=common_mask,
        common_primary_reference_index=np.flatnonzero(common_mask),
        crop_index=np.asarray([crop.spec.crop_index for crop in crops], dtype=np.int64),
        crop_start_xyz=np.asarray(
            [[crop.spec.x_start, crop.spec.y_start, crop.spec.z_start] for crop in crops],
            dtype=np.int64,
        ),
        crop_primary_valid_candidate_count=candidate_counts,
        crop_common_valid_count=np.asarray(
            [crop.primary_result.valid_count for crop in crops],
            dtype=np.int64,
        ),
    )


def _profile_statistics(
    profiles: NDArray[np.float64],
) -> dict[str, NDArray[np.float64]]:
    profile_length = int(profiles.shape[1])
    if profiles.shape[0] == 0:
        empty = np.full(profile_length, math.nan, dtype=np.float64)
        return {
            name: empty.copy()
            for name in (
                "mean",
                "median",
                "percentile_05",
                "percentile_25",
                "percentile_75",
                "percentile_95",
            )
        }
    percentiles = np.percentile(profiles, [5, 25, 75, 95], axis=0)
    return {
        "mean": np.mean(profiles, axis=0, dtype=np.float64),
        "median": np.median(profiles, axis=0),
        "percentile_05": np.asarray(percentiles[0], dtype=np.float64),
        "percentile_25": np.asarray(percentiles[1], dtype=np.float64),
        "percentile_75": np.asarray(percentiles[2], dtype=np.float64),
        "percentile_95": np.asarray(percentiles[3], dtype=np.float64),
    }


def _save_dataset_arrays(
    output_path: Path,
    *,
    label: str,
    crops: Sequence[_AnalyzedCrop],
    results: Sequence[EdgeTransition3DResult],
    records: Sequence[CropAnalysisRecord | SecondaryCropAnalysisRecord],
    primary_reference_index: NDArray[np.int64],
    parameters: EdgeTransition3DParameters,
) -> EdgeTransition3DResult:
    combined = combine_edge_transition_results_3d(results)
    crop_index = np.concatenate(
        [
            np.full(result.valid_count, crop.spec.crop_index, dtype=np.int64)
            for crop, result in zip(crops, results, strict=True)
        ]
    )
    x_crop = combined.x_selected
    y_crop = combined.y_selected
    z_crop = combined.z_selected
    x_global = np.concatenate([result.x_selected + crop.spec.x_start for crop, result in zip(crops, results)])
    y_global = np.concatenate([result.y_selected + crop.spec.y_start for crop, result in zip(crops, results)])
    z_global = np.concatenate([result.z_selected + crop.spec.z_start for crop, result in zip(crops, results)])
    profiles = _profile_statistics(combined.intensity_profiles)
    distance_axis = combined.distance_axis_voxels()
    if primary_reference_index.shape != (combined.valid_count,):
        raise ValueError("primary_reference_index does not match final rows")

    np.savez_compressed(
        output_path,
        dataset_label=np.asarray(label, dtype=np.str_),
        primary_reference_index=primary_reference_index,
        transition_crop_index=crop_index,
        x_crop=x_crop,
        y_crop=y_crop,
        z_crop=z_crop,
        x_global=x_global,
        y_global=y_global,
        z_global=z_global,
        normal_x=combined.normal_x,
        normal_y=combined.normal_y,
        normal_z=combined.normal_z,
        transition_distances_voxels=combined.transition_distances_voxels,
        transition_distances_nm=(combined.transition_distances_voxels * parameters.voxel_size_nm),
        intensity_profiles=combined.intensity_profiles,
        distance_axis_voxels=distance_axis,
        distance_axis_nm=distance_axis * parameters.voxel_size_nm,
        profile_mean=profiles["mean"],
        profile_median=profiles["median"],
        profile_percentile_05=profiles["percentile_05"],
        profile_percentile_25=profiles["percentile_25"],
        profile_percentile_75=profiles["percentile_75"],
        profile_percentile_95=profiles["percentile_95"],
        crop_index=np.asarray([crop.spec.crop_index for crop in crops], dtype=np.int64),
        crop_start_xyz=np.asarray(
            [[crop.spec.x_start, crop.spec.y_start, crop.spec.z_start] for crop in crops],
            dtype=np.int64,
        ),
        crop_reference_count=np.asarray(
            [
                getattr(record, "primary_valid_candidate_count", None)
                if isinstance(record, CropAnalysisRecord)
                else record.reference_count
                for record in records
            ],
            dtype=np.int64,
        ),
        crop_common_valid_count=np.asarray(
            [record.common_valid_count for record in records],
            dtype=np.int64,
        ),
    )
    return combined


def _get_pyplot():
    try:
        import matplotlib

        matplotlib.use("Agg")
        from matplotlib import pyplot as plt
    except ImportError as error:  # pragma: no cover - minimal environment only
        raise ImportError("Plot export requires matplotlib") from error
    return plt


def _save_histogram(
    result: EdgeTransition3DResult,
    parameters: EdgeTransition3DParameters,
    output_path: Path,
) -> None:
    plt = _get_pyplot()
    figure, axis = plt.subplots(figsize=(7.5, 5.0), constrained_layout=True)
    values = result.transition_distances_voxels * parameters.voxel_size_nm
    if values.size:
        axis.hist(values, bins="auto", color="#3569a8", edgecolor="white")
    else:
        axis.text(0.5, 0.5, "No common-valid transitions", ha="center", va="center")
    axis.set_title(f"3D edge-transition widths (n={values.size:,})")
    axis.set_xlabel("Transition width (nm)")
    axis.set_ylabel("Count")
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def _save_profiles(
    result: EdgeTransition3DResult,
    parameters: EdgeTransition3DParameters,
    output_path: Path,
) -> None:
    plt = _get_pyplot()
    figure, axis = plt.subplots(figsize=(7.5, 5.0), constrained_layout=True)
    profile_stats = _profile_statistics(result.intensity_profiles)
    axis_nm = result.distance_axis_voxels() * parameters.voxel_size_nm
    if result.valid_count:
        axis.fill_between(
            axis_nm,
            profile_stats["percentile_05"],
            profile_stats["percentile_95"],
            alpha=0.18,
            color="#3569a8",
            label="5th–95th percentile",
        )
        axis.fill_between(
            axis_nm,
            profile_stats["percentile_25"],
            profile_stats["percentile_75"],
            alpha=0.28,
            color="#3569a8",
            label="25th–75th percentile",
        )
        axis.plot(axis_nm, profile_stats["mean"], label="Mean", color="#b33a3a")
        axis.plot(
            axis_nm,
            profile_stats["median"],
            label="Median",
            color="#1c6b3c",
        )
        axis.legend()
    else:
        axis.text(0.5, 0.5, "No common-valid profiles", ha="center", va="center")
    axis.set_title("Common-valid 3D transition profiles")
    axis.set_xlabel("Distance along 3D normal (nm)")
    axis.set_ylabel("Raw intensity")
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def _secondary_record(
    *,
    dataset: _Dataset,
    output_path: Path,
    records: Sequence[SecondaryCropAnalysisRecord],
    combined: EdgeTransition3DResult,
    parameters: EdgeTransition3DParameters,
) -> SecondaryVolumeAnalysisRecord:
    reference_count = sum(record.reference_count for record in records)
    individual_valid_count = sum(record.individual_valid_count for record in records)
    stats = _result_statistics(combined, parameters.voxel_size_nm)
    return SecondaryVolumeAnalysisRecord(
        dataset_label=dataset.label,
        input_folder=dataset.input_folder,
        output_folder=str(output_path),
        crop_count=len(records),
        reference_count=reference_count,
        individual_valid_count=individual_valid_count,
        individual_failed_count=reference_count - individual_valid_count,
        common_valid_count=combined.valid_count,
        common_excluded_count=reference_count - combined.valid_count,
        common_retention_fraction=(float(combined.valid_count / reference_count) if reference_count else None),
        mean_transition_voxels=stats["mean_transition_voxels"],
        std_transition_voxels=stats["std_transition_voxels"],
        min_transition_voxels=stats["min_transition_voxels"],
        max_transition_voxels=stats["max_transition_voxels"],
        mean_transition_nm=stats["mean_transition_nm"],
        std_transition_nm=stats["std_transition_nm"],
        min_transition_nm=stats["min_transition_nm"],
        max_transition_nm=stats["max_transition_nm"],
    )


def _write_json(path: Path, payload: Mapping[str, object]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")


def _export_secondary(
    *,
    dataset: _Dataset,
    dataset_index: int,
    crops: Sequence[_AnalyzedCrop],
    common_reference_index: NDArray[np.int64],
    output_root: Path,
    parameters: EdgeTransition3DParameters,
    volume_shape: tuple[int, int, int],
    sampling_roi: tuple[int, int, int, int, int, int],
    layout: CropLayout,
) -> SecondaryVolumeAnalysisRecord:
    output_path = output_root / f"secondary_{dataset.label}"
    output_path.mkdir(parents=True, exist_ok=True)
    results = [crop.secondary_results[dataset_index].result for crop in crops]
    records = _secondary_crop_records(crops, dataset_index, parameters)
    _write_dataclass_csv(output_path / "per_crop_summary.csv", records)
    combined = _save_dataset_arrays(
        output_path / "combined_analysis_arrays.npz",
        label=dataset.label,
        crops=crops,
        results=results,
        records=records,
        primary_reference_index=common_reference_index,
        parameters=parameters,
    )
    _save_histogram(
        combined,
        parameters,
        output_path / "combined_transition_histogram.png",
    )
    _save_profiles(
        combined,
        parameters,
        output_path / "combined_intensity_profiles.png",
    )
    record = _secondary_record(
        dataset=dataset,
        output_path=output_path,
        records=records,
        combined=combined,
        parameters=parameters,
    )
    _write_json(
        output_path / "combined_summary.json",
        {
            "dataset": {
                "label": dataset.label,
                "role": "secondary fixed 3D geometry",
                "input_folder": dataset.input_folder,
                "volume_shape_zyx": list(volume_shape),
                "sampling_roi_xyzwhd": list(sampling_roi),
                "crop_size": layout.crop_size,
                "core_size": layout.core_size,
                "crop_count": len(crops),
            },
            "parameters": parameters.as_dict(),
            "counts": {
                "reference_count": record.reference_count,
                "individual_valid_count": record.individual_valid_count,
                "individual_failed_count": record.individual_failed_count,
                "common_valid_count": record.common_valid_count,
                "common_excluded_count": record.common_excluded_count,
                "common_retention_fraction": record.common_retention_fraction,
            },
            "statistics": _result_statistics(combined, parameters.voxel_size_nm),
            "selection": {
                "edge_detection": "primary volume only",
                "coordinates_and_normals": "reused exactly from primary crop",
                "final_population": "valid in primary and every secondary",
                "audit_file": "../common_edge_selection.npz",
            },
            "outputs": {
                "arrays": "combined_analysis_arrays.npz",
                "crop_qc": "per_crop_summary.csv",
                "histogram": "combined_transition_histogram.png",
                "profiles": "combined_intensity_profiles.png",
            },
        },
    )
    return record


def _write_dataset_summary(path: Path, primary: VolumeAnalysisRecord) -> None:
    fieldnames = [
        "dataset_label",
        "role",
        "input_folder",
        "output_folder",
        "reference_count",
        "individual_valid_count",
        "individual_failed_count",
        "common_valid_count",
        "common_excluded_count",
        "common_retention_fraction",
        "mean_transition_voxels",
        "std_transition_voxels",
        "min_transition_voxels",
        "max_transition_voxels",
        "mean_transition_nm",
        "std_transition_nm",
        "min_transition_nm",
        "max_transition_nm",
    ]
    rows: list[dict[str, object]] = [
        {
            "dataset_label": "primary",
            "role": "3D edge detection reference",
            "input_folder": primary.input_folder,
            "output_folder": primary.output_folder,
            "reference_count": primary.primary_valid_candidate_count,
            "individual_valid_count": primary.primary_valid_candidate_count,
            "individual_failed_count": 0,
            "common_valid_count": primary.common_valid_count,
            "common_excluded_count": primary.common_excluded_count,
            "common_retention_fraction": primary.common_retention_fraction,
            "mean_transition_voxels": primary.mean_transition_voxels,
            "std_transition_voxels": primary.std_transition_voxels,
            "min_transition_voxels": primary.min_transition_voxels,
            "max_transition_voxels": primary.max_transition_voxels,
            "mean_transition_nm": primary.mean_transition_nm,
            "std_transition_nm": primary.std_transition_nm,
            "min_transition_nm": primary.min_transition_nm,
            "max_transition_nm": primary.max_transition_nm,
        }
    ]
    for secondary in primary.secondary_results.values():
        rows.append(
            {
                "dataset_label": secondary.dataset_label,
                "role": "secondary fixed 3D geometry",
                "input_folder": secondary.input_folder,
                "output_folder": secondary.output_folder,
                "reference_count": secondary.reference_count,
                "individual_valid_count": secondary.individual_valid_count,
                "individual_failed_count": secondary.individual_failed_count,
                "common_valid_count": secondary.common_valid_count,
                "common_excluded_count": secondary.common_excluded_count,
                "common_retention_fraction": secondary.common_retention_fraction,
                "mean_transition_voxels": secondary.mean_transition_voxels,
                "std_transition_voxels": secondary.std_transition_voxels,
                "min_transition_voxels": secondary.min_transition_voxels,
                "max_transition_voxels": secondary.max_transition_voxels,
                "mean_transition_nm": secondary.mean_transition_nm,
                "std_transition_nm": secondary.std_transition_nm,
                "min_transition_nm": secondary.min_transition_nm,
                "max_transition_nm": secondary.max_transition_nm,
            }
        )
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def analyze_volume_folders(
    input_folder: str | Path,
    output_folder: str | Path,
    parameters: EdgeTransition3DParameters,
    *,
    secondary_folders: Mapping[str, str | Path] | None = None,
    sampling_roi: Sequence[int] | None,
    number_of_crops: int = 100,
    random_seed: int = 12345,
    max_workers: int = 8,
    crop_size: int = 192,
    core_size: int = 128,
    max_crop_attempts: int | None = None,
) -> VolumeAnalysisRecord:
    """Analyze a fixed count of accepted random 3D crops from TIFF volumes.

    A proposal containing any selected edge with an undefined averaged-gradient
    direction is rejected in full. Sampling then continues deterministically from
    the same seeded sequence until ``number_of_crops`` have been accepted.
    """

    pipeline_start = perf_counter()
    timings: dict[str, float] = {}
    parameters.validate()
    for name, value in (("crop_size", crop_size), ("core_size", core_size)):
        if isinstance(value, bool) or not isinstance(value, Integral):
            raise TypeError(f"{name} must be an integer")
    if isinstance(random_seed, bool) or not isinstance(random_seed, Integral):
        raise TypeError("random_seed must be an integer")
    if isinstance(number_of_crops, bool) or not isinstance(number_of_crops, Integral):
        raise TypeError("number_of_crops must be a positive integer")
    target_crop_count = int(number_of_crops)
    if target_crop_count < 1:
        raise ValueError("number_of_crops must be a positive integer")
    layout = CropLayout(crop_size=int(crop_size), core_size=int(core_size))
    layout.validate(parameters)
    if isinstance(max_workers, bool) or not isinstance(max_workers, Integral):
        raise TypeError("max_workers must be a positive integer")
    worker_limit = int(max_workers)
    if worker_limit < 1:
        raise ValueError("max_workers must be a positive integer")

    stage_start = perf_counter()
    primary, secondaries, volume_shape = _validate_datasets(
        input_folder,
        secondary_folders,
        max_workers=worker_limit,
    )
    sampling_box = normalize_sampling_roi(sampling_roi, volume_shape)
    generate_random_crop_specs(
        sampling_roi_xyzwhd=sampling_box,
        crop_size=layout.crop_size,
        number_of_crops=target_crop_count,
        random_seed=int(random_seed),
    )
    _, _, _, roi_width, roi_height, roi_depth = sampling_box
    possible_crop_count = (
        (roi_width - layout.crop_size + 1) * (roi_height - layout.crop_size + 1) * (roi_depth - layout.crop_size + 1)
    )
    if max_crop_attempts is None:
        configured_max_attempts = max(
            target_crop_count * 10,
            target_crop_count + 100,
        )
    else:
        if isinstance(max_crop_attempts, bool) or not isinstance(max_crop_attempts, Integral):
            raise TypeError("max_crop_attempts must be an integer or None")
        configured_max_attempts = int(max_crop_attempts)
        if configured_max_attempts < target_crop_count:
            raise ValueError("max_crop_attempts cannot be less than number_of_crops")
    crop_attempt_limit = min(configured_max_attempts, possible_crop_count)
    timings["validation_and_crop_selection"] = perf_counter() - stage_start
    worker_count = min(worker_limit, target_crop_count)
    print(f"Validated isotropic volume shape {volume_shape} with {len(secondaries)} secondary dataset(s).")
    print(
        f"Accepting {target_crop_count} random {layout.crop_size}^3 crop(s) from "
        f"the deterministic seed-{int(random_seed)} proposal sequence, accepting "
        f"centers from each {layout.core_size}^3 core, with {worker_count} worker(s)."
    )
    print(
        f"Primary TIFF access: "
        f"{sum(offset is not None for offset in primary.memmap_offsets)}/"
        f"{len(primary.paths)} "
        "planes are directly memory-mappable."
    )

    output_path = Path(output_folder).expanduser().resolve()
    output_path.mkdir(parents=True, exist_ok=True)

    config = _WorkerConfig(
        primary=primary,
        secondaries=secondaries,
        parameters=parameters,
        layout=layout,
    )
    stage_start = perf_counter()
    crops, crop_attempt_records = _run_crop_jobs_with_replacements(
        sampling_roi_xyzwhd=sampling_box,
        target_crop_count=target_crop_count,
        random_seed=int(random_seed),
        crop_size=layout.crop_size,
        max_crop_attempts=crop_attempt_limit,
        config=config,
        worker_limit=worker_limit,
    )
    timings["crop_analysis"] = perf_counter() - stage_start

    stage_start = perf_counter()
    _write_crop_manifest(
        output_path / "crop_manifest.csv",
        [crop.spec for crop in crops],
        layout,
    )
    _write_dataclass_csv(
        output_path / "crop_attempts.csv",
        crop_attempt_records,
    )
    primary_records = _crop_records(crops, parameters)
    _write_dataclass_csv(output_path / "per_crop_summary.csv", primary_records)
    _save_selection_audit(output_path / "common_edge_selection.npz", crops)
    common_reference_index = _common_reference_indices(crops)
    primary_combined = _save_dataset_arrays(
        output_path / "combined_analysis_arrays.npz",
        label="primary",
        crops=crops,
        results=[crop.primary_result for crop in crops],
        records=primary_records,
        primary_reference_index=common_reference_index,
        parameters=parameters,
    )
    _save_histogram(
        primary_combined,
        parameters,
        output_path / "combined_transition_histogram.png",
    )
    _save_profiles(
        primary_combined,
        parameters,
        output_path / "combined_intensity_profiles.png",
    )
    timings["primary_exports"] = perf_counter() - stage_start

    secondary_results: dict[str, SecondaryVolumeAnalysisRecord] = {}
    for dataset_index, dataset in enumerate(secondaries):
        stage_start = perf_counter()
        result = _export_secondary(
            dataset=dataset,
            dataset_index=dataset_index,
            crops=crops,
            common_reference_index=common_reference_index,
            output_root=output_path,
            parameters=parameters,
            volume_shape=volume_shape,
            sampling_roi=sampling_box,
            layout=layout,
        )
        secondary_results[dataset.label] = result
        timings[f"secondary_{dataset.label}_exports"] = perf_counter() - stage_start

    primary_candidate_count = sum(int(crop.common_valid_mask.size) for crop in crops)
    stats = _result_statistics(primary_combined, parameters.voxel_size_nm)
    timings["total_before_summary"] = perf_counter() - pipeline_start
    record = VolumeAnalysisRecord(
        input_folder=primary.input_folder,
        output_folder=str(output_path),
        volume_shape_zyx=volume_shape,
        sampling_roi_xyzwhd=sampling_box,
        crop_size=layout.crop_size,
        core_size=layout.core_size,
        crop_count=len(crops),
        crop_attempt_count=len(crop_attempt_records),
        rejected_crop_count=len(crop_attempt_records) - len(crops),
        max_crop_attempts=crop_attempt_limit,
        random_seed=int(random_seed),
        worker_count=worker_count,
        primary_valid_candidate_count=primary_candidate_count,
        common_valid_count=primary_combined.valid_count,
        common_excluded_count=(primary_candidate_count - primary_combined.valid_count),
        common_retention_fraction=(
            float(primary_combined.valid_count / primary_candidate_count) if primary_candidate_count else None
        ),
        mean_transition_voxels=stats["mean_transition_voxels"],
        std_transition_voxels=stats["std_transition_voxels"],
        min_transition_voxels=stats["min_transition_voxels"],
        max_transition_voxels=stats["max_transition_voxels"],
        mean_transition_nm=stats["mean_transition_nm"],
        std_transition_nm=stats["std_transition_nm"],
        min_transition_nm=stats["min_transition_nm"],
        max_transition_nm=stats["max_transition_nm"],
        timings_seconds=timings,
        secondary_results=secondary_results,
    )
    _write_dataset_summary(output_path / "datasets_summary.csv", record)
    _write_json(
        output_path / "combined_summary.json",
        {
            "method": {
                "name": "sampled isotropic 3D edge-transition analysis",
                "dimensionality": "true 3D gradients and trilinear normal profiles",
                "isotropic_voxels_only": True,
                "crop_thresholding": "one gradient threshold per outer crop",
                "candidate_population": "centers inside each central core only",
                "pooling": "one row per common-valid edge transition",
            },
            "dataset": {
                "input_folder": primary.input_folder,
                "volume_shape_zyx": list(volume_shape),
                "z_order": "lexically sorted TIFF filenames",
                "sampling_roi_xyzwhd": list(sampling_box),
                "crop_size": layout.crop_size,
                "core_size": layout.core_size,
                "halo": layout.halo,
                "crop_count": len(crops),
                "requested_crop_count": target_crop_count,
                "crop_attempt_count": len(crop_attempt_records),
                "rejected_crop_count": len(crop_attempt_records) - len(crops),
                "max_crop_attempts": crop_attempt_limit,
                "random_seed": int(random_seed),
                "sampled_core_voxel_count": len(crops) * layout.core_size**3,
            },
            "parameters": parameters.as_dict(),
            "execution": {
                "worker_count": worker_count,
                "crop_rejection_policy": (
                    "reject a complete crop if any selected primary edge has an "
                    "undefined averaged-gradient direction; continue the unique "
                    "seeded proposal sequence until the requested count is accepted"
                ),
                "primary_memmappable_plane_count": int(sum(offset is not None for offset in primary.memmap_offsets)),
                "primary_plane_count": len(primary.paths),
                "timings_seconds": timings,
            },
            "counts": {
                "primary_valid_candidate_count": record.primary_valid_candidate_count,
                "common_valid_count": record.common_valid_count,
                "common_excluded_count": record.common_excluded_count,
                "common_retention_fraction": record.common_retention_fraction,
            },
            "statistics": stats,
            "secondary_datasets": {label: result.as_dict() for label, result in secondary_results.items()},
            "outputs": {
                "arrays": "combined_analysis_arrays.npz",
                "selection_audit": "common_edge_selection.npz",
                "crop_manifest": "crop_manifest.csv",
                "crop_attempts": "crop_attempts.csv",
                "crop_qc": "per_crop_summary.csv",
                "dataset_summary": "datasets_summary.csv",
                "histogram": "combined_transition_histogram.png",
                "profiles": "combined_intensity_profiles.png",
            },
        },
    )
    print(
        f"Combined {len(crops)} accepted crop(s) from "
        f"{record.crop_attempt_count} proposal(s): {record.common_valid_count} common "
        f"transitions from {record.primary_valid_candidate_count} primary-valid "
        f"candidates -> {output_path}"
    )
    print(f"Timings: crop analysis={timings['crop_analysis']:.3f}s, total={timings['total_before_summary']:.3f}s")
    return record


__all__ = [
    "CropAnalysisRecord",
    "CropAttemptRecord",
    "CropSpec",
    "SecondaryCropAnalysisRecord",
    "SecondaryVolumeAnalysisRecord",
    "VolumeAnalysisRecord",
    "analyze_volume_folders",
    "discover_tiff_files",
    "generate_random_crop_specs",
    "normalize_sampling_roi",
]
