"""Standalone TIFF I/O and pooled exports for edge-transition analysis.

Each primary TIFF page is measured by the Fiji-compatible 2D algorithm.
Optional secondary datasets are measured at the primary coordinates and
directions without running edge detection again. Every final dataset result is
restricted to the intersection of edges valid in all configured datasets, then
those common transitions are pooled for statistics, arrays, and plots.
"""

from __future__ import annotations

import colorsys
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
from typing import Iterable, Sequence

import numpy as np
from numpy.typing import NDArray
import tifffile

from edge_transition import (
    EdgeTransitionParameters,
    EdgeTransitionResult,
    EllipseFit,
    FixedGeometryTransitionResult,
    UPSTREAM_COMMIT,
    UPSTREAM_URL,
    UPSTREAM_VERSION,
    analyze_edge_transitions,
    analyze_edge_transitions_at_fixed_geometry,
    fit_centered_ellipse,
    fixed_geometry_valid_result,
    normalize_roi,
)

DIRECTIONAL_PLOT_MAX_POINTS = 50_000
SECONDARY_LABEL_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")


@dataclass(frozen=True)
class PlaneAnalysisRecord:
    """Lightweight quality-control summary for one analyzed TIFF page."""

    plane_index: int
    input_path: str
    source_filename: str
    page_index: int
    series_index: int
    input_height: int
    input_width: int
    input_dtype: str
    roi_x: int
    roi_y: int
    roi_width: int
    roi_height: int
    initial_edge_count: int
    selected_edge_count: int
    analyzed_count: int
    primary_valid_candidate_count: int
    common_valid_count: int
    common_excluded_count: int
    gradient_threshold_absolute: float | None
    mean_transition_px: float | None
    std_transition_px: float | None
    min_transition_px: float | None
    max_transition_px: float | None
    mean_transition_nm: float | None
    std_transition_nm: float | None
    min_transition_nm: float | None
    max_transition_nm: float | None

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class SecondaryPlaneAnalysisRecord:
    """Quality-control summary for one fixed-geometry secondary plane."""

    dataset_label: str
    plane_index: int
    primary_input_path: str
    secondary_input_path: str
    source_filename: str
    page_index: int
    series_index: int
    input_height: int
    input_width: int
    input_dtype: str
    roi_x: int
    roi_y: int
    roi_width: int
    roi_height: int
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
    mean_transition_px: float | None
    std_transition_px: float | None
    min_transition_px: float | None
    max_transition_px: float | None
    mean_transition_nm: float | None
    std_transition_nm: float | None
    min_transition_nm: float | None
    max_transition_nm: float | None

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class SecondaryAnalysisRecord:
    """Compact return value for one fixed-geometry secondary dataset."""

    dataset_label: str
    input_folder: str
    output_folder: str
    plane_count: int
    available_plane_count: int
    requested_max_planes: int | None
    reference_count: int
    individual_valid_count: int
    individual_failed_count: int
    common_valid_count: int
    common_excluded_count: int
    common_retention_fraction: float | None
    mean_transition_px: float | None
    std_transition_px: float | None
    min_transition_px: float | None
    max_transition_px: float | None
    mean_transition_nm: float | None
    std_transition_nm: float | None
    min_transition_nm: float | None
    max_transition_nm: float | None
    ellipse_semi_major_px: float | None
    ellipse_semi_minor_px: float | None
    ellipse_angle_deg: float | None
    ellipticity: float | None
    worker_count: int
    timings_seconds: dict[str, float]

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class CombinedAnalysisRecord:
    """Compact return value for one pooled analysis run."""

    output_folder: str
    plane_count: int
    available_plane_count: int
    requested_max_planes: int | None
    planes_with_valid_transitions: int
    initial_edge_count: int
    selected_edge_count: int
    analyzed_count: int
    primary_valid_candidate_count: int
    common_valid_count: int
    common_excluded_count: int
    common_retention_fraction: float | None
    mean_transition_px: float | None
    std_transition_px: float | None
    min_transition_px: float | None
    max_transition_px: float | None
    mean_transition_nm: float | None
    std_transition_nm: float | None
    min_transition_nm: float | None
    max_transition_nm: float | None
    ellipse_semi_major_px: float | None
    ellipse_semi_minor_px: float | None
    ellipse_angle_deg: float | None
    ellipticity: float | None
    worker_count: int
    timings_seconds: dict[str, float]
    validated_volume_shape_zyx: tuple[int, int, int]
    secondary_results: dict[str, SecondaryAnalysisRecord]

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class _SecondaryDataset:
    label: str
    input_folder: str
    input_paths: tuple[str, ...]


@dataclass(frozen=True)
class _TiffSelectionMetadata:
    page_count: int
    selected_shapes: tuple[tuple[int, int], ...]


@dataclass(frozen=True)
class _SecondaryPlaneJob:
    dataset_label: str
    plane_index: int
    primary_input_path: str
    secondary_input_path: str
    page_index: int
    series_index: int
    roi: tuple[int, int, int, int] | None
    parameters: EdgeTransitionParameters
    tiff_decoder_workers: int | None
    x_reference: NDArray[np.int64]
    y_reference: NDArray[np.int64]
    cos_x_reference: NDArray[np.float64]
    cos_y_reference: NDArray[np.float64]


@dataclass(frozen=True)
class _PairedPlaneJob:
    plane_index: int
    primary_input_path: str
    secondary_inputs: tuple[tuple[str, str], ...]
    page_index: int
    series_index: int
    roi: tuple[int, int, int, int] | None
    parameters: EdgeTransitionParameters
    tiff_decoder_workers: int | None


@dataclass(frozen=True)
class _CommonSecondaryPlane:
    dataset_label: str
    record: SecondaryPlaneAnalysisRecord
    result: EdgeTransitionResult
    individual_valid_mask: NDArray[np.bool_]
    error_flags: NDArray[np.uint8]


@dataclass(frozen=True)
class _AnalyzedPairedPlane:
    primary_record: PlaneAnalysisRecord
    primary_result: EdgeTransitionResult
    candidate_x: NDArray[np.int64]
    candidate_y: NDArray[np.int64]
    candidate_cos_x: NDArray[np.float64]
    candidate_cos_y: NDArray[np.float64]
    common_valid_mask: NDArray[np.bool_]
    secondary_planes: tuple[_CommonSecondaryPlane, ...]


@dataclass(frozen=True)
class _ProfileStatistics:
    mean: NDArray[np.float64]
    median: NDArray[np.float64]
    percentile_05: NDArray[np.float64]
    percentile_25: NDArray[np.float64]
    percentile_75: NDArray[np.float64]
    percentile_95: NDArray[np.float64]


def discover_tiff_files(input_folder: str | Path) -> list[Path]:
    """Return every .tif/.tiff file directly inside input_folder."""

    folder = Path(input_folder).expanduser().resolve()
    if not folder.is_dir():
        raise NotADirectoryError(f"TIFF input folder does not exist: {folder}")
    return sorted(
        path.resolve() for path in folder.iterdir() if path.is_file() and path.suffix.lower() in {".tif", ".tiff"}
    )


def _normalize_max_planes(max_planes: int | None) -> int | None:
    if max_planes is None:
        return None
    if isinstance(max_planes, bool) or not isinstance(max_planes, Integral):
        raise TypeError("max_planes must be None or a positive integer")
    normalized = int(max_planes)
    if normalized < 1:
        raise ValueError("max_planes must be None or a positive integer")
    return normalized


def _normalize_random_seed(random_seed: int) -> int:
    if isinstance(random_seed, bool) or not isinstance(random_seed, Integral):
        raise TypeError("random_seed must be a nonnegative integer")
    normalized = int(random_seed)
    if normalized < 0:
        raise ValueError("random_seed must be a nonnegative integer")
    return normalized


def _sample_plane_indices(
    available_plane_count: int,
    requested_max_planes: int | None,
    random_seed: int,
) -> NDArray[np.int64]:
    """Select a reproducible uniform subset and restore population order."""

    if requested_max_planes is None or requested_max_planes >= available_plane_count:
        return np.arange(available_plane_count, dtype=np.int64)
    generator = np.random.default_rng(random_seed)
    selected = generator.choice(
        available_plane_count,
        size=requested_max_planes,
        replace=False,
    )
    return np.sort(np.asarray(selected, dtype=np.int64))


def read_tiff_plane(
    path: str | Path,
    *,
    page_index: int = 0,
    series_index: int = 0,
    decoder_workers: int | None = None,
) -> NDArray[np.generic]:
    """Read one 2D grayscale TIFF page, matching Fiji's current-slice input."""

    input_path = Path(path).expanduser().resolve()
    if page_index < 0 or series_index < 0:
        raise ValueError("page_index and series_index must be nonnegative")
    if decoder_workers is not None and decoder_workers < 1:
        raise ValueError("decoder_workers must be None or at least 1")
    try:
        plane = tifffile.imread(
            input_path,
            key=int(page_index),
            series=int(series_index),
            maxworkers=decoder_workers,
        )
    except (IndexError, KeyError) as error:
        raise IndexError(f"Could not read page {page_index} from series {series_index} of {input_path}") from error

    array = np.asarray(plane)
    if array.ndim > 2:
        array = np.squeeze(array)
    if array.ndim != 2:
        raise ValueError(
            "Edge-transition analysis expects one 2D grayscale page; "
            f"{input_path} page {page_index} has shape {array.shape}. "
            "Select a scalar TIFF series/page rather than an RGB image or volume."
        )
    return array


def _inspect_tiff_selection(
    path: str,
    *,
    page_indices: tuple[int, ...],
    series_index: int,
) -> tuple[str, _TiffSelectionMetadata]:
    input_path = Path(path)
    try:
        with tifffile.TiffFile(input_path) as tiff:
            if series_index >= len(tiff.series):
                raise IndexError(f"series {series_index} does not exist (file has {len(tiff.series)} series)")
            series = tiff.series[series_index]
            page_count = len(series.pages)
            selected_shapes: list[tuple[int, int]] = []
            for page_index in page_indices:
                if page_index >= page_count:
                    raise IndexError(
                        f"page {page_index} does not exist in series {series_index} (series has {page_count} pages)"
                    )
                raw_shape = tuple(int(value) for value in series.pages[page_index].shape)
                squeezed_shape = tuple(value for value in raw_shape if value != 1)
                if len(squeezed_shape) != 2:
                    raise ValueError(f"selected page is not scalar 2D data: shape {raw_shape}")
                selected_shapes.append((int(squeezed_shape[0]), int(squeezed_shape[1])))
    except (IndexError, KeyError, ValueError, tifffile.TiffFileError) as error:
        raise ValueError(f"Invalid TIFF selection for {input_path}: {error}") from error
    return (
        str(input_path),
        _TiffSelectionMetadata(
            page_count=page_count,
            selected_shapes=tuple(selected_shapes),
        ),
    )


def _inspect_tiff_selections(
    paths: Sequence[str],
    *,
    page_indices: tuple[int, ...],
    series_index: int,
    worker_count: int,
) -> dict[str, _TiffSelectionMetadata]:
    unique_paths = list(dict.fromkeys(paths))
    metadata_workers = min(max(1, worker_count * 2), 32, len(unique_paths))

    def inspect(path: str) -> tuple[str, _TiffSelectionMetadata]:
        return _inspect_tiff_selection(
            path,
            page_indices=page_indices,
            series_index=series_index,
        )

    if metadata_workers == 1:
        return dict(inspect(path) for path in unique_paths)
    with ThreadPoolExecutor(max_workers=metadata_workers) as executor:
        return dict(executor.map(inspect, unique_paths))


def _format_filename_mismatch(
    *,
    label: str,
    missing: set[str],
    extra: set[str],
) -> str:
    parts = [f"Secondary dataset {label!r} does not match primary filenames."]
    if missing:
        preview = ", ".join(sorted(missing)[:10])
        suffix = " ..." if len(missing) > 10 else ""
        parts.append(f"Missing ({len(missing)}): {preview}{suffix}.")
    if extra:
        preview = ", ".join(sorted(extra)[:10])
        suffix = " ..." if len(extra) > 10 else ""
        parts.append(f"Extra ({len(extra)}): {preview}{suffix}.")
    return " ".join(parts)


def _validate_datasets(
    *,
    primary_sources: Sequence[Path],
    secondary_datasets: Mapping[str, str | Path] | None,
    page_indices: Sequence[int],
    series_index: int,
    roi: Sequence[int] | None,
    worker_count: int,
) -> tuple[list[_SecondaryDataset], tuple[int, int, int]]:
    primary_names = [source.name for source in primary_sources]
    if len(set(primary_names)) != len(primary_names):
        raise ValueError("Primary input filenames must be unique when datasets are paired")
    primary_name_set = set(primary_names)

    if secondary_datasets is None:
        requested_secondary: Mapping[str, str | Path] = {}
    elif isinstance(secondary_datasets, Mapping):
        requested_secondary = secondary_datasets
    else:
        raise TypeError("secondary_datasets must be a mapping of label to folder path")

    validated_secondary: list[_SecondaryDataset] = []
    all_paths = [str(source) for source in primary_sources]
    for label, raw_folder in requested_secondary.items():
        if not isinstance(label, str) or not SECONDARY_LABEL_PATTERN.fullmatch(label):
            raise ValueError(
                "Secondary dataset labels must start with an alphanumeric "
                "character and contain only letters, numbers, '.', '_', or '-'"
            )
        folder = Path(raw_folder).expanduser().resolve()
        secondary_sources = discover_tiff_files(folder)
        secondary_by_name = {source.name: source for source in secondary_sources}
        if len(secondary_by_name) != len(secondary_sources):
            raise ValueError(f"Secondary dataset {label!r} contains duplicate filenames")
        secondary_names = set(secondary_by_name)
        missing = primary_name_set - secondary_names
        extra = secondary_names - primary_name_set
        if missing or extra:
            raise ValueError(
                _format_filename_mismatch(
                    label=label,
                    missing=missing,
                    extra=extra,
                )
            )
        ordered_paths = tuple(str(secondary_by_name[primary_name]) for primary_name in primary_names)
        validated_secondary.append(
            _SecondaryDataset(
                label=label,
                input_folder=str(folder),
                input_paths=ordered_paths,
            )
        )
        all_paths.extend(ordered_paths)

    pages = tuple(int(page) for page in page_indices)
    metadata = _inspect_tiff_selections(
        all_paths,
        page_indices=pages,
        series_index=series_index,
        worker_count=worker_count,
    )
    primary_metadata = [metadata[str(source)] for source in primary_sources]
    primary_shapes = [shape for selection in primary_metadata for shape in selection.selected_shapes]
    if len(set(primary_shapes)) != 1:
        raise ValueError(
            "Primary TIFF planes do not form one consistent 3D shape; selected "
            f"2D shapes are {sorted(set(primary_shapes))}"
        )
    plane_shape = primary_shapes[0]
    normalize_roi(roi, plane_shape)

    for dataset in validated_secondary:
        for source_index, secondary_path in enumerate(dataset.input_paths):
            primary_selection = primary_metadata[source_index]
            secondary_selection = metadata[secondary_path]
            if secondary_selection.page_count != primary_selection.page_count:
                raise ValueError(
                    f"Secondary dataset {dataset.label!r}, file "
                    f"{Path(secondary_path).name!r}, has "
                    f"{secondary_selection.page_count} page(s) in series "
                    f"{series_index}; primary has {primary_selection.page_count}"
                )
            if secondary_selection.selected_shapes != primary_selection.selected_shapes:
                raise ValueError(
                    f"Secondary dataset {dataset.label!r}, file "
                    f"{Path(secondary_path).name!r}, has selected shapes "
                    f"{secondary_selection.selected_shapes}; primary has "
                    f"{primary_selection.selected_shapes}"
                )

    volume_shape = (
        len(primary_sources) * len(pages),
        int(plane_shape[0]),
        int(plane_shape[1]),
    )
    return validated_secondary, volume_shape


def _finite_or_none(value: float) -> float | None:
    numeric = float(value)
    return numeric if math.isfinite(numeric) else None


def _statistic_or_none(
    value: float,
    valid_count: int,
) -> float | None:
    """Avoid presenting the upstream empty-result zero as a measurement."""

    return _finite_or_none(value) if valid_count else None


def _float_or_nan(value: float | None) -> float:
    return math.nan if value is None else float(value)


def _java_stream_mean(values: NDArray[np.float64]) -> float:
    """Match the compensated sequential mean used by Java DoubleStream."""

    compensated_sum = 0.0
    compensation = 0.0
    simple_sum = 0.0
    for raw_value in values:
        value = float(raw_value)
        adjusted = value - compensation
        updated = compensated_sum + adjusted
        compensation = (updated - compensated_sum) - adjusted
        compensated_sum = updated
        simple_sum += value
    final_sum = compensated_sum - compensation
    if math.isnan(final_sum) and math.isinf(simple_sum):
        final_sum = simple_sum
    return final_sum / int(values.size)


def _transition_colors(values: NDArray[np.float64]) -> list[tuple[float, float, float]]:
    if values.size == 0:
        return []
    minimum = float(values.min())
    maximum = float(values.max())
    if maximum == minimum:
        normalized = np.full(values.size, 0.5, dtype=np.float64)
    else:
        normalized = (values - minimum) / (maximum - minimum)
    colors: list[tuple[float, float, float]] = []
    for value in normalized:
        hue = 0.8 - float(value) * 0.8
        if hue < 0.0:
            hue += 1.0
        colors.append(colorsys.hsv_to_rgb(hue, 0.9, 0.9))
    return colors


def _get_pyplot():
    try:
        import matplotlib

        matplotlib.use("Agg")
        from matplotlib import pyplot as plt
    except ImportError as error:  # pragma: no cover - minimal environment only
        raise ImportError(
            "Plot export requires matplotlib. Install requirements.txt from the edge_transition folder."
        ) from error
    return plt


def combine_edge_transition_results(
    results: Sequence[EdgeTransitionResult],
) -> EdgeTransitionResult:
    """Concatenate valid transitions from independently analyzed 2D planes."""

    if not results:
        raise ValueError("At least one plane result is required")

    section_lengths = {
        int(result.intensity_profiles.shape[1]) for result in results if result.intensity_profiles.ndim == 2
    }
    if len(section_lengths) != 1:
        raise ValueError("All plane results must use the same profile length")
    roi_origins = {(result.roi_x, result.roi_y) for result in results}
    if len(roi_origins) != 1:
        raise ValueError("All plane results must use the same ROI origin")

    x_selected = np.concatenate([result.x_selected for result in results])
    y_selected = np.concatenate([result.y_selected for result in results])
    cosine_x = np.concatenate([result.cos_x_selected for result in results])
    cosine_y = np.concatenate([result.cos_y_selected for result in results])
    transitions = np.concatenate([result.transition_distances_px for result in results])
    profiles = np.concatenate([result.intensity_profiles for result in results], axis=0)
    valid_count = int(transitions.size)

    if valid_count == 0:
        mean_transition = 0.0
        std_transition = 0.0
        min_transition = 0.0
        max_transition = 0.0
    else:
        mean_transition = _java_stream_mean(transitions)
        squared_deviation_sum = 0.0
        for value in transitions:
            difference = float(value) - mean_transition
            squared_deviation_sum += difference * difference
        std_transition = math.nan if valid_count == 1 else math.sqrt(squared_deviation_sum / (valid_count - 1))
        min_transition = float(np.min(transitions))
        max_transition = float(np.max(transitions))

    first = results[0]
    return EdgeTransitionResult(
        x_selected=x_selected,
        y_selected=y_selected,
        cos_x_selected=cosine_x,
        cos_y_selected=cosine_y,
        transition_distances_px=transitions,
        intensity_profiles=profiles,
        mean_transition_px=mean_transition,
        std_transition_px=std_transition,
        min_transition_px=min_transition,
        max_transition_px=max_transition,
        initial_edge_count=sum(result.initial_edge_count for result in results),
        selected_edge_count=sum(result.selected_edge_count for result in results),
        analyzed_count=sum(result.analyzed_count for result in results),
        valid_count=valid_count,
        # There is deliberately no single absolute threshold for a pooled run:
        # every plane retains its independently calculated Fiji threshold.
        gradient_threshold_absolute=math.nan,
        roi=first.roi,
        source_shape=first.source_shape,
    )


def _select_result_rows(
    result: EdgeTransitionResult,
    selection_mask: NDArray[np.bool_],
) -> EdgeTransitionResult:
    """Select valid result rows while retaining the plane-level detection counts."""

    mask = np.asarray(selection_mask, dtype=np.bool_)
    if mask.ndim != 1 or mask.size != result.valid_count:
        raise ValueError("Result selection mask does not match the result rows")
    distances = np.asarray(result.transition_distances_px[mask], dtype=np.float64)
    valid_count = int(distances.size)
    if valid_count == 0:
        mean_transition = 0.0
        std_transition = 0.0
        min_transition = 0.0
        max_transition = 0.0
    else:
        mean_transition = _java_stream_mean(distances)
        squared_deviation_sum = 0.0
        for value in distances:
            difference = float(value) - mean_transition
            squared_deviation_sum += difference * difference
        std_transition = math.nan if valid_count == 1 else math.sqrt(squared_deviation_sum / (valid_count - 1))
        min_transition = float(np.min(distances))
        max_transition = float(np.max(distances))

    return EdgeTransitionResult(
        x_selected=result.x_selected[mask],
        y_selected=result.y_selected[mask],
        cos_x_selected=result.cos_x_selected[mask],
        cos_y_selected=result.cos_y_selected[mask],
        transition_distances_px=distances,
        intensity_profiles=result.intensity_profiles[mask],
        mean_transition_px=mean_transition,
        std_transition_px=std_transition,
        min_transition_px=min_transition,
        max_transition_px=max_transition,
        initial_edge_count=result.initial_edge_count,
        selected_edge_count=result.selected_edge_count,
        analyzed_count=result.analyzed_count,
        valid_count=valid_count,
        gradient_threshold_absolute=result.gradient_threshold_absolute,
        roi=result.roi,
        source_shape=result.source_shape,
    )


def _profile_statistics(result: EdgeTransitionResult) -> _ProfileStatistics:
    profile_length = int(result.intensity_profiles.shape[1]) if result.intensity_profiles.ndim == 2 else 0
    if result.valid_count == 0:
        empty = np.full(profile_length, math.nan, dtype=np.float64)
        return _ProfileStatistics(
            mean=empty.copy(),
            median=empty.copy(),
            percentile_05=empty.copy(),
            percentile_25=empty.copy(),
            percentile_75=empty.copy(),
            percentile_95=empty.copy(),
        )

    percentiles = np.percentile(
        result.intensity_profiles,
        [5.0, 25.0, 75.0, 95.0],
        axis=0,
    )
    return _ProfileStatistics(
        mean=np.mean(result.intensity_profiles, axis=0, dtype=np.float64),
        median=np.median(result.intensity_profiles, axis=0),
        percentile_05=np.asarray(percentiles[0], dtype=np.float64),
        percentile_25=np.asarray(percentiles[1], dtype=np.float64),
        percentile_75=np.asarray(percentiles[2], dtype=np.float64),
        percentile_95=np.asarray(percentiles[3], dtype=np.float64),
    )


def _plane_record(
    *,
    plane_index: int,
    source_path: Path,
    page_index: int,
    series_index: int,
    input_shape: Sequence[int],
    input_dtype: str,
    parameters: EdgeTransitionParameters,
    result: EdgeTransitionResult,
    primary_valid_candidate_count: int | None = None,
) -> PlaneAnalysisRecord:
    pixel_size = parameters.pixel_size_nm
    roi_x, roi_y, roi_width, roi_height = result.roi
    return PlaneAnalysisRecord(
        plane_index=plane_index,
        input_path=str(source_path),
        source_filename=source_path.name,
        page_index=page_index,
        series_index=series_index,
        input_height=int(input_shape[0]),
        input_width=int(input_shape[1]),
        input_dtype=input_dtype,
        roi_x=roi_x,
        roi_y=roi_y,
        roi_width=roi_width,
        roi_height=roi_height,
        initial_edge_count=result.initial_edge_count,
        selected_edge_count=result.selected_edge_count,
        analyzed_count=result.analyzed_count,
        primary_valid_candidate_count=(
            result.valid_count if primary_valid_candidate_count is None else primary_valid_candidate_count
        ),
        common_valid_count=result.valid_count,
        common_excluded_count=(
            0 if primary_valid_candidate_count is None else primary_valid_candidate_count - result.valid_count
        ),
        gradient_threshold_absolute=_finite_or_none(result.gradient_threshold_absolute),
        mean_transition_px=_statistic_or_none(
            result.mean_transition_px,
            result.valid_count,
        ),
        std_transition_px=_statistic_or_none(
            result.std_transition_px,
            result.valid_count,
        ),
        min_transition_px=_statistic_or_none(
            result.min_transition_px,
            result.valid_count,
        ),
        max_transition_px=_statistic_or_none(
            result.max_transition_px,
            result.valid_count,
        ),
        mean_transition_nm=_statistic_or_none(
            result.mean_transition_px * pixel_size,
            result.valid_count,
        ),
        std_transition_nm=_statistic_or_none(
            result.std_transition_px * pixel_size,
            result.valid_count,
        ),
        min_transition_nm=_statistic_or_none(
            result.min_transition_px * pixel_size,
            result.valid_count,
        ),
        max_transition_nm=_statistic_or_none(
            result.max_transition_px * pixel_size,
            result.valid_count,
        ),
    )


def _secondary_plane_record(
    *,
    job: _SecondaryPlaneJob,
    input_shape: Sequence[int],
    input_dtype: str,
    fixed_result: FixedGeometryTransitionResult,
    common_result: EdgeTransitionResult,
) -> SecondaryPlaneAnalysisRecord:
    pixel_size = job.parameters.pixel_size_nm
    roi_x, roi_y, roi_width, roi_height = fixed_result.roi
    flags = fixed_result.error_flags
    return SecondaryPlaneAnalysisRecord(
        dataset_label=job.dataset_label,
        plane_index=job.plane_index,
        primary_input_path=job.primary_input_path,
        secondary_input_path=job.secondary_input_path,
        source_filename=Path(job.secondary_input_path).name,
        page_index=job.page_index,
        series_index=job.series_index,
        input_height=int(input_shape[0]),
        input_width=int(input_shape[1]),
        input_dtype=input_dtype,
        roi_x=roi_x,
        roi_y=roi_y,
        roi_width=roi_width,
        roi_height=roi_height,
        reference_count=fixed_result.reference_count,
        individual_valid_count=fixed_result.valid_count,
        individual_failed_count=fixed_result.reference_count - fixed_result.valid_count,
        common_valid_count=common_result.valid_count,
        common_excluded_count=(fixed_result.reference_count - common_result.valid_count),
        minimum_criterion_failure_count=int(np.count_nonzero(flags & 1)),
        maximum_criterion_failure_count=int(np.count_nonzero(flags & 2)),
        crossing_or_low_limit_failure_count=int(np.count_nonzero(flags & 4)),
        high_limit_failure_count=int(np.count_nonzero(flags & 8)),
        nan_failure_count=int(np.count_nonzero(flags & 16)),
        mean_transition_px=_statistic_or_none(
            common_result.mean_transition_px,
            common_result.valid_count,
        ),
        std_transition_px=_statistic_or_none(
            common_result.std_transition_px,
            common_result.valid_count,
        ),
        min_transition_px=_statistic_or_none(
            common_result.min_transition_px,
            common_result.valid_count,
        ),
        max_transition_px=_statistic_or_none(
            common_result.max_transition_px,
            common_result.valid_count,
        ),
        mean_transition_nm=_statistic_or_none(
            common_result.mean_transition_px * pixel_size,
            common_result.valid_count,
        ),
        std_transition_nm=_statistic_or_none(
            common_result.std_transition_px * pixel_size,
            common_result.valid_count,
        ),
        min_transition_nm=_statistic_or_none(
            common_result.min_transition_px * pixel_size,
            common_result.valid_count,
        ),
        max_transition_nm=_statistic_or_none(
            common_result.max_transition_px * pixel_size,
            common_result.valid_count,
        ),
    )


def _initialize_worker_process() -> None:
    """Prevent nested native thread pools from oversubscribing CPU cores."""

    for variable in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "BLIS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[variable] = "1"


def _analyze_paired_plane_job(job: _PairedPlaneJob) -> _AnalyzedPairedPlane:
    primary_path = Path(job.primary_input_path)
    primary_image = read_tiff_plane(
        primary_path,
        page_index=job.page_index,
        series_index=job.series_index,
        decoder_workers=job.tiff_decoder_workers,
    )
    primary_shape = tuple(int(value) for value in primary_image.shape)
    primary_dtype = str(primary_image.dtype)
    primary_candidates = analyze_edge_transitions(
        primary_image,
        job.parameters,
        roi=job.roi,
    )
    del primary_image

    candidate_count = primary_candidates.valid_count
    common_valid_mask = np.ones(candidate_count, dtype=np.bool_)
    measurements: list[
        tuple[
            _SecondaryPlaneJob,
            tuple[int, int],
            str,
            FixedGeometryTransitionResult,
        ]
    ] = []
    for dataset_label, secondary_input_path in job.secondary_inputs:
        secondary_job = _SecondaryPlaneJob(
            dataset_label=dataset_label,
            plane_index=job.plane_index,
            primary_input_path=job.primary_input_path,
            secondary_input_path=secondary_input_path,
            page_index=job.page_index,
            series_index=job.series_index,
            roi=job.roi,
            parameters=job.parameters,
            tiff_decoder_workers=job.tiff_decoder_workers,
            x_reference=primary_candidates.x_selected,
            y_reference=primary_candidates.y_selected,
            cos_x_reference=primary_candidates.cos_x_selected,
            cos_y_reference=primary_candidates.cos_y_selected,
        )
        secondary_image = read_tiff_plane(
            secondary_input_path,
            page_index=job.page_index,
            series_index=job.series_index,
            decoder_workers=job.tiff_decoder_workers,
        )
        secondary_shape = tuple(int(value) for value in secondary_image.shape)
        secondary_dtype = str(secondary_image.dtype)
        fixed_result = analyze_edge_transitions_at_fixed_geometry(
            secondary_image,
            primary_candidates.x_selected,
            primary_candidates.y_selected,
            primary_candidates.cos_x_selected,
            primary_candidates.cos_y_selected,
            parameters=job.parameters,
            roi=job.roi,
        )
        del secondary_image
        common_valid_mask &= fixed_result.valid_mask
        measurements.append(
            (
                secondary_job,
                secondary_shape,
                secondary_dtype,
                fixed_result,
            )
        )

    primary_common = _select_result_rows(primary_candidates, common_valid_mask)
    primary_record = _plane_record(
        plane_index=job.plane_index,
        source_path=primary_path,
        page_index=job.page_index,
        series_index=job.series_index,
        input_shape=primary_shape,
        input_dtype=primary_dtype,
        parameters=job.parameters,
        result=primary_common,
        primary_valid_candidate_count=candidate_count,
    )

    secondary_planes: list[_CommonSecondaryPlane] = []
    for secondary_job, shape, dtype, fixed_result in measurements:
        individual_result = fixed_geometry_valid_result(fixed_result)
        common_within_individual = common_valid_mask[fixed_result.valid_mask]
        common_result = _select_result_rows(
            individual_result,
            common_within_individual,
        )
        record = _secondary_plane_record(
            job=secondary_job,
            input_shape=shape,
            input_dtype=dtype,
            fixed_result=fixed_result,
            common_result=common_result,
        )
        secondary_planes.append(
            _CommonSecondaryPlane(
                dataset_label=secondary_job.dataset_label,
                record=record,
                result=common_result,
                individual_valid_mask=fixed_result.valid_mask,
                error_flags=np.asarray(fixed_result.error_flags, dtype=np.uint8),
            )
        )

    return _AnalyzedPairedPlane(
        primary_record=primary_record,
        primary_result=primary_common,
        candidate_x=primary_candidates.x_selected,
        candidate_y=primary_candidates.y_selected,
        candidate_cos_x=primary_candidates.cos_x_selected,
        candidate_cos_y=primary_candidates.cos_y_selected,
        common_valid_mask=common_valid_mask,
        secondary_planes=tuple(secondary_planes),
    )


def _report_paired_progress(
    *,
    completed_count: int,
    total_count: int,
    plane: _AnalyzedPairedPlane,
) -> None:
    report_interval = max(1, total_count // 100)
    if (
        total_count <= 20
        or completed_count == 1
        or completed_count == total_count
        or completed_count % report_interval == 0
    ):
        record = plane.primary_record
        print(
            f"[{completed_count}/{total_count}] Completed paired plane "
            f"{record.source_filename} (series={record.series_index}, "
            f"page={record.page_index}): common={record.common_valid_count}/"
            f"{record.primary_valid_candidate_count} primary-valid"
        )


def _run_paired_plane_jobs(
    jobs: Sequence[_PairedPlaneJob],
    *,
    worker_count: int,
) -> list[_AnalyzedPairedPlane]:
    if worker_count == 1:
        planes: list[_AnalyzedPairedPlane] = []
        for completed_count, job in enumerate(jobs, start=1):
            plane = _analyze_paired_plane_job(job)
            planes.append(plane)
            _report_paired_progress(
                completed_count=completed_count,
                total_count=len(jobs),
                plane=plane,
            )
        return planes

    ordered_planes: list[_AnalyzedPairedPlane | None] = [None] * len(jobs)
    executor = ProcessPoolExecutor(
        max_workers=worker_count,
        initializer=_initialize_worker_process,
    )
    futures = {}
    try:
        futures = {executor.submit(_analyze_paired_plane_job, job): job for job in jobs}
        for completed_count, future in enumerate(as_completed(futures), start=1):
            job = futures[future]
            try:
                plane = future.result()
            except Exception as error:
                raise RuntimeError(
                    f"Failed paired-plane analysis for {job.primary_input_path} "
                    f"(series={job.series_index}, page={job.page_index})"
                ) from error
            ordered_planes[plane.primary_record.plane_index] = plane
            _report_paired_progress(
                completed_count=completed_count,
                total_count=len(jobs),
                plane=plane,
            )
    except BaseException:
        for future in futures:
            future.cancel()
        executor.shutdown(wait=True, cancel_futures=True)
        raise
    else:
        executor.shutdown(wait=True)

    planes = [plane for plane in ordered_planes if plane is not None]
    if len(planes) != len(jobs):  # pragma: no cover - defensive executor guard
        raise RuntimeError("Parallel paired analysis did not return every TIFF plane")
    return planes


def _write_per_plane_summary(
    output_path: Path,
    records: Sequence[PlaneAnalysisRecord],
) -> None:
    fieldnames = list(PlaneAnalysisRecord.__dataclass_fields__)
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for record in records:
            writer.writerow(record.as_dict())


def _write_secondary_per_plane_summary(
    output_path: Path,
    records: Sequence[SecondaryPlaneAnalysisRecord],
) -> None:
    fieldnames = list(SecondaryPlaneAnalysisRecord.__dataclass_fields__)
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for record in records:
            writer.writerow(record.as_dict())


def _concatenated_plane_indices(
    records: Sequence[PlaneAnalysisRecord],
) -> NDArray[np.int64]:
    return np.concatenate(
        [np.full(record.common_valid_count, record.plane_index, dtype=np.int64) for record in records]
    )


def _save_combined_arrays(
    output_path: Path,
    *,
    records: Sequence[PlaneAnalysisRecord],
    combined: EdgeTransitionResult,
    parameters: EdgeTransitionParameters,
    profiles: _ProfileStatistics,
    primary_reference_index: NDArray[np.int64] | None = None,
) -> None:
    transition_plane_index = _concatenated_plane_indices(records)
    direction_deg = np.degrees(np.arctan2(combined.cos_y_selected, combined.cos_x_selected))
    distance_axis_px = combined.distance_axis_px()
    if primary_reference_index is None:
        reference_index = np.arange(combined.valid_count, dtype=np.int64)
    else:
        reference_index = np.asarray(primary_reference_index, dtype=np.int64)
        if reference_index.shape != (combined.valid_count,):
            raise ValueError("primary_reference_index does not match combined rows")

    np.savez_compressed(
        output_path,
        primary_reference_index=reference_index,
        transition_plane_index=transition_plane_index,
        x_roi=combined.x_selected,
        y_roi=combined.y_selected,
        x_image=combined.x_image,
        y_image=combined.y_image,
        transition_distances_px=combined.transition_distances_px,
        transition_distances_nm=(combined.transition_distances_px * parameters.pixel_size_nm),
        normal_x=combined.cos_x_selected,
        normal_y=combined.cos_y_selected,
        direction_deg=direction_deg,
        distance_axis_px=distance_axis_px,
        distance_axis_nm=distance_axis_px * parameters.pixel_size_nm,
        intensity_profiles=combined.intensity_profiles,
        profile_mean=profiles.mean,
        profile_median=profiles.median,
        profile_percentile_05=profiles.percentile_05,
        profile_percentile_25=profiles.percentile_25,
        profile_percentile_75=profiles.percentile_75,
        profile_percentile_95=profiles.percentile_95,
        plane_index=np.asarray([record.plane_index for record in records], dtype=np.int64),
        plane_input_path=np.asarray([record.input_path for record in records], dtype=np.str_),
        plane_source_filename=np.asarray([record.source_filename for record in records], dtype=np.str_),
        plane_page_index=np.asarray([record.page_index for record in records], dtype=np.int64),
        plane_series_index=np.asarray([record.series_index for record in records], dtype=np.int64),
        plane_shape_yx=np.asarray(
            [[record.input_height, record.input_width] for record in records],
            dtype=np.int64,
        ),
        plane_roi_xywh=np.asarray(
            [
                [
                    record.roi_x,
                    record.roi_y,
                    record.roi_width,
                    record.roi_height,
                ]
                for record in records
            ],
            dtype=np.int64,
        ),
        plane_gradient_threshold_absolute=np.asarray(
            [_float_or_nan(record.gradient_threshold_absolute) for record in records],
            dtype=np.float64,
        ),
        plane_initial_edge_count=np.asarray([record.initial_edge_count for record in records], dtype=np.int64),
        plane_selected_edge_count=np.asarray([record.selected_edge_count for record in records], dtype=np.int64),
        plane_analyzed_count=np.asarray([record.analyzed_count for record in records], dtype=np.int64),
        plane_primary_valid_candidate_count=np.asarray(
            [record.primary_valid_candidate_count for record in records],
            dtype=np.int64,
        ),
        plane_common_valid_count=np.asarray([record.common_valid_count for record in records], dtype=np.int64),
        plane_common_excluded_count=np.asarray([record.common_excluded_count for record in records], dtype=np.int64),
        plane_mean_transition_px=np.asarray(
            [_float_or_nan(record.mean_transition_px) for record in records],
            dtype=np.float64,
        ),
        plane_std_transition_px=np.asarray(
            [_float_or_nan(record.std_transition_px) for record in records],
            dtype=np.float64,
        ),
        plane_min_transition_px=np.asarray(
            [_float_or_nan(record.min_transition_px) for record in records],
            dtype=np.float64,
        ),
        plane_max_transition_px=np.asarray(
            [_float_or_nan(record.max_transition_px) for record in records],
            dtype=np.float64,
        ),
    )


def _save_secondary_combined_arrays(
    output_path: Path,
    *,
    records: Sequence[SecondaryPlaneAnalysisRecord],
    combined: EdgeTransitionResult,
    parameters: EdgeTransitionParameters,
    profiles: _ProfileStatistics,
    primary_reference_index: NDArray[np.int64],
) -> None:
    transition_plane_index = np.concatenate(
        [np.full(record.common_valid_count, record.plane_index, dtype=np.int64) for record in records]
    )
    reference_index = np.asarray(primary_reference_index, dtype=np.int64)
    if reference_index.shape != (combined.valid_count,):
        raise ValueError("primary_reference_index does not match secondary rows")
    direction_deg = np.degrees(np.arctan2(combined.cos_y_selected, combined.cos_x_selected))
    distance_axis_px = combined.distance_axis_px()

    np.savez_compressed(
        output_path,
        dataset_label=np.asarray(records[0].dataset_label, dtype=np.str_),
        primary_reference_index=reference_index,
        transition_plane_index=transition_plane_index,
        x_roi=combined.x_selected,
        y_roi=combined.y_selected,
        x_image=combined.x_image,
        y_image=combined.y_image,
        transition_distances_px=combined.transition_distances_px,
        transition_distances_nm=(combined.transition_distances_px * parameters.pixel_size_nm),
        normal_x=combined.cos_x_selected,
        normal_y=combined.cos_y_selected,
        direction_deg=direction_deg,
        distance_axis_px=distance_axis_px,
        distance_axis_nm=distance_axis_px * parameters.pixel_size_nm,
        intensity_profiles=combined.intensity_profiles,
        profile_mean=profiles.mean,
        profile_median=profiles.median,
        profile_percentile_05=profiles.percentile_05,
        profile_percentile_25=profiles.percentile_25,
        profile_percentile_75=profiles.percentile_75,
        profile_percentile_95=profiles.percentile_95,
        plane_index=np.asarray([record.plane_index for record in records], dtype=np.int64),
        plane_primary_input_path=np.asarray([record.primary_input_path for record in records], dtype=np.str_),
        plane_secondary_input_path=np.asarray([record.secondary_input_path for record in records], dtype=np.str_),
        plane_source_filename=np.asarray([record.source_filename for record in records], dtype=np.str_),
        plane_page_index=np.asarray([record.page_index for record in records], dtype=np.int64),
        plane_series_index=np.asarray([record.series_index for record in records], dtype=np.int64),
        plane_shape_yx=np.asarray(
            [[record.input_height, record.input_width] for record in records],
            dtype=np.int64,
        ),
        plane_roi_xywh=np.asarray(
            [
                [
                    record.roi_x,
                    record.roi_y,
                    record.roi_width,
                    record.roi_height,
                ]
                for record in records
            ],
            dtype=np.int64,
        ),
        plane_reference_count=np.asarray([record.reference_count for record in records], dtype=np.int64),
        plane_individual_valid_count=np.asarray([record.individual_valid_count for record in records], dtype=np.int64),
        plane_individual_failed_count=np.asarray(
            [record.individual_failed_count for record in records], dtype=np.int64
        ),
        plane_common_valid_count=np.asarray([record.common_valid_count for record in records], dtype=np.int64),
        plane_common_excluded_count=np.asarray([record.common_excluded_count for record in records], dtype=np.int64),
        plane_minimum_criterion_failure_count=np.asarray(
            [record.minimum_criterion_failure_count for record in records],
            dtype=np.int64,
        ),
        plane_maximum_criterion_failure_count=np.asarray(
            [record.maximum_criterion_failure_count for record in records],
            dtype=np.int64,
        ),
        plane_crossing_or_low_limit_failure_count=np.asarray(
            [record.crossing_or_low_limit_failure_count for record in records],
            dtype=np.int64,
        ),
        plane_high_limit_failure_count=np.asarray(
            [record.high_limit_failure_count for record in records], dtype=np.int64
        ),
        plane_nan_failure_count=np.asarray([record.nan_failure_count for record in records], dtype=np.int64),
        plane_mean_transition_px=np.asarray(
            [_float_or_nan(record.mean_transition_px) for record in records],
            dtype=np.float64,
        ),
        plane_std_transition_px=np.asarray(
            [_float_or_nan(record.std_transition_px) for record in records],
            dtype=np.float64,
        ),
        plane_min_transition_px=np.asarray(
            [_float_or_nan(record.min_transition_px) for record in records],
            dtype=np.float64,
        ),
        plane_max_transition_px=np.asarray(
            [_float_or_nan(record.max_transition_px) for record in records],
            dtype=np.float64,
        ),
    )


def _common_primary_reference_indices(
    planes: Sequence[_AnalyzedPairedPlane],
) -> NDArray[np.int64]:
    chunks: list[NDArray[np.int64]] = []
    offset = 0
    for plane in planes:
        chunks.append(offset + np.flatnonzero(plane.common_valid_mask))
        offset += int(plane.common_valid_mask.size)
    return np.concatenate(chunks)


def _save_common_edge_selection(
    output_path: Path,
    *,
    planes: Sequence[_AnalyzedPairedPlane],
) -> None:
    candidate_counts = np.asarray(
        [plane.common_valid_mask.size for plane in planes],
        dtype=np.int64,
    )
    reference_plane_index = np.concatenate(
        [
            np.full(count, plane.primary_record.plane_index, dtype=np.int64)
            for plane, count in zip(planes, candidate_counts, strict=True)
        ]
    )
    reference_index_within_plane = np.concatenate([np.arange(count, dtype=np.int64) for count in candidate_counts])
    candidate_x = np.concatenate([plane.candidate_x for plane in planes])
    candidate_y = np.concatenate([plane.candidate_y for plane in planes])
    candidate_cos_x = np.concatenate([plane.candidate_cos_x for plane in planes])
    candidate_cos_y = np.concatenate([plane.candidate_cos_y for plane in planes])
    common_valid_mask = np.concatenate([plane.common_valid_mask for plane in planes])
    candidate_count = int(common_valid_mask.size)

    dataset_labels = tuple(secondary.dataset_label for secondary in planes[0].secondary_planes)
    valid_masks: list[NDArray[np.bool_]] = []
    error_flags: list[NDArray[np.uint8]] = []
    for dataset_index, label in enumerate(dataset_labels):
        dataset_masks: list[NDArray[np.bool_]] = []
        dataset_flags: list[NDArray[np.uint8]] = []
        for plane in planes:
            secondary = plane.secondary_planes[dataset_index]
            if secondary.dataset_label != label:
                raise RuntimeError("Secondary dataset ordering changed between planes")
            dataset_masks.append(secondary.individual_valid_mask)
            dataset_flags.append(secondary.error_flags)
        valid_masks.append(np.concatenate(dataset_masks))
        error_flags.append(np.concatenate(dataset_flags))

    if dataset_labels:
        secondary_valid_mask = np.stack(valid_masks, axis=0)
        secondary_error_flags = np.stack(error_flags, axis=0)
    else:  # pragma: no cover - selection file is only written with secondaries
        secondary_valid_mask = np.empty((0, candidate_count), dtype=np.bool_)
        secondary_error_flags = np.empty((0, candidate_count), dtype=np.uint8)

    roi_x = np.concatenate(
        [
            np.full(count, plane.primary_record.roi_x, dtype=np.int64)
            for plane, count in zip(planes, candidate_counts, strict=True)
        ]
    )
    roi_y = np.concatenate(
        [
            np.full(count, plane.primary_record.roi_y, dtype=np.int64)
            for plane, count in zip(planes, candidate_counts, strict=True)
        ]
    )
    np.savez_compressed(
        output_path,
        dataset_labels=np.asarray(dataset_labels, dtype=np.str_),
        primary_reference_index=np.arange(candidate_count, dtype=np.int64),
        reference_plane_index=reference_plane_index,
        reference_index_within_plane=reference_index_within_plane,
        x_roi=candidate_x,
        y_roi=candidate_y,
        x_image=candidate_x + roi_x,
        y_image=candidate_y + roi_y,
        normal_x=candidate_cos_x,
        normal_y=candidate_cos_y,
        direction_deg=np.degrees(np.arctan2(candidate_cos_y, candidate_cos_x)),
        secondary_individual_valid_mask=secondary_valid_mask,
        secondary_error_flags=secondary_error_flags,
        common_valid_mask=common_valid_mask,
        common_primary_reference_index=np.flatnonzero(common_valid_mask),
        plane_index=np.asarray([plane.primary_record.plane_index for plane in planes], dtype=np.int64),
        plane_primary_input_path=np.asarray([plane.primary_record.input_path for plane in planes], dtype=np.str_),
        plane_source_filename=np.asarray([plane.primary_record.source_filename for plane in planes], dtype=np.str_),
        plane_page_index=np.asarray([plane.primary_record.page_index for plane in planes], dtype=np.int64),
        plane_series_index=np.asarray([plane.primary_record.series_index for plane in planes], dtype=np.int64),
        plane_primary_valid_candidate_count=candidate_counts,
        plane_common_valid_count=np.asarray(
            [plane.primary_record.common_valid_count for plane in planes], dtype=np.int64
        ),
    )


def _save_histogram_plot(
    result: EdgeTransitionResult,
    parameters: EdgeTransitionParameters,
    output_path: Path,
    plane_count: int,
) -> None:
    plt = _get_pyplot()
    figure, axis = plt.subplots(figsize=(8, 8), constrained_layout=True)
    transitions = result.transition_distances_px
    if transitions.size:
        bin_count = max(1, int(4.0 * np.cbrt(transitions.size)))
        minimum = float(transitions.min())
        maximum = float(transitions.max())
        if minimum == maximum:
            half_width = max(abs(minimum) * 1e-6, 0.5)
            edges = np.linspace(
                minimum - half_width,
                maximum + half_width,
                bin_count + 1,
            )
        else:
            edges = np.linspace(minimum, maximum, bin_count + 1)
        axis.hist(
            transitions,
            bins=edges,
            color="#2f65b0",
            edgecolor="#203040",
            linewidth=0.5,
        )
        axis.axvline(
            result.mean_transition_px,
            color="#d73027",
            linewidth=1.5,
            label="Pooled mean",
        )
        std_text = f"{result.std_transition_px:.3f}" if math.isfinite(result.std_transition_px) else "undefined"
        text = (
            f"Planes = {plane_count}\n"
            f"N = {result.valid_count}\n"
            f"Mean = {result.mean_transition_px:.3f} px\n"
            f"Sample std = {std_text} px\n"
            f"Pixel size = {parameters.pixel_size_nm:.3f} nm\n"
            f"Mean = {result.mean_transition_px * parameters.pixel_size_nm:.3f} nm"
        )
        axis.text(
            0.025,
            0.975,
            text,
            transform=axis.transAxes,
            va="top",
            ha="left",
            fontsize=9,
        )
        axis.legend(loc="best")
        axis.set_ylim(bottom=0)
    else:
        axis.text(0.5, 0.5, "No valid transitions", ha="center", va="center")
    axis.set_title(f"Combined Transition Distribution [{parameters.lower_bound:.3f}, {parameters.upper_bound:.3f}]")
    axis.set_xlabel("Transition Distance (pixels)")
    axis.set_ylabel("Count")
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def _save_directional_plot(
    result: EdgeTransitionResult,
    ellipse: EllipseFit | None,
    output_path: Path,
    plane_count: int,
    *,
    maximum_points: int = DIRECTIONAL_PLOT_MAX_POINTS,
) -> None:
    plt = _get_pyplot()
    figure, axis = plt.subplots(figsize=(8, 8), constrained_layout=True)
    transitions = result.transition_distances_px
    if transitions.size:
        if transitions.size <= maximum_points:
            indices = np.arange(transitions.size, dtype=np.int64)
        else:
            indices = np.linspace(
                0,
                transitions.size - 1,
                maximum_points,
                dtype=np.int64,
            )
        shown_transitions = transitions[indices]
        transition_x = result.cos_x_selected[indices] * shown_transitions
        transition_y = result.cos_y_selected[indices] * shown_transitions
        colors = _transition_colors(shown_transitions)

        axis.axhline(0.0, color="#b0b0b0", linewidth=0.6)
        axis.axvline(0.0, color="#b0b0b0", linewidth=0.6)
        shown_text = (
            f"{indices.size:,} of {transitions.size:,} transitions shown"
            if indices.size < transitions.size
            else f"{transitions.size:,} transitions"
        )
        axis.scatter(
            transition_x,
            transition_y,
            c=colors,
            s=8,
            linewidths=0,
            alpha=0.65,
            label=shown_text,
        )

        maximum = float(np.max(transitions))
        if ellipse is not None:
            theta = np.linspace(-math.pi, math.pi, 720, endpoint=False)
            rotated = theta - ellipse.angle_rad
            radius = 1.0 / np.sqrt(
                (np.cos(rotated) / ellipse.semi_major_px) ** 2 + (np.sin(rotated) / ellipse.semi_minor_px) ** 2
            )
            axis.plot(
                radius * np.cos(theta),
                radius * np.sin(theta),
                color="#c51b8a",
                linewidth=2.0,
                label=(f"Pooled ellipse fit (ellipticity {ellipse.ellipticity:.3f})"),
            )
            maximum = max(maximum, ellipse.semi_major_px)

        limit = max(maximum, 1e-12) * 1.1
        axis.set_xlim(-limit, limit)
        axis.set_ylim(-limit, limit)
        axis.set_aspect("equal", adjustable="box")
        axis.legend(loc="best", fontsize=8)
    else:
        axis.text(0.5, 0.5, "No valid transitions", ha="center", va="center")
    axis.set_title(f"Combined Transition Distribution over Directions ({plane_count} planes)")
    axis.set_xlabel("Transition X Component (pixels)")
    axis.set_ylabel("Transition Y Component (pixels)")
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def _save_aggregate_profiles_plot(
    result: EdgeTransitionResult,
    parameters: EdgeTransitionParameters,
    profiles: _ProfileStatistics,
    output_path: Path,
    plane_count: int,
) -> None:
    plt = _get_pyplot()
    figure, axis = plt.subplots(figsize=(8, 8), constrained_layout=True)
    if result.valid_count:
        distance_nm = result.distance_axis_px() * parameters.pixel_size_nm
        axis.fill_between(
            distance_nm,
            profiles.percentile_05,
            profiles.percentile_95,
            color="#9ecae1",
            alpha=0.4,
            linewidth=0,
            label="5th–95th percentile",
        )
        axis.fill_between(
            distance_nm,
            profiles.percentile_25,
            profiles.percentile_75,
            color="#4292c6",
            alpha=0.45,
            linewidth=0,
            label="25th–75th percentile",
        )
        axis.plot(
            distance_nm,
            profiles.mean,
            color="#d73027",
            linewidth=1.8,
            label="Mean",
        )
        axis.plot(
            distance_nm,
            profiles.median,
            color="#252525",
            linewidth=1.8,
            linestyle="--",
            label="Median",
        )
        axis.legend(loc="best")
    else:
        axis.text(0.5, 0.5, "No valid transitions", ha="center", va="center")
    axis.set_title(f"Combined Raw-Intensity Profiles ({result.valid_count:,} transitions, {plane_count} planes)")
    axis.set_xlabel("Distance (nm)")
    axis.set_ylabel("Interpolated Image Intensity")
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def _gradient_threshold_summary(
    records: Sequence[PlaneAnalysisRecord],
) -> dict[str, int | float | None]:
    thresholds = np.asarray(
        [record.gradient_threshold_absolute for record in records if record.gradient_threshold_absolute is not None],
        dtype=np.float64,
    )
    if thresholds.size == 0:
        return {
            "finite_plane_count": 0,
            "minimum": None,
            "mean": None,
            "maximum": None,
        }
    return {
        "finite_plane_count": int(thresholds.size),
        "minimum": float(np.min(thresholds)),
        "mean": float(np.mean(thresholds, dtype=np.float64)),
        "maximum": float(np.max(thresholds)),
    }


def _summary_payload(
    *,
    records: Sequence[PlaneAnalysisRecord],
    parameters: EdgeTransitionParameters,
    requested_roi: Sequence[int] | None,
    combined: EdgeTransitionResult,
    ellipse: EllipseFit | None,
    worker_count: int,
    timings_seconds: dict[str, float],
    validated_volume_shape_zyx: tuple[int, int, int],
    source_file_count: int,
    available_plane_count: int,
    requested_max_planes: int | None,
    plane_sampling: Mapping[str, object],
    secondary_output_folders: Mapping[str, str],
) -> dict[str, object]:
    pixel_size = parameters.pixel_size_nm
    unique_sources = {record.input_path for record in records}
    outputs = {
        "arrays": "combined_analysis_arrays.npz",
        "plane_qc": "per_plane_summary.csv",
        "histogram": "combined_transition_histogram.png",
        "directional_distribution": ("combined_transition_directional_distribution.png"),
        "profiles": "combined_intensity_profiles.png",
    }
    if secondary_output_folders:
        outputs["dataset_summary"] = "datasets_summary.csv"
        outputs["common_edge_selection"] = "common_edge_selection.npz"
    primary_candidate_count = sum(record.primary_valid_candidate_count for record in records)
    return {
        "implementation": {
            "name": "Python port of fibsem-fiji Edge Transition Analysis",
            "upstream_version": UPSTREAM_VERSION,
            "upstream_commit": UPSTREAM_COMMIT,
            "upstream_url": UPSTREAM_URL,
        },
        "dataset": {
            "role": "primary edge-detection reference",
            "source_file_count": source_file_count,
            "analyzed_source_file_count": len(unique_sources),
            "plane_count": len(records),
            "available_plane_count": available_plane_count,
            "requested_max_planes": requested_max_planes,
            "plane_sampling": dict(plane_sampling),
            "plane_selection_order": (
                "selected planes restored to input path order, then page_indices order within each TIFF"
            ),
            "validated_volume_shape_zyx": list(validated_volume_shape_zyx),
            "planes_with_valid_transitions": sum(record.common_valid_count > 0 for record in records),
            "common_edge_retention_fraction": (
                float(combined.valid_count / primary_candidate_count) if primary_candidate_count else None
            ),
            "series_indices": sorted({record.series_index for record in records}),
            "page_indices": sorted({record.page_index for record in records}),
            "requested_roi_xywh": (None if requested_roi is None else [int(value) for value in requested_roi]),
            "plane_identity_table": "per_plane_summary.csv",
            "secondary_output_folders": dict(secondary_output_folders),
        },
        "pooling": {
            "unit": "common-valid edge transition",
            "weighting": "one row per common edge, not one vote per plane",
            "measurement": (
                "Primary-valid candidates are measured at fixed geometry in "
                "every paired secondary plane. Only candidates valid in every "
                "dataset are retained, then those common rows are concatenated."
            ),
            "gradient_threshold": (
                "Calculated independently for every plane; no pooled absolute threshold is substituted."
            ),
        },
        "parameters": parameters.as_dict(),
        "execution": {
            "worker_count": worker_count,
            "tiff_decoder_workers_per_process": (1 if worker_count > 1 else None),
            "timings_seconds": timings_seconds,
        },
        "counts": {
            "initial_edge_count": combined.initial_edge_count,
            "selected_edge_count": combined.selected_edge_count,
            "analyzed_count": combined.analyzed_count,
            "primary_valid_candidate_count": primary_candidate_count,
            "common_valid_count": combined.valid_count,
            "common_excluded_count": primary_candidate_count - combined.valid_count,
        },
        "per_plane_gradient_threshold_absolute": _gradient_threshold_summary(records),
        "statistics": {
            "population": "common-valid measurements only",
            "mean_transition_px": _statistic_or_none(
                combined.mean_transition_px,
                combined.valid_count,
            ),
            "sample_std_transition_px": _statistic_or_none(
                combined.std_transition_px,
                combined.valid_count,
            ),
            "min_transition_px": _statistic_or_none(
                combined.min_transition_px,
                combined.valid_count,
            ),
            "max_transition_px": _statistic_or_none(
                combined.max_transition_px,
                combined.valid_count,
            ),
            "mean_transition_nm": _statistic_or_none(
                combined.mean_transition_px * pixel_size,
                combined.valid_count,
            ),
            "sample_std_transition_nm": _statistic_or_none(
                combined.std_transition_px * pixel_size,
                combined.valid_count,
            ),
            "min_transition_nm": _statistic_or_none(
                combined.min_transition_px * pixel_size,
                combined.valid_count,
            ),
            "max_transition_nm": _statistic_or_none(
                combined.max_transition_px * pixel_size,
                combined.valid_count,
            ),
        },
        "ellipse_fit": ellipse.as_dict() if ellipse is not None else None,
        "profile_visualization": {
            "intensity_scale": "raw input intensity; profiles are not normalized",
            "curves": ["mean", "median"],
            "bands": ["5th–95th percentile", "25th–75th percentile"],
            "all_numeric_profiles": "combined_analysis_arrays.npz",
        },
        "directional_visualization": {
            "ellipse_fit": "all valid transitions",
            "scatter_maximum_points": DIRECTIONAL_PLOT_MAX_POINTS,
            "scatter_sampling": ("deterministic evenly spaced rows in pooled transition order"),
        },
        "outputs": outputs,
    }


def _secondary_failure_totals(
    records: Sequence[SecondaryPlaneAnalysisRecord],
) -> dict[str, int]:
    return {
        "minimum_criterion": sum(record.minimum_criterion_failure_count for record in records),
        "maximum_criterion": sum(record.maximum_criterion_failure_count for record in records),
        "crossing_or_low_limit": sum(record.crossing_or_low_limit_failure_count for record in records),
        "high_limit": sum(record.high_limit_failure_count for record in records),
        "nan": sum(record.nan_failure_count for record in records),
    }


def _secondary_summary_payload(
    *,
    dataset: _SecondaryDataset,
    records: Sequence[SecondaryPlaneAnalysisRecord],
    parameters: EdgeTransitionParameters,
    requested_roi: Sequence[int] | None,
    validated_volume_shape_zyx: tuple[int, int, int],
    available_plane_count: int,
    requested_max_planes: int | None,
    plane_sampling: Mapping[str, object],
    combined: EdgeTransitionResult,
    ellipse: EllipseFit | None,
    worker_count: int,
    timings_seconds: dict[str, float],
) -> dict[str, object]:
    pixel_size = parameters.pixel_size_nm
    reference_count = sum(record.reference_count for record in records)
    individual_valid_count = sum(record.individual_valid_count for record in records)
    valid_count = combined.valid_count
    return {
        "implementation": {
            "name": ("Fixed-geometry secondary measurement using the fibsem-fiji Edge Transition Analysis estimator"),
            "upstream_version": UPSTREAM_VERSION,
            "upstream_commit": UPSTREAM_COMMIT,
            "upstream_url": UPSTREAM_URL,
        },
        "dataset": {
            "role": "secondary fixed-geometry measurement",
            "label": dataset.label,
            "input_folder": dataset.input_folder,
            "source_file_count": len(dataset.input_paths),
            "analyzed_source_file_count": len({record.secondary_input_path for record in records}),
            "plane_count": len(records),
            "available_plane_count": available_plane_count,
            "requested_max_planes": requested_max_planes,
            "plane_sampling": dict(plane_sampling),
            "plane_selection_order": (
                "selected paired planes restored to primary input path order, then page_indices order"
            ),
            "validated_volume_shape_zyx": list(validated_volume_shape_zyx),
            "series_indices": sorted({record.series_index for record in records}),
            "page_indices": sorted({record.page_index for record in records}),
            "requested_roi_xywh": (None if requested_roi is None else [int(value) for value in requested_roi]),
            "plane_identity_table": "per_plane_summary.csv",
        },
        "reference_geometry": {
            "source": "valid primary transitions",
            "coordinates": "reused exactly from the paired primary plane",
            "directions": "reused exactly from the paired primary plane",
            "contrast_polarity_adjustment": False,
            "secondary_edge_detection": False,
            "secondary_gradient_threshold": False,
            "secondary_neighbor_exclusion": False,
            "local_intensity_thresholds": ("recalculated from each secondary image subset"),
            "final_selection": (
                "intersection of primary-valid candidates and every secondary dataset's individual validity mask"
            ),
        },
        "parameters": parameters.as_dict(),
        "execution": {
            "worker_count": worker_count,
            "tiff_decoder_workers_per_process": (1 if worker_count > 1 else None),
            "timings_seconds": timings_seconds,
        },
        "counts": {
            "reference_count": reference_count,
            "individual_valid_count": individual_valid_count,
            "individual_failed_count": reference_count - individual_valid_count,
            "individual_valid_fraction": (float(individual_valid_count / reference_count) if reference_count else None),
            "common_valid_count": valid_count,
            "common_excluded_count": reference_count - valid_count,
            "common_retention_fraction": (float(valid_count / reference_count) if reference_count else None),
        },
        "failure_flag_counts": _secondary_failure_totals(records),
        "failure_flag_definitions": {
            "1": "local minimum criterion",
            "2": "local maximum criterion",
            "4": "threshold crossing unavailable or transition below low limit",
            "8": "transition above high limit",
            "16": "transition distance is NaN",
        },
        "statistics": {
            "population": "common-valid fixed-geometry measurements only",
            "mean_transition_px": _statistic_or_none(
                combined.mean_transition_px,
                valid_count,
            ),
            "sample_std_transition_px": _statistic_or_none(
                combined.std_transition_px,
                valid_count,
            ),
            "min_transition_px": _statistic_or_none(
                combined.min_transition_px,
                valid_count,
            ),
            "max_transition_px": _statistic_or_none(
                combined.max_transition_px,
                valid_count,
            ),
            "mean_transition_nm": _statistic_or_none(
                combined.mean_transition_px * pixel_size,
                valid_count,
            ),
            "sample_std_transition_nm": _statistic_or_none(
                combined.std_transition_px * pixel_size,
                valid_count,
            ),
            "min_transition_nm": _statistic_or_none(
                combined.min_transition_px * pixel_size,
                valid_count,
            ),
            "max_transition_nm": _statistic_or_none(
                combined.max_transition_px * pixel_size,
                valid_count,
            ),
        },
        "ellipse_fit": ellipse.as_dict() if ellipse is not None else None,
        "profile_visualization": {
            "population": "common-valid fixed-geometry measurements only",
            "intensity_scale": "raw input intensity; profiles are not normalized",
            "curves": ["mean", "median"],
            "bands": ["5th–95th percentile", "25th–75th percentile"],
            "all_common_profiles": "combined_analysis_arrays.npz",
        },
        "directional_visualization": {
            "ellipse_fit": "all common-valid fixed-geometry measurements",
            "scatter_maximum_points": DIRECTIONAL_PLOT_MAX_POINTS,
            "scatter_sampling": ("deterministic evenly spaced rows in valid transition order"),
        },
        "outputs": {
            "arrays": "combined_analysis_arrays.npz",
            "plane_qc": "per_plane_summary.csv",
            "selection_audit": "../common_edge_selection.npz",
            "histogram": "combined_transition_histogram.png",
            "directional_distribution": ("combined_transition_directional_distribution.png"),
            "profiles": "combined_intensity_profiles.png",
        },
    }


def _secondary_record(
    *,
    dataset: _SecondaryDataset,
    output_path: Path,
    records: Sequence[SecondaryPlaneAnalysisRecord],
    parameters: EdgeTransitionParameters,
    combined: EdgeTransitionResult,
    ellipse: EllipseFit | None,
    worker_count: int,
    timings_seconds: dict[str, float],
    available_plane_count: int,
    requested_max_planes: int | None,
) -> SecondaryAnalysisRecord:
    pixel_size = parameters.pixel_size_nm
    reference_count = sum(record.reference_count for record in records)
    individual_valid_count = sum(record.individual_valid_count for record in records)
    return SecondaryAnalysisRecord(
        dataset_label=dataset.label,
        input_folder=dataset.input_folder,
        output_folder=str(output_path),
        plane_count=len(records),
        available_plane_count=available_plane_count,
        requested_max_planes=requested_max_planes,
        reference_count=reference_count,
        individual_valid_count=individual_valid_count,
        individual_failed_count=reference_count - individual_valid_count,
        common_valid_count=combined.valid_count,
        common_excluded_count=reference_count - combined.valid_count,
        common_retention_fraction=(float(combined.valid_count / reference_count) if reference_count else None),
        mean_transition_px=_statistic_or_none(
            combined.mean_transition_px,
            combined.valid_count,
        ),
        std_transition_px=_statistic_or_none(
            combined.std_transition_px,
            combined.valid_count,
        ),
        min_transition_px=_statistic_or_none(
            combined.min_transition_px,
            combined.valid_count,
        ),
        max_transition_px=_statistic_or_none(
            combined.max_transition_px,
            combined.valid_count,
        ),
        mean_transition_nm=_statistic_or_none(
            combined.mean_transition_px * pixel_size,
            combined.valid_count,
        ),
        std_transition_nm=_statistic_or_none(
            combined.std_transition_px * pixel_size,
            combined.valid_count,
        ),
        min_transition_nm=_statistic_or_none(
            combined.min_transition_px * pixel_size,
            combined.valid_count,
        ),
        max_transition_nm=_statistic_or_none(
            combined.max_transition_px * pixel_size,
            combined.valid_count,
        ),
        ellipse_semi_major_px=(ellipse.semi_major_px if ellipse is not None else None),
        ellipse_semi_minor_px=(ellipse.semi_minor_px if ellipse is not None else None),
        ellipse_angle_deg=ellipse.angle_deg if ellipse is not None else None,
        ellipticity=ellipse.ellipticity if ellipse is not None else None,
        worker_count=worker_count,
        timings_seconds=timings_seconds,
    )


def _combined_record(
    *,
    output_path: Path,
    records: Sequence[PlaneAnalysisRecord],
    parameters: EdgeTransitionParameters,
    combined: EdgeTransitionResult,
    ellipse: EllipseFit | None,
    worker_count: int,
    timings_seconds: dict[str, float],
    validated_volume_shape_zyx: tuple[int, int, int],
    available_plane_count: int,
    requested_max_planes: int | None,
    secondary_results: dict[str, SecondaryAnalysisRecord],
) -> CombinedAnalysisRecord:
    pixel_size = parameters.pixel_size_nm
    primary_valid_candidate_count = sum(record.primary_valid_candidate_count for record in records)
    return CombinedAnalysisRecord(
        output_folder=str(output_path),
        plane_count=len(records),
        available_plane_count=available_plane_count,
        requested_max_planes=requested_max_planes,
        planes_with_valid_transitions=sum(record.common_valid_count > 0 for record in records),
        initial_edge_count=combined.initial_edge_count,
        selected_edge_count=combined.selected_edge_count,
        analyzed_count=combined.analyzed_count,
        primary_valid_candidate_count=primary_valid_candidate_count,
        common_valid_count=combined.valid_count,
        common_excluded_count=primary_valid_candidate_count - combined.valid_count,
        common_retention_fraction=(
            float(combined.valid_count / primary_valid_candidate_count) if primary_valid_candidate_count else None
        ),
        mean_transition_px=_statistic_or_none(
            combined.mean_transition_px,
            combined.valid_count,
        ),
        std_transition_px=_statistic_or_none(
            combined.std_transition_px,
            combined.valid_count,
        ),
        min_transition_px=_statistic_or_none(
            combined.min_transition_px,
            combined.valid_count,
        ),
        max_transition_px=_statistic_or_none(
            combined.max_transition_px,
            combined.valid_count,
        ),
        mean_transition_nm=_statistic_or_none(
            combined.mean_transition_px * pixel_size,
            combined.valid_count,
        ),
        std_transition_nm=_statistic_or_none(
            combined.std_transition_px * pixel_size,
            combined.valid_count,
        ),
        min_transition_nm=_statistic_or_none(
            combined.min_transition_px * pixel_size,
            combined.valid_count,
        ),
        max_transition_nm=_statistic_or_none(
            combined.max_transition_px * pixel_size,
            combined.valid_count,
        ),
        ellipse_semi_major_px=(ellipse.semi_major_px if ellipse is not None else None),
        ellipse_semi_minor_px=(ellipse.semi_minor_px if ellipse is not None else None),
        ellipse_angle_deg=ellipse.angle_deg if ellipse is not None else None,
        ellipticity=ellipse.ellipticity if ellipse is not None else None,
        worker_count=worker_count,
        timings_seconds=timings_seconds,
        validated_volume_shape_zyx=validated_volume_shape_zyx,
        secondary_results=secondary_results,
    )


def _write_dataset_summary(
    output_path: Path,
    primary: CombinedAnalysisRecord,
) -> None:
    fieldnames = [
        "dataset_label",
        "role",
        "output_folder",
        "plane_count",
        "available_plane_count",
        "requested_max_planes",
        "reference_count",
        "individual_valid_count",
        "individual_failed_count",
        "common_valid_count",
        "common_excluded_count",
        "common_retention_fraction",
        "mean_transition_px",
        "std_transition_px",
        "min_transition_px",
        "max_transition_px",
        "mean_transition_nm",
        "std_transition_nm",
        "min_transition_nm",
        "max_transition_nm",
    ]
    rows: list[dict[str, object]] = [
        {
            "dataset_label": "primary",
            "role": "edge-detection reference",
            "output_folder": primary.output_folder,
            "plane_count": primary.plane_count,
            "available_plane_count": primary.available_plane_count,
            "requested_max_planes": primary.requested_max_planes,
            "reference_count": primary.primary_valid_candidate_count,
            "individual_valid_count": primary.primary_valid_candidate_count,
            "individual_failed_count": 0,
            "common_valid_count": primary.common_valid_count,
            "common_excluded_count": primary.common_excluded_count,
            "common_retention_fraction": primary.common_retention_fraction,
            "mean_transition_px": primary.mean_transition_px,
            "std_transition_px": primary.std_transition_px,
            "min_transition_px": primary.min_transition_px,
            "max_transition_px": primary.max_transition_px,
            "mean_transition_nm": primary.mean_transition_nm,
            "std_transition_nm": primary.std_transition_nm,
            "min_transition_nm": primary.min_transition_nm,
            "max_transition_nm": primary.max_transition_nm,
        }
    ]
    for label, secondary in primary.secondary_results.items():
        rows.append(
            {
                "dataset_label": label,
                "role": "secondary fixed geometry",
                "output_folder": secondary.output_folder,
                "plane_count": secondary.plane_count,
                "available_plane_count": secondary.available_plane_count,
                "requested_max_planes": secondary.requested_max_planes,
                "reference_count": secondary.reference_count,
                "individual_valid_count": secondary.individual_valid_count,
                "individual_failed_count": secondary.individual_failed_count,
                "common_valid_count": secondary.common_valid_count,
                "common_excluded_count": secondary.common_excluded_count,
                "common_retention_fraction": secondary.common_retention_fraction,
                "mean_transition_px": secondary.mean_transition_px,
                "std_transition_px": secondary.std_transition_px,
                "min_transition_px": secondary.min_transition_px,
                "max_transition_px": secondary.max_transition_px,
                "mean_transition_nm": secondary.mean_transition_nm,
                "std_transition_nm": secondary.std_transition_nm,
                "min_transition_nm": secondary.min_transition_nm,
                "max_transition_nm": secondary.max_transition_nm,
            }
        )
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _export_common_secondary_dataset(
    *,
    dataset: _SecondaryDataset,
    planes: Sequence[_CommonSecondaryPlane],
    primary_reference_index: NDArray[np.int64],
    output_root: Path,
    parameters: EdgeTransitionParameters,
    requested_roi: Sequence[int] | None,
    validated_volume_shape_zyx: tuple[int, int, int],
    available_plane_count: int,
    requested_max_planes: int | None,
    plane_sampling: Mapping[str, object],
    worker_count: int,
) -> SecondaryAnalysisRecord:
    export_start = perf_counter()
    timings_seconds: dict[str, float] = {}
    output_path = output_root / f"secondary_{dataset.label}"
    output_path.mkdir(parents=True, exist_ok=True)
    legacy_transition_table = output_path / "combined_edge_transitions.csv"
    if legacy_transition_table.is_file():
        legacy_transition_table.unlink()

    records = [plane.record for plane in planes]
    stage_start = perf_counter()
    _write_secondary_per_plane_summary(
        output_path / "per_plane_summary.csv",
        records,
    )
    timings_seconds["write_per_plane_qc"] = perf_counter() - stage_start

    stage_start = perf_counter()
    combined = combine_edge_transition_results([plane.result for plane in planes])
    timings_seconds["pool_common_transitions"] = perf_counter() - stage_start

    stage_start = perf_counter()
    ellipse = fit_centered_ellipse(combined)
    timings_seconds["fit_directional_ellipse"] = perf_counter() - stage_start

    stage_start = perf_counter()
    profile_statistics = _profile_statistics(combined)
    timings_seconds["aggregate_common_profiles"] = perf_counter() - stage_start

    stage_start = perf_counter()
    _save_secondary_combined_arrays(
        output_path / "combined_analysis_arrays.npz",
        records=records,
        combined=combined,
        parameters=parameters,
        profiles=profile_statistics,
        primary_reference_index=primary_reference_index,
    )
    timings_seconds["write_compressed_npz"] = perf_counter() - stage_start

    stage_start = perf_counter()
    _save_histogram_plot(
        combined,
        parameters,
        output_path / "combined_transition_histogram.png",
        len(planes),
    )
    _save_directional_plot(
        combined,
        ellipse,
        output_path / "combined_transition_directional_distribution.png",
        len(planes),
    )
    _save_aggregate_profiles_plot(
        combined,
        parameters,
        profile_statistics,
        output_path / "combined_intensity_profiles.png",
        len(planes),
    )
    timings_seconds["write_plots"] = perf_counter() - stage_start
    timings_seconds["total_before_summary_json"] = perf_counter() - export_start

    summary = _secondary_summary_payload(
        dataset=dataset,
        records=records,
        parameters=parameters,
        requested_roi=requested_roi,
        validated_volume_shape_zyx=validated_volume_shape_zyx,
        available_plane_count=available_plane_count,
        requested_max_planes=requested_max_planes,
        plane_sampling=plane_sampling,
        combined=combined,
        ellipse=ellipse,
        worker_count=worker_count,
        timings_seconds=timings_seconds,
    )
    with (output_path / "combined_summary.json").open(
        "w",
        encoding="utf-8",
    ) as handle:
        json.dump(summary, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")

    record = _secondary_record(
        dataset=dataset,
        output_path=output_path,
        records=records,
        parameters=parameters,
        combined=combined,
        ellipse=ellipse,
        worker_count=worker_count,
        timings_seconds=timings_seconds,
        available_plane_count=available_plane_count,
        requested_max_planes=requested_max_planes,
    )
    print(
        f"Secondary {dataset.label!r}: {record.common_valid_count} common from "
        f"{record.individual_valid_count}/{record.reference_count} individually "
        f"valid -> {record.output_folder}"
    )
    return record


def analyze_tiff_files(
    input_paths: Iterable[str | Path],
    output_folder: str | Path,
    parameters: EdgeTransitionParameters,
    *,
    secondary_datasets: Mapping[str, str | Path] | None = None,
    roi: Sequence[int] | None = None,
    page_indices: Iterable[int] = (0,),
    series_index: int = 0,
    max_workers: int = 8,
    max_planes: int | None = None,
    random_seed: int = 12345,
) -> CombinedAnalysisRecord:
    """Analyze paired datasets, optionally sampling planes after full validation.

    Plane order follows ``input_paths`` and then ``page_indices`` within each
    TIFF. When it is smaller than the available population, ``max_planes``
    selects a uniform sample without replacement using ``random_seed``. The
    selected planes are restored to population order before analysis. The cap
    does not weaken full-folder filename, page-count, or shape validation.
    """

    pipeline_start = perf_counter()
    timings_seconds: dict[str, float] = {}
    parameters.validate()
    sources = [Path(path).expanduser().resolve() for path in input_paths]
    pages = [int(page) for page in page_indices]
    if not sources:
        raise ValueError("No input TIFF files were provided")
    if not pages:
        raise ValueError("page_indices cannot be empty")
    if len(set(pages)) != len(pages):
        raise ValueError("page_indices contains duplicates")
    if any(page < 0 for page in pages):
        raise ValueError("page_indices must be nonnegative")
    series_value = int(series_index)
    if series_value < 0:
        raise ValueError("series_index must be nonnegative")
    worker_limit = int(max_workers)
    if worker_limit < 1 or worker_limit != max_workers:
        raise ValueError("max_workers must be a positive integer")
    requested_max_planes = _normalize_max_planes(max_planes)
    normalized_random_seed = _normalize_random_seed(random_seed)
    for source in sources:
        if not source.is_file():
            raise FileNotFoundError(f"TIFF input file does not exist: {source}")
        if source.suffix.lower() not in {".tif", ".tiff"}:
            raise ValueError(f"Input is not a .tif or .tiff file: {source}")

    job_roi = None if roi is None else tuple(int(value) for value in roi)
    if job_roi is not None and len(job_roi) != 4:
        raise ValueError("ROI must be None or (x, y, width, height)")
    all_source_pages = [(source, page) for source in sources for page in pages]
    available_plane_count = len(all_source_pages)
    selected_plane_indices = _sample_plane_indices(
        available_plane_count,
        requested_max_planes,
        normalized_random_seed,
    )
    job_count = int(selected_plane_indices.size)
    worker_count = min(worker_limit, job_count)
    decoder_workers = 1 if worker_count > 1 else None

    stage_start = perf_counter()
    validated_secondary, validated_volume_shape_zyx = _validate_datasets(
        primary_sources=sources,
        secondary_datasets=secondary_datasets,
        page_indices=pages,
        series_index=series_value,
        roi=job_roi,
        worker_count=worker_count,
    )
    timings_seconds["validate_datasets"] = perf_counter() - stage_start
    print(
        f"Validated primary volume shape {validated_volume_shape_zyx} against "
        f"{len(validated_secondary)} secondary dataset(s)."
    )
    source_pages = [all_source_pages[int(index)] for index in selected_plane_indices]
    sampled_population = job_count < available_plane_count
    plane_sampling: dict[str, object] = {
        "method": ("uniform_without_replacement" if sampled_population else "all_planes"),
        "random_seed": normalized_random_seed if sampled_population else None,
        "selected_flattened_plane_indices": (
            [int(index) for index in selected_plane_indices] if sampled_population else None
        ),
        "population_order": ("input path order, then page_indices order within each TIFF"),
    }
    if job_count < available_plane_count:
        print(
            f"Randomly selected {job_count} of {available_plane_count} "
            f"validated TIFF plane(s) without replacement (seed="
            f"{normalized_random_seed})."
        )

    output_path = Path(output_folder).expanduser().resolve()
    output_path.mkdir(parents=True, exist_ok=True)
    legacy_transition_table = output_path / "combined_edge_transitions.csv"

    all_secondary_source_pages = {
        dataset.label: [(secondary_path, page) for secondary_path in dataset.input_paths for page in pages]
        for dataset in validated_secondary
    }
    secondary_source_pages = {
        label: [population[int(index)] for index in selected_plane_indices]
        for label, population in all_secondary_source_pages.items()
    }
    jobs = [
        _PairedPlaneJob(
            plane_index=plane_index,
            primary_input_path=str(source),
            secondary_inputs=tuple(
                (
                    dataset.label,
                    secondary_source_pages[dataset.label][plane_index][0],
                )
                for dataset in validated_secondary
            ),
            page_index=page,
            series_index=series_value,
            parameters=parameters,
            roi=job_roi,
            tiff_decoder_workers=decoder_workers,
        )
        for plane_index, (source, page) in enumerate(source_pages)
    ]

    print(
        f"Analyzing {job_count} paired TIFF plane(s) across "
        f"{1 + len(validated_secondary)} dataset(s) with {worker_count} "
        "worker process(es)."
    )
    stage_start = perf_counter()
    analyzed_planes = _run_paired_plane_jobs(jobs, worker_count=worker_count)
    timings_seconds["plane_analysis"] = perf_counter() - stage_start
    timings_seconds["paired_plane_analysis"] = timings_seconds["plane_analysis"]
    if legacy_transition_table.is_file():
        legacy_transition_table.unlink()
        print(f"Removed obsolete transition CSV: {legacy_transition_table}")

    plane_records = [plane.primary_record for plane in analyzed_planes]
    common_primary_reference_index = _common_primary_reference_indices(analyzed_planes)
    if validated_secondary:
        stage_start = perf_counter()
        _save_common_edge_selection(
            output_path / "common_edge_selection.npz",
            planes=analyzed_planes,
        )
        timings_seconds["write_common_edge_selection"] = perf_counter() - stage_start
    else:
        stale_selection = output_path / "common_edge_selection.npz"
        if stale_selection.is_file():
            stale_selection.unlink()

    stage_start = perf_counter()
    _write_per_plane_summary(
        output_path / "per_plane_summary.csv",
        plane_records,
    )
    timings_seconds["write_per_plane_qc"] = perf_counter() - stage_start

    stage_start = perf_counter()
    combined = combine_edge_transition_results([plane.primary_result for plane in analyzed_planes])
    timings_seconds["pool_common_transitions"] = perf_counter() - stage_start
    timings_seconds["pool_transitions"] = timings_seconds["pool_common_transitions"]

    stage_start = perf_counter()
    ellipse = fit_centered_ellipse(combined)
    timings_seconds["fit_directional_ellipse"] = perf_counter() - stage_start

    stage_start = perf_counter()
    profile_statistics = _profile_statistics(combined)
    timings_seconds["aggregate_profiles"] = perf_counter() - stage_start

    stage_start = perf_counter()
    _save_combined_arrays(
        output_path / "combined_analysis_arrays.npz",
        records=plane_records,
        combined=combined,
        parameters=parameters,
        profiles=profile_statistics,
        primary_reference_index=common_primary_reference_index,
    )
    timings_seconds["write_compressed_npz"] = perf_counter() - stage_start

    stage_start = perf_counter()
    _save_histogram_plot(
        combined,
        parameters,
        output_path / "combined_transition_histogram.png",
        job_count,
    )
    _save_directional_plot(
        combined,
        ellipse,
        output_path / "combined_transition_directional_distribution.png",
        job_count,
    )
    _save_aggregate_profiles_plot(
        combined,
        parameters,
        profile_statistics,
        output_path / "combined_intensity_profiles.png",
        job_count,
    )
    timings_seconds["write_plots"] = perf_counter() - stage_start

    secondary_planes_by_label: dict[str, list[_CommonSecondaryPlane]] = {
        dataset.label: [] for dataset in validated_secondary
    }
    for plane in analyzed_planes:
        for secondary_plane in plane.secondary_planes:
            secondary_planes_by_label[secondary_plane.dataset_label].append(secondary_plane)

    secondary_results: dict[str, SecondaryAnalysisRecord] = {}
    for dataset in validated_secondary:
        secondary_record = _export_common_secondary_dataset(
            dataset=dataset,
            planes=secondary_planes_by_label[dataset.label],
            primary_reference_index=common_primary_reference_index,
            output_root=output_path,
            parameters=parameters,
            requested_roi=job_roi,
            validated_volume_shape_zyx=validated_volume_shape_zyx,
            available_plane_count=available_plane_count,
            requested_max_planes=requested_max_planes,
            plane_sampling=plane_sampling,
            worker_count=worker_count,
        )
        secondary_results[dataset.label] = secondary_record
        timings_seconds[f"secondary_{dataset.label}_total"] = secondary_record.timings_seconds[
            "total_before_summary_json"
        ]

    del analyzed_planes

    if not secondary_results:
        stale_dataset_summary = output_path / "datasets_summary.csv"
        if stale_dataset_summary.is_file():
            stale_dataset_summary.unlink()

    record = _combined_record(
        output_path=output_path,
        records=plane_records,
        parameters=parameters,
        combined=combined,
        ellipse=ellipse,
        worker_count=worker_count,
        timings_seconds=timings_seconds,
        validated_volume_shape_zyx=validated_volume_shape_zyx,
        available_plane_count=available_plane_count,
        requested_max_planes=requested_max_planes,
        secondary_results=secondary_results,
    )
    if secondary_results:
        stage_start = perf_counter()
        _write_dataset_summary(output_path / "datasets_summary.csv", record)
        timings_seconds["write_dataset_summary"] = perf_counter() - stage_start

    timings_seconds["total_before_summary_json"] = perf_counter() - pipeline_start
    secondary_output_folders = {
        label: str(Path(result.output_folder).relative_to(output_path)) for label, result in secondary_results.items()
    }
    summary = _summary_payload(
        records=plane_records,
        parameters=parameters,
        requested_roi=job_roi,
        combined=combined,
        ellipse=ellipse,
        worker_count=worker_count,
        timings_seconds=timings_seconds,
        validated_volume_shape_zyx=validated_volume_shape_zyx,
        source_file_count=len(sources),
        available_plane_count=available_plane_count,
        requested_max_planes=requested_max_planes,
        plane_sampling=plane_sampling,
        secondary_output_folders=secondary_output_folders,
    )
    with (output_path / "combined_summary.json").open(
        "w",
        encoding="utf-8",
    ) as handle:
        json.dump(summary, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")

    print(
        f"Combined {record.plane_count} plane(s): {record.common_valid_count} common "
        f"transitions from {record.primary_valid_candidate_count} primary-valid "
        f"candidates -> {record.output_folder}"
    )
    print(
        "Timings (seconds): "
        f"analysis={timings_seconds['plane_analysis']:.3f}, "
        f"pooling={timings_seconds['pool_transitions']:.3f}, "
        f"NPZ={timings_seconds['write_compressed_npz']:.3f}, "
        f"plots={timings_seconds['write_plots']:.3f}, "
        f"total={timings_seconds['total_before_summary_json']:.3f}"
    )
    return record


__all__ = [
    "CombinedAnalysisRecord",
    "PlaneAnalysisRecord",
    "SecondaryAnalysisRecord",
    "SecondaryPlaneAnalysisRecord",
    "analyze_tiff_files",
    "combine_edge_transition_results",
    "discover_tiff_files",
    "read_tiff_plane",
]
