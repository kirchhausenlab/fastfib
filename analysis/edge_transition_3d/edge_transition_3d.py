"""Standalone isotropic 3D edge-transition analysis.

This is a deliberate three-dimensional extension of the one-dimensional
transition estimator used by fibsem-fiji's Edge Transition Analysis.  A 3D
gradient identifies sparse samples of edge surfaces, and each transition is
measured along the local 3D gradient direction with trilinear interpolation.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Sequence

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from numpy.typing import ArrayLike, NDArray


Float32Array = NDArray[np.float32]
Float64Array = NDArray[np.float64]
IntArray = NDArray[np.int64]
BoolArray = NDArray[np.bool_]
Uint8Array = NDArray[np.uint8]


@dataclass(frozen=True)
class EdgeTransition3DParameters:
    """Parameters for the isotropic 3D transition estimator.

    All geometric distances are in voxels. ``voxel_size_nm`` only converts
    reported transition widths to nanometers.
    """

    lower_bound: float = 0.37
    upper_bound: float = 0.63
    voxel_size_nm: float = 1.0
    subset_size: int = 25
    section_length: int = 25
    min_max_aperture: int = 5
    gradient_threshold: float = 0.005
    min_threshold_criterion: float = 0.15
    max_threshold_criterion: float = 0.15
    neighbor_exclusion_radius: float = 10.0
    direction_average_size: int = 7
    transition_low_limit: float = 0.5
    transition_high_limit: float = 10.0

    def validate(self) -> None:
        if not (0.0 <= self.lower_bound < self.upper_bound <= 1.0):
            raise ValueError("lower_bound and upper_bound must satisfy 0 <= lower_bound < upper_bound <= 1")
        if not math.isfinite(self.voxel_size_nm) or self.voxel_size_nm <= 0.0:
            raise ValueError("voxel_size_nm must be finite and greater than zero")
        for name, value, minimum in (
            ("subset_size", self.subset_size, 3),
            ("section_length", self.section_length, 3),
            ("direction_average_size", self.direction_average_size, 1),
        ):
            if isinstance(value, bool) or int(value) != value or value < minimum:
                raise ValueError(f"{name} must be an integer of at least {minimum}")
            if int(value) % 2 == 0:
                raise ValueError(f"{name} must be odd")
        if self.min_max_aperture < 2:
            raise ValueError("min_max_aperture must be at least 2")
        if self.min_max_aperture > self.section_length:
            raise ValueError("min_max_aperture cannot exceed section_length")
        if not (0.0 <= self.gradient_threshold <= 1.0):
            raise ValueError("gradient_threshold must be between 0 and 1")
        for name, value in (
            ("min_threshold_criterion", self.min_threshold_criterion),
            ("max_threshold_criterion", self.max_threshold_criterion),
        ):
            if not (0.0 <= value <= 0.5):
                raise ValueError(f"{name} must be between 0 and 0.5")
        if self.neighbor_exclusion_radius < 0.0:
            raise ValueError("neighbor_exclusion_radius cannot be negative")
        if self.transition_low_limit < 0.0:
            raise ValueError("transition_low_limit cannot be negative")
        if self.transition_high_limit < self.transition_low_limit:
            raise ValueError("transition_high_limit must be greater than or equal to transition_low_limit")

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class CropLayout:
    """Outer crop and central accepted-core dimensions."""

    crop_size: int = 192
    core_size: int = 128

    @property
    def halo(self) -> int:
        return (self.crop_size - self.core_size) // 2

    @property
    def core_start(self) -> int:
        return self.halo

    @property
    def core_stop(self) -> int:
        return self.halo + self.core_size

    def validate(self, parameters: EdgeTransition3DParameters) -> None:
        if isinstance(self.crop_size, bool) or self.crop_size < 3:
            raise ValueError("crop_size must be an integer of at least 3")
        if isinstance(self.core_size, bool) or self.core_size < 1:
            raise ValueError("core_size must be a positive integer")
        if int(self.crop_size) != self.crop_size or int(self.core_size) != self.core_size:
            raise ValueError("crop_size and core_size must be integers")
        if self.core_size > self.crop_size:
            raise ValueError("core_size cannot exceed crop_size")
        if (self.crop_size - self.core_size) % 2:
            raise ValueError("crop_size - core_size must be even")

        distances = _profile_distance_axis(parameters.section_length)
        required_halo = max(
            parameters.subset_size // 2,
            parameters.direction_average_size // 2,
            int(math.ceil(parameters.neighbor_exclusion_radius)),
            # One voxel beyond the farthest profile sample: trilinear interpolation reads the
            # neighbor on the far side, so a sample on the crop's last voxel is not a complete one.
            int(np.max(np.abs(distances))) + 1,
        )
        if self.halo < required_halo:
            raise ValueError(
                f"Crop halo is {self.halo} voxels but the configured algorithm requires at least {required_halo}"
            )


class UndefinedGradientDirectionError(RuntimeError):
    """Signal that a crop contains selected edges with no usable direction."""

    def __init__(self, undefined_direction_count: int) -> None:
        self.undefined_direction_count = int(undefined_direction_count)
        # Keep the integer as the sole exception argument so the exception can
        # be serialized safely if it ever crosses a process boundary.
        super().__init__(self.undefined_direction_count)

    def __str__(self) -> str:
        count = self.undefined_direction_count
        return (
            f"crop has {count} selected edge candidate"
            f"{'s' if count != 1 else ''} with undefined averaged-gradient "
            "direction"
        )


@dataclass(frozen=True)
class EdgeTransition3DResult:
    """Valid 3D edge transitions from one crop."""

    x_selected: IntArray
    y_selected: IntArray
    z_selected: IntArray
    normal_x: Float64Array
    normal_y: Float64Array
    normal_z: Float64Array
    transition_distances_voxels: Float64Array
    intensity_profiles: Float64Array
    initial_edge_count: int
    selected_edge_count: int
    analyzed_count: int
    valid_count: int
    gradient_threshold_absolute: float
    crop_shape: tuple[int, int, int]
    core_bounds_zyx: tuple[int, int, int, int, int, int]

    def distance_axis_voxels(self) -> IntArray:
        return _profile_distance_axis(self.intensity_profiles.shape[1])


@dataclass(frozen=True)
class FixedGeometry3DResult:
    """Secondary measurements retaining one row per primary reference edge."""

    x_reference: IntArray
    y_reference: IntArray
    z_reference: IntArray
    normal_x: Float64Array
    normal_y: Float64Array
    normal_z: Float64Array
    transition_distances_voxels: Float64Array
    intensity_profiles: Float64Array
    error_flags: Uint8Array
    crop_shape: tuple[int, int, int]

    @property
    def reference_count(self) -> int:
        return int(self.x_reference.size)

    @property
    def valid_mask(self) -> BoolArray:
        return np.asarray(self.error_flags == 0, dtype=np.bool_)

    @property
    def valid_count(self) -> int:
        return int(np.count_nonzero(self.error_flags == 0))


def _profile_distance_axis(section_length: int) -> IntArray:
    half_length = int(section_length) // 2
    # Retain the upstream profile indexing convention.
    return np.arange(int(section_length), dtype=np.int64) - half_length + 1


def _as_float_volume(volume: ArrayLike) -> Float32Array:
    array = np.asarray(volume)
    if array.ndim != 3:
        raise ValueError(f"Expected a 3D scalar volume, got shape {array.shape}")
    if any(size < 3 for size in array.shape):
        raise ValueError("Every volume dimension must contain at least 3 voxels")
    if not (np.issubdtype(array.dtype, np.integer) or np.issubdtype(array.dtype, np.floating)):
        raise TypeError(f"Unsupported scalar volume dtype: {array.dtype}")
    return np.ascontiguousarray(array, dtype=np.float32)


def compute_gradient_components_3d(
    volume: ArrayLike,
) -> tuple[Float32Array, Float32Array, Float32Array]:
    """Return central-difference ``(gx, gy, gz)`` arrays in float32."""

    image = _as_float_volume(volume)
    gradient_x = np.zeros_like(image, dtype=np.float32)
    gradient_y = np.zeros_like(image, dtype=np.float32)
    gradient_z = np.zeros_like(image, dtype=np.float32)
    half = np.float32(0.5)
    gradient_x[1:-1, 1:-1, 1:-1] = np.float32(np.float32(image[1:-1, 1:-1, 2:] - image[1:-1, 1:-1, :-2]) * half)
    gradient_y[1:-1, 1:-1, 1:-1] = np.float32(np.float32(image[1:-1, 2:, 1:-1] - image[1:-1, :-2, 1:-1]) * half)
    gradient_z[1:-1, 1:-1, 1:-1] = np.float32(np.float32(image[2:, 1:-1, 1:-1] - image[:-2, 1:-1, 1:-1]) * half)
    return gradient_x, gradient_y, gradient_z


def compute_gradient_magnitude_3d(
    gradient_x: ArrayLike,
    gradient_y: ArrayLike,
    gradient_z: ArrayLike,
) -> Float32Array:
    """Compute a 3D float32 gradient magnitude with bounded peak memory."""

    gx = np.asarray(gradient_x, dtype=np.float32)
    gy = np.asarray(gradient_y, dtype=np.float32)
    gz = np.asarray(gradient_z, dtype=np.float32)
    if gx.shape != gy.shape or gx.shape != gz.shape:
        raise ValueError("All gradient component arrays must have the same shape")
    magnitude = np.asarray(gx * gx, dtype=np.float32)
    magnitude += np.asarray(gy * gy, dtype=np.float32)
    magnitude += np.asarray(gz * gz, dtype=np.float32)
    np.sqrt(magnitude, out=magnitude)
    return magnitude


def _histogram_threshold(
    values: Float32Array,
    *,
    upper_fraction: float,
    bins: int = 256,
) -> float:
    minimum_32 = np.float32(np.min(values))
    maximum_32 = np.float32(np.max(values))
    if minimum_32 == maximum_32:
        return math.nan

    histogram, _ = np.histogram(
        values,
        bins=bins,
        range=(float(minimum_32), float(maximum_32)),
    )
    cumulative = np.cumsum(histogram, dtype=np.int64)
    target = (1.0 - float(np.float32(upper_fraction))) * values.size
    index = int(np.searchsorted(cumulative, target, side="left"))
    index = min(max(index, 0), bins - 1)
    span_32 = np.float32(maximum_32 - minimum_32)
    bin_width_32 = np.float32(span_32 / np.float32(bins))
    return float(np.float32(minimum_32 + np.float32(index + 0.5) * np.float32(bin_width_32)))


def _select_edge_centers_3d(
    x_sorted: IntArray,
    y_sorted: IntArray,
    z_sorted: IntArray,
    exclusion_radius: float,
) -> tuple[IntArray, IntArray, IntArray]:
    """Greedy 3D spherical neighbor exclusion using a spatial hash."""

    if x_sorted.size == 0:
        empty = np.empty(0, dtype=np.int64)
        return empty.copy(), empty.copy(), empty.copy()
    if exclusion_radius <= 0.0:
        return x_sorted.copy(), y_sorted.copy(), z_sorted.copy()

    radius = float(exclusion_radius)
    radius_squared = radius * radius
    selected_x: list[int] = []
    selected_y: list[int] = []
    selected_z: list[int] = []
    buckets: dict[tuple[int, int, int], list[int]] = {}

    for raw_x, raw_y, raw_z in zip(x_sorted, y_sorted, z_sorted, strict=True):
        x = int(raw_x)
        y = int(raw_y)
        z = int(raw_z)
        key = (
            math.floor(x / radius),
            math.floor(y / radius),
            math.floor(z / radius),
        )
        accepted = True
        for bucket_z in range(key[2] - 1, key[2] + 2):
            for bucket_y in range(key[1] - 1, key[1] + 2):
                for bucket_x in range(key[0] - 1, key[0] + 2):
                    for selected_index in buckets.get((bucket_x, bucket_y, bucket_z), ()):
                        delta_x = selected_x[selected_index] - x
                        delta_y = selected_y[selected_index] - y
                        delta_z = selected_z[selected_index] - z
                        if delta_x * delta_x + delta_y * delta_y + delta_z * delta_z <= radius_squared:
                            accepted = False
                            break
                    if not accepted:
                        break
                if not accepted:
                    break
            if not accepted:
                break
        if not accepted:
            continue

        selected_index = len(selected_x)
        selected_x.append(x)
        selected_y.append(y)
        selected_z.append(z)
        buckets.setdefault(key, []).append(selected_index)

    return (
        np.asarray(selected_x, dtype=np.int64),
        np.asarray(selected_y, dtype=np.int64),
        np.asarray(selected_z, dtype=np.int64),
    )


def _average_gradients_at_centers(
    gradient_x: Float32Array,
    gradient_y: Float32Array,
    gradient_z: Float32Array,
    x: IntArray,
    y: IntArray,
    z: IntArray,
    window_size: int,
) -> Float64Array:
    if x.size == 0:
        return np.empty((0, 3), dtype=np.float64)
    radius = window_size // 2
    components: list[Float64Array] = []
    for gradient in (gradient_x, gradient_y, gradient_z):
        windows = sliding_window_view(
            gradient,
            (window_size, window_size, window_size),
        )
        selected = windows[z - radius, y - radius, x - radius]
        components.append(np.mean(selected, axis=(1, 2, 3), dtype=np.float64))
    return np.column_stack(components)


def _local_histogram_thresholds(
    volume: Float32Array,
    x: IntArray,
    y: IntArray,
    z: IntArray,
    parameters: EdgeTransition3DParameters,
    *,
    batch_size: int = 64,
) -> tuple[Float64Array, Float64Array]:
    """Calculate per-reference 3D histogram thresholds in bounded batches."""

    count = int(x.size)
    minimum_thresholds = np.full(count, math.nan, dtype=np.float64)
    maximum_thresholds = np.full(count, math.nan, dtype=np.float64)
    if count == 0:
        return minimum_thresholds, maximum_thresholds

    subset_size = parameters.subset_size
    radius = subset_size // 2
    element_count = subset_size**3
    bins = 256
    windows = sliding_window_view(
        volume,
        (subset_size, subset_size, subset_size),
    )
    minimum_fraction = float(np.float32(parameters.min_threshold_criterion))
    maximum_fraction = float(np.float32(parameters.max_threshold_criterion))

    for batch_start in range(0, count, batch_size):
        batch_stop = min(count, batch_start + batch_size)
        batch_x = x[batch_start:batch_stop]
        batch_y = y[batch_start:batch_stop]
        batch_z = z[batch_start:batch_stop]
        patches = np.asarray(
            windows[
                batch_z - radius,
                batch_y - radius,
                batch_x - radius,
            ],
            dtype=np.float32,
        ).reshape(batch_stop - batch_start, element_count)
        minima = np.min(patches, axis=1).astype(np.float32, copy=False)
        maxima = np.max(patches, axis=1).astype(np.float32, copy=False)
        spans = np.asarray(maxima - minima, dtype=np.float32)
        nonuniform = spans > np.float32(0.0)
        if not np.any(nonuniform):
            continue

        active_patches = patches[nonuniform]
        active_minima = minima[nonuniform]
        active_spans = spans[nonuniform]
        scaled = np.asarray(
            ((active_patches - active_minima[:, None]) / active_spans[:, None]) * np.float32(bins),
            dtype=np.float32,
        )
        indices = np.trunc(scaled).astype(np.int32)
        np.clip(indices, 0, bins - 1, out=indices)
        row_offsets = np.arange(indices.shape[0], dtype=np.int32)[:, None] * bins
        indices += row_offsets
        histograms = np.bincount(
            indices.ravel(),
            minlength=indices.shape[0] * bins,
        ).reshape(indices.shape[0], bins)
        cumulative = np.cumsum(histograms, axis=1, dtype=np.int64)
        minimum_indices = np.argmax(
            cumulative >= minimum_fraction * element_count,
            axis=1,
        )
        maximum_indices = np.argmax(
            cumulative >= (1.0 - maximum_fraction) * element_count,
            axis=1,
        )
        bin_widths = active_spans.astype(np.float64) / bins
        minimum_values = active_minima.astype(np.float64) + (minimum_indices.astype(np.float64) + 0.5) * bin_widths
        maximum_values = active_minima.astype(np.float64) + (maximum_indices.astype(np.float64) + 0.5) * bin_widths

        output_indices = np.flatnonzero(nonuniform) + batch_start
        minimum_thresholds[output_indices] = minimum_values
        maximum_thresholds[output_indices] = maximum_values

    return minimum_thresholds, maximum_thresholds


def _sample_profiles_trilinear(
    volume: Float32Array,
    x: IntArray,
    y: IntArray,
    z: IntArray,
    normals: Float64Array,
    section_length: int,
) -> Float64Array:
    count = int(x.size)
    if count == 0:
        return np.empty((0, section_length), dtype=np.float64)

    distances = _profile_distance_axis(section_length).astype(np.float64)
    sample_x = x[:, None].astype(np.float64) + normals[:, 0, None] * distances
    sample_y = y[:, None].astype(np.float64) + normals[:, 1, None] * distances
    sample_z = z[:, None].astype(np.float64) + normals[:, 2, None] * distances
    depth, height, width = volume.shape
    inside = (
        (sample_x >= 0.0)
        & (sample_x < width - 1)
        & (sample_y >= 0.0)
        & (sample_y < height - 1)
        & (sample_z >= 0.0)
        & (sample_z < depth - 1)
    )

    sample_x = np.clip(sample_x, 0.0, width - 1.000001)
    sample_y = np.clip(sample_y, 0.0, height - 1.000001)
    sample_z = np.clip(sample_z, 0.0, depth - 1.000001)
    x0 = np.floor(sample_x).astype(np.int64)
    y0 = np.floor(sample_y).astype(np.int64)
    z0 = np.floor(sample_z).astype(np.int64)
    x1 = x0 + 1
    y1 = y0 + 1
    z1 = z0 + 1
    dx = sample_x - x0
    dy = sample_y - y0
    dz = sample_z - z0

    value_000 = volume[z0, y0, x0].astype(np.float64)
    value_100 = volume[z0, y0, x1].astype(np.float64)
    value_010 = volume[z0, y1, x0].astype(np.float64)
    value_110 = volume[z0, y1, x1].astype(np.float64)
    value_001 = volume[z1, y0, x0].astype(np.float64)
    value_101 = volume[z1, y0, x1].astype(np.float64)
    value_011 = volume[z1, y1, x0].astype(np.float64)
    value_111 = volume[z1, y1, x1].astype(np.float64)

    value_00 = value_000 * (1.0 - dx) + value_100 * dx
    value_10 = value_010 * (1.0 - dx) + value_110 * dx
    value_01 = value_001 * (1.0 - dx) + value_101 * dx
    value_11 = value_011 * (1.0 - dx) + value_111 * dx
    value_0 = value_00 * (1.0 - dy) + value_10 * dy
    value_1 = value_01 * (1.0 - dy) + value_11 * dy
    profiles = value_0 * (1.0 - dz) + value_1 * dz
    profiles[~inside] = math.nan
    return profiles


def _estimate_transitions(
    volume: Float32Array,
    x: IntArray,
    y: IntArray,
    z: IntArray,
    normals: Float64Array,
    parameters: EdgeTransition3DParameters,
) -> tuple[Float64Array, Float64Array, Uint8Array]:
    count = int(x.size)
    section_length = parameters.section_length
    if count == 0:
        return (
            np.empty(0, dtype=np.float64),
            np.empty((0, section_length), dtype=np.float64),
            np.empty(0, dtype=np.uint8),
        )

    minimum_thresholds, maximum_thresholds = _local_histogram_thresholds(
        volume,
        x,
        y,
        z,
        parameters,
    )
    profiles = _sample_profiles_trilinear(
        volume,
        x,
        y,
        z,
        normals,
        section_length,
    )
    center_index = (section_length - 1) // 2
    row_indices = np.arange(count, dtype=np.int64)

    local_minimum_indices = np.argmin(profiles[:, : center_index + 1], axis=1)
    local_maximum_indices = center_index + np.argmax(
        profiles[:, center_index:],
        axis=1,
    )

    half_aperture = parameters.min_max_aperture // 2
    aperture_count = 2 * half_aperture
    minimum_starts = local_minimum_indices - half_aperture + 1
    minimum_starts = np.maximum(minimum_starts, 0)
    maximum_starts = local_maximum_indices - half_aperture + 1
    maximum_starts = np.minimum(maximum_starts, section_length - aperture_count)
    aperture_offsets = np.arange(aperture_count, dtype=np.int64)
    minimum_values = np.take_along_axis(
        profiles,
        minimum_starts[:, None] + aperture_offsets[None, :],
        axis=1,
    ).mean(axis=1)
    maximum_values = np.take_along_axis(
        profiles,
        maximum_starts[:, None] + aperture_offsets[None, :],
        axis=1,
    ).mean(axis=1)

    error_flags = np.zeros(count, dtype=np.uint8)
    invalid_thresholds = ~np.isfinite(minimum_thresholds) | ~np.isfinite(maximum_thresholds)
    error_flags[invalid_thresholds] |= np.uint8(3)
    error_flags[minimum_values > minimum_thresholds] |= np.uint8(1)
    error_flags[maximum_values < maximum_thresholds] |= np.uint8(2)

    transition_minimum = minimum_values + parameters.lower_bound * (maximum_values - minimum_values)
    transition_maximum = minimum_values + parameters.upper_bound * (maximum_values - minimum_values)
    distances = _profile_distance_axis(section_length).astype(np.float64)

    upper_comparisons = profiles[:, center_index:] >= transition_maximum[:, None]
    upper_exists = np.any(upper_comparisons, axis=1)
    upper_indices = center_index + np.argmax(upper_comparisons, axis=1)
    valid_upper = upper_exists & (upper_indices < section_length - 1)

    lower_comparisons = profiles[:, : center_index + 1] <= transition_minimum[:, None]
    lower_exists = np.any(lower_comparisons, axis=1)
    lower_indices = center_index - np.argmax(lower_comparisons[:, ::-1], axis=1)
    valid_lower = lower_exists & (lower_indices > 0)
    valid_crossings = valid_upper & valid_lower
    error_flags[~valid_crossings] |= np.uint8(4)

    safe_upper = np.clip(upper_indices, 1, section_length - 1)
    upper_previous = safe_upper - 1
    upper_left_values = profiles[row_indices, upper_previous]
    upper_right_values = profiles[row_indices, safe_upper]
    upper_denominator = upper_right_values - upper_left_values
    upper_fraction = np.zeros(count, dtype=np.float64)
    nonflat_upper = np.abs(upper_denominator) >= 1e-9
    np.divide(
        transition_maximum - upper_left_values,
        upper_denominator,
        out=upper_fraction,
        where=nonflat_upper,
    )
    upper_positions = np.where(
        nonflat_upper,
        distances[upper_previous] + upper_fraction,
        distances[safe_upper],
    )

    safe_lower = np.clip(lower_indices, 0, section_length - 2)
    lower_next = safe_lower + 1
    lower_left_values = profiles[row_indices, safe_lower]
    lower_right_values = profiles[row_indices, lower_next]
    lower_denominator = lower_left_values - lower_right_values
    lower_fraction = np.zeros(count, dtype=np.float64)
    nonflat_lower = np.abs(lower_denominator) >= 1e-9
    np.divide(
        (transition_minimum - lower_right_values) * (distances[safe_lower] - distances[lower_next]),
        lower_denominator,
        out=lower_fraction,
        where=nonflat_lower,
    )
    lower_positions = np.where(
        nonflat_lower,
        distances[lower_next] + lower_fraction,
        distances[safe_lower],
    )

    transition_distances = np.abs(upper_positions - lower_positions)
    transition_distances[~valid_crossings] = math.nan
    error_flags[np.isfinite(transition_distances) & (transition_distances < parameters.transition_low_limit)] |= (
        np.uint8(4)
    )
    error_flags[np.isfinite(transition_distances) & (transition_distances > parameters.transition_high_limit)] |= (
        np.uint8(8)
    )
    nonfinite = ~np.isfinite(transition_distances) | ~np.all(np.isfinite(profiles), axis=1)
    error_flags[nonfinite] |= np.uint8(16)
    return transition_distances, profiles, error_flags


def _empty_result(
    *,
    parameters: EdgeTransition3DParameters,
    initial_count: int,
    selected_count: int,
    analyzed_count: int,
    threshold: float,
    crop_shape: tuple[int, int, int],
    core_bounds: tuple[int, int, int, int, int, int],
) -> EdgeTransition3DResult:
    return EdgeTransition3DResult(
        x_selected=np.empty(0, dtype=np.int64),
        y_selected=np.empty(0, dtype=np.int64),
        z_selected=np.empty(0, dtype=np.int64),
        normal_x=np.empty(0, dtype=np.float64),
        normal_y=np.empty(0, dtype=np.float64),
        normal_z=np.empty(0, dtype=np.float64),
        transition_distances_voxels=np.empty(0, dtype=np.float64),
        intensity_profiles=np.empty(
            (0, parameters.section_length),
            dtype=np.float64,
        ),
        initial_edge_count=initial_count,
        selected_edge_count=selected_count,
        analyzed_count=analyzed_count,
        valid_count=0,
        gradient_threshold_absolute=threshold,
        crop_shape=crop_shape,
        core_bounds_zyx=core_bounds,
    )


def analyze_edge_transitions_3d(
    volume: ArrayLike,
    parameters: EdgeTransition3DParameters | None = None,
    layout: CropLayout | None = None,
) -> EdgeTransition3DResult:
    """Detect and measure 3D edge transitions inside a crop's central core."""

    settings = parameters or EdgeTransition3DParameters()
    crop_layout = layout or CropLayout()
    settings.validate()
    crop_layout.validate(settings)
    image = _as_float_volume(volume)
    expected_shape = (crop_layout.crop_size,) * 3
    if image.shape != expected_shape:
        raise ValueError(f"Expected a {expected_shape} crop, got volume shape {image.shape}")
    core_start = crop_layout.core_start
    core_stop = crop_layout.core_stop
    core_bounds = (
        core_start,
        core_stop,
        core_start,
        core_stop,
        core_start,
        core_stop,
    )

    gradient_x, gradient_y, gradient_z = compute_gradient_components_3d(image)
    gradient_magnitude = compute_gradient_magnitude_3d(
        gradient_x,
        gradient_y,
        gradient_z,
    )
    absolute_threshold = _histogram_threshold(
        gradient_magnitude,
        upper_fraction=settings.gradient_threshold,
    )
    if not math.isfinite(absolute_threshold):
        return _empty_result(
            parameters=settings,
            initial_count=0,
            selected_count=0,
            analyzed_count=0,
            threshold=absolute_threshold,
            crop_shape=image.shape,
            core_bounds=core_bounds,
        )

    safe_margin = max(
        settings.subset_size // 2,
        settings.direction_average_size // 2,
    )
    safe_stop = crop_layout.crop_size - safe_margin
    interior = gradient_magnitude[
        safe_margin:safe_stop,
        safe_margin:safe_stop,
        safe_margin:safe_stop,
    ]
    local_z, local_y, local_x = np.nonzero(interior > np.float32(absolute_threshold))
    x_candidates = np.asarray(local_x + safe_margin, dtype=np.int64)
    y_candidates = np.asarray(local_y + safe_margin, dtype=np.int64)
    z_candidates = np.asarray(local_z + safe_margin, dtype=np.int64)
    initial_count = int(x_candidates.size)
    if initial_count == 0:
        return _empty_result(
            parameters=settings,
            initial_count=0,
            selected_count=0,
            analyzed_count=0,
            threshold=absolute_threshold,
            crop_shape=image.shape,
            core_bounds=core_bounds,
        )

    candidate_magnitudes = gradient_magnitude[
        z_candidates,
        y_candidates,
        x_candidates,
    ]
    order = np.argsort(-candidate_magnitudes, kind="stable")
    selected_x, selected_y, selected_z = _select_edge_centers_3d(
        x_candidates[order],
        y_candidates[order],
        z_candidates[order],
        settings.neighbor_exclusion_radius,
    )
    selected_count = int(selected_x.size)
    in_core = (
        (selected_x >= core_start)
        & (selected_x < core_stop)
        & (selected_y >= core_start)
        & (selected_y < core_stop)
        & (selected_z >= core_start)
        & (selected_z < core_stop)
    )
    selected_x = selected_x[in_core]
    selected_y = selected_y[in_core]
    selected_z = selected_z[in_core]
    analyzed_count = int(selected_x.size)
    if analyzed_count == 0:
        return _empty_result(
            parameters=settings,
            initial_count=initial_count,
            selected_count=selected_count,
            analyzed_count=0,
            threshold=absolute_threshold,
            crop_shape=image.shape,
            core_bounds=core_bounds,
        )

    averaged_gradients = _average_gradients_at_centers(
        gradient_x,
        gradient_y,
        gradient_z,
        selected_x,
        selected_y,
        selected_z,
        settings.direction_average_size,
    )
    del gradient_x, gradient_y, gradient_z, gradient_magnitude
    lengths = np.linalg.norm(averaged_gradients, axis=1)
    finite_direction = np.isfinite(lengths) & (lengths >= 1e-6)
    undefined_direction_count = int(np.count_nonzero(~finite_direction))
    if undefined_direction_count:
        raise UndefinedGradientDirectionError(undefined_direction_count)
    normals = averaged_gradients / lengths[:, None]

    transition_distances, profiles, error_flags = _estimate_transitions(
        image,
        selected_x,
        selected_y,
        selected_z,
        normals,
        settings,
    )
    valid_mask = error_flags == 0
    valid_count = int(np.count_nonzero(valid_mask))
    if valid_count == 0:
        return _empty_result(
            parameters=settings,
            initial_count=initial_count,
            selected_count=selected_count,
            analyzed_count=analyzed_count,
            threshold=absolute_threshold,
            crop_shape=image.shape,
            core_bounds=core_bounds,
        )

    return EdgeTransition3DResult(
        x_selected=selected_x[valid_mask],
        y_selected=selected_y[valid_mask],
        z_selected=selected_z[valid_mask],
        normal_x=normals[valid_mask, 0],
        normal_y=normals[valid_mask, 1],
        normal_z=normals[valid_mask, 2],
        transition_distances_voxels=transition_distances[valid_mask],
        intensity_profiles=profiles[valid_mask],
        initial_edge_count=initial_count,
        selected_edge_count=selected_count,
        analyzed_count=analyzed_count,
        valid_count=valid_count,
        gradient_threshold_absolute=absolute_threshold,
        crop_shape=image.shape,
        core_bounds_zyx=core_bounds,
    )


def analyze_edge_transitions_at_fixed_geometry_3d(
    volume: ArrayLike,
    x_reference: ArrayLike,
    y_reference: ArrayLike,
    z_reference: ArrayLike,
    normal_x: ArrayLike,
    normal_y: ArrayLike,
    normal_z: ArrayLike,
    parameters: EdgeTransition3DParameters | None = None,
) -> FixedGeometry3DResult:
    """Measure one secondary crop at primary 3D positions and normals."""

    settings = parameters or EdgeTransition3DParameters()
    settings.validate()
    image = _as_float_volume(volume)
    arrays = [
        np.asarray(values)
        for values in (
            x_reference,
            y_reference,
            z_reference,
            normal_x,
            normal_y,
            normal_z,
        )
    ]
    if any(array.ndim != 1 for array in arrays):
        raise ValueError("Reference coordinates and normals must be one-dimensional")
    count = arrays[0].size
    if any(array.size != count for array in arrays[1:]):
        raise ValueError("Reference coordinate and normal arrays must have equal length")

    coordinates: list[IntArray] = []
    for name, raw in zip(("x", "y", "z"), arrays[:3], strict=True):
        converted = np.asarray(raw, dtype=np.int64)
        if not np.all(raw == converted):
            raise TypeError(f"{name}_reference must contain integer coordinates")
        coordinates.append(converted)
    x, y, z = coordinates
    normals = np.column_stack([np.asarray(array, dtype=np.float64) for array in arrays[3:]])
    if count:
        lengths = np.linalg.norm(normals, axis=1)
        if not np.all(np.isfinite(normals)) or not np.allclose(
            lengths,
            1.0,
            rtol=1e-6,
            atol=1e-6,
        ):
            raise ValueError("Reference normals must be finite unit vectors")

    margin = max(
        settings.subset_size // 2,
        int(np.max(np.abs(_profile_distance_axis(settings.section_length)))) + 1,
    )
    depth, height, width = image.shape
    if count and (
        np.any(x < margin)
        or np.any(x >= width - margin)
        or np.any(y < margin)
        or np.any(y >= height - margin)
        or np.any(z < margin)
        or np.any(z >= depth - margin)
    ):
        raise ValueError("Reference geometry lacks the required crop-boundary margin")

    transition_distances, profiles, error_flags = _estimate_transitions(
        image,
        x,
        y,
        z,
        normals,
        settings,
    )
    return FixedGeometry3DResult(
        x_reference=x,
        y_reference=y,
        z_reference=z,
        normal_x=normals[:, 0],
        normal_y=normals[:, 1],
        normal_z=normals[:, 2],
        transition_distances_voxels=transition_distances,
        intensity_profiles=profiles,
        error_flags=error_flags,
        crop_shape=tuple(int(value) for value in image.shape),
    )


def select_result_rows_3d(
    result: EdgeTransition3DResult,
    selection_mask: ArrayLike,
) -> EdgeTransition3DResult:
    """Return selected rows while preserving crop-level detection counts."""

    mask = np.asarray(selection_mask, dtype=np.bool_)
    if mask.shape != (result.valid_count,):
        raise ValueError("Selection mask does not match the result rows")
    return EdgeTransition3DResult(
        x_selected=result.x_selected[mask],
        y_selected=result.y_selected[mask],
        z_selected=result.z_selected[mask],
        normal_x=result.normal_x[mask],
        normal_y=result.normal_y[mask],
        normal_z=result.normal_z[mask],
        transition_distances_voxels=result.transition_distances_voxels[mask],
        intensity_profiles=result.intensity_profiles[mask],
        initial_edge_count=result.initial_edge_count,
        selected_edge_count=result.selected_edge_count,
        analyzed_count=result.analyzed_count,
        valid_count=int(np.count_nonzero(mask)),
        gradient_threshold_absolute=result.gradient_threshold_absolute,
        crop_shape=result.crop_shape,
        core_bounds_zyx=result.core_bounds_zyx,
    )


def fixed_geometry_valid_result_3d(
    fixed_result: FixedGeometry3DResult,
    template: EdgeTransition3DResult,
) -> EdgeTransition3DResult:
    """Convert valid fixed-geometry rows to the standard result representation."""

    valid_mask = fixed_result.valid_mask
    return EdgeTransition3DResult(
        x_selected=fixed_result.x_reference[valid_mask],
        y_selected=fixed_result.y_reference[valid_mask],
        z_selected=fixed_result.z_reference[valid_mask],
        normal_x=fixed_result.normal_x[valid_mask],
        normal_y=fixed_result.normal_y[valid_mask],
        normal_z=fixed_result.normal_z[valid_mask],
        transition_distances_voxels=(fixed_result.transition_distances_voxels[valid_mask]),
        intensity_profiles=fixed_result.intensity_profiles[valid_mask],
        initial_edge_count=fixed_result.reference_count,
        selected_edge_count=fixed_result.reference_count,
        analyzed_count=fixed_result.reference_count,
        valid_count=fixed_result.valid_count,
        gradient_threshold_absolute=math.nan,
        crop_shape=fixed_result.crop_shape,
        core_bounds_zyx=template.core_bounds_zyx,
    )


def combine_edge_transition_results_3d(
    results: Sequence[EdgeTransition3DResult],
) -> EdgeTransition3DResult:
    """Concatenate valid rows from independently analyzed 3D crops."""

    if not results:
        raise ValueError("At least one crop result is required")
    profile_lengths = {result.intensity_profiles.shape[1] for result in results}
    if len(profile_lengths) != 1:
        raise ValueError("All crop results must use the same profile length")

    def concatenate(name: str) -> NDArray[np.generic]:
        return np.concatenate([getattr(result, name) for result in results])

    return EdgeTransition3DResult(
        x_selected=np.asarray(concatenate("x_selected"), dtype=np.int64),
        y_selected=np.asarray(concatenate("y_selected"), dtype=np.int64),
        z_selected=np.asarray(concatenate("z_selected"), dtype=np.int64),
        normal_x=np.asarray(concatenate("normal_x"), dtype=np.float64),
        normal_y=np.asarray(concatenate("normal_y"), dtype=np.float64),
        normal_z=np.asarray(concatenate("normal_z"), dtype=np.float64),
        transition_distances_voxels=np.asarray(
            concatenate("transition_distances_voxels"),
            dtype=np.float64,
        ),
        intensity_profiles=np.concatenate(
            [result.intensity_profiles for result in results],
            axis=0,
        ),
        initial_edge_count=sum(result.initial_edge_count for result in results),
        selected_edge_count=sum(result.selected_edge_count for result in results),
        analyzed_count=sum(result.analyzed_count for result in results),
        valid_count=sum(result.valid_count for result in results),
        gradient_threshold_absolute=math.nan,
        crop_shape=results[0].crop_shape,
        core_bounds_zyx=results[0].core_bounds_zyx,
    )


__all__ = [
    "CropLayout",
    "EdgeTransition3DParameters",
    "EdgeTransition3DResult",
    "FixedGeometry3DResult",
    "UndefinedGradientDirectionError",
    "analyze_edge_transitions_3d",
    "analyze_edge_transitions_at_fixed_geometry_3d",
    "combine_edge_transition_results_3d",
    "compute_gradient_components_3d",
    "compute_gradient_magnitude_3d",
    "fixed_geometry_valid_result_3d",
    "select_result_rows_3d",
]
