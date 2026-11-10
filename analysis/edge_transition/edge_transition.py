"""Numerically faithful Python port of fibsem-fiji's edge-transition analyzer.

This module is standalone: it imports no FastFIB code.  The implementation is
derived from fibsem-fiji v1.6.1, commit 7e4d9e45afe3922acab487dfdd4ae78e8dae202f:

https://github.com/davidshtengel/fibsem-fiji

The upstream implementation is Copyright (c) 2026 davidshtengel and licensed
under the BSD 3-Clause License.  See LICENSE.fibsem-fiji in this directory.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray


UPSTREAM_VERSION = "v1.6.1"
UPSTREAM_COMMIT = "7e4d9e45afe3922acab487dfdd4ae78e8dae202f"
UPSTREAM_URL = "https://github.com/davidshtengel/fibsem-fiji"

Float32Array = NDArray[np.float32]
Float64Array = NDArray[np.float64]
IntArray = NDArray[np.int64]
ROI = tuple[int, int, int, int]


@dataclass(frozen=True)
class EdgeTransitionParameters:
    """Parameters exposed by the Fiji Edge Transition Analysis dialog.

    Pixel distances are in pixels. ``pixel_size_nm`` only converts reported
    values to nanometers and does not change the analysis.
    """

    lower_bound: float = 0.37
    upper_bound: float = 0.63
    pixel_size_nm: float = 1.0
    subset_size: int = 25
    section_length: float = 25.0
    min_max_aperture: int = 5
    gradient_threshold: float = 0.005
    min_threshold_criterion: float = 0.15
    max_threshold_criterion: float = 0.15
    neighbor_exclusion_radius: float = 10.0
    exclude_center: bool = False
    center_exclusion_radius: float = 10.0
    transition_low_limit: float = 0.5
    transition_high_limit: float = 10.0

    def validate(self) -> None:
        if not (0.0 <= self.lower_bound < self.upper_bound <= 1.0):
            raise ValueError("lower_bound and upper_bound must satisfy 0 <= lower_bound < upper_bound <= 1")
        if not math.isfinite(self.pixel_size_nm) or self.pixel_size_nm <= 0:
            raise ValueError("pixel_size_nm must be finite and greater than zero")
        if self.subset_size < 10:
            raise ValueError("subset_size must be at least 10 pixels")
        if int(self.section_length) < 3:
            raise ValueError("section_length must truncate to at least 3 pixels")
        if self.min_max_aperture < 2:
            raise ValueError("min_max_aperture must be at least 2 pixels")
        if self.min_max_aperture > int(self.section_length):
            raise ValueError("min_max_aperture cannot exceed section_length")
        if not (0.0 <= self.gradient_threshold <= 1.0):
            raise ValueError("gradient_threshold must be between 0 and 1")
        for name, value in (
            ("min_threshold_criterion", self.min_threshold_criterion),
            ("max_threshold_criterion", self.max_threshold_criterion),
        ):
            if not (0.0 <= value <= 0.5):
                raise ValueError(f"{name} must be between 0 and 0.5")
        if self.neighbor_exclusion_radius < 0:
            raise ValueError("neighbor_exclusion_radius cannot be negative")
        if self.center_exclusion_radius < 0:
            raise ValueError("center_exclusion_radius cannot be negative")
        if self.transition_low_limit < 0:
            raise ValueError("transition_low_limit cannot be negative")
        if self.transition_high_limit < self.transition_low_limit:
            raise ValueError("transition_high_limit must be greater than or equal to transition_low_limit")

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class ThresholdResult:
    min_intensity: float
    max_intensity: float
    min_threshold: float
    max_threshold: float
    pdf: Float64Array | None
    cdf: Float64Array | None


@dataclass(frozen=True)
class EllipseFit:
    semi_major_px: float
    semi_minor_px: float
    angle_rad: float
    ellipticity: float

    @property
    def angle_deg(self) -> float:
        return math.degrees(self.angle_rad)

    def as_dict(self) -> dict[str, float]:
        return {
            "semi_major_px": self.semi_major_px,
            "semi_minor_px": self.semi_minor_px,
            "angle_rad": self.angle_rad,
            "angle_deg": self.angle_deg,
            "ellipticity": self.ellipticity,
        }


@dataclass(frozen=True)
class EdgeTransitionResult:
    """All numeric results returned by the upstream core analyzer."""

    x_selected: IntArray
    y_selected: IntArray
    cos_x_selected: Float64Array
    cos_y_selected: Float64Array
    transition_distances_px: Float64Array
    intensity_profiles: Float64Array
    mean_transition_px: float
    std_transition_px: float
    min_transition_px: float
    max_transition_px: float
    initial_edge_count: int
    selected_edge_count: int
    analyzed_count: int
    valid_count: int
    gradient_threshold_absolute: float
    roi: ROI
    source_shape: tuple[int, int]

    @property
    def roi_x(self) -> int:
        return self.roi[0]

    @property
    def roi_y(self) -> int:
        return self.roi[1]

    @property
    def x_image(self) -> IntArray:
        return self.x_selected + self.roi_x

    @property
    def y_image(self) -> IntArray:
        return self.y_selected + self.roi_y

    def distance_axis_px(self) -> IntArray:
        """Profile coordinates, including the upstream indexing convention."""

        if self.intensity_profiles.ndim != 2:
            return np.empty(0, dtype=np.int64)
        section_length = self.intensity_profiles.shape[1]
        half_length = section_length // 2
        return np.arange(section_length, dtype=np.int64) - half_length + 1


@dataclass(frozen=True)
class FixedGeometryTransitionResult:
    """Measurements made at reference edge coordinates and directions.

    Arrays retain one row per reference edge. Invalid transition distances are
    NaN, while error flags and the sampled profile preserve why and where a
    secondary measurement failed.
    """

    x_reference: IntArray
    y_reference: IntArray
    cos_x_reference: Float64Array
    cos_y_reference: Float64Array
    transition_distances_px: Float64Array
    intensity_profiles: Float64Array
    error_flags: IntArray
    roi: ROI
    source_shape: tuple[int, int]

    @property
    def reference_count(self) -> int:
        return int(self.x_reference.size)

    @property
    def valid_mask(self) -> NDArray[np.bool_]:
        return self.error_flags == 0

    @property
    def valid_count(self) -> int:
        return int(np.count_nonzero(self.valid_mask))

    @property
    def x_image(self) -> IntArray:
        return self.x_reference + self.roi[0]

    @property
    def y_image(self) -> IntArray:
        return self.y_reference + self.roi[1]

    def distance_axis_px(self) -> IntArray:
        if self.intensity_profiles.ndim != 2:
            return np.empty(0, dtype=np.int64)
        section_length = self.intensity_profiles.shape[1]
        half_length = section_length // 2
        return np.arange(section_length, dtype=np.int64) - half_length + 1


@dataclass(frozen=True)
class _TransitionEstimate:
    error_flag: int
    transition_distance: float
    intensity_profile: Float64Array | None


def normalize_roi(roi: Sequence[int] | None, image_shape: Sequence[int]) -> ROI:
    """Validate an ImageJ-style ``(x, y, width, height)`` rectangular ROI."""

    if len(image_shape) != 2:
        raise ValueError(f"Expected a 2D image shape, got {tuple(image_shape)!r}")
    image_height, image_width = (int(image_shape[0]), int(image_shape[1]))
    if roi is None:
        return (0, 0, image_width, image_height)
    if len(roi) != 4:
        raise ValueError("ROI must be None or (x, y, width, height)")
    if any(isinstance(value, bool) for value in roi):
        raise TypeError("ROI values must be integers, not booleans")
    converted = tuple(int(value) for value in roi)
    if any(converted[i] != roi[i] for i in range(4)):
        raise TypeError("ROI values must be integers")
    x, y, width, height = converted
    if x < 0 or y < 0 or width <= 0 or height <= 0:
        raise ValueError("ROI x/y must be nonnegative and width/height positive")
    if x + width > image_width or y + height > image_height:
        raise ValueError(f"ROI {converted!r} exceeds image bounds (width={image_width}, height={image_height})")
    return converted


def crop_to_roi(image: ArrayLike, roi: Sequence[int] | None = None) -> tuple[Float32Array, ROI]:
    """Convert to ImageJ float precision and crop to the ROI bounding box."""

    array = np.asarray(image)
    if array.ndim != 2:
        raise ValueError(f"Expected a 2D grayscale image, got shape {array.shape}")
    if array.shape[0] < 2 or array.shape[1] < 2:
        raise ValueError("Image must be at least 2 x 2 pixels")
    normalized_roi = normalize_roi(roi, array.shape)
    x, y, width, height = normalized_roi
    cropped = np.asarray(array[y : y + height, x : x + width], dtype=np.float32)
    return np.ascontiguousarray(cropped), normalized_roi


def compute_thresholds(
    pixels: ArrayLike,
    threshold_min_fraction: float,
    threshold_max_fraction: float,
    bins: int = 256,
) -> ThresholdResult:
    """Reproduce ``ThresholdAnalyzer.computeThresholds`` histogram quantiles."""

    values = np.asarray(pixels, dtype=np.float32).ravel(order="C")
    if values.size == 0:
        raise ValueError("Cannot compute thresholds for an empty array")
    if bins <= 0:
        raise ValueError("bins must be positive")

    min_intensity_32 = np.float32(values.min())
    max_intensity_32 = np.float32(values.max())
    min_intensity = float(min_intensity_32)
    max_intensity = float(max_intensity_32)

    if min_intensity_32 == max_intensity_32:
        return ThresholdResult(
            min_intensity,
            max_intensity,
            math.nan,
            math.nan,
            None,
            None,
        )

    # Java evaluates these expressions in float precision before widening the
    # bin width to double. Keeping each NumPy operation float32 avoids moving a
    # pixel across a histogram boundary in rare exact-boundary cases.
    span_32 = np.float32(max_intensity_32 - min_intensity_32)
    bin_width = float(np.float32(span_32 / np.float32(bins)))
    scaled = np.float32(np.float32(np.float32(values - min_intensity_32) / span_32) * np.float32(bins))
    indices = np.trunc(scaled).astype(np.int64)
    np.clip(indices, 0, bins - 1, out=indices)
    histogram = np.bincount(indices, minlength=bins).astype(np.float64)

    pdf = histogram / float(values.size)
    cdf = np.empty(bins, dtype=np.float64)
    cumulative = 0.0
    for index in range(bins):
        cumulative += float(pdf[index])
        cdf[index] = cumulative

    min_index = 0
    max_index = bins - 1
    for index, value in enumerate(cdf):
        if value >= threshold_min_fraction:
            min_index = index
            break
    for index, value in enumerate(cdf):
        if value >= 1.0 - threshold_max_fraction:
            max_index = index
            break

    min_threshold = min_intensity + (min_index + 0.5) * bin_width
    max_threshold = min_intensity + (max_index + 0.5) * bin_width
    return ThresholdResult(
        min_intensity,
        max_intensity,
        min_threshold,
        max_threshold,
        pdf,
        cdf,
    )


def compute_gradient_components(image: ArrayLike) -> tuple[Float32Array, Float32Array]:
    """Central finite differences with the same float arithmetic as ImageJ."""

    float_image = np.asarray(image, dtype=np.float32)
    if float_image.ndim != 2:
        raise ValueError("Gradient input must be a 2D image")
    gradient_x = np.zeros_like(float_image, dtype=np.float32)
    gradient_y = np.zeros_like(float_image, dtype=np.float32)
    if float_image.shape[0] >= 3 and float_image.shape[1] >= 3:
        gradient_x[1:-1, 1:-1] = np.float32(
            np.float32(float_image[1:-1, 2:] - float_image[1:-1, :-2]) * np.float32(0.5)
        )
        gradient_y[1:-1, 1:-1] = np.float32(
            np.float32(float_image[2:, 1:-1] - float_image[:-2, 1:-1]) * np.float32(0.5)
        )
    return gradient_x, gradient_y


def compute_gradient_magnitude(gradient_x: ArrayLike, gradient_y: ArrayLike) -> Float32Array:
    """Compute float32 gradient magnitude exactly as the Fiji analyzer does."""

    gx = np.asarray(gradient_x, dtype=np.float32)
    gy = np.asarray(gradient_y, dtype=np.float32)
    if gx.shape != gy.shape:
        raise ValueError("Gradient component arrays must have the same shape")
    squared = np.float32(np.float32(gx * gx) + np.float32(gy * gy))
    return np.asarray(np.sqrt(squared), dtype=np.float32)


def compute_gradient_threshold(gradient_magnitude: ArrayLike, gradient_threshold: float) -> float:
    """Return the upstream 256-bin upper-CDF gradient cutoff."""

    # The Fiji dialog stores this field as a Java float.
    fraction = float(np.float32(gradient_threshold))
    threshold = compute_thresholds(
        gradient_magnitude,
        threshold_min_fraction=0.005,
        threshold_max_fraction=fraction,
        bins=256,
    ).max_threshold
    return float(np.float32(threshold))


def _average_gradient_7x7(
    gradient_x: Float32Array,
    gradient_y: Float32Array,
    center_x: int,
    center_y: int,
) -> tuple[np.float32, np.float32]:
    height, width = gradient_x.shape
    sum_x = np.float32(0.0)
    sum_y = np.float32(0.0)
    count = 0
    for delta_y in range(-3, 4):
        for delta_x in range(-3, 4):
            x = center_x + delta_x
            y = center_y + delta_y
            if 0 <= x < width and 0 <= y < height:
                sum_x = np.float32(sum_x + gradient_x[y, x])
                sum_y = np.float32(sum_y + gradient_y[y, x])
                count += 1
    return (
        np.float32(sum_x / np.float32(count)),
        np.float32(sum_y / np.float32(count)),
    )


def _select_edge_centers(
    x_sorted: IntArray,
    y_sorted: IntArray,
    gradient_x: Float32Array,
    gradient_y: Float32Array,
    exclusion_radius: float,
) -> tuple[IntArray, IntArray, Float32Array]:
    """Greedy neighbor exclusion in the upstream gradient-sorted order."""

    selected_x: list[int] = []
    selected_y: list[int] = []
    selected_gradients: list[tuple[np.float32, np.float32]] = []

    # The Java code marks all later candidates around each accepted point.
    # Rejecting a candidate when it is close to any accepted point is exactly
    # equivalent. A spatial hash removes the original quadratic cost without
    # changing the accepted ordering.
    radius = float(exclusion_radius)
    buckets: dict[tuple[int, int], list[int]] = {}

    for raw_x, raw_y in zip(x_sorted, y_sorted, strict=True):
        x = int(raw_x)
        y = int(raw_y)
        accept = True
        bucket_key = (0, 0)

        if radius > 0.0:
            bucket_key = (math.floor(x / radius), math.floor(y / radius))
            for bucket_y in range(bucket_key[1] - 1, bucket_key[1] + 2):
                for bucket_x in range(bucket_key[0] - 1, bucket_key[0] + 2):
                    for selected_index in buckets.get((bucket_x, bucket_y), ()):
                        delta_x = selected_x[selected_index] - x
                        delta_y = selected_y[selected_index] - y
                        distance = math.sqrt(float(delta_x * delta_x + delta_y * delta_y))
                        if distance <= radius:
                            accept = False
                            break
                    if not accept:
                        break
                if not accept:
                    break

        if not accept:
            continue

        selected_index = len(selected_x)
        selected_x.append(x)
        selected_y.append(y)
        selected_gradients.append(_average_gradient_7x7(gradient_x, gradient_y, x, y))
        if radius > 0.0:
            buckets.setdefault(bucket_key, []).append(selected_index)

    if selected_gradients:
        gradients = np.asarray(selected_gradients, dtype=np.float32)
    else:
        gradients = np.empty((0, 2), dtype=np.float32)
    return (
        np.asarray(selected_x, dtype=np.int64),
        np.asarray(selected_y, dtype=np.int64),
        gradients,
    )


def _bilinear_interpolate(image: Float32Array, x: float, y: float) -> float:
    height, width = image.shape
    if x < 0.0:
        x = 0.0
    if x >= width - 1:
        x = width - 1 - 1e-6
    if y < 0.0:
        y = 0.0
    if y >= height - 1:
        y = height - 1 - 1e-6

    x0 = int(x)
    y0 = int(y)
    x1 = x0 + 1
    y1 = y0 + 1
    delta_x = x - x0
    delta_y = y - y0

    value_00 = float(image[y0, x0])
    value_10 = float(image[y0, x1])
    value_01 = float(image[y1, x0])
    value_11 = float(image[y1, x1])
    value_0 = value_00 * (1.0 - delta_x) + value_10 * delta_x
    value_1 = value_01 * (1.0 - delta_x) + value_11 * delta_x
    return value_0 * (1.0 - delta_y) + value_1 * delta_y


def _estimate_edge_transition(
    image: Float32Array,
    center_x: int,
    center_y: int,
    gradient: Float32Array,
    parameters: EdgeTransitionParameters,
) -> _TransitionEstimate:
    gradient_x = np.float32(gradient[0])
    gradient_y = np.float32(gradient[1])
    gradient_squared = np.float32(np.float32(gradient_x * gradient_x) + np.float32(gradient_y * gradient_y))
    gradient_magnitude = math.sqrt(float(gradient_squared))
    if gradient_magnitude < 1e-6:
        return _TransitionEstimate(1, 0.0, None)

    cosine_x = float(gradient_x) / gradient_magnitude
    cosine_y = float(gradient_y) / gradient_magnitude
    return _estimate_edge_transition_along_direction(
        image,
        center_x,
        center_y,
        cosine_x,
        cosine_y,
        parameters,
    )


def _estimate_edge_transition_along_direction(
    image: Float32Array,
    center_x: int,
    center_y: int,
    cosine_x: float,
    cosine_y: float,
    parameters: EdgeTransitionParameters,
) -> _TransitionEstimate:
    """Measure one transition along an already established sampling direction."""

    height, width = image.shape
    subset_size = int(parameters.subset_size)
    half_subset = subset_size // 2
    subset_x_start = max(0, center_x - half_subset)
    subset_x_end = min(width, subset_x_start + subset_size)
    subset_x_start = max(0, subset_x_end - subset_size)
    subset_y_start = max(0, center_y - half_subset)
    subset_y_end = min(height, subset_y_start + subset_size)
    subset_y_start = max(0, subset_y_end - subset_size)

    subset = np.zeros((subset_size, subset_size), dtype=np.float32)
    copy_width = min(subset_size, width - subset_x_start)
    copy_height = min(subset_size, height - subset_y_start)
    if copy_width > 0 and copy_height > 0:
        subset[:copy_height, :copy_width] = image[
            subset_y_start : subset_y_start + copy_height,
            subset_x_start : subset_x_start + copy_width,
        ]

    # These three fields are Java floats in the plugin dialog.
    min_fraction = float(np.float32(parameters.min_threshold_criterion))
    max_fraction = float(np.float32(parameters.max_threshold_criterion))
    local_thresholds = compute_thresholds(
        subset,
        threshold_min_fraction=min_fraction,
        threshold_max_fraction=max_fraction,
        bins=256,
    )

    section_length = int(parameters.section_length)
    half_length = section_length // 2
    distances = np.arange(section_length, dtype=np.int64) - half_length + 1
    profile = np.empty(section_length, dtype=np.float64)
    for index, distance in enumerate(distances):
        x_position = center_x + cosine_x * int(distance)
        y_position = center_y + cosine_y * int(distance)
        profile[index] = _bilinear_interpolate(image, x_position, y_position)

    center_index = (section_length - 1) // 2

    local_min_index = 0
    local_min_value = math.inf
    for index in range(center_index + 1):
        if profile[index] < local_min_value:
            local_min_value = float(profile[index])
            local_min_index = index

    local_max_index = center_index
    local_max_value = -math.inf
    for index in range(center_index, section_length):
        if profile[index] > local_max_value:
            local_max_value = float(profile[index])
            local_max_index = index

    half_aperture = parameters.min_max_aperture // 2
    min_start = local_min_index - half_aperture + 1
    min_end = local_min_index + half_aperture + 1
    if min_start < 0:
        shift = -min_start
        min_start += shift
        min_end += shift

    min_sum = 0.0
    min_count = 0
    for index in range(min_start, min(min_end, section_length)):
        min_sum += float(profile[index])
        min_count += 1
    min_value_mean = min_sum / min_count

    max_start = local_max_index - half_aperture + 1
    max_end = local_max_index + half_aperture + 1
    if max_end > section_length:
        shift = max_end - section_length
        max_start -= shift
        max_end -= shift

    max_sum = 0.0
    max_count = 0
    for index in range(max_start, min(max_end, section_length)):
        max_sum += float(profile[index])
        max_count += 1
    max_value_mean = max_sum / max_count

    error_flag = 0
    if not (math.isfinite(local_thresholds.min_threshold) and math.isfinite(local_thresholds.max_threshold)):
        # A uniform subset has no intensity range and so no thresholds. Comparisons with NaN are
        # false, which would pass both criteria and measure a zero-width "transition": both criteria
        # fail instead, as in the 3D tool.
        error_flag = 3
    else:
        if min_value_mean > local_thresholds.min_threshold:
            error_flag += 1
        if max_value_mean < local_thresholds.max_threshold:
            error_flag += 2
    if error_flag != 0:
        return _TransitionEstimate(error_flag, 0.0, profile)

    transition_min = min_value_mean + parameters.lower_bound * (max_value_mean - min_value_mean)
    transition_max = min_value_mean + parameters.upper_bound * (max_value_mean - min_value_mean)

    upper_index = center_index
    while upper_index < section_length - 1 and profile[upper_index] < transition_max:
        upper_index += 1
    if upper_index >= section_length - 1:
        return _TransitionEstimate(4, 0.0, profile)

    if abs(profile[upper_index] - profile[upper_index - 1]) < 1e-9:
        upper_position = float(distances[upper_index])
    else:
        upper_position = float(distances[upper_index - 1]) + (
            (transition_max - profile[upper_index - 1])
            * (distances[upper_index] - distances[upper_index - 1])
            / (profile[upper_index] - profile[upper_index - 1])
        )

    lower_index = center_index
    while lower_index > 0 and profile[lower_index] > transition_min:
        lower_index -= 1
    if lower_index <= 0:
        return _TransitionEstimate(4, 0.0, profile)

    if abs(profile[lower_index] - profile[lower_index + 1]) < 1e-9:
        lower_position = float(distances[lower_index])
    else:
        lower_position = float(distances[lower_index + 1]) + (
            (transition_min - profile[lower_index + 1])
            * (distances[lower_index] - distances[lower_index + 1])
            / (profile[lower_index] - profile[lower_index + 1])
        )

    transition_distance = abs(upper_position - lower_position)
    low_limit = float(np.float32(parameters.transition_low_limit))
    high_limit = float(np.float32(parameters.transition_high_limit))
    if transition_distance < low_limit:
        error_flag += 4
    if transition_distance > high_limit:
        error_flag += 8
    if math.isnan(transition_distance):
        error_flag += 16
    return _TransitionEstimate(error_flag, transition_distance, profile)


def _empty_result(
    *,
    section_length: int,
    initial_count: int,
    filtered_count: int,
    analyzed_count: int,
    gradient_threshold_absolute: float,
    roi: ROI,
    source_shape: tuple[int, int],
) -> EdgeTransitionResult:
    return EdgeTransitionResult(
        x_selected=np.empty(0, dtype=np.int64),
        y_selected=np.empty(0, dtype=np.int64),
        cos_x_selected=np.empty(0, dtype=np.float64),
        cos_y_selected=np.empty(0, dtype=np.float64),
        transition_distances_px=np.empty(0, dtype=np.float64),
        intensity_profiles=np.empty((0, section_length), dtype=np.float64),
        mean_transition_px=0.0,
        std_transition_px=0.0,
        min_transition_px=0.0,
        max_transition_px=0.0,
        initial_edge_count=initial_count,
        selected_edge_count=filtered_count,
        analyzed_count=analyzed_count,
        valid_count=0,
        gradient_threshold_absolute=gradient_threshold_absolute,
        roi=roi,
        source_shape=source_shape,
    )


def _java_stream_mean(values: Sequence[float]) -> float:
    """Sequential compensated sum used by Java DoubleStream.average()."""

    compensated_sum = 0.0
    compensation = 0.0
    simple_sum = 0.0
    count = 0
    for raw_value in values:
        value = float(raw_value)
        adjusted = value - compensation
        updated = compensated_sum + adjusted
        compensation = (updated - compensated_sum) - adjusted
        compensated_sum = updated
        simple_sum += value
        count += 1
    final_sum = compensated_sum - compensation
    if math.isnan(final_sum) and math.isinf(simple_sum):
        final_sum = simple_sum
    return final_sum / count


def _require_finite_pixels(float_image: Float32Array) -> None:
    """Refuse NaN and infinite pixels in the analysed region.

    One such pixel makes the gradient threshold NaN, and every comparison with it false: the analysis
    would report "no edges" for an image full of them.
    """
    finite = np.isfinite(float_image)
    if not finite.all():
        count = int(float_image.size - np.count_nonzero(finite))
        raise ValueError(
            f"The analysed region has {count} NaN or infinite pixel(s); "
            "the edge-transition analysis needs finite values everywhere."
        )


def analyze_edge_transitions(
    image: ArrayLike,
    parameters: EdgeTransitionParameters | None = None,
    roi: Sequence[int] | None = None,
) -> EdgeTransitionResult:
    """Run the fibsem-fiji v1.6.1 edge-transition algorithm on one image.

    Parameters
    ----------
    image:
        Two-dimensional grayscale array. It is converted to float32 exactly as
        ImageJ's ``convertToFloatProcessor`` does for standard TIFF types.
    parameters:
        Algorithm parameters. Defaults mirror the current Fiji dialog (with a
        1 nm pixel size for ordinary TIFF input).
    roi:
        Optional rectangular ``(x, y, width, height)`` ROI. Analysis coordinates
        are ROI-local, matching the Fiji ResultsTable; ``result.x_image`` and
        ``result.y_image`` add the ROI offset.
    """

    settings = parameters or EdgeTransitionParameters()
    settings.validate()
    source = np.asarray(image)
    if source.ndim != 2:
        raise ValueError(f"Expected a 2D grayscale image, got shape {source.shape}")
    source_shape = (int(source.shape[0]), int(source.shape[1]))
    float_image, normalized_roi = crop_to_roi(source, roi)
    _require_finite_pixels(float_image)
    height, width = float_image.shape

    gradient_x, gradient_y = compute_gradient_components(float_image)
    gradient_magnitude = compute_gradient_magnitude(gradient_x, gradient_y)
    absolute_threshold = compute_gradient_threshold(gradient_magnitude, settings.gradient_threshold)

    half_subset = settings.subset_size // 2
    if height <= 2 * half_subset or width <= 2 * half_subset:
        return _empty_result(
            section_length=int(settings.section_length),
            initial_count=0,
            filtered_count=0,
            analyzed_count=0,
            gradient_threshold_absolute=absolute_threshold,
            roi=normalized_roi,
            source_shape=source_shape,
        )

    interior = gradient_magnitude[
        half_subset : height - half_subset,
        half_subset : width - half_subset,
    ]
    local_y, local_x = np.nonzero(interior > np.float32(absolute_threshold))
    x_candidates = np.asarray(local_x + half_subset, dtype=np.int64)
    y_candidates = np.asarray(local_y + half_subset, dtype=np.int64)
    candidate_gradients = gradient_magnitude[y_candidates, x_candidates]
    initial_count = int(x_candidates.size)

    if initial_count == 0:
        return _empty_result(
            section_length=int(settings.section_length),
            initial_count=0,
            filtered_count=0,
            analyzed_count=0,
            gradient_threshold_absolute=absolute_threshold,
            roi=normalized_roi,
            source_shape=source_shape,
        )

    # Arrays.sort(Object[], comparator) is stable. Negation plus NumPy's stable
    # sort preserves the original row-major order for equal gradient values.
    order = np.argsort(-candidate_gradients, kind="stable")
    x_sorted = x_candidates[order]
    y_sorted = y_candidates[order]

    if settings.exclude_center:
        center_x = width // 2
        center_y = height // 2
        keep = np.empty(x_sorted.size, dtype=bool)
        for index, (x, y) in enumerate(zip(x_sorted, y_sorted, strict=True)):
            distance = math.sqrt(float((int(x) - center_x) ** 2 + (int(y) - center_y) ** 2))
            keep[index] = distance > settings.center_exclusion_radius
        x_sorted = x_sorted[keep]
        y_sorted = y_sorted[keep]

    x_centers, y_centers, center_gradients = _select_edge_centers(
        x_sorted,
        y_sorted,
        gradient_x,
        gradient_y,
        settings.neighbor_exclusion_radius,
    )
    filtered_count = int(x_centers.size)
    if filtered_count == 0:
        return _empty_result(
            section_length=int(settings.section_length),
            initial_count=initial_count,
            filtered_count=0,
            analyzed_count=0,
            gradient_threshold_absolute=absolute_threshold,
            roi=normalized_roi,
            source_shape=source_shape,
        )

    valid_x: list[int] = []
    valid_y: list[int] = []
    valid_cos_x: list[float] = []
    valid_cos_y: list[float] = []
    valid_distances: list[float] = []
    valid_profiles: list[Float64Array] = []

    for center_x, center_y, gradient in zip(x_centers, y_centers, center_gradients, strict=True):
        estimate = _estimate_edge_transition(
            float_image,
            int(center_x),
            int(center_y),
            gradient,
            settings,
        )
        if estimate.error_flag != 0:
            continue

        gradient_component_x = np.float32(gradient[0])
        gradient_component_y = np.float32(gradient[1])
        gradient_squared = np.float32(
            np.float32(gradient_component_x * gradient_component_x)
            + np.float32(gradient_component_y * gradient_component_y)
        )
        gradient_length = math.sqrt(float(gradient_squared))
        valid_x.append(int(center_x))
        valid_y.append(int(center_y))
        valid_cos_x.append(float(gradient_component_x) / gradient_length)
        valid_cos_y.append(float(gradient_component_y) / gradient_length)
        valid_distances.append(estimate.transition_distance)
        assert estimate.intensity_profile is not None
        valid_profiles.append(estimate.intensity_profile)

    valid_count = len(valid_x)
    if valid_count == 0:
        return _empty_result(
            section_length=int(settings.section_length),
            initial_count=initial_count,
            filtered_count=filtered_count,
            analyzed_count=filtered_count,
            gradient_threshold_absolute=absolute_threshold,
            roi=normalized_roi,
            source_shape=source_shape,
        )

    distances_array = np.asarray(valid_distances, dtype=np.float64)
    mean_transition = _java_stream_mean(valid_distances)
    squared_deviation_sum = 0.0
    for value in valid_distances:
        difference = value - mean_transition
        squared_deviation_sum += difference * difference
    if valid_count == 1:
        std_transition = math.nan
    else:
        std_transition = math.sqrt(squared_deviation_sum / (valid_count - 1))

    return EdgeTransitionResult(
        x_selected=np.asarray(valid_x, dtype=np.int64),
        y_selected=np.asarray(valid_y, dtype=np.int64),
        cos_x_selected=np.asarray(valid_cos_x, dtype=np.float64),
        cos_y_selected=np.asarray(valid_cos_y, dtype=np.float64),
        transition_distances_px=distances_array,
        intensity_profiles=np.stack(valid_profiles).astype(np.float64, copy=False),
        mean_transition_px=mean_transition,
        std_transition_px=std_transition,
        min_transition_px=float(min(valid_distances)),
        max_transition_px=float(max(valid_distances)),
        initial_edge_count=initial_count,
        selected_edge_count=filtered_count,
        analyzed_count=filtered_count,
        valid_count=valid_count,
        gradient_threshold_absolute=absolute_threshold,
        roi=normalized_roi,
        source_shape=source_shape,
    )


def _reference_coordinate_array(values: ArrayLike, name: str) -> IntArray:
    raw = np.asarray(values)
    if raw.ndim != 1:
        raise ValueError(f"{name} must be a one-dimensional array")
    if np.issubdtype(raw.dtype, np.bool_):
        raise TypeError(f"{name} must contain integer coordinates")
    try:
        converted = np.asarray(raw, dtype=np.int64)
    except (TypeError, ValueError, OverflowError) as error:
        raise TypeError(f"{name} must contain integer coordinates") from error
    if not np.all(raw == converted):
        raise TypeError(f"{name} must contain integer coordinates")
    return converted


def analyze_edge_transitions_at_fixed_geometry(
    image: ArrayLike,
    x_reference: ArrayLike,
    y_reference: ArrayLike,
    cos_x_reference: ArrayLike,
    cos_y_reference: ArrayLike,
    parameters: EdgeTransitionParameters | None = None,
    roi: Sequence[int] | None = None,
) -> FixedGeometryTransitionResult:
    """Measure transitions without detecting or redirecting reference edges."""

    settings = parameters or EdgeTransitionParameters()
    settings.validate()
    source = np.asarray(image)
    if source.ndim != 2:
        raise ValueError(f"Expected a 2D grayscale image, got shape {source.shape}")
    source_shape = (int(source.shape[0]), int(source.shape[1]))
    float_image, normalized_roi = crop_to_roi(source, roi)
    _require_finite_pixels(float_image)
    height, width = float_image.shape

    x_values = _reference_coordinate_array(x_reference, "x_reference")
    y_values = _reference_coordinate_array(y_reference, "y_reference")
    cosine_x = np.asarray(cos_x_reference, dtype=np.float64)
    cosine_y = np.asarray(cos_y_reference, dtype=np.float64)
    arrays = (x_values, y_values, cosine_x, cosine_y)
    if any(array.ndim != 1 for array in arrays):
        raise ValueError("Reference coordinate and direction arrays must be 1D")
    reference_count = int(x_values.size)
    if any(array.size != reference_count for array in arrays[1:]):
        raise ValueError("Reference coordinate and direction lengths must match")
    if reference_count:
        if np.any(x_values < 0) or np.any(x_values >= width) or np.any(y_values < 0) or np.any(y_values >= height):
            raise ValueError("Reference coordinates fall outside the selected ROI")
        direction_lengths = np.hypot(cosine_x, cosine_y)
        if not np.all(np.isfinite(direction_lengths)):
            raise ValueError("Reference directions must be finite")
        if not np.allclose(
            direction_lengths,
            1.0,
            rtol=0.0,
            atol=1e-6,
        ):
            raise ValueError("Reference directions must be unit vectors")

    section_length = int(settings.section_length)
    transition_distances = np.full(reference_count, math.nan, dtype=np.float64)
    profiles = np.full(
        (reference_count, section_length),
        math.nan,
        dtype=np.float64,
    )
    error_flags = np.zeros(reference_count, dtype=np.int64)

    for index in range(reference_count):
        estimate = _estimate_edge_transition_along_direction(
            float_image,
            int(x_values[index]),
            int(y_values[index]),
            float(cosine_x[index]),
            float(cosine_y[index]),
            settings,
        )
        error_flags[index] = estimate.error_flag
        if estimate.intensity_profile is not None:
            profiles[index] = estimate.intensity_profile
        if estimate.error_flag == 0:
            transition_distances[index] = estimate.transition_distance

    return FixedGeometryTransitionResult(
        x_reference=x_values,
        y_reference=y_values,
        cos_x_reference=cosine_x,
        cos_y_reference=cosine_y,
        transition_distances_px=transition_distances,
        intensity_profiles=profiles,
        error_flags=error_flags,
        roi=normalized_roi,
        source_shape=source_shape,
    )


def fixed_geometry_valid_result(
    fixed_result: FixedGeometryTransitionResult,
) -> EdgeTransitionResult:
    """Return the valid fixed-geometry rows in the standard result structure."""

    reference_count = fixed_result.reference_count
    valid_mask = fixed_result.valid_mask
    valid_count = int(np.count_nonzero(valid_mask))
    section_length = int(fixed_result.intensity_profiles.shape[1])
    if valid_count == 0:
        return _empty_result(
            section_length=section_length,
            initial_count=reference_count,
            filtered_count=reference_count,
            analyzed_count=reference_count,
            gradient_threshold_absolute=math.nan,
            roi=fixed_result.roi,
            source_shape=fixed_result.source_shape,
        )

    distances = np.asarray(
        fixed_result.transition_distances_px[valid_mask],
        dtype=np.float64,
    )
    mean_transition = _java_stream_mean(distances)
    squared_deviation_sum = 0.0
    for value in distances:
        difference = float(value) - mean_transition
        squared_deviation_sum += difference * difference
    std_transition = math.nan if valid_count == 1 else math.sqrt(squared_deviation_sum / (valid_count - 1))
    return EdgeTransitionResult(
        x_selected=fixed_result.x_reference[valid_mask],
        y_selected=fixed_result.y_reference[valid_mask],
        cos_x_selected=fixed_result.cos_x_reference[valid_mask],
        cos_y_selected=fixed_result.cos_y_reference[valid_mask],
        transition_distances_px=distances,
        intensity_profiles=fixed_result.intensity_profiles[valid_mask],
        mean_transition_px=mean_transition,
        std_transition_px=std_transition,
        min_transition_px=float(np.min(distances)),
        max_transition_px=float(np.max(distances)),
        initial_edge_count=reference_count,
        selected_edge_count=reference_count,
        analyzed_count=reference_count,
        valid_count=valid_count,
        gradient_threshold_absolute=math.nan,
        roi=fixed_result.roi,
        source_shape=fixed_result.source_shape,
    )


def _normalize_angle(angle: float) -> float:
    while angle > math.pi:
        angle -= 2.0 * math.pi
    while angle < -math.pi:
        angle += 2.0 * math.pi
    return angle


def _ellipse_initial_guess(theta: Float64Array, transitions: Float64Array, mean_transition: float) -> Float64Array:
    number_of_bins = 36
    bin_sums = np.zeros(number_of_bins, dtype=np.float64)
    bin_counts = np.zeros(number_of_bins, dtype=np.int64)
    for angle, transition in zip(theta, transitions, strict=True):
        adjusted_angle = float(angle)
        if adjusted_angle < 0.0:
            adjusted_angle += 2.0 * math.pi
        bin_index = int(adjusted_angle / (2.0 * math.pi) * number_of_bins)
        if bin_index >= number_of_bins:
            bin_index = number_of_bins - 1
        bin_sums[bin_index] += float(transition)
        bin_counts[bin_index] += 1

    bin_means = np.full(number_of_bins, mean_transition, dtype=np.float64)
    nonempty = bin_counts > 0
    bin_means[nonempty] = bin_sums[nonempty] / bin_counts[nonempty]

    maximum_bin_mean = -math.inf
    maximum_bin = 0
    for index in range(number_of_bins):
        if bin_counts[index] > 0 and bin_means[index] > maximum_bin_mean:
            maximum_bin_mean = float(bin_means[index])
            maximum_bin = index

    angle_initial = maximum_bin * 2.0 * math.pi / number_of_bins - math.pi
    sorted_means = np.sort(bin_means)
    major_initial = float(sorted_means[int(number_of_bins * 0.8)])
    minor_initial = float(sorted_means[int(number_of_bins * 0.2)])
    if major_initial < minor_initial:
        major_initial, minor_initial = minor_initial, major_initial
        angle_initial += math.pi / 2.0
    return np.asarray(
        [major_initial, minor_initial, _normalize_angle(angle_initial)],
        dtype=np.float64,
    )


def fit_centered_ellipse(result: EdgeTransitionResult) -> EllipseFit | None:
    """Fit the directional ellipse used by the Fiji plugin's direction plot.

    SciPy's Levenberg-Marquardt implementation is used with the same model,
    analytic Jacobian, initial guess, and 2,000-evaluation limit as the Java
    Apache Commons Math fit. Core transition measurements do not depend on this
    optional fit.
    """

    transitions = np.asarray(result.transition_distances_px, dtype=np.float64)
    cosine_x = np.asarray(result.cos_x_selected, dtype=np.float64)
    cosine_y = np.asarray(result.cos_y_selected, dtype=np.float64)
    if transitions.size < 3:
        return None
    if not (
        transitions.size == cosine_x.size == cosine_y.size
        and np.all(np.isfinite(transitions))
        and np.all(transitions > 0.0)
        and np.all(np.isfinite(cosine_x))
        and np.all(np.isfinite(cosine_y))
    ):
        return None

    try:
        from scipy.optimize import least_squares
    except ImportError as error:  # pragma: no cover - exercised in minimal installs
        raise ImportError(
            "Ellipse fitting requires scipy. Install requirements.txt from the edge_transition folder."
        ) from error

    theta = np.arctan2(cosine_y, cosine_x)
    mean_transition = _java_stream_mean(transitions)
    initial_guess = _ellipse_initial_guess(theta, transitions, mean_transition)

    def model(parameters: Float64Array) -> Float64Array:
        major, minor, angle = parameters
        rotated = theta - angle
        cosine = np.cos(rotated)
        sine = np.sin(rotated)
        denominator = np.sqrt((cosine / major) ** 2 + (sine / minor) ** 2)
        return 1.0 / denominator

    def residual(parameters: Float64Array) -> Float64Array:
        return model(parameters) - transitions

    def jacobian(parameters: Float64Array) -> Float64Array:
        major, minor, angle = parameters
        rotated = theta - angle
        cosine = np.cos(rotated)
        sine = np.sin(rotated)
        denominator = np.sqrt((cosine / major) ** 2 + (sine / minor) ** 2)
        denominator_cubed = denominator**3
        output = np.empty((theta.size, 3), dtype=np.float64)
        output[:, 0] = cosine**2 / (major**3 * denominator_cubed)
        output[:, 1] = sine**2 / (minor**3 * denominator_cubed)
        output[:, 2] = sine * cosine * (1.0 / minor**2 - 1.0 / major**2) / denominator_cubed
        return output

    try:
        optimum = least_squares(
            residual,
            initial_guess,
            jac=jacobian,
            method="lm",
            max_nfev=2000,
        )
    except (FloatingPointError, ValueError):
        try:
            optimum = least_squares(
                residual,
                initial_guess,
                jac=jacobian,
                method="trf",
                max_nfev=1000,
            )
        except (FloatingPointError, ValueError):
            return None

    # A fit that stopped at its evaluation limit has not converged: its parameters are where the
    # search happened to be, not an ellipse. The Java fit throws in that case; here there is no fit.
    if not optimum.success:
        return None
    fitted = optimum.x
    if not np.all(np.isfinite(fitted)):
        return None
    major = abs(float(fitted[0]))
    minor = abs(float(fitted[1]))
    angle = float(fitted[2])
    if major < minor:
        major, minor = minor, major
        angle += math.pi / 2.0
    angle = _normalize_angle(angle)
    if major <= 0.0:
        ellipticity = 0.0
    else:
        ellipticity = 1.0 - min(major, minor) / max(major, minor)
    return EllipseFit(major, minor, angle, ellipticity)


__all__ = [
    "EdgeTransitionParameters",
    "EdgeTransitionResult",
    "EllipseFit",
    "FixedGeometryTransitionResult",
    "ROI",
    "UPSTREAM_COMMIT",
    "UPSTREAM_URL",
    "UPSTREAM_VERSION",
    "analyze_edge_transitions",
    "analyze_edge_transitions_at_fixed_geometry",
    "compute_gradient_components",
    "compute_gradient_magnitude",
    "compute_gradient_threshold",
    "compute_thresholds",
    "crop_to_roi",
    "fit_centered_ellipse",
    "fixed_geometry_valid_result",
    "normalize_roi",
]
