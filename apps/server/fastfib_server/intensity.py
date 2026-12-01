from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Callable, Iterable

import numpy as np

from fastfib_server.masking import MaskCval, masked_pixels

DEFAULT_QUANTILES = (0.0001, 0.9999)
FLOAT_HISTOGRAM_BINS = 1 << 20


def quantiles_problem(quantiles: tuple[float, float], label: str = "Window quantiles") -> str | None:
    lower, upper = quantiles
    if not (math.isfinite(lower) and math.isfinite(upper) and 0.0 <= lower < upper <= 1.0):
        return f"{label} must be finite and satisfy 0 ≤ lower < upper ≤ 1."
    return None


def output_mask_value(bits: int) -> int:
    return 255 if bits == 8 else 65535


def input_bits(dtype: np.dtype) -> int | None:
    dtype = np.dtype(dtype)
    if dtype in (np.dtype(np.uint8), np.dtype(np.int8)):
        return 8
    if dtype in (np.dtype(np.uint16), np.dtype(np.int16)):
        return 16
    if dtype == np.dtype(np.float32):
        return None
    raise ValueError(f"Unsupported input type {dtype}.")


def default_output_bits(dtype: np.dtype) -> int:
    return input_bits(dtype) or 16


def needs_window(dtype: np.dtype, bits: int) -> bool:
    source = input_bits(dtype)
    return source is None or (source == 16 and bits == 8)


@dataclass(frozen=True)
class Window:
    lo: float
    hi: float
    quantiles: tuple[float, float]
    valid_pixels: int
    clipped_low: int
    clipped_high: int

    def to_dict(self) -> dict:
        total = max(1, self.valid_pixels)
        return {
            "lo": self.lo,
            "hi": self.hi,
            "quantiles": list(self.quantiles),
            "valid_pixels": self.valid_pixels,
            "clipped_low_fraction": self.clipped_low / total,
            "clipped_high_fraction": self.clipped_high / total,
        }


@dataclass(frozen=True)
class Mapping:
    input_dtype: np.dtype
    output_dtype: np.dtype
    bits: int
    mask_value: int
    scale: float
    offset: float
    invert: bool
    window: Window | None

    @property
    def top(self) -> int:
        return self.mask_value - 1

    @property
    def is_identity(self) -> bool:
        return self.output_dtype == self.input_dtype and self.scale == 1.0 and self.offset == 0.0

    def to_dict(self) -> dict:
        return {
            "input_dtype": str(self.input_dtype),
            "output_dtype": str(self.output_dtype),
            "mask_value": self.mask_value,
            "formula": f"clip(rint({self.scale!r}·x + {self.offset!r}), 0, {self.top}); masked → {self.mask_value}",
            "invert": self.invert,
            "window": self.window.to_dict() if self.window is not None else None,
        }


def plan_mapping(dtype: np.dtype, bits: int, *, invert: bool, window: Window | None) -> Mapping:
    dtype = np.dtype(dtype)
    if bits not in (8, 16):
        raise ValueError("Output bit depth must be 8 or 16.")
    mask_value = output_mask_value(bits)
    output_dtype = np.dtype(np.uint8 if bits == 8 else np.uint16)
    if needs_window(dtype, bits):
        if window is None:
            raise ValueError(f"Converting {dtype} to {bits}-bit needs an intensity window.")
        span = window.hi - window.lo
        top = mask_value - 1
        if invert:
            scale, offset = -top / span, window.hi * top / span
        else:
            scale, offset = top / span, -window.lo * top / span
    else:
        info = np.iinfo(dtype)
        full = float((1 << (8 * dtype.itemsize)) - 1)
        if invert:
            scale, offset = -1.0, full + info.min
        else:
            scale, offset = 1.0, -float(info.min)
        if bits == 16 and dtype.itemsize == 1:
            scale, offset = 257.0 * scale, 257.0 * offset
    return Mapping(
        input_dtype=dtype,
        output_dtype=output_dtype,
        bits=bits,
        mask_value=mask_value,
        scale=float(scale),
        offset=float(offset),
        invert=invert,
        window=window,
    )


def integer_tables(mapping: Mapping, cval: MaskCval) -> tuple[np.ndarray, np.ndarray]:
    info = np.iinfo(mapping.input_dtype)
    values = np.arange(info.min, info.max + 1, dtype=np.float64)
    exact = values * mapping.scale + mapping.offset
    final = np.clip(np.rint(exact), 0, mapping.top).astype(mapping.output_dtype)
    unrounded = exact.astype(np.float32)
    if cval is not None and not math.isnan(cval):
        final[int(cval) - info.min] = mapping.mask_value
        unrounded[int(cval) - info.min] = np.nan
    return final, unrounded


def table_index(array: np.ndarray) -> np.ndarray:
    dtype = array.dtype
    if dtype == np.dtype(np.int8):
        return array.view(np.uint8) ^ np.uint8(0x80)
    if dtype == np.dtype(np.int16):
        return array.view(np.uint16) ^ np.uint16(0x8000)
    return array


def to_output_units(array: np.ndarray, mapping: Mapping, cval: MaskCval) -> np.ndarray:
    values = array.astype(np.float64)
    values *= mapping.scale
    values += mapping.offset
    out = values.astype(np.float32)
    masked = masked_pixels(array, cval)
    if masked is not None:
        out[masked] = np.nan
    return out


def finish(values: np.ndarray, mapping: Mapping) -> np.ndarray:
    masked = np.isnan(values)
    np.rint(values, out=values)
    np.clip(values, 0, mapping.top, out=values)
    values[masked] = mapping.mask_value
    return values.astype(mapping.output_dtype)


def saturating_input(mapping: Mapping, cval: MaskCval) -> int | None:
    if mapping.window is not None:
        return None
    info = np.iinfo(mapping.input_dtype)
    for value in (info.min, info.max):
        if value * mapping.scale + mapping.offset >= mapping.mask_value:
            if cval is not None and not math.isnan(cval) and int(cval) == value:
                return None
            return value
    return None


def _quantile_index(counts: np.ndarray, total: int, q: float) -> int:
    cumulative = np.cumsum(counts)
    target = max(1, math.ceil(q * total))
    return int(np.searchsorted(cumulative, target, side="left"))


def compute_window(
    read_crop: Callable[[int], np.ndarray],
    count: int,
    *,
    dtype: np.dtype,
    cval: MaskCval,
    quantiles: tuple[float, float],
    workers: int,
    stop: Callable[[], bool] = lambda: False,
) -> Window:
    lower_q, upper_q = (float(quantiles[0]), float(quantiles[1]))
    if not (0.0 <= lower_q < upper_q <= 1.0):
        raise ValueError("Quantiles must satisfy 0 ≤ lower < upper ≤ 1.")
    dtype = np.dtype(dtype)

    def valid_values(index: int) -> np.ndarray:
        if stop():
            raise InterruptedError("Stopped.")
        crop = read_crop(index)
        masked = masked_pixels(crop, cval)
        return crop.ravel() if masked is None else crop[~masked]

    def per_slice(function: Callable[[int], object]) -> Iterable:
        with ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
            yield from executor.map(function, range(count))

    if np.issubdtype(dtype, np.integer):
        info = np.iinfo(dtype)
        counts = np.zeros(info.max - info.min + 1, dtype=np.int64)
        for part in per_slice(lambda i: np.bincount(table_index(valid_values(i)), minlength=counts.size)):
            counts += part
        total = int(counts.sum())
        if total == 0:
            raise ValueError("No valid pixels to set the intensity window: every pixel is masked.")
        lo_index = _quantile_index(counts, total, lower_q)
        hi_index = _quantile_index(counts, total, upper_q)
        lo, hi = float(info.min + lo_index), float(info.min + hi_index)
        clipped_low, clipped_high = int(counts[:lo_index].sum()), int(counts[hi_index + 1 :].sum())
    else:
        extremes = [
            (float(values.min()), float(values.max())) if values.size else None for values in per_slice(valid_values)
        ]
        present = [item for item in extremes if item is not None]
        if not present:
            raise ValueError("No valid pixels to set the intensity window: every pixel is masked.")
        low, high = min(item[0] for item in present), max(item[1] for item in present)
        if high <= low:
            raise ValueError(f"The intensity window is empty: every valid pixel has the value {low}.")
        width = (high - low) / FLOAT_HISTOGRAM_BINS

        def histogram(index: int) -> np.ndarray:
            values = valid_values(index).astype(np.float64)
            bins = np.minimum(((values - low) / width).astype(np.int64), FLOAT_HISTOGRAM_BINS - 1)
            return np.bincount(bins, minlength=FLOAT_HISTOGRAM_BINS)

        counts = np.zeros(FLOAT_HISTOGRAM_BINS, dtype=np.int64)
        for part in per_slice(histogram):
            counts += part
        total = int(counts.sum())
        lo_index = _quantile_index(counts, total, lower_q)
        hi_index = _quantile_index(counts, total, upper_q)
        lo, hi = low + (lo_index + 0.5) * width, low + (hi_index + 0.5) * width
        lo, hi = (low, hi) if lower_q == 0.0 else (lo, hi)
        lo, hi = (lo, high) if upper_q == 1.0 else (lo, hi)
        clipped_low, clipped_high = int(counts[:lo_index].sum()), int(counts[hi_index + 1 :].sum())

    if hi <= lo:
        raise ValueError(
            f"The intensity window is empty (lower and upper quantile both give {lo}); choose quantiles further apart."
        )
    return Window(
        lo=lo,
        hi=hi,
        quantiles=(lower_q, upper_q),
        valid_pixels=total,
        clipped_low=clipped_low,
        clipped_high=clipped_high,
    )
