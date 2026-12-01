from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np

INPUT_DTYPES = ("uint8", "uint16")
DEFAULT_QUANTILES = (0.0001, 0.9999)


def bits_of(dtype):
    return 8 if np.dtype(dtype) == np.uint8 else 16


def window_of(stack_paths, quantiles=DEFAULT_QUANTILES, workers=8, read=None):
    import tifffile

    read = read or tifffile.imread
    lower, upper = (float(quantiles[0]), float(quantiles[1]))
    if not 0.0 <= lower < upper <= 1.0:
        raise ValueError("Window quantiles must satisfy 0 ≤ lower < upper ≤ 1")

    def counts(path):
        image = read(path)
        if image.dtype != np.uint16:
            raise ValueError(f"Expected a uint16 plane: {path}")
        valid = image[image != 65535]
        return np.bincount(valid, minlength=65536)

    total = np.zeros(65536, dtype=np.int64)
    with ThreadPoolExecutor(max_workers=max(1, int(workers))) as executor:
        for part in executor.map(counts, stack_paths):
            total += part
    n = int(total.sum())
    if n == 0:
        raise ValueError("No valid pixels to set the intensity window: every pixel is 65535")
    cumulative = np.cumsum(total)
    lo = int(np.searchsorted(cumulative, max(1, math.ceil(lower * n)), side="left"))
    hi = int(np.searchsorted(cumulative, max(1, math.ceil(upper * n)), side="left"))
    if hi <= lo:
        raise ValueError(f"The intensity window is empty (both quantiles give {lo}); choose quantiles further apart")
    return lo, hi


def measuring_copy(image, window):
    lo, hi = window
    values = (image.astype(np.float64) - lo) * (254.0 / (hi - lo))
    out = np.clip(np.rint(values), 0, 254).astype(np.uint8)
    out[image == 65535] = 255
    return out


@dataclass(frozen=True)
class Coding:
    dtype: str
    offset: float = 0.0
    scale: float = 1.0
    top: int = 0
    missing: int = 0


def coding(input_bits, bits, window=None):
    if input_bits == 8 and bits == 8:
        return Coding("uint8", top=254, missing=255)
    if input_bits == 8:
        return Coding("uint16", scale=257.0, top=65534, missing=65535)
    if bits == 16:
        return Coding("uint16", top=65534, missing=65535)
    if window is None:
        raise ValueError("16-bit input saved as 8-bit needs its intensity window")
    lo, hi = window
    return Coding("uint8", offset=float(lo), scale=254.0 / (hi - lo), top=254, missing=255)


def intermediate_coding(input_bits):
    return coding(8, 16) if input_bits == 8 else Coding("float32")


def apply(code, values, valid):
    if code.dtype == "float32":
        out = values.astype(np.float32)
        out[~valid] = np.nan
        return out
    if code.offset != 0.0:
        values -= code.offset
    if code.scale != 1.0:
        values *= code.scale
    np.rint(values, out=values)
    np.clip(values, 0, code.top, out=values)
    out = values.astype(code.dtype)
    out[~valid] = code.missing
    return out


def encode_intermediate(values, valid, input_bits):
    return apply(intermediate_coding(input_bits), np.array(values, dtype=np.float64), valid)


def decode_intermediate(plane, input_bits):
    expected = intermediate_coding(input_bits).dtype
    if plane.dtype != np.dtype(expected):
        raise ValueError(f"Expected a {expected} intermediate plane for {input_bits}-bit input, not {plane.dtype}")
    values = plane.astype(np.float64)
    if input_bits == 8:
        values /= 257.0
        return values, plane != 65535
    return values, np.isfinite(plane)


def is_outside(plane):
    if np.issubdtype(plane.dtype, np.floating):
        return ~np.isfinite(plane)
    return plane == np.iinfo(plane.dtype).max
