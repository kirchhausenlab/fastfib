"""The input mask value ("Mask cval") of Preprocess: which pixels of a source TIFF are masked.

A cval is a number (pixels equal to it are masked), NaN (float data only: non-finite pixels
are masked), or None ("No mask": nothing is masked by value). For float data, NaN and ±Inf
are always masked, whatever the cval.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

MaskCval = float | None


def parse_mask_cval(value: Any) -> MaskCval:
    """A cval from a request: a number, "nan", or None / "" / "none" for "No mask"."""
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError("Mask cval must be a number, NaN, or empty for no mask.")
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip()
    if text.casefold() in {"", "none"}:
        return None
    if text.casefold() == "nan":
        return math.nan
    try:
        return float(text)
    except ValueError as exc:
        raise ValueError(f"Mask cval must be a number, NaN, or empty for no mask; got {text!r}.") from exc


def check_mask_cval(cval: MaskCval, dtype: np.dtype | str) -> None:
    """Refuse a cval that cannot occur in data of ``dtype`` (rather than silently clamping it)."""
    if cval is None:
        return
    dtype = np.dtype(dtype)
    if np.issubdtype(dtype, np.integer):
        info = np.iinfo(dtype)
        if math.isnan(cval) or not float(cval).is_integer() or not info.min <= cval <= info.max:
            raise ValueError(
                f"Mask cval {format_mask_cval(cval)} cannot occur in {dtype} data "
                f"(whole numbers from {info.min} to {info.max})."
            )


def check_mask_cval_for_tiff(cval: MaskCval, path: Path) -> None:
    """``check_mask_cval`` against the type of a TIFF's first page."""
    import tifffile

    with tifffile.TiffFile(path) as tif:
        dtype = tif.pages[0].dtype
    check_mask_cval(cval, dtype)


def format_mask_cval(cval: MaskCval) -> str:
    if cval is None:
        return "none"
    if math.isnan(cval):
        return "NaN"
    return str(int(cval)) if float(cval).is_integer() else repr(float(cval))


def masked_pixels(array: np.ndarray, cval: MaskCval) -> np.ndarray | None:
    """Boolean mask of the masked pixels of ``array``, or None when no pixel can be masked."""
    if np.issubdtype(array.dtype, np.floating):
        masked = ~np.isfinite(array)
        if cval is not None and not math.isnan(cval):
            masked |= array == cval
        return masked
    if cval is None or math.isnan(cval):
        return None
    return array == cval
