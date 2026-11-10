"""Row fields: dense per-row displacements from strip vectors, and the exact inverse sampler."""

import numpy as np

from scipy.ndimage import map_coordinates


def dense_field(centers, vectors, height):
    """Per-row field interpolated linearly between strip centers; raises ValueError if it folds."""
    centers = np.asarray(centers, float)
    vectors = np.asarray(vectors, float)
    field = np.column_stack([np.interp(np.arange(height), centers, vectors[:, k]) for k in range(2)])
    if not np.isfinite(field).all() or np.any(np.diff(np.arange(height) + field[:, 0]) <= 0):
        raise ValueError("Field folds or contains nonfinite values")
    return field


def sample_field(image, mask, field, y, x):
    """Inverse sample: align contributing raw rows in X before mixing them in Y.

    Source row r maps to output Y=r+field[r,0], X=x+field[r,1].
    Mask is already eroded; it may additionally restrict samples to checking pixels.
    """
    image = np.asarray(image)
    field = np.asarray(field, dtype=float)
    if image.ndim != 2 or np.shape(mask) != image.shape:
        raise ValueError("Equal-shaped 2D image and source validity mask required")
    h = image.shape[0]
    if field.shape != (h, 2) or not np.isfinite(field).all():
        raise ValueError("One finite YX vector per source row required")
    mapped = np.arange(h) + field[:, 0]
    if np.any(np.diff(mapped) <= 0):
        raise ValueError("Vertical mapping must preserve row order")
    yy, xx = np.broadcast_arrays(np.asarray(y, float), np.asarray(x, float))
    shape = yy.shape
    sy = np.interp(yy.ravel(), mapped, np.arange(h), left=np.nan, right=np.nan)
    valid = np.isfinite(sy) & np.isfinite(xx.ravel())
    sy = np.nan_to_num(sy, nan=-1)
    xflat = np.nan_to_num(xx.ravel(), nan=-1, posinf=-1, neginf=-1)
    lo = np.floor(sy).astype(int)
    fraction = sy - lo
    values = np.zeros(sy.shape, dtype=float)
    for row, weight in [(lo, 1 - fraction), (lo + 1, fraction)]:
        index = np.clip(row, 0, h - 1)
        sx = xflat - field[index, 1]
        points = np.array([row, sx])
        values += weight * map_coordinates(
            image,
            points,
            order=1,
            output=np.float64,
            mode="constant",
            cval=0,
            prefilter=False,
        )
        supported = (
            map_coordinates(
                mask,
                points,
                order=1,
                output=np.float64,
                mode="constant",
                cval=0,
                prefilter=False,
            )
            >= 1 - 1e-9
        )
        valid &= supported | (weight <= 1e-12)
    return values.reshape(shape), valid.reshape(shape)
