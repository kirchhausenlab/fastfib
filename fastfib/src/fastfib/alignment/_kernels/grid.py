"""Exact dynamic programs for the starting row path through per-strip score surfaces."""

import numpy as np


def optimize(scores, centers, strength, min_scale=0.05):
    """Exact grid dynamic program, separable absolute XY penalties, monotone vertical map."""
    bands, ny, nx = scores.shape
    previous = scores[0].astype(float)
    back = np.empty((bands, ny, nx), np.int32)
    identity = np.arange(ny * nx, dtype=np.int32).reshape(ny, nx)
    for row, spacing in enumerate(np.diff(centers), 1):
        value = previous.copy()
        origin = identity.copy()
        k = strength / spacing
        for x in range(1, nx):
            take = value[:, x - 1] - k > value[:, x]
            value[take, x] = value[take, x - 1] - k
            origin[take, x] = origin[take, x - 1]
        for x in range(nx - 2, -1, -1):
            take = value[:, x + 1] - k > value[:, x]
            value[take, x] = value[take, x + 1] - k
            origin[take, x] = origin[take, x + 1]
        out = value.copy()
        idx = origin.copy()
        for y in range(1, ny):
            take = out[y - 1] - k > out[y]
            out[y, take] = out[y - 1, take] - k
            idx[y, take] = idx[y - 1, take]
        limit = int(np.floor((1 - min_scale) * spacing))
        for d in range(1, min(limit + 1, ny)):
            proposed = value[d:] - k * d
            take = proposed > out[:-d]
            out[:-d][take] = proposed[take]
            idx[:-d][take] = origin[d:][take]
        previous = out + scores[row]
        back[row] = idx
    path = np.empty(bands, np.int32)
    path[-1] = previous.argmax()
    for i in range(bands - 1, 0, -1):
        path[i - 1] = back[i].flat[path[i]]
    return np.column_stack(np.unravel_index(path, (ny, nx)))


def optimize_fast(scores, centers, strength, min_scale=0.05):
    """The program of ``optimize`` with running maxima instead of sweeps, pixel by pixel.

    The same maximisation; sums are formed in another order, so equal-valued paths may be told apart
    differently. Used only where the result is screened, never for a field that is applied.
    """
    bands, ny, nx = scores.shape
    previous = scores[0].astype(float)
    back = np.empty((bands, ny, nx), np.int32)
    xs = np.arange(nx)
    ys = np.arange(ny)[:, None]
    flat = (np.arange(ny) * nx)[:, None]
    for row, spacing in enumerate(np.diff(centers), 1):
        k = strength / spacing
        weighted = previous + k * xs
        prefix = np.maximum.accumulate(weighted, 1)
        origin = np.maximum.accumulate(np.where(weighted >= prefix, xs, -1), 1)
        value = prefix - k * xs
        weighted = previous - k * xs
        suffix = np.maximum.accumulate(weighted[:, ::-1], 1)[:, ::-1]
        other = np.minimum.accumulate(np.where(weighted >= suffix, xs, nx)[:, ::-1], 1)[:, ::-1]
        proposed = suffix + k * xs
        take = proposed > value
        value[take] = proposed[take]
        origin[take] = other[take]
        origin = (origin + flat).astype(np.int32)
        weighted = value + k * ys
        prefix = np.maximum.accumulate(weighted, 0)
        source = np.maximum.accumulate(np.where(weighted >= prefix, ys, -1), 0)
        out = prefix - k * ys
        idx = np.take_along_axis(origin, source, 0)
        limit = int(np.floor((1 - min_scale) * spacing))
        for d in range(1, min(limit + 1, ny)):
            proposed = value[d:] - k * d
            take = proposed > out[:-d]
            out[:-d][take] = proposed[take]
            idx[:-d][take] = origin[d:][take]
        previous = out + scores[row]
        back[row] = idx
    path = np.empty(bands, np.int32)
    path[-1] = previous.argmax()
    for i in range(bands - 1, 0, -1):
        path[i - 1] = back[i].flat[path[i]]
    return np.column_stack(np.unravel_index(path, (ny, nx)))
