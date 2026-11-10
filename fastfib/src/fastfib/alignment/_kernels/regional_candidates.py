"""Integer candidate shifts of a slice pair, the sampled pixels they are checked on, and their NCC.

The candidates are every whole-pixel shift within a radius of the proposed movements. The checking
samples are drawn from the pixels valid under every candidate, spread over 4 x 4 spatial regions.
"""

from ..numerics import valid_mask, erode_mask

import numpy as np

from scipy.ndimage import map_coordinates

from .fractional_alignment import refine_minimum


class InsufficientSupport(ValueError):
    """Valid inputs do not contain enough shared signal to estimate a movement."""


def candidate_grid(centers, radius=3):
    """Every whole-pixel shift within ``radius`` of a rounded center, sorted, without repeats."""
    centers = np.asarray(centers, float)
    if centers.ndim != 2 or centers.shape[1] != 2 or not np.isfinite(centers).all():
        raise ValueError("Finite YX candidate centers required")
    return np.array(
        sorted(
            {
                (int(y + dy), int(x + dx))
                for y, x in np.rint(centers).astype(int)
                for dy in range(-radius, radius + 1)
                for dx in range(-radius, radius + 1)
            }
        )
    )


def common_samples(images, candidates, seed=619, per_region=512, support_centers=None):
    """Training and checking samples (y, x, region) of pixels valid under every candidate shift."""
    if len(images) != 2 or any(len(c) != 2 for c in images):
        raise ValueError("Two channels, two planes required")
    shape = images[0][0].shape
    if any(a.shape != shape or a.dtype != np.uint8 for c in images for a in c):
        raise ValueError("Shared uint8 image grids required")
    masks = [[valid_mask(a) for a in c] for c in images]
    valid = masks[0][0] & masks[1][0]
    ids = np.flatnonzero(valid)
    if len(ids) < 512:
        raise InsufficientSupport("Insufficient valid reference pixels")
    rng = np.random.default_rng(seed)
    if len(ids) > 131072:
        ids = rng.choice(ids, 131072, replace=False)
    y, x = np.unravel_index(ids, shape)
    bounds = (int(y.min()), int(y.max()) + 1, int(x.min()), int(x.max()) + 1)
    moving = masks[0][1] & masks[1][1]
    if support_centers is not None:
        if not np.array_equal(candidate_grid(support_centers, 3), candidates):
            raise ValueError("Support centers must describe exactly the scored candidates")
        # Min over a union of 7x7 candidate squares equals min over their centers
        # after one 7x7 erosion. This retains precisely the same common pixels.
        moving = erode_mask(moving, size=7)
        support_offsets = np.unique(np.rint(support_centers).astype(int), axis=0)
    else:
        support_offsets = candidates
    common = np.ones(len(y), bool)
    for dy, dx in support_offsets:
        yy, xx = y - dy, x - dx
        ok = (yy >= 1) & (yy < shape[0] - 1) & (xx >= 1) & (xx < shape[1] - 1)
        ii = np.flatnonzero(ok)
        ok[ii] &= moving[yy[ii], xx[ii]]
        common &= ok
    y, x = y[common], x[common]
    y0, y1, x0, x1 = bounds
    region = np.minimum((y - y0) * 4 // (y1 - y0), 3) * 4 + np.minimum((x - x0) * 4 // (x1 - x0), 3)
    train = []
    test = []
    groups = []
    for g in range(16):
        ids = np.flatnonzero(region == g)
        rng.shuffle(ids)
        n = min(per_region, len(ids) // 2)
        if n < 64:
            continue
        train.extend(ids[:n])
        test.extend(ids[n : 2 * n])
        groups.extend([g] * n)
    if len(set(groups)) < 4:
        raise InsufficientSupport("Fewer than four spatial regions have shared candidate support")
    return [(y[np.array(t)], x[np.array(t)], np.array(groups)) for t in [train, test]], dict(
        bounds_yxyx=bounds,
        common_pixels=len(y),
        samples_per_half=len(train),
        regions=len(set(groups)),
        seed=seed,
    )


def ncc_rows(a, b):
    """NCC along the last axis; NaN where either side is constant."""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    a = a - a.mean(-1, keepdims=True)
    b = b - b.mean(-1, keepdims=True)
    den = np.sqrt(np.sum(a * a, axis=-1) * np.sum(b * b, axis=-1))
    return np.divide(np.sum(a * b, axis=-1), den, out=np.full_like(den, np.nan), where=den > 1e-10)


def score_candidates(images, candidates, sample):
    """NCC of every candidate on ``sample``, per channel: by region [channel, candidate, region] and pooled."""
    y, x, groups = sample
    gids = np.unique(groups)
    region = np.empty((2, len(candidates), len(gids)))
    pooled = np.empty((2, len(candidates)))
    for c, (a, b) in enumerate(images):
        av = a[y, x].astype(float)
        moving = b if np.issubdtype(candidates.dtype, np.integer) else np.asarray(b, float)
        for start in range(0, len(candidates), 32):
            shifts = candidates[start : start + 32]
            yy = y[None, :] - shifts[:, 0, None]
            xx = x[None, :] - shifts[:, 1, None]
            if np.issubdtype(candidates.dtype, np.integer):
                bv = b[yy, xx].astype(float)
            else:
                bv = map_coordinates(
                    moving,
                    [yy, xx],
                    order=1,
                    prefilter=False,
                    mode="constant",
                    cval=np.nan,
                )
            pooled[c, start : start + len(shifts)] = ncc_rows(av, bv)
            for j, g in enumerate(gids):
                take = groups == g
                region[c, start : start + len(shifts), j] = ncc_rows(av[take], bv[:, take])
    return region, pooled


def refine_choice(candidates, values, index):
    """Sub-pixel shift of candidate ``index`` from the scores ``values`` of its 3x3 neighbours."""
    center = candidates[index]
    lookup = {tuple(p): j for j, p in enumerate(candidates)}
    positions = [(center[0] + dy, center[1] + dx) for dy in [-1, 0, 1] for dx in [-1, 0, 1]]
    if any(p not in lookup for p in positions):
        return center.astype(float), dict(reason="incomplete_neighborhood", accepted=False)
    cost = -np.array([values[lookup[p]] for p in positions]).reshape(3, 3)
    pos, record = refine_minimum(cost, (1, 1))
    return center + pos - 1, record
