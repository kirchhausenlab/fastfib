"""Refinement of a rigid proposal on band-pass images sampled every 8 px (one of the proposals)."""

from ..numerics import erode_mask

import numpy as np


from scipy.ndimage import gaussian_filter, map_coordinates


def prepare(a, keep_clipped):
    """(band-pass image, usable pixels): usable pixels are 12 px or more from padding (255) and,
    unless ``keep_clipped``, from clipped pixels (<=1 or >=254)."""
    data = a != 255 if keep_clipped else (a > 1) & (a < 254)
    a = a.astype(np.float32)
    valid = erode_mask(data, size=25)
    detail = gaussian_filter(a, 1) - gaussian_filter(a, 3)
    return detail, valid


def refine(a, am, b, bm, initial, keep_clipped):
    """(refined shift, NCC at zero shift, NCC at the refined shift) near ``initial`` and zero.

    The best whole-pixel shift within 3 px of either, with a parabola per axis; the sub-pixel
    shift is kept only if it scores at least as well. ``keep_clipped`` only words the error.
    """
    rule = "padding (255)" if keep_clipped else "padding or clipped (intensity <=1 or >=254)"
    ys, xs = np.nonzero(am[::8, ::8])
    ys = ys * 8
    xs = xs * 8
    av = a[ys, xs]

    def score_integer(dy, dx):
        yy = ys - dy
        xx = xs - dx
        ok = (yy >= 0) & (yy < b.shape[0]) & (xx >= 0) & (xx < b.shape[1])
        ids = np.flatnonzero(ok)
        ids = ids[bm[yy[ids], xx[ids]]]
        if len(ids) < 1000:
            return -1.0
        aa = av[ids]
        bb = b[yy[ids], xx[ids]]
        aa = aa - aa.mean()
        bb = bb - bb.mean()
        return float(np.sum(aa * bb) / np.sqrt(np.sum(aa * aa) * np.sum(bb * bb) + 1e-20))

    centers = [tuple(np.rint(initial).astype(int)), (0, 0)]
    candidates = set((cy + dy, cx + dx) for cy, cx in centers for dy in range(-3, 4) for dx in range(-3, 4))
    scores = {d: score_integer(*d) for d in sorted(candidates)}
    best = max(scores, key=scores.get)
    s = np.array(best, dtype=float)
    peak = scores[best]
    if peak <= -1:
        raise RuntimeError(
            "Too few usable pixels to compare the two slices: fewer than 1000 of the"
            " sampled pixels (every 8th pixel in Y and X) are usable in both at any"
            " tested shift. A pixel is unusable when it, or any pixel within 12 px,"
            f" is {rule}; usable: {am.mean():.1%} of the first slice,"
            f" {bm.mean():.1%} of the second."
            + (
                ""
                if keep_clipped
                else " For detectors with many scattered clipped pixels, try the advanced"
                ' option "Keep clipped pixels" (--keep-clipped).'
            )
        )
    for axis in range(2):
        low = list(best)
        high = list(best)
        low[axis] -= 1
        high[axis] += 1
        left = score_integer(*low)
        right = score_integer(*high)
        den = left - 2 * peak + right
        if den < -1e-8:
            s[axis] += float(np.clip(0.5 * (left - right) / den, -0.5, 0.5))
    coords = np.array([ys - s[0], xs - s[1]])
    mask = map_coordinates(bm.astype(np.uint8), coords, order=0, mode="constant") > 0
    aa = av[mask]
    bb = map_coordinates(b, coords[:, mask], order=1, mode="constant")
    aa = aa - aa.mean()
    bb = bb - bb.mean()
    subscore = float(np.sum(aa * bb) / np.sqrt(np.sum(aa * aa) * np.sum(bb * bb) + 1e-20))
    if subscore < peak:
        s = np.array(best, dtype=float)
        subscore = peak
    return s, score_integer(0, 0), subscore
