"""Row field of the middle slice from the strip surfaces against both neighbours, fitted jointly.

The two neighbours' surfaces are averaged (the next one moved by the outer shift); the rigid shift
is the optimum of their sum on a cubic spline, and the row field the smooth path through the
strips found by ``smooth_stable.solve``.
"""

import numpy as np


from scipy.ndimage import map_coordinates

from ..numerics import CachedSpline as RectBivariateSpline

from scipy.optimize import minimize

from .smooth_stable import solve

from .field import dense_field


BEND = 0.03  # cost of the row field bending (see smooth_stable.solve)


def fit_joint(left, right, outer, field=True, screening=False):
    """Fit one detector-shared row field from two cached full score grids.

    Returns (rigid shift tiled per row, row field or None, optimizer record or None): without
    ``field`` only the rigid shift is fitted; the field is None when its optimizer fails.
    """
    outer = np.asarray(outer, dtype=float)
    if outer.shape != (2,) or not np.isfinite(outer).all():
        raise ValueError("Finite outer-neighbor YX movement required")
    if not np.array_equal(left["centers"], right["centers"]) or int(left["radius"]) != int(right["radius"]):
        raise ValueError("Neighbor score grids must use identical row centers and radii")
    yy, xx = np.indices(left["ncc"].shape[-2:], dtype=float)
    shifted = np.stack(
        [
            map_coordinates(
                s,
                [yy - outer[0], xx - outer[1]],
                order=1,
                prefilter=False,
                mode="constant",
                cval=-1,
            )
            for s in right["ncc"][0, 1]
        ]
    )
    supported = (left["counts"] > 0).all(0) & (right["counts"] > 0).all(0)
    scores = 0.5 * (left["ncc"][0, 1] + shifted)
    scores[~supported] = 0
    radius = int(left["radius"])
    axis = np.arange(-radius, radius + 1, dtype=float)
    pooled = scores.sum(0)
    peak = np.array(np.unravel_index(pooled.argmax(), pooled.shape)) - radius
    spline = RectBivariateSpline(axis, axis, pooled)

    def rigid_objective(v):
        return -float(spline.ev(*v)), -np.array([spline.ev(*v, dx=1, dy=0), spline.ev(*v, dx=0, dy=1)])

    rigid = minimize(
        rigid_objective,
        peak.astype(float),
        jac=True,
        method="L-BFGS-B",
        bounds=list(zip(np.maximum(peak - 1, -radius), np.minimum(peak + 1, radius), strict=True)),
    )
    if not rigid.success:
        raise ValueError("Fractional rigid fit failed: " + rigid.message)
    h = int(left["height"])
    rigid_field = np.tile(rigid.x, (h, 1))
    if not field:
        return rigid_field, None, None
    vectors, detail = solve(scores, left["centers"], radius, bend_cost=BEND, screening=screening)
    if not detail["success"]:
        return rigid_field, None, detail
    return rigid_field, dense_field(left["centers"], vectors, h), detail
