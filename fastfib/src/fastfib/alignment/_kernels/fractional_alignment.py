"""Sub-pixel position of a score or cost optimum: a quadratic fitted to its 3x3 neighbourhood."""

import numpy as np

from scipy.ndimage import map_coordinates


def refine_minimum(cost, position):
    """Fit a minimum in score-grid coordinates, not applied-shift coordinates.

    A quadratic is fitted to the 3x3 neighbourhood of ``position`` (YX index into ``cost``). Returns
    (fitted YX position, record); the position stays ``position`` when the fit is not a strict,
    well-conditioned minimum within one grid step.
    """
    cost = np.asarray(cost, dtype=np.float64)
    center = np.asarray(position, dtype=int)
    record = dict(method="3x3", accepted=False, offset_yx=[0.0, 0.0])
    if cost.ndim != 2 or center.shape != (2,):
        raise ValueError("Expected 2D cost and YX center")
    if np.any(center < 1) or np.any(center + 1 >= cost.shape):
        return center.astype(float), dict(record, reason="incomplete_neighborhood")
    y, x = center
    window = cost[y - 1 : y + 2, x - 1 : x + 2]
    yy, xx = np.mgrid[-1:2, -1:2]
    yy, xx, values = yy.ravel(), xx.ravel(), window.ravel()
    design = np.column_stack((yy**2, xx**2, yy * xx, yy, xx, np.ones(9)))
    if not np.isfinite(values).all():
        return center.astype(float), dict(record, reason="nonfinite_neighborhood")
    coef, _, rank, _ = np.linalg.lstsq(design, values - values.mean(), rcond=None)
    gradient = coef[3:5]
    hessian = np.array([[2 * coef[0], coef[2]], [coef[2], 2 * coef[1]]])
    eigenvalues = np.linalg.eigvalsh(hessian)
    record.update(
        curvature_eigenvalues=eigenvalues.tolist(),
        rms_fit_error=float(np.sqrt(np.mean((design @ coef - (values - values.mean())) ** 2))),
    )
    if rank != design.shape[1] or eigenvalues[0] <= 1e-12:
        return center.astype(float), dict(record, reason="not_strict_minimum")
    if eigenvalues[-1] / eigenvalues[0] > 1e6:
        return center.astype(float), dict(record, reason="ill_conditioned_curvature")
    offset = -np.linalg.solve(hessian, gradient)
    if not np.isfinite(offset).all() or np.any(abs(offset) > 1):
        return center.astype(float), dict(record, reason="optimum_outside_neighborhood")
    return center + offset, dict(record, accepted=True, reason="fitted", offset_yx=offset.tolist())


def sample_surfaces(surfaces, position):
    """Every surface of ``surfaces`` [n, y, x] bilinearly sampled at one fractional YX position."""
    return map_coordinates(
        surfaces,
        [
            np.arange(len(surfaces)),
            np.full(len(surfaces), position[0]),
            np.full(len(surfaces), position[1]),
        ],
        order=1,
        prefilter=False,
        mode="nearest",
    ).astype(np.float64)
