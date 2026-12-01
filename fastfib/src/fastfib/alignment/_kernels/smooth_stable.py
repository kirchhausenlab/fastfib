"""Smooth row path through per-strip score surfaces: a grid start refined by SLSQP on splines.

Each strip's surface is a cubic spline; the objective rewards scores above 0.1 (a soft hinge) and
penalizes the change and the bending of the displacement between strips. Rows keep their order
(the vertical mapping may shrink a strip spacing to 5 % but not fold it).
"""

import numpy as np

from ..numerics import CachedSpline as RectBivariateSpline

from scipy.special import expit

from scipy.optimize import minimize, Bounds, LinearConstraint

from .grid import optimize, optimize_fast


def solve(scores, centers, radius, change_cost=0.03, bend_cost=0.1, screening=False):
    """(per-strip YX displacement [n, 2], optimizer record) of the path through ``scores``.

    The start is the exact grid program (``grid.optimize``); when ``screening``, its faster
    equivalent (``grid.optimize_fast``), which may break ties differently.
    """
    axis = np.arange(-radius, radius + 1, dtype=float)
    splines = [RectBivariateSpline(axis, axis, row, kx=3, ky=3) for row in scores]
    start = np.maximum(scores - 0.1, 0)
    initial = (optimize_fast(start, centers, 0.03) if screening else optimize(start, centers, 0.03)).astype(
        float
    ) - radius
    count = len(centers)
    spacing = np.diff(centers)

    def objective(v):
        v = v.reshape(count, 2)
        values = np.array([s.ev(y, x) for s, (y, x) in zip(splines, v, strict=True)])
        weight = expit((values - 0.1) / 0.01)
        grad = -np.array(
            [[s.ev(y, x, dx=1, dy=0), s.ev(y, x, dx=0, dy=1)] for s, (y, x) in zip(splines, v, strict=True)]
        )
        grad *= weight[:, None]
        result = -0.01 * np.logaddexp(0, (values - 0.1) / 0.01).sum()
        velocity = np.diff(v, axis=0) / spacing[:, None]
        norm = np.sqrt(velocity**2 + 1e-4)
        result += change_cost * norm.sum()
        dv = change_cost * velocity / norm
        bend = np.diff(velocity, axis=0)
        norm_bend = np.sqrt(bend**2 + 1e-4)
        result += bend_cost * norm_bend.sum()
        db = bend_cost * bend / norm_bend
        dv[:-1] -= db
        dv[1:] += db
        dv /= spacing[:, None]
        grad[:-1] -= dv
        grad[1:] += dv
        return float(result), grad.ravel()

    # Keep both finite-difference samples inside the spline's fitted domain.
    point = np.clip(initial.ravel() + 0.123, -radius + 1e-3, radius - 1e-3)
    _, g = objective(point)
    check_indices = sorted({min(10, len(point) - 1), len(point) // 2, max(0, len(point) - 10)})
    for j in check_indices:
        delta = np.zeros_like(point)
        delta[j] = 1e-5
        actual = (objective(point + delta)[0] - objective(point - delta)[0]) / 2e-5
        if not abs(g[j] - actual) < 1e-4:
            raise RuntimeError(f"Analytic gradient {g[j]} disagrees with the finite difference {actual}")
    matrix = np.zeros((count - 1, 2 * count))
    i = np.arange(count - 1)
    matrix[i, 2 * i] = -1
    matrix[i, 2 * i + 2] = 1
    result = minimize(
        objective,
        initial.ravel(),
        jac=True,
        method="SLSQP",
        bounds=Bounds(-radius, radius),
        constraints=[LinearConstraint(matrix, -0.95 * spacing, np.inf)],
        options=dict(ftol=1e-5, maxiter=350),
    )
    detail = dict(
        success=bool(result.success),
        message=str(result.message),
        iterations=int(result.nit),
        initial_objective=objective(initial.ravel())[0],
        final_objective=float(result.fun),
        change_cost=change_cost,
        bend_cost=bend_cost,
    )
    return result.x.reshape(count, 2), detail
