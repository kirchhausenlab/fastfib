"""Fine-fit row path: exact 1D dynamic programs on a grid of states, one axis at a time.

Each axis is optimized with the other held fixed (X on a 0.1-px grid, then Y on a 0.05-px grid
with a monotone vertical mapping), until the path stops changing.
"""

import numpy as np

from scipy.interpolate import RectBivariateSpline


def one_axis(scores, states, centers, cost, vertical=False, min_scale=0.05):
    """Best path through ``scores`` [row, state] with cost per unit of change between rows."""
    n, m = scores.shape
    ds = float(states[1] - states[0])
    index = np.arange(m, dtype=np.int32)
    previous = scores[0].copy()
    back = np.empty((n, m), np.int32)
    for row, spacing in enumerate(np.diff(centers), 1):
        weighted = previous + cost * states
        prefix = np.maximum.accumulate(weighted)
        origins = np.maximum.accumulate(np.where(weighted >= prefix, index, -1))
        best = prefix - cost * states
        if not vertical:
            weighted = previous - cost * states
            suffix = np.maximum.accumulate(weighted[::-1])[::-1]
            reverse_origin = np.minimum.accumulate(np.where(weighted >= suffix, index, m)[::-1])[::-1]
            proposed = suffix + cost * states
            take = proposed > best
            best[take] = proposed[take]
            origins[take] = reverse_origin[take]
        else:
            limit = min(m - 1, int(np.floor((1 - min_scale) * spacing / ds + 1e-8)))
            for offset in range(1, limit + 1):
                proposed = previous[offset:] - cost * ds * offset
                take = proposed > best[:-offset]
                best[:-offset][take] = proposed[take]
                origins[:-offset][take] = index[offset:][take]
        previous = best + scores[row]
        back[row] = origins
    path = np.empty(n, np.int32)
    path[-1] = previous.argmax()
    for row in range(n - 1, 0, -1):
        path[row - 1] = back[row, path[row]]
    return states[path]


def solve(scores, centers, initial, radius, alpha=0.03, floor=0.2, max_iterations=30):
    """(path [n, 2], record) from ``initial`` by alternating exact axis programs.

    Raises ValueError when an iteration makes the objective worse.
    """
    axis = np.arange(-radius, radius + 1, dtype=float)
    splines = [RectBivariateSpline(axis, axis, row) for row in scores]
    spacing = np.diff(centers)
    weights = np.r_[spacing[0] / 2, (spacing[:-1] + spacing[1:]) / 2, spacing[-1] / 2] / 16
    field = initial.copy()
    history = []
    converged = False

    def objective(f):
        value = np.array([s.ev(y, x) for s, (y, x) in zip(splines, f, strict=True)])
        return float(-np.sum(weights * np.maximum(value - floor, 0)) + alpha / 16 * abs(np.diff(f, axis=0)).sum())

    for iteration in range(max_iterations):
        old = field.copy()
        for dimension, ds in [(1, 0.1), (0, 0.05)]:
            states = np.linspace(-radius, radius, round(2 * radius / ds) + 1)

            # One call per strip for its whole line of states: the same evaluation as point by
            # point (identical numbers), without the per-point overhead.
            lines = np.stack(
                [
                    s(f[0], states, grid=True)[0] if dimension == 1 else s(states, f[1], grid=True)[:, 0]
                    for s, f in zip(splines, field, strict=True)
                ]
            )
            data = np.maximum(lines - floor, 0) * weights[:, None]
            field[:, dimension] = one_axis(data, states, centers, alpha / 16, vertical=dimension == 0)
        value = objective(field)
        change = float(abs(field - old).max())
        history.append(dict(iteration=iteration, objective=value, max_change=change))
        if iteration > 0 and not value <= history[-2]["objective"] + 1e-5:
            raise ValueError(
                f"Coordinate iteration {iteration} raised the objective from {history[-2]['objective']} to {value}"
            )
        if change < 1e-6:
            converged = True
            break
    return field, dict(
        success=converged,
        history=history,
        alpha=alpha,
        floor=floor,
        grid_step_yx=[0.05, 0.1],
        scope="Exact conditional1D optima, not a proof of the global2D optimum",
    )
