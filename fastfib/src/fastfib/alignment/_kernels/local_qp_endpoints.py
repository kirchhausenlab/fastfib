"""Fine-fit row path refined by trust-region quadratic programs (Clarabel) on spline surfaces.

The data term is a soft hinge of the scores above ``floor``; L1 penalties act on the velocity's
deviation from an auxiliary smooth velocity, on that velocity, and on its changes.
"""

import warnings

import cvxpy as cp

import numpy as np

from ..numerics import CachedSpline as RectBivariateSpline

from scipy.special import expit


def solve(scores, centers, initial, radius, alpha=0.03, beta=0.03, gamma=0.003, floor=0.1):
    n = len(centers)
    spacing = np.diff(centers)
    weights = np.r_[spacing[0] / 2, (spacing[:-1] + spacing[1:]) / 2, spacing[-1] / 2] / 16
    intervals = spacing[:, None] / 16
    axis = np.arange(-radius, radius + 1, dtype=float)
    splines = [RectBivariateSpline(axis, axis, s) for s in scores]

    def data(field, derivatives=False):
        value = 0.0
        grad = []
        hess = []
        for i, (s, (y, x)) in enumerate(zip(splines, field, strict=True)):
            score = float(s.ev(y, x))
            p = expit((score - floor) / 0.01)
            value -= weights[i] * 0.01 * np.logaddexp(0, (score - floor) / 0.01)
            if derivatives:
                g = np.array([s.ev(y, x, dx=1), s.ev(y, x, dy=1)])
                H = np.array(
                    [
                        [s.ev(y, x, dx=2), s.ev(y, x, dx=1, dy=1)],
                        [s.ev(y, x, dx=1, dy=1), s.ev(y, x, dy=2)],
                    ]
                )
                grad.append(-weights[i] * p * g)
                hess.append(-weights[i] * (p * H + p * (1 - p) / 0.01 * np.outer(g, g)))
        return (value, np.array(grad), np.array(hess)) if derivatives else value

    def total(field, aux):
        velocity = np.diff(field, axis=0) / spacing[:, None]
        return float(
            data(field)
            + alpha * np.sum(intervals * abs(velocity - aux))
            + gamma * np.sum(intervals * abs(aux))
            + beta * np.abs(np.diff(aux, axis=0)).sum()
        )

    base = cp.Parameter((n, 2))
    gradp = cp.Parameter((n, 2))
    a = cp.Parameter(n)
    b = cp.Parameter(n)
    c = cp.Parameter(n)
    trust = cp.Parameter(nonneg=True)
    step = cp.Variable((n, 2))
    aux = cp.Variable((n - 1, 2))
    field = base + step
    velocity = cp.multiply(1 / spacing[:, None], field[1:] - field[:-1])
    objective = (
        0.5 * cp.sum_squares(cp.multiply(a, step[:, 0]) + cp.multiply(b, step[:, 1]))
        + 0.5 * cp.sum_squares(cp.multiply(c, step[:, 1]))
        + cp.sum(cp.multiply(gradp, step))
    )
    objective += (
        alpha * cp.norm1(cp.multiply(intervals, velocity - aux))
        + gamma * cp.norm1(cp.multiply(intervals, aux))
        + beta * cp.norm1(aux[1:] - aux[:-1])
    )
    constraints = [
        field[1:, 0] - field[:-1, 0] >= -0.95 * spacing,
        field >= -radius,
        field <= radius,
        step >= -trust,
        step <= trust,
    ]
    constraints.extend([aux[0, :] == 0, aux[-1, :] == 0])
    problem = cp.Problem(cp.Minimize(objective), constraints)
    current = initial.copy()
    current_aux = np.diff(current, axis=0) / spacing[:, None]
    history = []
    converged = False
    reason = "iteration_limit"
    trust_value = 2.0
    for iteration in range(100):
        value, g, H = data(current, True)
        eigen, vectors = np.linalg.eigh(H)
        positive = np.einsum("nij,nj,nkj->nik", vectors, np.maximum(eigen, 1e-4), vectors)
        L = np.linalg.cholesky(positive)
        base.value = current
        gradp.value = g
        a.value = L[:, 0, 0]
        b.value = L[:, 1, 0]
        c.value = L[:, 1, 1]
        before = total(current, current_aux)
        accepted = False
        for attempt in range(7):
            trust.value = trust_value
            with warnings.catch_warnings(record=True) as caught:
                problem.solve(
                    solver="CLARABEL",
                    warm_start=True,
                    tol_gap_abs=1e-8,
                    tol_gap_rel=1e-8,
                    tol_feas=1e-8,
                    max_iter=200,
                    max_threads=1,
                )
            if problem.status != cp.OPTIMAL:
                return current, dict(
                    success=False,
                    reason="qp_" + problem.status,
                    history=history,
                    warnings=[str(w.message) for w in caught],
                )
            candidate = current + step.value
            candidate_aux = aux.value
            after = total(candidate, candidate_aux)
            change = float(np.max(abs(step.value)))
            if after <= before + 1e-6:
                current = candidate
                current_aux = candidate_aux
                accepted = True
                history.append(
                    dict(
                        iteration=iteration,
                        objective=after,
                        improvement=before - after,
                        max_step=change,
                        trust=trust_value,
                    )
                )
                if change < 0.05 and before - after < 1e-4:
                    converged = True
                    reason = "small_step_and_objective_change"
                trust_value = min(4.0, trust_value * 1.5)
                break
            trust_value *= 0.5
        if not accepted:
            reason = "no_descent_step"
            break
        if converged:
            break
    feasible = bool(np.max(abs(current)) <= radius + 1e-3 and np.all(np.diff(centers + current[:, 0]) > 0))
    return current, dict(
        success=converged and feasible,
        reason=reason,
        history=history,
        alpha=alpha,
        beta=beta,
        gamma=gamma,
    )
