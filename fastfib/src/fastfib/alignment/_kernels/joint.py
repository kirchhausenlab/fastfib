"""Rigid shift between the two outer slices of a triplet, chosen on the fit role (ESB)."""

import numpy as np


from .patch_surfaces import Config, build_evidence, _position_to_shift

from .regional_candidates import candidate_grid
from .dense_selection import full_selection


def outer_shift(images, xy_nm):
    """Shift of the next slice against the previous one of ``images`` [role][previous, middle, next].

    Candidates are within 3 px of zero and of every patch's best whole-pixel match in either role;
    the shift is selected on all common pixels of the fit role. When the chosen candidate lies on
    the edge of the candidates, it becomes a center too and the selection is repeated (at most four
    times). Raises ValueError when the shift has no supported signal.
    """
    centers = [[0, 0]]
    pair = [[p[0], p[2]] for p in images]
    for a, b in pair:
        evidence = build_evidence(a, b, xy_nm, Config())
        centers.extend(
            _position_to_shift(
                np.array(np.unravel_index(s.argmax(), s.shape)),
                evidence.geometry["radius_px"],
            )
            for s in evidence.surfaces
        )
    candidates = candidate_grid(centers, 3)
    history = []
    for _ in range(4):
        selected, support = full_selection(
            pair,
            candidates,
            1,
            seed=7183,
            per_region=4096,
            support_centers=centers,
        )
        history.append(selected)
        if selected.get("fit", {}).get("reason") != "incomplete_neighborhood":
            break
        centers.append(selected["shift_yx"])
        candidates = candidate_grid(centers, 3)
    if not selected["resolved"]:
        raise ValueError(f"Outer neighbor rigid movement unsupported: {selected}")
    return np.asarray(selected["shift_yx"]), dict(history=history, support=support)
