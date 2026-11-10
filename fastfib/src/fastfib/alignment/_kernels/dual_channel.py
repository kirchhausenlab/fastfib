"""Patch evidence of the two detectors combined: equal-coordinate surfaces mixed with a fixed weight."""

from dataclasses import replace

import numpy as np


from .patch_surfaces import Evidence


def joint_evidence(inlens: Evidence, esb: Evidence, esb_weight: float) -> Evidence:
    """(1 - esb_weight) InLens + esb_weight ESB, on the patches both detectors have."""
    if not np.isfinite(esb_weight) or not 0 <= esb_weight <= 1:
        raise ValueError("ESB weight must be finite and in [0,1]")
    if inlens.geometry != esb.geometry or inlens.image_shape != esb.image_shape:
        raise ValueError("Channels must share image shape and search geometry")
    for evidence in (inlens, esb):
        coords = evidence.coordinates
        if coords.shape != (len(evidence.surfaces), 2) or len(set(map(tuple, coords))) != len(coords):
            raise ValueError("Unique YX coordinates required for every surface")
        if not np.isfinite(evidence.surfaces).all():
            raise ValueError("Channel surfaces must be finite")
    if esb_weight == 0:
        return replace(inlens)
    if esb_weight == 1:
        return replace(esb)
    lookup = {tuple(c): i for i, c in enumerate(esb.coordinates)}
    left = np.array([i for i, c in enumerate(inlens.coordinates) if tuple(c) in lookup], dtype=int)
    right = np.array([lookup[tuple(inlens.coordinates[i])] for i in left], dtype=int)
    # No peak/range normalization: genuinely flat evidence has no directional vote.
    # Combining correlations equals combining relative losses up to a constant.
    combined = (1 - esb_weight) * inlens.surfaces[left].astype(np.float64) + esb_weight * esb.surfaces[right]
    return Evidence(
        combined,
        inlens.coordinates[left],
        inlens.geometry,
        inlens.image_shape,
        dict(
            inlens_unshared=len(inlens.surfaces) - len(left),
            esb_unshared=len(esb.surfaces) - len(right),
        ),
    )
