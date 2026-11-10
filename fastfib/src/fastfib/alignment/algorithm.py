"""Paired rigid registration and the fine row evidence; the deformation rule is in deformation.py.

No dataset paths, experiment identifiers, image exports, or process pools belong here.
Arrays are uint8 XY planes; all displacement vectors are in YX pixel order.
"""

from .numerics import column_blocks, longest_run, parallel_map, valid_mask

import numpy as np
import cv2
from scipy.ndimage import (
    maximum_filter1d,
    minimum_filter1d,
    map_coordinates,
)

from ._kernels import multiscale_estimator
from ._kernels import refine_shifts
from ._kernels.patch_surfaces import Config, build_evidence, analyze_evidence
from ._kernels.dual_channel import joint_evidence
from ._kernels.regional_candidates import candidate_grid
from ._kernels.dense_selection import ordinary_selection

PATCH_CONFIG = Config()


def proposal_centers(row):
    """Every shift a patch proposal record names: its choice, candidates, competitors and plates."""
    out = [
        row[k]
        for k in (
            "shift_yx",
            "candidate_shift_yx",
            "competing_shift_yx",
            "integer_shift_yx",
        )
        if k in row
    ]
    for k in ("candidates", "plate_checks"):
        for item in row.get(k, []):
            out.extend(proposal_centers(item))
    if "unconstrained_choice" in row:
        out.extend(proposal_centers(row["unconstrained_choice"]))
    return out


def patch_proposals(images, xy_nm):
    """Patch proposals of a pair ``images`` [role][earlier, later]: score role, both equally, fit role."""
    evidence = [build_evidence(*images[0], xy_nm, PATCH_CONFIG)]
    # One detector in both roles (the same list twice) has the same evidence twice.
    evidence.append(evidence[0] if images[1] is images[0] else build_evidence(*images[1], xy_nm, PATCH_CONFIG))
    return [analyze_evidence(joint_evidence(*evidence, weight), PATCH_CONFIG) for weight in (0.0, 0.5, 1.0)]


def multiscale_proposals(a, b, keep_clipped):
    """Rigid proposals of one detector's pair from filtered, resized working copies.

    The coarse-to-fine patch estimate, its refinement on band-pass images, and, when that
    refinement scores low, a phase-correlation alternative. The working copies serve only these
    proposals; the rigid shift is chosen on the raw intensities. Pixels at <=1 or >=254 count as
    missing, like padding (255), unless ``keep_clipped``: then only padding is missing.
    """
    from skimage.registration import phase_cross_correlation

    if keep_clipped:
        mask = (a != 255) | (b != 255)
    else:
        mask = ((a > 1) & (a < 254)) | ((b > 1) & (b < 254))
    ys, xs = np.flatnonzero(mask.any(1)), np.flatnonzero(mask.any(0))
    if not len(ys):
        raise ValueError("No non-padding pixels for rigid proposals")
    crop = (
        slice(max(0, int(ys[0]) - 64), min(a.shape[0], int(ys[-1]) + 65)),
        slice(max(0, int(xs[0]) - 64), min(a.shape[1], int(xs[-1]) + 65)),
    )
    a, b = a[crop], b[crop]
    coarse, _, _ = multiscale_estimator.estimate_pair(a.astype(np.float32), b.astype(np.float32), [0, 0], keep_clipped)
    ap, am = refine_shifts.prepare(a, keep_clipped)
    bp, bm = refine_shifts.prepare(b, keep_clipped)
    delta, _, after = refine_shifts.refine(ap, am, bp, bm, coarse, keep_clipped)
    proposals = [coarse.tolist(), delta.tolist()]
    if after < 0.2:
        candidate, _, _ = phase_cross_correlation(
            (ap * am)[::2, ::2],
            (bp * bm)[::2, ::2],
            upsample_factor=2,
            normalization=None,
        )
        candidate *= 2
        if np.max(np.abs(candidate)) <= 256:
            alternative, _, score = refine_shifts.refine(ap, am, bp, bm, candidate, keep_clipped)
            proposals.append(alternative.tolist())
            if score > 0.2 and score > after + 0.05:
                delta = alternative
    proposals.append(delta.tolist())
    if not np.isfinite(proposals).all() or not np.isfinite(after):
        raise ValueError("Non-finite rigid proposal")
    return proposals


def select_rigid(images, centers, index):
    """The rigid shift of pair ``index`` among the candidates within 3 px of ``centers``."""
    record, support = ordinary_selection(
        images,
        candidate_grid(centers, 3),
        seed=719 + index,
        per_region=4096,
        support_centers=centers,
    )
    return dict(record, support=support)


def fine_evidence(images, initial, outer):
    """Fit-role score surfaces of single rows for the fine fit, against both neighbours.

    Rows are every 16th row and every row within 16 of a change of ``initial`` by more than
    0.15 px. A row's columns are the longest run valid in all three slices with a 100-px margin;
    they are cut into eight windows, and the surface against each neighbour is the mean NCC of
    the even (fitting) windows. The next neighbour's surface is moved by ``outer`` and the two are
    averaged. Rows whose valid run is shorter than 512 px have zero surfaces (shifted, -1 outside).
    """
    h, w = images[0][0].shape
    radius = 100
    changing = np.r_[False, np.max(np.abs(np.diff(initial, axis=0)), axis=1) > 0.15]
    active = maximum_filter1d(changing.astype(np.uint8), size=33) > 0
    positions = np.unique(np.r_[np.arange(radius + 4, h - radius - 4, 16), np.flatnonzero(active)])
    positions = positions[(positions >= radius + 4) & (positions < h - radius - 4)]
    masks = [[valid_mask(a) for a in row] for row in images]
    domains = np.zeros((len(positions), 2), int)
    counts = np.zeros((2, len(positions)), int)
    joint = np.zeros((len(positions), 201, 201), np.float32)
    yy, xx = np.indices((201, 201), dtype=float)
    esb = [a.astype(np.float32) for a in images[1]]

    def one(item):
        i, y = item
        valid = np.ones(w, bool)
        for m in masks:
            valid &= m[1][y]
            for idx in (0, 2):
                valid &= m[idx][y - radius : y + radius + 1].all(0)
        valid = minimum_filter1d(valid.astype(np.uint8), size=201, mode="constant") > 0
        run = longest_run(valid)
        if run is None:
            return
        left, right = run
        if right - left < 256:
            return
        domains[i] = left, right
        for half in (0, 1):
            counts[half, i] = np.sum(column_blocks(right - left) == half)
        # Rows narrower than 512 px get zero surfaces; the next neighbour's zero surface still
        # receives the out-of-domain -1 when it is shifted below.
        means = []
        for idx in (0, 2):
            if right - left < 512:
                means.append(np.zeros((201, 201), np.float32))
                continue  # the loop over the two neighbours
            edges = np.linspace(left, right, 9, dtype=int)
            windows = [
                cv2.matchTemplate(
                    np.ascontiguousarray(esb[idx][y - 100 : y + 101, lo - 100 : hi + 100]),
                    np.ascontiguousarray(esb[1][y : y + 1, lo:hi]),
                    cv2.TM_CCOEFF_NORMED,
                )
                for lo, hi in zip(edges[:-1:2], edges[1::2], strict=True)
            ]
            if not all(np.isfinite(v).all() for v in windows):
                raise ValueError("Nonfinite fine-window evidence")
            means.append(np.stack(windows).mean(0))
        joint[i] = 0.5 * (
            means[0]
            + map_coordinates(
                means[1],
                [yy - outer[0], xx - outer[1]],
                order=1,
                prefilter=False,
                mode="constant",
                cval=-1,
            )
        )

    # Every row writes only its own entries: the rows are independent pieces of work.
    parallel_map(one, enumerate(positions))
    # Even rows without a valid domain have the shifted-zero surface's -1 border.
    empty = domains[:, 1] == 0
    if empty.any():
        joint[empty] = 0.5 * map_coordinates(
            np.zeros((201, 201), np.float32),
            [yy - outer[0], xx - outer[1]],
            order=1,
            prefilter=False,
            mode="constant",
            cval=-1,
        )
    return dict(
        joint=joint,
        centers=positions,
        domains=domains,
        counts=counts,
        height=h,
        radius=radius,
    )
