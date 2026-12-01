"""Source-row deformation of one slice relative to its neighbours: fit, acceptance, applied field.

Everything is decided from the images. No dataset paths, exports or process pools belong here.
Images are [[previous, middle, next] InLens, [previous, middle, next] ESB] uint8 planes; fields
are (H, 2) YX displacements of the middle slice's source rows.

Acceptance is by measured error (``row_errors``: every pixel, both images interpolated):

* a slice is accepted when some 64-row band shows, on held-out columns, an InLens error at least
  ``FLOOR`` lower than the rigid shift against BOTH neighbours, with ESB also lower, in both
  halves of the held-out columns;
* the fitted field is kept except in harmful bands. A band is harmful when, on EVERY valid pixel
  and against either neighbour in either channel, the error rises (row-wise z below ``-HARM_Z``
  or by more than ``HARM_RISE``). The field as finally applied is measured again, also against
  the slices two away; a harmful band becomes exactly rigid and the check repeats;
* the correction is withheld if the held-out gain is no longer there.
"""

import numpy as np
from scipy.ndimage import minimum_filter1d

from ._kernels.joint import outer_shift
from ._kernels.joint_smooth import fit_joint
from ._kernels.row_errors import row_errors
from .numerics import (
    column_blocks,
    longest_run,
    masked_strip_ncc,
    masked_strip_ncc_cuda_batch,
    parallel_map,
    valid_mask,
    warn,
)

STRIP = 16  # rows per evidence strip
BAND = 64  # rows per acceptance band
FLOOR = 0.10  # minimum InLens error reduction of the accepting band
MIN_Z = 3.0
HARM_Z = 3.0
HARM_RISE = 0.05
RAMP = 3  # unavailable displacements of a border strip fall to zero within this many pixels
CUT_MARGIN = 1  # a border strip whose best match is this close to the cut edge is not used
MIN_SEARCH = 32  # a border strip needs this many available Y displacements (or the radius)
FINE_EDGE = 104  # the fine fit has no evidence above this row or below height - 1 - FINE_EDGE
MAX_REFERENCE = 3  # how far away a settled reference slice may be
ROUNDS = 30


def strip_evidence(images, radius, screening=False):
    """ESB match surface of every 16-row strip of the moving image, on the training columns.

    images: [[reference, moving] InLens, [reference, moving] ESB]. With ``screening`` the strips
    are matched on this worker's GPU, otherwise exactly on the CPU (see ``fit``). A strip near the top or
    bottom is matched against the part of its search window that lies inside the reference;
    displacements needing rows outside it carry no evidence (the score falls to zero within
    RAMP pixels of the last available one, so the fit's spline does not ring).
    """
    h, w = images[0][0].shape
    masks = [[valid_mask(a) for a in pair] for pair in images]
    rows = np.flatnonzero(masks[0][0].any(1) & masks[1][0].any(1))
    top, bottom = (int(rows[0]), int(rows[-1]) + 1) if len(rows) else (0, 0)
    edges = np.r_[np.arange(0, h, STRIP), h]
    centers = (edges[:-1] + edges[1:] - 1) / 2
    n, size = len(centers), 2 * radius + 1
    ncc = np.full((1, 2, n, size, size), np.nan, np.float32)
    ncc[0, 1] = 0
    counts = np.zeros((2, n), int)
    domains = np.zeros((n, 2), int)
    full = np.zeros(n, bool)  # strips with the whole search range
    jobs = []
    for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:], strict=True)):
        a, b = max(lo - radius, top), min(hi + radius, bottom)
        if b - a < (hi - lo) + min(MIN_SEARCH, radius):
            continue
        valid = np.ones(w, bool)
        for m in masks:
            valid &= m[0][a:b].all(0) & m[1][lo:hi].all(0)
        valid = minimum_filter1d(valid.astype(np.uint8), size=size, mode="constant") > 0
        run = longest_run(valid)
        if run is None:
            continue
        left, right = run
        if right - left < 256:
            continue
        # Eight column blocks, alternating: even blocks fit, odd blocks check.
        halves = column_blocks(right - left)
        mask = np.broadcast_to((halves == 0).astype(np.uint8), (hi - lo, right - left)).copy()
        reference = np.ascontiguousarray(images[1][0][a:b, left - radius : right + radius], dtype=np.float32)
        moving = np.ascontiguousarray(images[1][1][lo:hi, left:right], dtype=np.float32)
        jobs.append((i, lo, hi, a, b, left, right, halves, mask, reference, moving))
    if screening:
        # All strips of the slice in batches on the device: the same arithmetic as strip by strip.
        surfaces = masked_strip_ncc_cuda_batch([(j[9], j[10], j[8]) for j in jobs])
    else:
        surfaces = parallel_map(lambda j: masked_strip_ncc(j[9], j[10], j[8]), jobs)
    for (i, lo, hi, a, b, left, right, halves, mask, _, _), values in zip(jobs, surfaces, strict=True):
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite fitting-grid image evidence")
        values = np.clip(values, -1, 1)
        first, last = a - lo, b - hi  # available Y displacements, inclusive
        peak = int(np.unravel_index(values.argmax(), values.shape)[0])
        if (first > -radius and peak <= CUT_MARGIN) or (last < radius and peak >= values.shape[0] - 1 - CUT_MARGIN):
            # Best match on the cut edge: the true displacement may lie outside the reference.
            continue
        counts[0, i] = mask.sum()
        counts[1, i] = (halves == 1).sum() * (hi - lo)
        domains[i] = left, right
        full[i] = first == -radius and last == radius
        surface = np.empty((size, size), np.float32)
        k0, k1 = first + radius, last + radius
        surface[k0 : k1 + 1] = values
        if k0 > 0:
            d = (k0 - np.arange(k0))[:, None]
            surface[:k0] = values[0] * np.clip(1 - d / RAMP, 0, 1)
        if k1 < size - 1:
            d = (np.arange(k1 + 1, size) - k1)[:, None]
            surface[k1 + 1 :] = values[-1] * np.clip(1 - d / RAMP, 0, 1)
        ncc[0, 1, i] = surface
    return dict(
        ncc=ncc,
        counts=counts,
        centers=centers,
        height=h,
        radius=radius,
        domains=domains,
        full=full,
    )


def _interior_only(grid):
    """The same evidence without the border strips."""
    out = dict(grid, ncc=grid["ncc"].copy(), counts=grid["counts"].copy())
    out["ncc"][0, 1][~grid["full"]] = 0
    out["counts"][:, ~grid["full"]] = 0
    return out


def checking_pixels(shape, domains):
    """Held-out pixels: the odd column blocks of every strip, for both neighbours."""
    h, w = shape
    out = np.ones((h, w), bool)
    edges = np.r_[np.arange(0, h, STRIP), h]
    for side in domains:
        one = np.zeros((h, w), bool)
        for (lo, hi), (left, right) in zip(zip(edges[:-1], edges[1:], strict=True), side, strict=True):
            if right > left:
                one[lo:hi, left:right] = column_blocks(right - left) == 1
        out &= one
    return out


SCREEN_FLOOR = 0.07  # a fit screened on the device is redone exactly when any candidate comes this close
SCREEN_Z = 2.0
SCREEN_ESB = -0.01


def fit(images, xy_nm, device):
    """Fit the row field of the middle slice and measure it against the rigid shift.

    The strips are first matched on the CUDA ``device``. Those numbers differ from the CPU ones in the
    last digits, which can tip a near-tie, so they only screen: when the fit fails, or any candidate
    field comes near acceptance (SCREEN_* instead of FLOOR, MIN_Z and 0), the whole fit is redone with
    the CPU strips and that result is returned. A slice far from acceptance keeps the screened result;
    it is not corrected either way.
    """
    out = _fit(images, xy_nm, device, True)
    if not out.pop("near", True):
        return out
    out = _fit(images, xy_nm, device, False)
    out.pop("near", None)
    return out


def _fit(images, xy_nm, device, screening):
    """Fit the row field of the middle slice and measure it against the rigid shift.

    The fit is made with and without the border strips and the one with the lower held-out
    error (first half of the held-out columns) is kept: border strips are needed for
    deformations at the top or bottom, but one that matches poorly can pull the field away.
    Returns a dict; ``field`` is absent when no fit converged.
    """
    outer, _ = outer_shift(images, xy_nm)
    grids = [strip_evidence([[p[i], p[1]] for p in images], round(100 / xy_nm), screening) for i in (0, 2)]
    domains = np.array([g["domains"] for g in grids])
    out = dict(outer=outer, domains=domains, optimizer={})
    candidates = {}
    for name, use in (
        ("with border strips", grids),
        ("interior strips only", [_interior_only(g) for g in grids]),
    ):
        try:
            rigid, field, detail = fit_joint(*use, outer, screening=screening)
        except ValueError as error:
            out["optimizer"][name] = dict(success=False, message=str(error))
            continue
        out["optimizer"][name] = detail
        if field is not None:
            candidates[name] = dict(rigid=rigid, field=field)
    if not candidates:
        return out
    out["near"] = False
    checking = checking_pixels(images[0][1].shape, domains)
    choice = next(iter(candidates))
    if len(candidates) > 1:
        methods = {}
        for name, fields in candidates.items():
            methods[name + "/rigid"] = fields["rigid"]
            methods[name + "/field"] = fields["field"]
        sums, counts = row_errors(images, methods, outer, checking, device, screening)
        for k in range(len(candidates)):
            out["near"] |= _near(sums[:, :, 2 * k : 2 * k + 2], counts)
        totals = sums[:, :, :, 0].sum((0, 1, 3))
        error = {name: float(totals[list(methods).index(name + "/field")]) for name in candidates}
        choice = min(error, key=error.get)
    rigid, field = candidates[choice]["rigid"], candidates[choice]["field"]
    if screening and len(candidates) > 1:
        # Screening: the measurement already made of both candidates decides; no second one.
        k = list(candidates).index(choice)
        sums = sums[:, :, 2 * k : 2 * k + 2]
    else:
        sums, counts = row_errors(images, {"rigid": rigid, "field": field}, outer, checking, device, screening)
        out["near"] |= _near(sums, counts)
    out.update(rigid=rigid, field=field, sums=sums, counts=counts, choice=choice)
    return out


def _near(sums, counts):
    """Whether a field comes near a replicated held-out gain in some band (looser than acceptance)."""
    held_sums, held_counts = sums[:, :, :, :2], counts[:, :2]
    if not (held_counts > 0).all((0, 1)).any():
        return False
    reduction, z = _band_table(held_sums, held_counts, _band_edges(held_counts))
    # Respect overridden acceptance thresholds so lowered FLOOR/MIN_Z still triggers exact CPU refitting.
    screen_floor = min(SCREEN_FLOOR, FLOOR * 0.7)
    screen_z = min(SCREEN_Z, MIN_Z * 0.7)
    with np.errstate(invalid="ignore"):
        return bool(
            (
                (reduction[:, :, 0] >= screen_floor).all((0, 1))
                & (z[:, :, 0] >= screen_z).all((0, 1))
                & (reduction[:, :, 1] > SCREEN_ESB).all((0, 1))
            ).any()
        )


def _band_edges(counts):
    rows = np.flatnonzero((counts > 0).all((0, 1)))
    edges = np.r_[np.arange(int(rows[0]), int(rows[-1]) + 1, BAND), int(rows[-1]) + 1]
    if edges[-1] - edges[-2] < BAND // 2 and len(edges) > 2:
        edges = np.r_[edges[:-2], edges[-1]]  # a short last band joins the previous one
    return edges


def _band_table(sums, counts, edges):
    """Per part, side, channel and band: error reduction of field 1 against field 0, and row-wise z."""
    bands, parts = len(edges) - 1, sums.shape[3]
    reduction = np.full((parts, 2, 2, bands), np.nan)
    z = np.full((parts, 2, 2, bands), np.nan)
    for p in range(parts):
        for s in (0, 1):
            for j, (lo, hi) in enumerate(zip(edges[:-1], edges[1:], strict=True)):
                n = counts[s, p, lo:hi]
                use = n >= 32
                if use.sum() < (hi - lo) // 2:
                    continue
                for c in (0, 1):
                    r, f = sums[s, c, 0, p, lo:hi][use], sums[s, c, 1, p, lo:hi][use]
                    d = (r - f) / n[use]
                    se = d.std(ddof=1) / np.sqrt(len(d))
                    reduction[p, s, c, j] = 1 - f.sum() / r.sum()
                    z[p, s, c, j] = d.mean() / se if se > 0 else 0.0
    return reduction, z


def held_out_gain(sums, counts):
    """Best band with a replicated held-out gain: (reduction or None, edges of the acceptance bands)."""
    held_sums, held_counts = sums[:, :, :, :2], counts[:, :2]
    if not (held_counts > 0).all((0, 1)).any():
        return None, None
    edges = _band_edges(held_counts)
    reduction, z = _band_table(held_sums, held_counts, edges)
    with np.errstate(invalid="ignore"):
        passing = (
            (reduction[:, :, 0] >= FLOOR).all((0, 1))
            & (z[:, :, 0] >= MIN_Z).all((0, 1))
            & (reduction[:, :, 1] > 0).all((0, 1))
        )
    if not passing.any():
        return None, edges
    return float(reduction[:, :, 0].min((0, 1))[passing].max()), edges


def harmful_bands(sums, counts, edges):
    """Bands where, on every valid pixel, the field is worse than rigid (either side, either channel)."""
    wide = np.asarray(edges).copy()
    wide[0], wide[-1] = 0, sums.shape[-1]
    reduction, z = _band_table(sums[:, :, :, 2:], counts[:, 2:], wide)
    with np.errstate(invalid="ignore"):
        harmful = (z[0] < -HARM_Z).any((0, 1)) | (reduction[0] < -HARM_RISE).any((0, 1))
    return [int(j) for j in np.flatnonzero(harmful)]


def accepted(sums, counts):
    """Held-out gain in some band, and at least one band that is not harmful."""
    gain, edges = held_out_gain(sums, counts)
    if gain is None:
        return None
    return gain if len(harmful_bands(sums, counts, edges)) < len(edges) - 1 else None


def row_weight(edges, harmful, forced, height):
    """1 where the field is kept, falling linearly to 0 across a harmful band; exactly 0 in forced bands."""
    edges = np.asarray(edges)
    bands = len(edges) - 1
    weight = np.zeros(height)
    j = 0
    while j < bands:
        if j in harmful:
            j += 1
            continue
        k = j
        while k + 1 < bands and k + 1 not in harmful:
            k += 1
        lo, hi = edges[j], edges[k + 1]
        one = np.zeros(height)
        one[lo:hi] = 1
        if j == 0:
            one[:lo] = 1
        else:
            t0 = edges[j - 1]
            one[t0:lo] = (np.arange(t0, lo) - t0 + 1) / (lo - t0 + 1)
        if k == bands - 1:
            one[hi:] = 1
        else:
            t1 = edges[k + 2]
            one[hi:t1] = 1 - (np.arange(hi, t1) - hi + 1) / (t1 - hi + 1)
        weight = np.maximum(weight, one)
        j = k + 1
    rigid_rows = np.zeros(height, bool)
    for j in forced:
        rigid_rows[(0 if j == 0 else edges[j]) : (height if j == bands - 1 else edges[j + 1])] = True
    if rigid_rows.any():
        at = np.flatnonzero(rigid_rows)
        rows = np.arange(height)
        after = at[np.clip(np.searchsorted(at, rows), 0, len(at) - 1)]
        before = at[np.clip(np.searchsorted(at, rows) - 1, 0, len(at) - 1)]
        distance = np.minimum(np.abs(rows - after), np.abs(rows - before))
        weight = np.minimum(weight, np.clip(distance / BAND, 0, 1))
    return weight


def _refine(images, rigid, field, outer, kept, checking, device):
    """The fine fit (validated at 1 nm; its search and border are in px), used only if better on
    held-out pixels of the kept rows.

    Better means a lower error against both neighbours in both channels. Held-out pixels
    exclude the columns either fit used.
    """
    from cvxpy.error import SolverError

    from . import algorithm as alg
    from ._kernels.coordinate_dp import solve as conditional_solve
    from ._kernels.field import dense_field
    from ._kernels.local_qp_endpoints import solve as fractional_solve

    h = len(field)
    try:
        evidence = alg.fine_evidence(images, field, outer)
        positions = evidence["centers"]
        vectors, conditional = conditional_solve(evidence["joint"], positions, field[positions], 100)
        if not conditional["success"]:
            return field, dict(status="fine_fit_failed", reason="conditional_iteration_limit")
        vectors, fractional = fractional_solve(evidence["joint"], positions, vectors, 100, floor=0.2)
        if not fractional["success"]:
            return field, dict(status="fine_fit_failed", reason=str(fractional.get("reason")))
        fine = dense_field(positions, vectors, h)
    except (ValueError, SolverError) as error:
        return field, dict(status="fine_fit_failed", reason=str(error))
    # The fine fit has no evidence near the borders: continue the fitted field from its value there.
    fine[:FINE_EDGE] = fine[FINE_EDGE] + field[:FINE_EDGE] - field[FINE_EDGE]
    fine[h - FINE_EDGE :] = fine[h - 1 - FINE_EDGE] + field[h - FINE_EDGE :] - field[h - 1 - FINE_EDGE]
    if np.any(np.diff(np.arange(h) + fine[:, 0]) <= 0):
        return field, dict(status="fine_fit_failed", reason="refined field folds at the border")
    reserve = checking.copy()
    for y, (left, right) in zip(positions, evidence["domains"], strict=True):
        if right > left:
            reserve[y, left:right] &= column_blocks(right - left) == 1
    sums, _ = row_errors(
        images,
        {"rigid": rigid, "fitted": field, "refined": fine},
        outer,
        reserve,
        device,
    )
    totals = sums[:, :, 1:, :2][..., kept].sum((3, 4))
    better = bool((totals[:, :, 1] < totals[:, :, 0]).all())
    return (fine if better else field), dict(
        status="complete",
        selected="refined" if better else "fitted",
        refined_error_change=(totals[:, :, 1] / totals[:, :, 0] - 1).tolist(),
    )


def _second_frame(images, xy_nm):
    """Rigid position and checking pixels of the middle slice against the slices two away."""
    outer, _ = outer_shift(images, xy_nm)
    grids = [strip_evidence([[p[i], p[1]] for p in images], round(100 / xy_nm)) for i in (0, 2)]
    rigid, _, _ = fit_joint(*grids, outer, field=False)
    return dict(
        images=images,
        outer=outer,
        rigid=rigid,
        checking=checking_pixels(images[0][1].shape, [g["domains"] for g in grids]),
    )


def apply(images, xy_nm, fitted, second_images, device, fine):
    """Turn an accepted fit into the field that is applied. Returns (field or None, record).

    ``fine`` refines the field row by row (the fine fit, validated at 1 nm).

    ``fitted`` has outer, rigid, field, sums, counts, domains. ``second_images`` is the same
    slice between the slices two away (current state), or None when there are none.
    """
    rigid, field, outer = fitted["rigid"], fitted["field"], fitted["outer"]
    h = len(rigid)
    checking = checking_pixels(images[0][1].shape, fitted["domains"])
    gain, edges = held_out_gain(fitted["sums"], fitted["counts"])
    record = dict(best_band_reduction=gain, checks=[])
    harmful = set(harmful_bands(fitted["sums"], fitted["counts"], edges))
    selected = field
    if fine:
        kept = row_weight(edges, harmful, (), h) >= 1
        selected, record["refinement"] = _refine(images, rigid, field, outer, kept, checking, device)
    second = None
    if second_images is None:
        record["two_away"] = "no slice two away"
    else:
        try:
            second = _second_frame(second_images, xy_nm)
            record["two_away"] = "checked"
        except ValueError as error:
            # The slice is still checked against its references; the run counts the skipped check.
            warn("two_away_check_skipped")
            record["two_away"] = f"not checked: {error}"

    def rows(bands):
        return [[int(edges[j]), int(edges[j + 1])] for j in bands]

    forced = []
    for _ in range(ROUNDS):
        weight = row_weight(edges, harmful, forced, h)
        final = rigid + weight[:, None] * (selected - rigid)
        folds = np.flatnonzero(np.diff(np.arange(h) + final[:, 0]) <= 0)
        if len(folds):
            # The transition folds: those bands become exactly rigid, which moves the
            # transition; if they already are, the bands next to them do.
            bands = sorted(
                {
                    int(
                        np.clip(
                            np.searchsorted(edges, r, side="right") - 1,
                            0,
                            len(edges) - 2,
                        )
                    )
                    for r in folds
                }
            )
            new = [j for j in bands if j not in forced] or sorted(
                {j for b in bands for j in (b - 1, b + 1) if 0 <= j < len(edges) - 1 and j not in forced}
            )
            record["checks"].append(dict(folds=[int(folds[0]), int(folds[-1])], made_rigid=rows(new)))
            if not new:
                return None, dict(record, reason="the field folds and no band is left to make rigid")
            forced = sorted(set(forced) | set(new))
            continue
        if not np.any(final != rigid):
            return None, dict(record, reason="no band left after excluding harmful bands")
        sums, counts = row_errors(images, {"rigid": rigid, "applied": final}, outer, checking, device)
        gain, _ = held_out_gain(sums, counts)
        new = [j for j in harmful_bands(sums, counts, edges) if j not in forced]
        check = dict(best_band_reduction=gain, harmful_rows=rows(new))
        record["checks"].append(check)
        if gain is None:
            return None, dict(record, reason="the field as applied no longer shows the held-out gain")
        if not new and second:
            sums, counts = row_errors(
                second["images"],
                {
                    "rigid": second["rigid"],
                    "applied": second["rigid"] + (final - rigid),
                },
                second["outer"],
                second["checking"],
                device,
            )
            new = [j for j in harmful_bands(sums, counts, edges) if j not in forced]
            check["harmful_rows_two_away"] = rows(new)
        if not new:
            record.update(
                best_band_reduction=gain,
                rigid_rows=rows(forced),
                max_displacement_px=float(np.abs(final - rigid).max()),
            )
            return final, record
        forced = sorted(forced + new)
    return None, dict(record, reason=f"harmful or folding bands remained after {ROUNDS} rounds")


def settle(index, count, waiting, corrected, load, saved, xy_nm, device, fine):
    """Decide one accepted slice once every stronger accepted slice near it is settled.

    ``load(j)`` returns [InLens, ESB] of slice j in its current state (corrected slices already
    corrected). The reference on each side is the nearest slice, at most MAX_REFERENCE away,
    that is not ``waiting``; with none, the raw immediate neighbour. With both references the
    raw immediate neighbours the ``saved`` fit is used; otherwise the slice is fitted again and
    must be accepted again. If that fails and no immediate neighbour has been corrected, the
    saved fit against the raw immediate neighbours is used; an error of the new fit is recorded
    (``refit_error``).
    Returns (applied field or None, its deviation from the rigid shift or None, record).
    """
    references = []
    for step in (-1, 1):
        candidates = (index + step * k for k in range(1, MAX_REFERENCE + 1))
        references.append(
            next(
                (j for j in candidates if 0 <= j < count and j not in waiting),
                index + step,
            )
        )
    immediate = [index - 1, index + 1]
    next_to_corrected = any(j in corrected for j in immediate)
    middle = load(index)

    def triplet(a, b):
        left, right = load(a), load(b)
        return [[left[c], middle[c], right[c]] for c in (0, 1)]

    record = dict(references=references)
    fitted = None
    if references != immediate or next_to_corrected:
        images = triplet(*references)
        try:
            again = fit(images, xy_nm, device)
        except ValueError as error:
            again = {}
            record["refit_error"] = str(error)
        if "field" in again and accepted(again["sums"], again["counts"]) is not None:
            fitted, record["source"] = again, "fitted against its references"
        elif next_to_corrected:
            return (
                None,
                None,
                dict(record, reason="no longer accepted once its neighbour is corrected"),
            )
    if fitted is None:
        references = record["references"] = immediate
        images = triplet(*immediate)
        fitted, record["source"] = saved, "fit against the raw immediate neighbours"
    second = None
    if index - 2 >= 0 and index + 2 < count:
        second = triplet(index - 2, index + 2)
    final, detail = apply(images, xy_nm, fitted, second, device, fine)
    record.update(detail)
    return final, None if final is None else final - fitted["rigid"], record
