"""Patch proposals of a slice pair: fixed square patches matched within a search radius.

Corresponding patches of the two slices give NCC score surfaces over every whole-pixel movement
within the radius; their mean loss is minimized with a 3x3 quadratic fractional fit. Where the
patches suggest different movements above and below some row, both plates are kept as candidates,
and ``choose_neighbor_context`` picks among them with the outer neighbours.
"""

from __future__ import annotations

import copy

import math

from dataclasses import asdict, dataclass

from itertools import product

from typing import Callable

import cv2

import numpy as np

from .fractional_alignment import refine_minimum, sample_surfaces

NUMERICAL_GAP = 4e-6


@dataclass(frozen=True)
class Config:
    patch_nm: float = 500.0
    radius_nm: float = 100.0
    min_tiles: int = 8
    tolerance_nm: float = 10.0
    min_gap_errors: float = 2.0
    split_gap_sigma: float = 2.0
    split_agreement: float = 0.8
    split_min_fraction: float = 0.2

    def __post_init__(self):
        for name, value in asdict(self).items():
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{name} must be numeric")
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
        for name in (
            "patch_nm",
            "radius_nm",
            "tolerance_nm",
            "min_gap_errors",
            "split_gap_sigma",
        ):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.patch_nm <= 2 * self.radius_nm or self.tolerance_nm >= self.radius_nm:
            raise ValueError("Require patch_nm > 2*radius_nm > 2*tolerance_nm")
        if not isinstance(self.min_tiles, int) or self.min_tiles < 4:
            raise ValueError("min_tiles must be an integer >= 4")
        if not 0.5 < self.split_agreement <= 1 or not 0 < self.split_min_fraction < 0.5:
            raise ValueError("Invalid split support settings")

    def geometry(self, xy_nm: float) -> dict:
        if not math.isfinite(xy_nm) or xy_nm <= 0:
            raise ValueError("Stored XY nm/pixel must be finite and positive")
        p = math.floor(self.patch_nm / xy_nm + 0.5)
        r = math.ceil(self.radius_nm / xy_nm)
        k = p - 2 * r
        tolerance = max(1, math.ceil(self.tolerance_nm / xy_nm))
        if r < 1 or k < 2 or tolerance >= 2 * r:
            raise ValueError("Sampling leaves insufficient comparison/search support")
        return dict(
            patch_px=p,
            radius_px=r,
            core_px=k,
            surface_width=2 * r + 1,
            tolerance_px=tolerance,
            xy_nm=float(xy_nm),
            actual_patch_nm=p * xy_nm,
            actual_radius_nm=r * xy_nm,
            actual_core_nm=k * xy_nm,
            actual_tolerance_nm=tolerance * xy_nm,
        )


@dataclass
class Evidence:
    surfaces: np.ndarray
    coordinates: np.ndarray
    geometry: dict
    image_shape: tuple[int, int]
    rejected: dict


def validate_planes(reference: np.ndarray, moving: np.ndarray) -> None:
    if reference.ndim != 2 or moving.ndim != 2 or reference.shape != moving.shape:
        raise ValueError("Both inputs must be full, equally shaped 2D planes")
    if reference.dtype != np.uint8 or moving.dtype != np.uint8:
        raise ValueError("Registration inputs must be grayscale uint8")


def patch_response(a: np.ndarray, b: np.ndarray, radius: int) -> tuple[np.ndarray | None, str | None]:
    """One NCC call inside two fixed windows; no read outside either window."""
    validate_planes(a, b)
    if a.shape[0] != a.shape[1] or not isinstance(radius, int) or radius < 1:
        raise ValueError("Square windows and a positive integer movement limit required")
    p = a.shape[0]
    k = p - 2 * radius
    if k < 2:
        raise ValueError("Movement limit consumes the comparison area")
    if np.any(a == 255) or np.any(b == 255):
        return None, "contains_255"
    core = a[radius : p - radius, radius : p - radius]
    if np.ptp(core) == 0:
        return None, "constant_reference_core"
    # Exact uint8 extrema avoid both low-contrast thresholds and moment cancellation.
    kernel = np.ones((k, k), np.uint8)
    low = cv2.erode(b, kernel, anchor=(0, 0), borderType=cv2.BORDER_CONSTANT, borderValue=255)
    high = cv2.dilate(b, kernel, anchor=(0, 0), borderType=cv2.BORDER_CONSTANT, borderValue=0)
    width = 2 * radius + 1
    if np.any(low[:width, :width] == high[:width, :width]):
        return None, "constant_moving_footprint"
    pooled = (float(core.sum(dtype=np.float64)) + float(b.sum(dtype=np.float64))) / (core.size + b.size)
    response = cv2.matchTemplate(
        b.astype(np.float32) - pooled,
        core.astype(np.float32) - pooled,
        cv2.TM_CCOEFF_NORMED,
    )
    if response.shape != (width, width):
        raise RuntimeError("OpenCV response does not match fixed-window coordinates")
    if not np.isfinite(response).all():
        return None, "nonfinite_ncc"
    return response, None


def build_evidence(
    reference: np.ndarray,
    moving: np.ndarray,
    xy_nm: float,
    config: Config = Config(),
) -> Evidence:
    """Score surfaces of the patches of a grid from the top left corner, one patch apart."""
    validate_planes(reference, moving)
    geometry = config.geometry(xy_nm)
    p, r, width = geometry["patch_px"], geometry["radius_px"], geometry["surface_width"]
    arrays, coordinates, rejected = [], [], {}
    for y in range(0, reference.shape[0] - p + 1, p):
        for x in range(0, reference.shape[1] - p + 1, p):
            a, b = reference[y : y + p, x : x + p], moving[y : y + p, x : x + p]
            if np.any(a == 255) or np.any(b == 255):
                rejected["contains_255"] = rejected.get("contains_255", 0) + 1
                continue
            response, reason = patch_response(a, b, r)
            if response is None:
                rejected[reason] = rejected.get(reason, 0) + 1
                continue
            arrays.append(response)
            coordinates.append((y, x))
    surfaces = np.stack(arrays) if arrays else np.empty((0, width, width), np.float32)
    return Evidence(
        surfaces,
        np.asarray(coordinates, dtype=np.int32).reshape(-1, 2),
        geometry,
        reference.shape,
        rejected,
    )


def aggregate_cost(surfaces: np.ndarray) -> np.ndarray:
    """Mean over the patches of each patch's loss from its own peak score, at every movement."""
    if surfaces.ndim != 3 or not len(surfaces) or not np.isfinite(surfaces).all():
        raise ValueError("Finite, nonempty per-patch score surfaces required")
    peaks = surfaces.max(axis=(1, 2))[:, None, None]
    losses = peaks - surfaces
    return losses.mean(axis=0, dtype=np.float64)


def _position_to_shift(position: tuple[int, int], radius: int) -> list[int]:
    return [radius - int(position[0]), radius - int(position[1])]


def _choice(
    evidence: Evidence,
    ids: np.ndarray,
    config: Config,
    minimum: int,
    spatial_check: bool,
) -> tuple[dict, np.ndarray | None]:
    count, geometry = len(ids), evidence.geometry
    base = dict(
        shift_yx=[0, 0],
        resolved=False,
        reason="insufficient_tiles",
        support=count,
        tile_ids=ids.tolist(),
        boundary=False,
    )
    if count < minimum:
        return base, None
    surfaces = evidence.surfaces[ids]
    cost = aggregate_cost(surfaces)
    position = tuple(map(int, np.unravel_index(np.argmin(cost), cost.shape)))
    radius, tolerance = geometry["radius_px"], geometry["tolerance_px"]
    fitted, fit_record = refine_minimum(cost, position)
    integer_shift = _position_to_shift(position, radius)
    shift = (radius - fitted).tolist()
    base.update(
        shift_yx=shift,
        integer_shift_yx=integer_shift,
        fractional_fit=fit_record,
        objective_loss=float(sample_surfaces(cost[None], fitted)[0]),
        integer_objective_loss=float(cost[position]),
        mean_ncc=float(sample_surfaces(surfaces, fitted).mean()),
        boundary=any(v in (0, 2 * radius) for v in position),
    )
    competitor = cost.copy()
    y, x = position
    competitor[
        max(0, y - tolerance) : y + tolerance + 1,
        max(0, x - tolerance) : x + tolerance + 1,
    ] = np.inf
    if not np.isfinite(competitor).any():
        base["reason"] = "no_separated_comparison"
        return base, cost
    second = tuple(map(int, np.unravel_index(np.argmin(competitor), competitor.shape)))
    second_fitted, second_fit = refine_minimum(cost, second)
    # The competing point is selected outside the winning neighborhood. A wide
    # local fit may slide back into the same peak; that is not another movement.
    if np.max(np.abs(second_fitted - fitted)) <= tolerance:
        second_fitted = np.asarray(second, dtype=float)
        second_fit = dict(
            second_fit,
            accepted=False,
            reason="entered_winning_neighborhood",
            offset_yx=[0.0, 0.0],
        )
    delta = sample_surfaces(surfaces, fitted) - sample_surfaces(surfaces, second_fitted)
    error = float(delta.std(ddof=1) / math.sqrt(count)) if count > 1 else 0.0
    gap = float(sample_surfaces(cost[None], second_fitted)[0] - sample_surfaces(cost[None], fitted)[0])
    gap_errors = gap / error if error > 0 else None
    base.update(
        competing_shift_yx=(radius - second_fitted).tolist(),
        competing_integer_shift_yx=_position_to_shift(second, radius),
        competing_fractional_fit=second_fit,
        objective_gap=gap,
        gap_standard_error=error,
        gap_errors=gap_errors,
        numerical_gap_floor=NUMERICAL_GAP,
    )
    reason = None
    if np.ptp(cost) <= NUMERICAL_GAP:
        reason = "flat_surface"
    elif base["boundary"]:
        reason = "search_boundary"
    elif gap <= NUMERICAL_GAP or (gap_errors is not None and gap_errors < config.min_gap_errors):
        reason = "competing_or_broad_match"
    jackknife = []
    if spatial_check:
        coordinates = evidence.coordinates[ids] + geometry["patch_px"] / 2
        quadrant = (coordinates[:, 0] >= evidence.image_shape[0] / 2).astype(int) * 2
        quadrant += (coordinates[:, 1] >= evidence.image_shape[1] / 2).astype(int)
        for section in np.unique(quadrant):
            remaining = surfaces[quadrant != section]
            if len(remaining) < minimum:
                jackknife.append(dict(excluded_quadrant=int(section), enough_tiles=False))
                continue
            alternative_cost = aggregate_cost(remaining)
            peak = tuple(map(int, np.unravel_index(np.argmin(alternative_cost), cost.shape)))
            alternative_fitted, _ = refine_minimum(alternative_cost, peak)
            movement = (radius - alternative_fitted).tolist()
            change = float(np.max(np.abs(np.asarray(movement) - shift)))
            jackknife.append(
                dict(
                    excluded_quadrant=int(section),
                    enough_tiles=True,
                    shift_yx=movement,
                    change_px=change,
                    change_nm=change * geometry["xy_nm"],
                )
            )
        if reason is None and any(j.get("change_px", 0) > tolerance for j in jackknife):
            reason = "spatial_instability"
    base.update(resolved=reason is None, reason=reason or "measured", spatial_checks=jackknife)
    return base, cost


def _split_groups(evidence: Evidence, primary: list[int], secondary: list[int], config: Config):
    radius = evidence.geometry["radius_px"]
    a, b = (
        np.asarray([radius - x for x in primary]),
        np.asarray([radius - x for x in secondary]),
    )
    surfaces = evidence.surfaces
    difference = surfaces[:, a[0], a[1]] - surfaces[:, b[0], b[1]]
    variation = surfaces.std(axis=(1, 2), dtype=np.float64)
    informative = np.abs(difference) > config.split_gap_sigma * variation
    total = len(surfaces)
    if int(informative.sum()) < math.ceil(total / 2):
        return None
    preference = difference >= 0
    centers = evidence.coordinates[:, 0] + evidence.geometry["patch_px"] / 2
    heights = np.unique(centers)
    minimum = max(4, math.ceil(total * config.split_min_fraction))
    best = None
    for cut in (heights[:-1] + heights[1:]) / 2:
        above = centers < cut
        for upper_prefers_primary in (True, False):
            agrees = preference == np.where(above, upper_prefers_primary, not upper_prefers_primary)
            upper = np.flatnonzero(informative & agrees & above)
            lower = np.flatnonzero(informative & agrees & ~above)
            matched = len(upper) + len(lower)
            if min(len(upper), len(lower)) < minimum:
                continue
            if matched / int(informative.sum()) < config.split_agreement:
                continue
            if any(len(np.unique(evidence.coordinates[group, 1])) < 2 for group in (upper, lower)):
                continue
            ranking = (matched, min(len(upper), len(lower)), -float(cut))
            if best is None or ranking > best[0]:
                best = ranking, upper, lower, float(cut)
    if best is None:
        return None
    return dict(
        upper=best[1],
        lower=best[2],
        split_y_px=best[3],
        informative_tiles=int(informative.sum()),
        partition_agreement=best[0][0] / int(informative.sum()),
    )


def _set_selected(result: dict, index: int, source: str) -> None:
    chosen = result["candidates"][index]
    result.update(
        selected_candidate=index,
        resolved=chosen["resolved"],
        reason=chosen["reason"],
        shift_yx=chosen["shift_yx"] if chosen["resolved"] else [0, 0],
        candidate_shift_yx=chosen["shift_yx"],
        selection_source=source,
        support=chosen["support"],
        mean_ncc=chosen.get("mean_ncc"),
        boundary=chosen.get("boundary", False),
    )


def analyze_evidence(evidence: Evidence, config: Config = Config()) -> dict:
    """The movement of the mean loss of all patches, with its upper and lower plates when they differ."""
    ids = np.arange(len(evidence.surfaces))
    choice, cost = _choice(evidence, ids, config, config.min_tiles, True)
    result = dict(
        geometry=evidence.geometry,
        usable_tiles=len(ids),
        rejected=evidence.rejected,
        unconstrained_choice=choice,
        candidates=[choice],
        split=False,
    )
    if cost is not None and "competing_shift_yx" in choice:
        groups = _split_groups(
            evidence,
            choice["integer_shift_yx"],
            choice["competing_integer_shift_yx"],
            config,
        )
        if groups is not None:
            branches = []
            for name in ("upper", "lower"):
                branch, _ = _choice(evidence, groups[name], config, 4, False)
                branch["plate"] = name
                branches.append(branch)
            result["split_detection"] = {k: v for k, v in groups.items() if k not in ("upper", "lower")}
            result["plate_checks"] = branches
            if all(branch["resolved"] for branch in branches):
                distance = np.max(np.abs(np.asarray(branches[0]["shift_yx"]) - branches[1]["shift_yx"]))
                if distance > evidence.geometry["tolerance_px"]:
                    result.update(split=True, candidates=branches)
    selected = (
        min(
            range(len(result["candidates"])),
            key=lambda i: (
                -result["candidates"][i]["support"],
                -result["candidates"][i].get("mean_ncc", -math.inf),
                i,
            ),
        )
        if result["split"]
        else 0
    )
    _set_selected(
        result,
        selected,
        "larger_supported_plate" if result["split"] else "combined_surface",
    )
    result["independent_shift_yx"] = result["shift_yx"].copy()
    result["independent_selected_candidate"] = selected
    return result


def choose_neighbor_context(
    pairs: list[dict],
    outer_pair: Callable[[int], dict],
    xy_nm: float,
    config: Config = Config(),
) -> tuple[list[dict], list[dict]]:
    """Choose existing credible alternatives, never synthesize bypass/fallback shifts."""
    chosen, records, locked = copy.deepcopy(pairs), [], set()
    possible = {
        center for i, pair in enumerate(pairs) if pair["split"] for center in (i, i + 1) if 0 < center < len(pairs)
    }
    centers = sorted(
        possible,
        key=lambda z: (-(int(pairs[z - 1]["split"]) + int(pairs[z]["split"])), z),
    )
    tolerance = config.geometry(xy_nm)["tolerance_px"]
    for center in centers:
        edges = (center - 1, center)
        trace = dict(center_slice_index=center, pair_indices=list(edges), status="pending")
        if any(edge in locked for edge in edges):
            trace["status"] = "overlapping_context_review"
            records.append(trace)
            continue
        direct = outer_pair(center)
        trace["outer_comparison"] = direct
        both_split = all(chosen[edge]["split"] for edge in edges)
        direct_credible = direct["resolved"] and not direct["split"]
        if not direct_credible and not both_split:
            trace["status"] = "missing_clean_neighbor_evidence"
            records.append(trace)
            continue
        if direct["split"]:
            trace["status"] = "outer_comparison_also_split"
            records.append(trace)
            continue
        combinations = []
        left, right = (chosen[edge]["candidates"] for edge in edges)
        for i, j in product(range(len(left)), range(len(right))):
            a, b = left[i], right[j]
            if not a["resolved"] or not b["resolved"]:
                continue
            if both_split and a["plate"] != b["plate"]:
                continue
            total = np.asarray(a["shift_yx"]) + b["shift_yx"]
            residual = total - direct["shift_yx"] if direct_credible else None
            if residual is not None and np.max(np.abs(residual)) > tolerance:
                continue
            score = (
                a["support"] + b["support"],
                a["mean_ncc"] + b["mean_ncc"],
                int(a.get("plate") == "upper") + int(b.get("plate") == "upper"),
                -i,
                -j,
            )
            combinations.append((score, i, j, residual))
        if not combinations:
            trace["status"] = "context_conflict_unresolved"
            for edge in edges:
                if chosen[edge]["split"]:
                    chosen[edge].update(
                        resolved=False,
                        reason="neighbor_context_conflict",
                        shift_yx=[0, 0],
                        selection_source="neighbor_context",
                        context_center=center,
                    )
                    locked.add(edge)
            records.append(trace)
            continue
        _, i, j, residual = max(combinations, key=lambda entry: entry[0])
        trace.update(
            status="selected" if direct_credible else "same_plate_without_outer_confirmation",
            selected_candidates=[i, j],
            before_shifts=[chosen[edge]["shift_yx"] for edge in edges],
            cycle_residual_yx=residual.tolist() if residual is not None else None,
        )
        for edge, index in zip(edges, (i, j), strict=True):
            _set_selected(chosen[edge], index, "neighbor_context")
            chosen[edge]["context_center"] = center
            if chosen[edge]["split"]:
                locked.add(edge)
        trace["after_shifts"] = [chosen[edge]["shift_yx"] for edge in edges]
        records.append(trace)
    return chosen, records
