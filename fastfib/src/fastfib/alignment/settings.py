"""Method constants a run may override, at the caller's own risk.

The defaults are the values the method was validated with (see docs/methods/paired-alignment.md).
Overrides are recorded in ``run.json`` and applied in the main process and in every worker.
"""

from __future__ import annotations

import contextlib
import importlib

# name: (module, attribute, kind, description); kind is "int", "float" or "ints" (a list of ints).
CONSTANTS = {
    "acceptance_reduction": (
        "deformation",
        "FLOOR",
        "float",
        "Minimum error reduction of the accepting band for a deformed slice to be corrected.",
    ),
    "acceptance_z": (
        "deformation",
        "MIN_Z",
        "float",
        "Minimum row-wise z of that reduction.",
    ),
    "harm_z": (
        "deformation",
        "HARM_Z",
        "float",
        "A band whose error rises with row-wise z below minus this value is made rigid.",
    ),
    "harm_rise": (
        "deformation",
        "HARM_RISE",
        "float",
        "A band whose error rises by more than this fraction is made rigid.",
    ),
    "strip_rows": (
        "deformation",
        "STRIP",
        "int",
        "Rows per evidence strip of the deformation fit.",
    ),
    "acceptance_band_rows": (
        "deformation",
        "BAND",
        "int",
        "Rows per acceptance band of the deformation fit.",
    ),
    "max_reference": (
        "deformation",
        "MAX_REFERENCE",
        "int",
        "How many slices away a settled reference slice may be.",
    ),
    "separations": (
        "runner",
        "SEPARATIONS",
        "ints",
        "Slices this far apart are also matched directly for the multi-separation solve.",
    ),
    "far_radius": (
        "runner",
        "FAR_RADIUS",
        "int",
        "Pixels searched around the summed adjacent shifts when matching slices 2 to 16 apart.",
    ),
    "robust_px": (
        "runner",
        "ROBUST_PX",
        "float",
        "Smallest residual (px) at which a shift measurement starts to lose weight in the solve.",
    ),
    "vote_bands": (
        "runner",
        "VOTE_BANDS",
        "int",
        "Every shift of the solve is the middle value of the matches of this many bands of rows.",
    ),
    "vote_min": (
        "runner",
        "VOTE_MIN",
        "int",
        "With fewer matched bands a pair has no voted shift of its own.",
    ),
    "vote_radius": (
        "runner",
        "VOTE_RADIUS",
        "int",
        "Pixels searched around the whole-image shift when matching a band.",
    ),
    "band_passes": (
        "runner",
        "BAND_PASSES",
        "ints",
        "Band correction: the image height is cut into this many bands, pass after pass.",
    ),
    "band_reach": (
        "runner",
        "BAND_REACH",
        "int",
        "Band correction: neighbours up to this many slices away on both sides are compared.",
    ),
    "lean_slices": (
        "runner",
        "LEAN_SLICES",
        "float",
        "Lean removal: Gaussian width (slices) of the local straight line taken as the slow drift.",
    ),
    "depth_block_nm": (
        "depth",
        "BLOCK_NM",
        "float",
        "Depth: images are averaged over square blocks of about this size (nm) before comparison.",
    ),
    "damaged_spreads": (
        "depth",
        "DAMAGED",
        "float",
        "Depth: a slice this many robust spreads less like both neighbours is treated as damaged.",
    ),
    "suspect_steps": (
        "depth",
        "SUSPECT",
        "float",
        "Depth: a step thicker than this many nominal steps is reported as suspect.",
    ),
    "min_step_share": (
        "depth",
        "MIN_SHARE",
        "float",
        "Depth: a step is never thinner than this share of the nominal step.",
    ),
    "ruler_window": (
        "depth",
        "RULER_WINDOW",
        "int",
        "Depth: slices on either side over which the sideways ruler is the median.",
    ),
    "ceiling_window": (
        "depth",
        "CEILING_WINDOW",
        "int",
        "Depth: slices on either side for the local likeness of neighbours.",
    ),
    "depth_smoothing": (
        "depth",
        "SMOOTH",
        "float",
        "Depth: penalty on the step thickness changing abruptly.",
    ),
}


def _module(name):
    return importlib.import_module(f"fastfib.alignment.{name}")


def defaults():
    """The current value of every constant, by name (lists for "ints")."""
    out = {}
    for name, (module, attribute, kind, _) in CONSTANTS.items():
        value = getattr(_module(module), attribute)
        out[name] = list(value) if kind == "ints" else value
    return out


def checked(overrides):
    """Every constant with ``overrides`` applied, validated; raises ValueError for unknown or invalid values."""
    values = defaults()
    for name, value in (overrides or {}).items():
        if name not in CONSTANTS:
            raise ValueError(f"Unknown alignment setting: {name}")
        kind = CONSTANTS[name][2]
        if kind == "ints":
            if (
                not isinstance(value, (list, tuple))
                or not value
                or not all(isinstance(v, int) and not isinstance(v, bool) and v > 0 for v in value)
            ):
                raise ValueError(f"{name} must be a non-empty list of positive integers")
            value = sorted(set(int(v) for v in value))
        elif kind == "int":
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        else:
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not float(value) == float(value):
                raise ValueError(f"{name} must be a finite number")
            value = float(value)
            if value in (float("inf"), float("-inf")) or value < 0:
                raise ValueError(f"{name} must be a finite, non-negative number")
        values[name] = value
    return values


def apply(values):
    """Set the module constants to ``values`` (as ``checked`` returns them)."""
    for name, value in values.items():
        module, attribute, kind, _ = CONSTANTS[name]
        setattr(_module(module), attribute, tuple(value) if kind == "ints" else value)


@contextlib.contextmanager
def applied(values):
    """Apply ``values`` for the duration of the block, then restore the previous constants."""
    previous = defaults()
    apply(values)
    try:
        yield
    finally:
        apply(previous)
