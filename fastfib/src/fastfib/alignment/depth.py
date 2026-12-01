"""Depth of every slice of an aligned run, from the images alone, and an evenly spaced copy of the stack.

Milling does not remove the same thickness at every step. Two slices far apart look less alike than two slices
close together, so likeness can stand in for distance, if one knows how much likeness is lost per nanometre.
That is measured inside the slices, where distance is known: a slice is compared with its neighbour moved
sideways by known numbers of pixels. This "ruler" is measured at every place along the stack, because where the
sample is coarse a picture can move far before it changes. The likeness of two slices some steps apart is then
read off the local ruler as a distance, and the step thicknesses that agree best with all those distances are
solved for.

It assumes that structures are, on average, as fine along Z as they are sideways. Only the thickness of one step
relative to another is found: the total depth of the stack is set by the caller (number of steps times the
nominal step). No recorded Z, file name or log is used.
"""

import json
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import shared_memory
from pathlib import Path

BLOCK_NM = 8.0  # the images are averaged over square blocks of about this size before anything is compared
LAGS_NM = (
    8.0,
    16.0,
    32.0,
)  # nominal separations whose likeness is turned into a distance
DAMAGED = 6.0  # a slice this many spreads less like both its neighbours than usual is left out of the estimate
SUSPECT = 4.0  # a step thicker than this many nominal steps is reported: more likely bad slices than milling
SHIFTS = (0, 1, 2, 3, 4, 6, 8, 12, 16)  # sideways shifts of the ruler, in blocks
CEILING_WINDOW = 15  # slices on either side for the local likeness of neighbours
RULER_WINDOW = 32  # slices on either side over which the ruler is the median
SMOOTH = 3.0
MIN_SHARE = 0.02  # a step is never thinner than this share of the nominal step
MIN_PIXELS = 500  # blocks two images must share to be compared
_SHARED = {}


def settings(xy_nm, z_nm):
    """(block in px, separations in slices) for a stack sampled at ``xy_nm`` with nominal step ``z_nm``."""
    block = max(1, round(BLOCK_NM / float(xy_nm)))
    lags = sorted({max(2, round(lag / float(z_nm))) for lag in LAGS_NM})
    return block, tuple(lags)


def reduce(image, block):
    """``image`` averaged over block x block px, float32; a block touching the outside is nan.

    Outside is 255 for uint8, 65535 for uint16 and NaN for float32 (the "On Z" intermediate stacks).
    """
    import numpy as np

    from .intensity import is_outside

    h, w = image.shape[0] // block * block, image.shape[1] // block * block
    cut = image[:h, :w].reshape(h // block, block, w // block, block)
    out = cut.mean((1, 3), dtype=np.float32)
    out[is_outside(cut).any((1, 3))] = np.nan
    return out


def _correlation(a, b):
    import numpy as np

    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < MIN_PIXELS:
        return float("nan")
    x, y = a[ok].astype(np.float64), b[ok].astype(np.float64)
    x, y = x - x.mean(), y - y.mean()
    scale = np.sqrt((x * x).sum() * (y * y).sum())
    return float((x * y).sum() / scale) if scale > 0 else float("nan")


def measure(planes, index, lags, shifts=SHIFTS):
    """Likeness of plane ``index`` of ``planes`` [slice, y, x] with later planes.

    Returns (along, sideways): ``along`` is its correlation with the planes 1 and ``lags`` further on;
    ``sideways`` [axis, shift] its correlation with the next plane moved by ``shifts`` blocks in Y and in X.
    The next plane is used, not the plane itself, so that the two pictures never share their noise.
    """
    n = len(planes)
    a = planes[index]
    along = [_correlation(a, planes[index + lag]) if index + lag < n else float("nan") for lag in (1, *lags)]
    if index + 1 >= n:
        return along, [[float("nan")] * len(shifts)] * 2
    b = planes[index + 1]
    sideways = [
        [_correlation(a[s:], b[: a.shape[0] - s]) for s in shifts],
        [_correlation(a[:, s:], b[:, : a.shape[1] - s]) for s in shifts],
    ]
    return along, sideways


def damaged_slices(along):
    """Slices that are unlike both their neighbours, in every channel: bool [slice].

    A thick step makes one pair of neighbours unlike; a slice that is unlike the one before it and the one after
    it is a bad picture (lost contrast, charging), and says nothing about distance. ``along`` as for
    ``thickness``. A pair is unlike when its loss of likeness, against the local likeness of neighbours, is more
    than DAMAGED robust spreads of that loss over the stack.
    """
    import numpy as np

    along = np.asarray(along, float)
    n = along.shape[1]
    low = np.ones(n, bool)
    for channel in along:
        near = channel[:, 0]
        ceiling = np.array([np.nanmedian(near[max(0, i - CEILING_WINDOW) : i + CEILING_WINDOW + 1]) for i in range(n)])
        loss = 1 - near / ceiling
        spread = 1.4826 * np.nanmedian(np.abs(loss - np.nanmedian(loss)))
        low &= loss > DAMAGED * spread
    bad = np.zeros(n, bool)
    bad[1:] = low[:-1] & low[1:]
    return bad


def _distances(along, sideways, lags, shifts_px):
    """(index, lag, distance in px) for every pair of one channel, read off the local ruler."""
    import numpy as np

    n = len(along)
    ceiling = np.array([np.nanmedian(along[max(0, i - CEILING_WINDOW) : i + CEILING_WINDOW + 1, 0]) for i in range(n)])
    relative = sideways / sideways[:, :, :1]
    ruler = np.array([np.nanmedian(relative[max(0, i - RULER_WINDOW) : i + RULER_WINDOW + 1], 0) for i in range(n)])
    ruler = np.minimum.accumulate(ruler, axis=2)  # likeness never rises with distance
    index, lag_of, wanted = [], [], []
    for k, lag in enumerate(lags, 1):
        for i in range(n - lag):
            if not np.isfinite(along[i, k]):
                continue
            likeness = along[i, k] / np.nanmean(ceiling[i : i + lag])
            both = []
            for curve in ruler[min(i + lag // 2, n - 2)]:
                if not np.all(np.isfinite(curve)):
                    both.append(np.nan)
                elif likeness >= curve[-1]:
                    both.append(np.interp(-likeness, -curve, shifts_px))
                elif curve[-2] - curve[-1] <= 0:
                    both.append(np.nan)
                else:  # beyond the ruler: its last slope is continued
                    both.append(
                        shifts_px[-1]
                        + (curve[-1] - likeness) * (shifts_px[-1] - shifts_px[-2]) / (curve[-2] - curve[-1])
                    )
            if np.all(np.isfinite(both)):
                index.append(i)
                lag_of.append(lag)
                wanted.append(np.sqrt(max(both[0], 1e-6) * max(both[1], 1e-6)))
    return np.array(index, int), np.array(lag_of, int), np.array(wanted)


def _solve(n, total, index, lag, wanted):
    """Thickness of the n - 1 steps (sum ``total``) whose sums agree best with the pairs' distances."""
    import numpy as np
    from scipy.optimize import lsq_linear
    from scipy.sparse import coo_matrix, vstack

    if len(index) < n:
        raise ValueError("too few pairs of slices could be compared: thickness cannot be estimated")
    rows = np.repeat(np.arange(len(index)), lag)
    cols = np.concatenate([np.arange(i, i + k) for i, k in zip(index, lag, strict=True)])
    span = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(index), n - 1)).tocsr()
    bend = coo_matrix(
        (
            np.tile([1.0, -2.0, 1.0], n - 3),
            (
                np.repeat(np.arange(n - 3), 3),
                (np.arange(n - 3)[:, None] + np.arange(3)).ravel(),
            ),
        ),
        shape=(n - 3, n - 1),
    ).tocsr()
    weight = 1.0 / np.sqrt(lag)  # a pair constrains the sum of `lag` thicknesses
    nominal = total / (n - 1)
    wanted = wanted * nominal / np.median(wanted / lag)  # ruler px to about nm; the total is set below
    system = vstack(
        [
            span.multiply(weight[:, None]),
            SMOOTH * bend * np.sqrt(np.mean(weight**2) * 16),
        ]
    ).tocsr()
    solved = lsq_linear(
        system,
        np.r_[wanted * weight, np.zeros(n - 3)],
        bounds=(MIN_SHARE * nominal, np.inf),
        lsmr_tol="auto",
        max_iter=200,
    )
    return solved.x * total / solved.x.sum()


def thickness(along, sideways, total, lags, shifts_px, names=("InLens", "ESB")):
    """Step thicknesses from the measurements of every channel (one or two).

    ``along`` [channel, slice, 1 + lags] and ``sideways`` [channel, slice, axis, shift] as ``measure`` gives
    them; ``names`` name the channels. Returns {name of each channel, "both"}: arrays of n - 1 thicknesses
    that sum to ``total``; "both" is from all channels together (with one channel, that channel's).
    Pairs with a damaged slice (``damaged_slices``) are not used; the steps next to it follow from the pairs
    that span it.
    """
    import numpy as np

    along, sideways = np.array(along, float), np.array(sideways, float)
    n = along.shape[1]
    for j in np.flatnonzero(damaged_slices(along)):
        along[:, j] = np.nan
        sideways[:, j] = np.nan
        if j >= 1:
            sideways[:, j - 1] = np.nan
        for k, lag in enumerate((1, *lags)):
            if j - lag >= 0:
                along[:, j - lag, k] = np.nan
    pairs = [_distances(along[c], sideways[c], lags, np.asarray(shifts_px, float)) for c in range(len(names))]
    steps = {name: _solve(n, total, *pairs[c]) for c, name in enumerate(names)}
    steps["both"] = (
        steps[names[0]]
        if len(names) == 1
        else _solve(n, total, *(np.concatenate([p[j] for p in pairs]) for j in range(3)))
    )
    return steps


def _planes(name, shape):
    import numpy as np

    if name not in _SHARED:
        memory = shared_memory.SharedMemory(name=name)
        _SHARED[name] = (memory, np.ndarray(shape, np.float32, buffer=memory.buf))
    return _SHARED[name][1]


def _read(job):
    import tifffile

    files, index, memory, shape, block = job
    planes = _planes(memory, shape)
    for channel, path in enumerate(files):
        planes[channel, index] = reduce(tifffile.imread(path), block)
    return index


def _measure(job):
    memory, shape, index, lags, shifts = job
    planes = _planes(memory, shape)
    return [measure(planes[channel], index, lags, shifts) for channel in range(shape[0])]


def _pool(workers):
    """Processes for reading, measuring and blending; started fresh (spawn), as the caller may run threads."""
    return ProcessPoolExecutor(
        workers or max(1, min(96, len(os.sched_getaffinity(0)) // 2)),
        mp_context=multiprocessing.get_context("spawn"),
    )


def estimate_depths(run, z_nm, *, xy_nm, stacks, workers=None):
    """Estimate the depth of every slice of the finished run ``run`` and write ``depths.json`` there.

    ``stacks`` maps a name to (folder, filenames in slice order) of each detector's aligned slices
    (one or two); the slices are named as in the run's geometry.

    ``z_nm`` is the nominal step; the stack is given a total depth of (slices - 1) * z_nm. ``xy_nm`` is the
    pixel size. With two detectors thickness is estimated from each separately (their agreement is
    reported) and from both together (used); with one, from it alone.
    """
    import numpy as np
    import tifffile

    run = Path(run)
    names = [s["name"] for s in json.loads((run / "geometry.json").read_text())["slices"]]
    channels = list(stacks)
    paths = [[str(Path(folder) / file) for file in files] for folder, files in stacks.values()]
    if any(len(p) != len(names) for p in paths):
        raise ValueError("Every detector needs one aligned slice per slice of the run")
    n = len(names)
    block, lags = settings(xy_nm, z_nm)
    if n < 4 * max(lags):
        raise ValueError(f"{n} slices are too few to estimate thickness (at least {4 * max(lags)} needed)")
    total = (n - 1) * float(z_nm)
    first = reduce(tifffile.imread(paths[0][0]), block)
    shape = (len(paths), n, *first.shape)
    shifts = [s for s in SHIFTS if s < min(first.shape) // 2]
    memory = shared_memory.SharedMemory(create=True, size=int(np.prod(shape)) * 4)
    try:
        with _pool(workers) as pool:
            list(
                pool.map(
                    _read,
                    [([p[i] for p in paths], i, memory.name, shape, block) for i in range(n)],
                    chunksize=4,
                )
            )
            rows = list(
                pool.map(
                    _measure,
                    [(memory.name, shape, i, tuple(lags), tuple(shifts)) for i in range(n)],
                    chunksize=8,
                )
            )
    finally:
        memory.close()
        memory.unlink()
    along = np.array([[row[c][0] for row in rows] for c in range(len(paths))])
    sideways = np.array([[row[c][1] for row in rows] for c in range(len(paths))])
    steps = thickness(along, sideways, total, lags, np.array(shifts, float) * block, channels)
    damaged = damaged_slices(along)

    def smooth(values, width):
        return np.convolve(
            np.pad(values, width // 2, mode="edge"),
            np.ones(width) / width,
            mode="valid",
        )[: len(values)]

    agreement = (
        {
            str(width): float(np.corrcoef(smooth(steps[channels[0]], width), smooth(steps[channels[1]], width))[0, 1])
            for width in (1, 5, 15, 41)
        }
        if len(channels) == 2
        else None
    )
    depth = np.r_[0.0, np.cumsum(steps["both"])]
    report = dict(
        format="fastfib-depths",
        detectors=channels,
        z_nm=float(z_nm),
        total_depth_nm=total,
        note="relative thickness from image likeness, turned into distance by a ruler measured sideways inside the slices; total depth is nominal",
        channel_agreement_by_smoothing_width=agreement,
        thickness_nm_percentiles_1_25_50_75_99=np.percentile(steps["both"], [1, 25, 50, 75, 99]).tolist(),
        damaged_slices=[names[i] for i in np.flatnonzero(damaged)],
        suspect_steps=[
            dict(after=names[i], step_nm=float(steps["both"][i]))
            for i in np.flatnonzero(steps["both"] > SUSPECT * float(z_nm))
        ],
        fit=dict(
            block_px=block,
            lags=list(lags),
            shifts_px=[s * block for s in shifts],
            neighbour_likeness_median=np.nanmedian(along[:, :, 0], 1).tolist(),
            likeness_by_lag_median=np.nanmedian(along[:, :, 1:], 1).tolist(),
            ruler_median=np.nanmedian(sideways / sideways[:, :, :, :1], 1).tolist(),
        ),
        slices=[
            dict(
                name=name,
                depth_nm=float(depth[i]),
                step_to_next_nm=None if i == n - 1 else float(steps["both"][i]),
                step_to_next_by_detector_nm=None if i == n - 1 else {name: float(steps[name][i]) for name in channels},
            )
            for i, name in enumerate(names)
        ],
    )
    (run / "depths.json").write_text(json.dumps(report, indent=1) + "\n")
    return report


def _blend(job):
    import tifffile

    from .intensity import apply, decode_intermediate
    from .intensity import coding as code
    from .runner import tiff_options

    folders, before, after, share, name, xy_nm, compress, coding = job  # before, after: slice positions
    for stack, out, files, window in folders:
        # The intermediate keeps fractions: blend in input units, round once, into the output type.
        values, valid = decode_intermediate(tifffile.imread(Path(stack) / files[before]), coding["input_bits"])
        if after is not None:
            other, other_valid = decode_intermediate(tifffile.imread(Path(stack) / files[after]), coding["input_bits"])
            # In place (the planes are large): (1 − share)·a + share·b.
            values *= 1 - share
            other *= share
            values += other
            valid &= other_valid
        pixels = apply(code(coding["input_bits"], coding["bits"], window), values, valid)
        tifffile.imwrite(Path(out) / name, pixels, **tiff_options(xy_nm, compress))
    return name


def export_even(run, folders, workers=None, compress=False, input_bits=8, bits=8, windows=None):
    """Write aligned stacks of ``run`` resampled to evenly spaced depths (``depths.json`` must exist).

    Each output slice is the blend, in proportion to depth, of the two aligned slices on either side of its
    depth; a pixel outside either of them stays outside. XY is not touched. The spacing is the run's
    nominal step. ``folders`` lists (aligned stack folder, output folder, aligned filenames in slice
    order) of every detector to write; the spacing and names of the new slices are added to
    ``depths.json`` as "even". Returns the output slice names. The aligned stacks are the run's
    intermediate (fractions kept, see ``intensity.intermediate_coding``; other types are refused),
    written as ``bits``-bit output; ``windows`` lists, per folder, the window of 16-bit input saved as
    8-bit.
    """
    import numpy as np

    run = Path(run)
    windows = list(windows) if windows is not None else [None] * len(folders)
    folders = [
        (str(stack), str(out), list(files), window)
        for (stack, out, files), window in zip(folders, windows, strict=True)
    ]
    coding = dict(input_bits=input_bits, bits=bits)
    report = json.loads((run / "depths.json").read_text())
    xy_nm = json.loads((run / "run.json").read_text())["xy_nm"]
    depth = np.array([s["depth_nm"] for s in report["slices"]])
    spacing = float(report["z_nm"])
    for _, out, _, _ in folders:
        Path(out).mkdir(parents=True, exist_ok=True)
    jobs = []
    for q, target in enumerate(np.arange(0, depth[-1] + 1e-6, spacing)):
        k = min(int(np.searchsorted(depth, target, side="right") - 1), len(depth) - 1)
        name = f"slice_{q:05d}_depth={target:07.1f}nm.tif"
        share = (
            None
            if k >= len(depth) - 1 or depth[k + 1] <= depth[k]
            else float((target - depth[k]) / (depth[k + 1] - depth[k]))
        )
        if share is None:
            jobs.append((folders, k, None, 0.0, name, xy_nm, compress, coding))
        elif share <= 1e-9 or share >= 1 - 1e-9:
            # At an aligned slice (to rounding): a copy of it, so that a neighbour of no weight adds no padding.
            jobs.append((folders, k if share <= 1e-9 else k + 1, None, 0.0, name, xy_nm, compress, coding))
        else:
            jobs.append((folders, k, k + 1, share, name, xy_nm, compress, coding))
    with _pool(workers) as pool:
        written = list(pool.map(_blend, jobs, chunksize=8))
    report["even"] = dict(spacing_nm=spacing, slices=written)
    (run / "depths.json").write_text(json.dumps(report, indent=1) + "\n")
    return written
