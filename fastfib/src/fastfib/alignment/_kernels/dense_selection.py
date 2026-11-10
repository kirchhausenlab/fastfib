"""Rigid selection on all common pixels, with local Lanczos refinement of the ordinary shift.

``full_selection`` scores every integer candidate with the exact NCC over all pixels common to
the candidates (circular FFT correlations; every scored offset has valid, non-wrapped
support, so this equals direct finite-image scoring). ``ordinary_selection`` then refines the
chosen integer shift from the 7x7 neighbourhood of scores with a Lanczos-3 surface and finishes
on the lowest every-pixel error. A signal-presence check on sampled regions follows; it is not an
independent test, because all pixels contribute to the selection.
"""

import cv2
import numpy as np
from scipy.fft import next_fast_len

from ..numerics import erode_mask, gpu_slot, valid_mask, warn, worker_device
from . import regional_candidates as rc
from .fractional_alignment import refine_minimum
from .regional_candidates import InsufficientSupport, candidate_grid, refine_choice


def common_mask(images, centers):
    masks = [[valid_mask(a) for a in row] for row in images]
    h, w = images[0][0].shape
    valid = masks[0][0] & masks[1][0]
    moving = erode_mask(masks[0][1] & masks[1][1], 7)
    for dy, dx in np.unique(np.rint(centers).astype(int), axis=0):
        ok = np.zeros((h, w), bool)
        y0, y1 = max(0, dy + 1), min(h, h - 1 + dy)
        x0, x1 = max(0, dx + 1), min(w, w - 1 + dx)
        if y1 > y0 and x1 > x0:
            ok[y0:y1, x0:x1] = moving[y0 - dy : y1 - dy, x0 - dx : x1 - dx]
        valid &= ok
    if valid.sum() < 4096:
        raise InsufficientSupport("Insufficient common full-image support")
    return valid


_MOVING = {}  # the last moving image matched and its two transforms
_ON_DEVICE = {}  # id(image) -> (image, device, its bytes on the device): the last few images


def on_device(image, device):
    """The image's bytes on the device, sent once while the same array is being matched."""
    import torch

    known = _ON_DEVICE.get(id(image))
    if known is not None and known[0] is image and known[1] == str(device):
        return known[2]
    sent = torch.as_tensor(np.ascontiguousarray(image), device=device)
    if isinstance(image, np.ndarray) and image.dtype == np.uint8:
        while len(_ON_DEVICE) >= 8:
            _ON_DEVICE.pop(next(iter(_ON_DEVICE)))
        _ON_DEVICE[id(image)] = (image, str(device), sent)
    return sent


def _ncc(images, candidates, mask, device):
    """Exact NCC of every candidate shift on the pixels of ``mask``: values[channel, candidate]."""
    import torch

    cv2.setNumThreads(1)
    with gpu_slot(device, mask.size):
        return _ncc_on_device(torch, images, candidates, mask, device)


def _ncc_on_device(torch, images, candidates, mask, device):
    n = int(mask.sum())
    shape = tuple(next_fast_len(v) for v in mask.shape)

    def array(x):
        # Upload the bytes and convert on the device: the same numbers, without a float64 copy on the CPU.
        return on_device(x, device).to(torch.float64)

    def fft(x):
        return torch.fft.rfft2(x, s=shape)

    index = (
        torch.as_tensor(candidates[:, 0] % shape[0], device=device),
        torch.as_tensor(candidates[:, 1] % shape[1], device=device),
    )

    def correlate(af, bf):
        return torch.fft.irfft2(af * bf.conj(), s=shape)[index]

    m = array(mask)
    mf = fft(m)
    scores = []
    for a, b in images:
        # Centering changes neither NCC nor its argmax; improves moment arithmetic.
        av = array(a)
        ac = (av - av[m.bool()].mean()) * m
        af = fft(ac)
        # The moving image's transforms do not depend on the mask: the matches of one crop on
        # different pixels (whole, and its two halves) share them.
        known = _MOVING.get("key")
        if known is not None and known[0] is b and known[1:] == (shape, str(device)):
            bf, b2f = _MOVING["value"]
        else:
            bv = array(b) - 128
            bf, b2f = fft(bv), fft(bv * bv)
            _MOVING.clear()
            if isinstance(b, np.ndarray):
                _MOVING.update(key=(b, shape, str(device)), value=(bf, b2f))
        numerator = correlate(af, bf)
        total = correlate(mf, bf)
        squared = correlate(mf, b2f)
        variance = squared - total * total / n
        values = numerator / torch.sqrt((ac * ac).sum() * variance)
        # One transfer brings the scores and the smallest variance.
        back = torch.cat([values, variance.min()[None]]).cpu().numpy()
        if back[-1] <= 0:
            raise InsufficientSupport("Constant moving samples for a candidate")
        scores.append(back[:-1])
    values = np.array(scores)
    if not np.isfinite(values).all() or np.max(abs(values)) > 1 + 1e-10:
        raise RuntimeError(f"NCC outside [-1, 1] or not finite: {np.abs(values).max()}")
    return values


def score(images, centers, device):
    """NCC of every integer candidate within 3 px of the centers, on all common pixels."""
    candidates = candidate_grid(centers, 3)
    mask = common_mask(images, centers)
    n = int(mask.sum())
    values = _ncc(images, candidates, mask, device)
    results = []
    for channel in range(2):
        i = int(values[channel].argmax())
        shift, fit = refine_choice(candidates, values[channel], i)
        results.append(
            dict(
                shift_yx=shift.tolist(),
                integer_shift_yx=candidates[i].tolist(),
                resolved=True,
                fit=fit,
                integer_ncc=float(values[channel, i]),
                common_pixels=n,
                candidates=len(candidates),
            )
        )
    return results, candidates, values, mask


def direct_shift(images, center, radius=12, device=None, pixels=None):
    """Shift between two slices that need not be adjacent, searched within ``radius`` px of ``center``.

    Every whole-pixel shift in the box is scored by InLens NCC on the pixels common to all of them;
    the best is refined like an adjacent pair (Lanczos, then lowest error). Unresolved when the best
    lies within 3 px of the edge of the box or the common support is too small. ``pixels`` (bool
    image) restricts the match to a subset of the pixels, for repeatability measurements. A failure of
    the lowest-error step keeps the Lanczos shift; it is recorded and counted as a warning.
    """
    device = worker_device() if device is None else device
    base = np.rint(np.asarray(center, float)).astype(int)
    masks = [[valid_mask(a) for a in row] for row in images]
    h, w = images[0][0].shape
    moving = erode_mask(erode_mask(masks[0][1] & masks[1][1], 7), 2 * radius + 1)
    valid = np.zeros((h, w), bool)
    dy, dx = base
    y0, y1 = max(0, dy + radius + 1), min(h, h - 1 + dy - radius)
    x0, x1 = max(0, dx + radius + 1), min(w, w - 1 + dx - radius)
    if y1 > y0 and x1 > x0:
        valid[y0:y1, x0:x1] = moving[y0 - dy : y1 - dy, x0 - dx : x1 - dx]
    valid &= masks[0][0] & masks[1][0]
    if pixels is not None:
        valid &= pixels
    if valid.sum() < 4096:
        return dict(resolved=False, reason="insufficient_common_support")
    offsets = np.arange(-radius, radius + 1)
    candidates = np.array([base + [y, x] for y in offsets for x in offsets])
    values = _ncc(images[:1], candidates, valid, device)[0].reshape(len(offsets), len(offsets))
    iy, ix = np.unravel_index(values.argmax(), values.shape)
    if min(iy, ix) < 3 or max(iy, ix) > 2 * radius - 3:
        return dict(resolved=False, reason="best_match_at_search_edge")
    integer = base + [offsets[iy], offsets[ix]]
    offset, _ = lanczos_peak(values[iy - 3 : iy + 4, ix - 3 : ix + 4])
    shift = integer + offset if offset is not None else integer.astype(float)
    try:
        shift, detail = lowest_error_shift(images, shift, device, pixels, masks)
    except ValueError as error:
        warn("lowest_error_failed")
        detail = dict(reason=str(error))
    return dict(
        resolved=True,
        shift_yx=np.asarray(shift, float).tolist(),
        integer_shift_yx=integer.tolist(),
        integer_ncc=float(values[iy, ix]),
        common_pixels=int(valid.sum()),
        lowest_error=detail,
    )


def lanczos_peak(values):
    """Fractional peak of a (2r+1)x(2r+1) score neighbourhood on a Lanczos-r surface, or None at its boundary."""
    values = np.asarray(values, float)
    radius = values.shape[0] // 2
    if values.shape != (2 * radius + 1, 2 * radius + 1) or not np.isfinite(values).all():
        raise RuntimeError(f"Lanczos peak needs a finite odd square of scores, not {values.shape}")
    axis = np.arange(-radius, radius + 1)
    step = 0.025
    q = np.arange(-30, 31) * step
    d = q[:, None] - axis[None, :]
    kernel = np.sinc(d) * np.sinc(d / radius)
    kernel[abs(d) >= radius] = 0
    kernel /= kernel.sum(1)[:, None]
    surface = kernel @ values @ kernel.T
    idx = np.unravel_index(surface.argmax(), surface.shape)
    if min(idx) == 0 or max(idx) == len(q) - 1:
        return None, "boundary"
    fitted, record = refine_minimum(-surface, idx)
    return q[0] + step * fitted, record


def _signal(images, candidates, seed, per_region, support_centers, shift):
    samples, support = rc.common_samples(images, candidates, seed, per_region, support_centers)
    regions, pools = rc.score_candidates(images, np.array([shift, shift]), samples[1])
    hs = regions[:, 0, :]
    hs = hs[:, np.isfinite(hs).all(0)]
    mean = hs.mean(1)
    se = hs.std(1, ddof=1) / np.sqrt(hs.shape[1])
    return mean, pools, (mean > 0.05) & (mean > 3 * se), support


def _same_candidates(expected, actual):
    if not np.array_equal(expected, actual):
        raise RuntimeError("The scored candidates differ from the requested ones")


def full_selection(images, candidates, channel, seed, per_region, support_centers):
    """All-pixel selection of the shift on ``channel`` (0: score role, 1: fit role); (record, support)."""
    results, scored, values, mask = score(images, support_centers, worker_device())
    _same_candidates(candidates, scored)
    result = results[channel]
    shift = np.array(result["shift_yx"])
    mean, pools, signal, support = _signal(images, candidates, seed, per_region, support_centers, shift)
    accepted = bool(signal[channel])
    record = dict(
        result,
        candidate_index=int(values[channel].argmax()),
        proposed_shift_yx=shift.tolist(),
        selected=True,
        resolved=accepted,
        shift_yx=shift.tolist() if accepted else [0.0, 0.0],
        reason="signal_present_after_full_pixel_selection" if accepted else "no_supported_signal",
        heldout_regional_ncc=mean.tolist(),
        heldout_pooled_ncc=pools[:, 0].tolist(),
        heldout_signal_channels=signal.tolist(),
        checking_is_independent=False,
        selection_pixels=int(mask.sum()),
    )
    return record, {
        **support,
        "selection_pixels": int(mask.sum()),
        "selection": "all_common_pixels",
    }


def ordinary_selection(images, candidates, seed, per_region, support_centers):
    """The ordinary (adjacent-pair) shift: all-pixel selection on the score role, then local Lanczos
    refinement and the lowest every-pixel error; (record, support)."""
    record, support = full_selection(images, candidates, 0, seed, per_region, support_centers)
    center = np.array(record["integer_shift_yx"])
    _, local_candidates, values, mask = score(images, [center.tolist()], worker_device())
    _same_candidates(
        local_candidates,
        np.array([center + [y, x] for y in range(-3, 4) for x in range(-3, 4)]),
    )
    offset, fit = lanczos_peak(values[0].reshape(7, 7))
    shift = center + offset if offset is not None else np.array(record["proposed_shift_yx"])
    # The Lanczos peak of the scores can sit a few tenths of a pixel from the shift with the lowest
    # error, and such offsets add up along the stack: finish on the error itself.
    lanczos = shift
    try:
        shift, lowest = lowest_error_shift(images, lanczos)
    except ValueError as error:
        warn("lowest_error_failed")
        lowest = dict(reason=str(error))
    # Recheck signal at the new movement: the presence guard, not an independent validation.
    mean, pools, signal, _ = _signal(images, candidates, seed, per_region, support_centers, shift)
    accepted = bool(signal[0])
    record.update(
        proposed_shift_yx=shift.tolist(),
        shift_yx=shift.tolist() if accepted else [0.0, 0.0],
        resolved=accepted,
        fit=dict(
            method="local_lanczos3_then_lowest_error",
            accepted=offset is not None,
            fine_fit=fit,
            lanczos_shift_yx=np.asarray(lanczos, float).tolist(),
            lowest_error=lowest,
            retained_previous=offset is None,
            local_common_pixels=int(mask.sum()),
        ),
        reason="signal_present_after_local_fractional_selection" if accepted else "no_supported_signal",
        heldout_regional_ncc=mean.tolist(),
        heldout_pooled_ncc=pools[:, 0].tolist(),
        heldout_signal_channels=signal.tolist(),
    )
    return record, support


class PairError:
    """Every-pixel InLens error of a slice pair as a function of the rigid shift, near a starting shift.

    The error of one pixel is integrated over every sub-pixel position with both images bilinearly
    interpolated (as ``row_errors``), on one fixed set of pixels for every shift within ``REACH`` of the
    start, so that errors at different shifts are comparable. ``images`` is [[earlier, later], ...];
    the shift is the later slice's position minus the earlier one's.
    """

    REACH = 1.25

    def __init__(self, images, start, device, pixels=None, masks=None):
        import torch

        self.torch = torch
        earlier, later = images[0]
        h, w = later.shape
        self.start = np.asarray(start, float)
        base = np.rint(self.start).astype(int)
        m = self.margin = int(np.abs(base).max()) + 5
        if h <= 2 * m + 16 or w <= 2 * m + 16:
            raise ValueError("Shift too large for the image")
        if masks is None:
            masks = [[valid_mask(a) for a in row] for row in images]
        ok = [masks[0][k] & masks[1][k] for k in (0, 1)]
        cell = ok[1][:-1, :-1] & ok[1][1:, :-1] & ok[1][:-1, 1:] & ok[1][1:, 1:]
        reach = erode_mask(ok[0], 7)  # every tap of every shift within REACH of the start
        use = np.zeros((h, w), bool)
        use[m : h - m, m : w - m] = (
            cell[m : h - m, m : w - m] & reach[m + base[0] : h - m + base[0], m + base[1] : w - m + base[1]]
        )
        if pixels is not None:
            use &= pixels
        self.count = int(use.sum())
        if self.count < 4096:
            raise ValueError("Insufficient common support for the sub-pixel shift")
        self.use = torch.as_tensor(use[m : h - m, m : w - m], device=device)
        self.earlier = on_device(earlier, device).to(torch.float32)
        self.later = on_device(later, device).to(torch.float32)
        self.shape = (h, w)
        self._grams = {}

    BLOCK_BYTES = 256 << 20  # device memory of one piece of the images while the sums are formed

    def _sums(self, offsets):
        """Sums over the fixed pixels of every product of two of these images: the earlier slice at
        each whole-pixel offset of ``offsets`` and the later one at (0, 0), (0, 1), (1, 0), (1, 1)."""
        torch = self.torch
        h, w = self.shape
        m = self.margin
        taps = [(self.earlier, dy, dx) for dy, dx in offsets] + [(self.later, dy, dx) for dy in (0, 1) for dx in (0, 1)]
        rows = h - 2 * m
        step = max(1, self.BLOCK_BYTES // (8 * len(taps) * (w - 2 * m)))
        total = torch.zeros((len(taps), len(taps)), dtype=torch.float64, device=self.use.device)
        for r in range(0, rows, step):
            stack = torch.stack(
                [image[m + dy + r : m + dy + min(r + step, rows), m + dx : w - m + dx] for image, dy, dx in taps]
            ).to(torch.float64)
            # A common offset cancels in the difference (both sets of weights sum to one).
            stack -= 128.0
            stack *= self.use[r : r + step]
            stack = stack.flatten(1)
            total += stack @ stack.T
        return total.cpu().numpy()

    def _gram(self, iy, ix):
        """The sums of products of the eight images one cell uses: the earlier slice at whole-pixel
        offsets (iy, ix) + {0, 1}^2 and the later one at {0, 1}^2. The cells a scan normally visits
        (three by three around the start) are formed together in one pass over the pixels."""
        key = (iy, ix)
        if key not in self._grams and not self._grams:
            first = np.floor(self.start - 0.6).astype(int)
            offsets = [(first[0] + i, first[1] + j) for i in range(4) for j in range(4)]
            sums = self._sums(offsets)
            for i in range(3):
                for j in range(3):
                    pick = [4 * (i + di) + (j + dj) for di in (0, 1) for dj in (0, 1)]
                    pick += [16, 17, 18, 19]
                    self._grams[(first[0] + i, first[1] + j)] = sums[np.ix_(pick, pick)]
        if key not in self._grams:
            offsets = [(iy + di, ix + dj) for di in (0, 1) for dj in (0, 1)]
            self._grams[key] = self._sums(offsets)
        return self._grams[key]

    def __call__(self, shift):
        shift = np.asarray(shift, float)
        if np.abs(shift - self.start).max() > self.REACH:
            raise ValueError("Shift outside the prepared range")
        axes = []
        for s in shift:
            cut = (-s) % 1.0
            nodes, weights = [], []
            for lo, hi in ((0.0, cut), (cut, 1.0)):
                mid, width = (lo + hi) / 2, hi - lo
                nodes += [
                    mid - width / (2 * np.sqrt(3)),
                    mid + width / (2 * np.sqrt(3)),
                ]
                weights += [width / 2, width / 2]
            axes.append((nodes, weights, s))
        # The squared difference at one sub-pixel position is a quadratic form of the eight
        # interpolation weights in the sums of products of the images: the same integral as adding
        # the squared difference image by image, without passing over the pixels for every shift.
        total = 0.0
        for u, wu in zip(axes[0][0], axes[0][1]):
            if wu == 0:
                continue
            iy = int(np.floor(u + shift[0]))
            fy = u + shift[0] - iy
            for v, wv in zip(axes[1][0], axes[1][1]):
                if wv == 0:
                    continue
                ix = int(np.floor(v + shift[1]))
                fx = v + shift[1] - ix
                c = np.array(
                    [
                        (1 - fy) * (1 - fx),
                        (1 - fy) * fx,
                        fy * (1 - fx),
                        fy * fx,
                        -(1 - u) * (1 - v),
                        -(1 - u) * v,
                        -u * (1 - v),
                        -u * v,
                    ]
                )
                total += (wu * wv) * float(c @ self._gram(iy, ix) @ c)
        return total / self.count


def lowest_error_shift(images, start, device=None, pixels=None, masks=None):
    """The rigid shift near ``start`` with the lowest every-pixel InLens error.

    Y is scanned in 0.1-px steps within 0.6 px, then X from the best Y, each finished with a parabola
    through the minimum and its neighbours; a minimum on the edge of a scan moves the scan once.
    Returns (shift, detail).
    """
    device = worker_device() if device is None else device
    with gpu_slot(device, images[0][0].size):
        return _lowest_error_shift(PairError(images, start, device, pixels, masks), start)


def _lowest_error_shift(error, start):
    scan = np.round(np.arange(-0.6, 0.61, 0.1), 2)
    best = np.asarray(start, float).copy()
    first = error(best)
    for axis in (0, 1):
        step = np.eye(2)[axis]
        for _ in range(2):
            values = np.array([error(best + step * d) for d in scan])
            j = int(values.argmin())
            if 0 < j < len(scan) - 1:
                curve = values[j - 1] - 2 * values[j] + values[j + 1]
                best = best + step * (scan[j] + (0.05 * (values[j - 1] - values[j + 1]) / curve if curve > 0 else 0.0))
                break
            best = best + step * scan[j]
    last = error(best)
    if last > first:  # never accept a shift that measures worse than the starting one
        return np.asarray(start, float).copy(), dict(start_error=first, error=first, moved_px=[0.0, 0.0])
    return best, dict(
        start_error=first,
        error=last,
        moved_px=(best - np.asarray(start, float)).tolist(),
    )
