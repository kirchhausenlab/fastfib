"""Coarse-to-fine patch estimate of the rigid shift of a slice pair (one of the rigid proposals).

At each of three scales the images are resized, the moving one is shifted by the estimate so far,
and the most textured patches of the reference are matched (band-pass filtered NCC) within a
search window. The median of the patch shifts, after removing outliers, refines the estimate.
Patch sizes are in full-resolution pixels and are scaled with the image.
"""

import numpy as np


from scipy.ndimage import gaussian_filter, zoom, shift as ndi_shift

from skimage.feature import match_template

SCALES = [0.125, 0.25, 0.5]  # coarse to fine

PATCH_FULL = 128

STEP_FULL = 96

SEARCH_FULL = 64

EDGE_MARGIN_FULL = 32

MIN_STD = 3.0

MIN_CORR = 0.20

MAX_PATCHES = 60


def prep(im):
    im = im.astype(np.float32)
    im = gaussian_filter(im, 1) - gaussian_filter(im, 3)
    im -= im.mean()
    im /= im.std() + 1e-6
    return im


def tissue_ok(p):
    p2, p98 = np.percentile(p, [2, 98])
    thr = p2 + 0.85 * (p98 - p2)
    return np.mean(p < thr) > 0.80 and p.std() > MIN_STD


def estimate_at_scale(ref, mov, initial, scale, keep_clipped):
    ref_s = zoom(ref, scale, order=1)
    mov_s = zoom(mov, scale, order=1)
    init = np.array(initial) * scale
    mov_s = ndi_shift(mov_s, init, order=1, mode="nearest")
    if keep_clipped:
        # Only padding (255) is missing data; a scaled pixel is data when nothing it was
        # interpolated from is padding.
        ref_data = zoom((ref != 255).astype(np.float32), scale, order=1) >= 1 - 1e-6
        mov_data = (
            ndi_shift(
                zoom((mov != 255).astype(np.float32), scale, order=1),
                init,
                order=1,
                mode="nearest",
            )
            >= 1 - 1e-6
        )
    else:
        ref_data = (ref_s > 1) & (ref_s < 254)
        mov_data = (mov_s > 1) & (mov_s < 254)
    patch = max(16, int(PATCH_FULL * scale))
    step = max(12, int(STEP_FULL * scale))
    search = max(8, int(SEARCH_FULL * scale))
    edge = max(8, int(EDGE_MARGIN_FULL * scale))
    rp = prep(ref_s)
    mp = prep(mov_s)
    h, w = rp.shape
    shifts = []
    corrs = []
    candidates = []
    for y in range(edge + search, h - edge - search - patch, step):
        for x in range(edge + search, w - edge - search - patch, step):
            raw = ref_s[y : y + patch, x : x + patch]
            if tissue_ok(raw) and np.mean(ref_data[y : y + patch, x : x + patch]) > 0.995:
                candidates.append((raw.std(), y, x))
    candidates.sort(reverse=True)
    for _, y, x in candidates[:MAX_PATCHES]:
        templ = rp[y : y + patch, x : x + patch]
        sr = mp[y - search : y + patch + search, x - search : x + patch + search]
        if sr.shape != (patch + 2 * search, patch + 2 * search):
            continue
        cc = match_template(sr, templ, pad_input=False)
        valid = mov_data[y - search : y + patch + search, x - search : x + patch + search].astype(np.float32)
        sums = np.pad(valid, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
        fraction = (sums[patch:, patch:] - sums[:-patch, patch:] - sums[patch:, :-patch] + sums[:-patch, :-patch]) / (
            patch * patch
        )
        cc[fraction < 0.995] = -1
        iy, ix = np.unravel_index(np.argmax(cc), cc.shape)
        c = cc[iy, ix]
        if c < MIN_CORR:
            continue
        dy = iy - search
        dx = ix - search
        shifts.append([-dy, -dx])
        corrs.append(c)
    if len(shifts) < 3:
        return initial, 0, 0
    shifts = np.array(shifts, dtype=float)
    med = np.median(shifts, axis=0)
    d = np.sqrt(np.sum((shifts - med) ** 2, axis=1))
    mad = np.median(np.abs(d - np.median(d))) + 1e-6
    good = d < (3.5 * mad + 2)
    if np.sum(good) >= 3:
        med = np.median(shifts[good], axis=0)
        cmean = float(np.mean(np.array(corrs)[good]))
        n = int(np.sum(good))
    else:
        cmean = float(np.mean(corrs))
        n = len(shifts)
    refined = np.array(initial) + (med / scale)
    return refined, n, cmean


def estimate_pair(ref, mov, guess, keep_clipped):
    s = np.array(guess, dtype=float)
    ntot = 0
    csum = 0
    for scale in SCALES:
        s, n, c = estimate_at_scale(ref, mov, s, scale, keep_clipped)
        ntot += n
        csum += c * n
    return s, ntot, (csum / max(ntot, 1))
