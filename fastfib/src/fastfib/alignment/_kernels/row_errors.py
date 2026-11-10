"""Squared error per source row between a slice and its two neighbours, for row fields.

The error of one pixel is integrated over every sub-pixel position of its unit cell, with
BOTH images bilinearly interpolated. Interpolating only one image averages its noise, so a
field whose fractional part is near one half would look better than a whole-pixel shift
even when it aligns nothing; integrating over the cell makes the noise contribution the
same for every displacement. Within one row a row field is a single shift, the squared
difference is piecewise quadratic in the position, and two Gauss points per piece per axis
integrate it exactly.
"""

import numpy as np

from ..numerics import valid_mask, warn

_GAUSS = 1 / (2 * np.sqrt(3))


def _nodes(delta):
    """Per row: four positions in [0, 1) with weights, split where the neighbour's sample crosses a pixel."""
    cut = (-delta) % 1.0
    lo = np.stack([np.zeros_like(cut), cut], 1)
    hi = np.stack([cut, np.ones_like(cut)], 1)
    mid, width = (lo + hi) / 2, hi - lo
    return (
        np.concatenate([mid - width * _GAUSS, mid + width * _GAUSS], 1),
        np.concatenate([width / 2, width / 2], 1),
    )


def _shift_columns(torch, source, shift, out):
    """out[y, x] = source[y, x + shift[y]]; positions outside the image are zero (False)."""
    width = source.shape[1]
    out.zero_()
    for value in torch.unique(shift).tolist():
        rows = torch.nonzero(shift == value)[:, 0]
        lo, hi = max(0, -value), min(width, width - value)
        if hi > lo:
            out[rows, lo:hi] = source[rows, lo + value : hi + value]
    return out


def row_errors(images, fields, outer, checking, device, single=False):
    """Error sums per row of the middle slice, for every field, on identical pixels.

    images: [[previous, middle, next] InLens, [previous, middle, next] ESB].
    fields: {name: (H, 2) YX displacement of the middle slice relative to the previous one};
    relative to the next slice it is the field minus `outer`.
    checking: (H, W) bool, the held-out pixels.

    Returns sums[side, channel, field, part, row] and counts[side, part, row]. Parts 0 and 1
    are the checking pixels in alternating 256-column tiles; part 2 is every valid pixel.
    A pixel counts only if it is valid, with all its interpolation neighbours, in the middle
    slice and in the neighbour under every field.

    When the CUDA ``device`` runs out of memory (another job filled it), the same arithmetic is
    done on the CPU, only slower; that is printed to the worker log and counted as a warning.
    """
    import torch

    from ..numerics import gpu_slot

    try:
        with gpu_slot(device):
            return _row_errors(torch, images, fields, outer, checking, device, single)
    except torch.OutOfMemoryError as error:
        torch.cuda.empty_cache()
        print(f"row errors recomputed on the CPU: {device} out of memory ({error})", flush=True)
        warn("row_errors_recomputed_on_cpu")
        return _row_errors(torch, images, fields, outer, checking, "cpu", single)


def _row_errors(torch, images, fields, outer, checking, device, single=False):
    h, w = images[0][1].shape
    # Single precision only where the result screens; decisions and applied fields use double.
    real = torch.float32 if single else torch.float64

    def tensor(array, dtype=real):
        # Upload the bytes and convert on the device: the same numbers, less CPU work.
        return torch.as_tensor(np.ascontiguousarray(array), device=device).to(dtype)

    names = list(fields)
    middle = [tensor(images[c][1]) for c in (0, 1)]
    middle_ok = tensor(valid_mask(images[0][1]) & valid_mask(images[1][1]), torch.bool)
    cell_ok = torch.zeros((h, w), dtype=torch.bool, device=device)
    cell_ok[:-1, :-1] = middle_ok[:-1, :-1] & middle_ok[1:, :-1] & middle_ok[:-1, 1:] & middle_ok[1:, 1:]
    held = tensor(checking, torch.bool)
    tile = tensor((np.arange(w) // 256) % 2, torch.long)
    columns = torch.arange(w, device=device)
    sums = np.zeros((2, 2, len(names), 3, h))
    counts = np.zeros((2, 3, h))
    blended, scratch, cell, difference = (torch.empty((h, w), dtype=real, device=device) for _ in range(4))
    shifted = [torch.empty((h, w), dtype=real, device=device) for _ in range(3)]
    tap = torch.empty((h, w), dtype=torch.bool, device=device)
    for side, index in enumerate((0, 2)):
        neighbour = [tensor(images[c][index]) for c in (0, 1)]
        neighbour_ok = tensor(valid_mask(images[0][index]) & valid_mask(images[1][index]), torch.bool)
        errors, common = [], cell_ok.clone()
        for name in names:
            field = np.asarray(fields[name], float) - (outer if index == 2 else 0)
            (uy, wy), (ux, wx) = _nodes(field[:, 0]), _nodes(field[:, 1])
            base = np.floor(field[:, 1])
            step = np.floor(ux + field[:, 1][:, None]) - base[:, None]  # 0 or 1
            base_t = tensor(base, torch.long)
            inside = (columns[None, :] + base_t[:, None] >= 0) & (
                columns[None, :] + base_t[:, None] + 1 + tensor(step.max(1), torch.long)[:, None] <= w - 1
            )
            needs_third = tensor(step.max(1) > 0, torch.bool)[:, None]
            total = [torch.zeros((h, w), dtype=real, device=device) for _ in (0, 1)]
            for a in range(4):
                source = np.arange(h) + uy[:, a] + field[:, 0]
                row = np.floor(source)
                fy, u = tensor(source - row)[:, None], tensor(uy[:, a])[:, None]
                row = tensor(row, torch.long)
                upper, lower = row.clamp(0, h - 1), (row + 1).clamp(0, h - 1)
                rows_ok = neighbour_ok[upper] & neighbour_ok[lower]
                common &= ((row >= 0) & (row + 1 <= h - 1))[:, None] & inside
                for k in (0, 1, 2):
                    _shift_columns(torch, rows_ok, base_t + k, tap)
                    common &= tap if k < 2 else tap | ~needs_third
                for channel in (0, 1):
                    # Whole-image buffers are reused in place: fresh allocations dominate the cost on a CPU.
                    torch.index_select(neighbour[channel], 0, upper, out=blended).mul_(1 - fy)
                    blended.addcmul_(
                        torch.index_select(neighbour[channel], 0, lower, out=scratch),
                        fy,
                    )
                    for k in (0, 1, 2):
                        _shift_columns(torch, blended, base_t + k, shifted[k])
                    m = middle[channel]
                    cell.zero_()
                    cell[:-1].copy_(m[:-1]).mul_(1 - u[:-1]).addcmul_(m[1:], u[:-1])
                    for b in range(4):
                        position = ux[:, b] + field[:, 1]
                        fx = position - np.floor(position)
                        second = step[:, b] > 0
                        v = tensor(ux[:, b])[:, None]
                        difference.copy_(shifted[0]).mul_(tensor(np.where(second, 0.0, 1 - fx))[:, None])
                        difference.addcmul_(shifted[1], tensor(np.where(second, 1 - fx, fx))[:, None])
                        difference.addcmul_(shifted[2], tensor(np.where(second, fx, 0.0))[:, None])
                        difference[:, :-1].addcmul_(cell[:, :-1], v - 1).addcmul_(cell[:, 1:], -v)
                        scratch.copy_(difference).mul_(tensor(wy[:, a] * wx[:, b])[:, None])
                        total[channel].addcmul_(scratch, difference)
            errors.append(total)
        for part in (0, 1, 2):
            use = common if part == 2 else common & held & (tile[None, :] == part)
            counts[side, part] = use.sum(1).cpu().numpy()
            for m, total in enumerate(errors):
                for channel in (0, 1):
                    sums[side, channel, m, part] = (
                        torch.mul(total[channel], use, out=scratch).sum(1, dtype=torch.float64).cpu().numpy()
                    )
    return sums, counts
