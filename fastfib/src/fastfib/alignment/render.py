"""Bounded-memory row-aware bilinear rendering of original TIFF intensities, on the GPU.

Each output row is inverted to its source row once; the two contributing source rows are shifted
in X with linear interpolation, then mixed in Y. Pixels without full support of valid (7x7-eroded)
source pixels stay no-data.
"""

from .numerics import valid_mask

import numpy as np


def render(image, field, origin, shape, device, code=None, block_rows=1024):
    """The image with its row field applied, on the frame ``origin``/``shape``; 255 where it has no pixel.

    Rendered on the CUDA ``device`` in double precision, ``block_rows`` output rows at a time.
    ``code`` (an ``intensity.Coding``) writes instead another type or bit depth from the unrounded
    values, rounded once; the image may then also be uint16 (65535 = no data).
    """
    if image.ndim != 2 or image.dtype not in (np.uint8, np.uint16) or (image.dtype == np.uint16 and code is None):
        raise ValueError("Rendering requires a uint8 XY plane (or uint16 with a coding)")
    return _render_on_device(image, field, origin, shape, device, block_rows, code)


def _empty(shape, code):
    """A plane of ``code`` with no pixels."""
    if code.dtype == "float32":
        return np.full(shape, np.nan, np.float32)
    return np.full(shape, code.missing, code.dtype)


def _render_on_device(image, field, origin, shape, device, block_rows, code):
    import torch

    from .numerics import gpu_slot

    h, w = image.shape
    field = np.asarray(field, float)
    if field.shape != (h, 2) or not np.isfinite(field).all():
        raise ValueError("One finite YX displacement per source row required")
    mapped = np.arange(h) + field[:, 0]
    if np.any(np.diff(mapped) <= 0):
        raise ValueError("The vertical mapping must preserve row order")
    sy = np.interp(np.arange(shape[0]) + origin[0], mapped, np.arange(h), left=np.nan, right=np.nan)
    finite = np.isfinite(sy)
    y = np.nan_to_num(sy, nan=-1.0)
    lo = np.floor(y).astype(int)
    fy = y - lo
    x = np.arange(shape[1], dtype=float) + origin[1]
    with gpu_slot(device, image.size):

        def tensor(array, dtype=None):
            out = torch.as_tensor(np.ascontiguousarray(array), device=device)
            return out if dtype is None else out.to(dtype)

        # torch has no general uint16 support: such planes go to the device as float64 (exact).
        pixels = tensor(image if image.dtype == np.uint8 else image.astype(np.float64), torch.float64)
        mask = tensor(valid_mask(image), torch.float64)
        x = tensor(x)
        if code is None:
            out = torch.full(tuple(shape), 255, dtype=torch.uint8, device=device)
        else:
            # Integer codings are rounded and clipped in float64 on the device, then stored in a type
            # that holds every value exactly (torch has no general uint16), and cast on the host.
            out = torch.as_tensor(
                _empty(shape, code).astype(np.float32 if code.dtype == "float32" else np.int32), device=device
            )
        for start in range(0, shape[0], block_rows):
            block = slice(start, start + block_rows)
            if not finite[block].any():
                continue
            values = torch.zeros((len(y[block]), shape[1]), dtype=torch.float64, device=device)
            valid = tensor(finite[block])[:, None].expand(-1, shape[1]).clone()
            for row, weight in ((lo[block], 1 - fy[block]), (lo[block] + 1, fy[block])):
                iy = np.clip(row, 0, h - 1)
                sx = x[None, :] - tensor(field[iy, 1])[:, None]
                x0 = torch.floor(sx)
                fx = sx - x0
                x0 = x0.long()
                ix0, ix1 = x0.clamp(0, w - 1), (x0 + 1).clamp(0, w - 1)
                inside = tensor((row >= 0) & (row < h))[:, None] & (sx >= 0) & (sx <= w - 1)
                rows = tensor(iy)
                source, support = pixels[rows], mask[rows]
                samples = (1 - fx) * source.gather(1, ix0) + fx * source.gather(1, ix1)
                supported = ((1 - fx) * support.gather(1, ix0) + fx * support.gather(1, ix1) >= 1 - 1e-9) & inside
                weight = tensor(weight)[:, None]
                values += weight * torch.where(inside, samples, 0.0)
                valid &= supported | (weight <= 1e-12)
            if code is not None:
                out[block] = _apply_on_device(code, values, valid)
                continue
            out[block] = torch.where(valid, torch.clip(torch.round(values), 0, 254), 255.0).to(torch.uint8)
        if code is not None:
            return out.cpu().numpy().astype(code.dtype)
        return out.cpu().numpy()


def _apply_on_device(code, values, valid):
    """``intensity.apply`` on the device: the same float64 operations in the same order."""
    import torch

    if code.dtype == "float32":
        return torch.where(valid, values.to(torch.float32), float("nan"))
    if code.offset != 0.0:
        values = values - code.offset
    if code.scale != 1.0:
        values = values * code.scale
    values = torch.clip(torch.round(values), 0, code.top)
    return torch.where(valid, values, float(code.missing)).to(torch.int32)
