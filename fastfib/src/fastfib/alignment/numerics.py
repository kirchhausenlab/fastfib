from collections import Counter
from contextlib import contextmanager
from functools import lru_cache
from threading import get_ident

import cv2
import numpy as np
from scipy.interpolate import RectBivariateSpline


_THREADS = 1
_WARNINGS = Counter()


def warn(name):
    _WARNINGS[name] += 1


def take_warnings():
    counts = dict(_WARNINGS)
    _WARNINGS.clear()
    return counts


def worker_device():
    import multiprocessing

    import torch

    worker = multiprocessing.current_process()._identity
    return f"cuda:{((worker[0] - 1) if worker else 0) % torch.cuda.device_count()}"


def set_threads(count):
    global _THREADS
    _THREADS = max(1, int(count))


def parallel_map(function, items):
    items = list(items)
    if _THREADS == 1 or len(items) < 2:
        return [function(item) for item in items]
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(_THREADS) as pool:
        return list(pool.map(function, items))


_GPU_SLOTS = None
_GPU_DEPTH = 0
SMALL_WORK = 2_000_000


def set_gpu_slots(slots):
    global _GPU_SLOTS
    _GPU_SLOTS = slots


@contextmanager
def gpu_slot(device, pixels=None):
    global _GPU_DEPTH
    if (
        _GPU_SLOTS is None
        or not str(device).startswith("cuda")
        or _GPU_DEPTH
        or (pixels is not None and pixels < SMALL_WORK)
    ):
        yield
        return
    slot = _GPU_SLOTS[int(str(device).split(":")[1]) % len(_GPU_SLOTS)]
    with slot:
        _GPU_DEPTH += 1
        try:
            yield
        finally:
            _GPU_DEPTH -= 1


def column_blocks(width):
    return (np.arange(width) * 8 // width) % 2


def longest_run(valid):
    bounds = np.flatnonzero(np.diff(np.r_[False, valid, False]))
    if not len(bounds):
        return None
    starts, stops = bounds[::2], bounds[1::2]
    j = (stops - starts).argmax()
    return int(starts[j]), int(stops[j])


def erode_mask(mask, size=7):
    return cv2.erode(
        np.asarray(mask, dtype=np.uint8),
        np.ones((size, size), np.uint8),
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0,
    ).astype(bool)


_MASKS = {}


def valid_mask(image):
    known = _MASKS.get(id(image))
    if known is not None and known[0] is image:
        return known[1]
    mask = erode_mask(image != (65535 if image.dtype == np.uint16 else 255))
    mask.setflags(write=False)
    if isinstance(image, np.ndarray) and image.base is None:
        while len(_MASKS) >= 12:
            _MASKS.pop(next(iter(_MASKS)))
        _MASKS[id(image)] = (image, mask)
    return mask


class CachedSpline(RectBivariateSpline):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._derivatives = {}

    def ev(self, xi, yi, dx=0, dy=0):
        if dx == 0 and dy == 0:
            return super().ev(xi, yi)
        key = dx, dy
        if key not in self._derivatives:
            self._derivatives[key] = self.partial_derivative(dx, dy)
        return self._derivatives[key](xi, yi, grid=False)


def _transform(array, shape, padded=None):
    if padded is None:
        padded = np.empty(shape, np.float64)
    padded[: array.shape[0], : array.shape[1]] = array
    padded[: array.shape[0], array.shape[1] :] = 0
    cv2.dft(padded, padded, nonzeroRows=array.shape[0])
    return padded


def _correlate(left, right, shape, product):
    cv2.mulSpectrums(left, right, 0, product, conjB=True)
    cv2.idft(product, product, flags=cv2.DFT_SCALE, nonzeroRows=shape[0])
    return product[: shape[0], : shape[1]].astype(np.float32)


@lru_cache(maxsize=2)
def _workspace(shape, thread):
    return np.empty(shape, np.float64), np.empty(shape, np.float64)


@lru_cache(maxsize=8)
def _mask_transform(first_row, height, shape):
    mask = np.broadcast_to(np.frombuffer(first_row, np.uint8), (height, len(first_row))).astype(np.float32)
    return mask, _transform(mask, shape)


def _integer_mask_sum(reference, mask):
    count = int(mask.sum())
    if count * 255 > 2**24 or not np.array_equal(reference, reference.astype(np.uint8)):
        return None
    h, w = mask.shape
    rows, cols = np.subtract(reference.shape, mask.shape) + 1
    integral = cv2.integral(reference, sdepth=cv2.CV_64F)
    edges = np.flatnonzero(np.diff(np.r_[0, mask[0], 0].astype(int)))
    total = np.zeros((rows, cols), np.float64)
    for left, right in zip(edges[::2], edges[1::2], strict=True):
        total += (
            integral[h:, right : right + cols]
            - integral[:-h, right : right + cols]
            - integral[h:, left : left + cols]
            + integral[:-h, left : left + cols]
        )
    return total.astype(np.float32)


def masked_strip_ncc(reference, template, mask):
    h, w = template.shape
    rows, cols = np.subtract(reference.shape, template.shape) + 1
    if (
        rows > max(round(h * 4.5), 256 - h + 1)
        or cols > max(round(w * 4.5), 256 - w + 1)
        or not np.all(mask == mask[0])
        or not np.isin(mask, (0, 1)).all()
    ):
        return cv2.matchTemplate(reference, template, cv2.TM_CCOEFF_NORMED, mask=mask)
    shape = tuple(cv2.getOptimalDFTSize(int(n)) for n in reference.shape)
    m, mf = _mask_transform(mask[0].astype(np.uint8).tobytes(), h, shape)
    count = cv2.sumElems(m)[0]
    if count == 0:
        raise ValueError("Empty fitting mask")
    centered = cv2.multiply(m, cv2.subtract(template, cv2.sumElems(cv2.multiply(m, template))[0] / count))
    rf, scratch = _workspace(shape, get_ident())
    _transform(reference, shape, rf)
    _transform(centered, shape, scratch)
    numerator = _correlate(rf, scratch, (rows, cols), scratch)
    total = _integer_mask_sum(reference, mask)
    if total is None:
        total = _correlate(rf, mf, (rows, cols), scratch)
    _transform(cv2.multiply(reference, reference), shape, rf)
    squared = _correlate(rf, mf, (rows, cols), scratch)
    return _normalize(numerator, total, squared, centered, count)


def _normalize(numerator, total, squared, centered, count):
    numerator = cv2.subtract(numerator, cv2.multiply(total, cv2.sumElems(centered)[0] / count))
    variance_term = cv2.multiply(cv2.multiply(total, 1 / count), cv2.subtract(total, cv2.multiply(total, 2.0)))
    norm = cv2.sqrt(cv2.add(squared, variance_term))
    return cv2.divide(numerator, norm * np.float32(cv2.norm(centered)))


@lru_cache(maxsize=8)
def _cuda_mask(first_row, height, shape, device):
    import torch

    mask = np.broadcast_to(np.frombuffer(first_row, np.uint8), (height, len(first_row))).copy()
    return torch.fft.rfft2(torch.as_tensor(mask, dtype=torch.float64, device=device), s=shape)


def masked_strip_ncc_cuda_batch(items):
    device = worker_device()
    groups = {}
    for index, (reference, template, mask) in enumerate(items):
        if not np.all(mask == mask[0]) or not np.isin(mask, (0, 1)).all():
            raise ValueError("CUDA strip matching requires a row-constant binary mask")
        key = reference.shape, template.shape, mask[0].astype(np.uint8).tobytes()
        groups.setdefault(key, []).append(index)
    output = [None] * len(items)
    with gpu_slot(device):
        _strip_groups(items, groups, output, device)
    return output


def _strip_groups(items, groups, output, device):
    import torch

    for (ref_shape, template_shape, first_row), indices in groups.items():
        h, w = template_shape
        rows, cols = np.subtract(ref_shape, template_shape) + 1
        shape = tuple(cv2.getOptimalDFTSize(int(n)) for n in ref_shape)
        m = items[indices[0]][2].astype(np.float32)
        count = cv2.sumElems(m)[0]
        if count == 0:
            raise ValueError("Empty fitting mask")
        mf = _cuda_mask(first_row, h, shape, device)

        def transform(array):
            return torch.fft.rfft2(torch.as_tensor(array, device=device).to(torch.float64), s=shape)

        def correlate(left, right):
            return torch.fft.irfft2(left * right.conj(), s=shape)[..., :rows, :cols].float().cpu().numpy()

        batch_size = max(1, min(8, 8_000_000 // (shape[0] * shape[1])))
        for start in range(0, len(indices), batch_size):
            batch = indices[start : start + batch_size]
            references = np.stack([items[i][0] for i in batch])
            centered = np.stack(
                [
                    cv2.multiply(
                        m,
                        cv2.subtract(
                            items[i][1],
                            cv2.sumElems(cv2.multiply(m, items[i][1]))[0] / count,
                        ),
                    )
                    for i in batch
                ]
            )
            reference_gpu = torch.as_tensor(references, device=device)
            rf = torch.fft.rfft2(reference_gpu.to(torch.float64), s=shape)
            numerator = correlate(rf, transform(centered))
            totals = correlate(rf, mf)
            squared = correlate(
                torch.fft.rfft2((reference_gpu * reference_gpu).to(torch.float64), s=shape),
                mf,
            )
            for j, i in enumerate(batch):
                output[i] = _normalize(numerator[j], totals[j], squared[j], centered[j], count)
