"""Restartable, bounded-process registration of one detector's TIFF directory or two paired ones.

The method has two roles for its images: the first ("score") chooses rigid shifts and accepts
deformations; the second ("fit") fits the deformations and confirms them. Aligning on two detectors
gives each its role (the primary detector scores); aligning on one gives it both roles, so every
condition on both images becomes a condition on that one detector.
"""

from __future__ import annotations

import collections
import contextlib
import csv
import fcntl
import hashlib
import importlib.metadata
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

from .intensity import (
    DEFAULT_QUANTILES,
    INPUT_DTYPES,
    apply,
    bits_of,
    coding,
    intermediate_coding,
    measuring_copy,
    window_of,
)
from .numerics import take_warnings, worker_device
from ..slices import list_slice_files


SEPARATIONS = (2, 4, 8, 16)  # slices this far apart are also matched directly
FAR_RADIUS = 12  # px searched around the shift the adjacent pairs add up to, in those direct matches
ROBUST_PX = 0.25  # smallest residual at which a shift measurement starts to lose weight
NOISE_PAIRS = 48  # pairs per separation on which the noise of a match is measured
BAND_PASSES = (8, 16)  # the image height is cut into this many bands, pass after pass
BAND_REACH = 3  # a slice is compared with its neighbours up to this many slices away, on both sides
BAND_PAD = 16  # px of the neighbouring rows a band's match may use
BAND_NOISE_SLICES = 96  # slices on which the repeatable part of the band deviations is measured
BAND_MIN_NOISE_SLICES = 16
BAND_MAX_UNMATCHED = 0.2  # a band unmatched in more slices than this lies on the image border
VOTE_BANDS = 8  # every shift is the middle value of the matches of this many bands of rows
VOTE_MIN = 3  # with fewer matched bands a pair has no shift of its own
VOTE_RADIUS = 8  # px searched around the whole-image shift
NOISE_TILE = 128  # px: the two halves of the pixels are the two colours of a checkerboard of this size
MIN_NOISE_PAIRS = 8  # a separation with fewer noise measurements is not used
MIN_NOISE_PX = 0.005
LEAN_SLICES = 300.0  # lean removal: Gaussian width (slices) of the local straight line taken as the lean


class AlignmentCancelled(RuntimeError):
    """The caller requested cancellation; completed checkpoints are reusable."""


def _json(value):
    import numpy as np

    if isinstance(value, dict):
        return {str(k): _json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_json(v) for v in value]
    if isinstance(value, np.generic):
        return _json(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def _write(path, value):
    temp = path.with_name(path.name + ".partial")
    temp.write_text(json.dumps(_json(value), indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def _hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _stat(path):
    stat = path.stat()
    return [stat.st_size, stat.st_mtime_ns]


def _digest(value):
    return hashlib.sha256(json.dumps(_json(value), sort_keys=True, allow_nan=False).encode()).hexdigest()


FINE_FIT_MAX_NM = 2  # the fine fit is on by default for pixels this small or smaller
MARKER = ".fastfib-alignment"  # in every folder a run writes stacks to: it may replace that folder


def fine_fit_choice(xy_nm, requested):
    """Whether the fine fit runs: as ``requested``, or by default for pixels of at most FINE_FIT_MAX_NM."""
    return xy_nm <= FINE_FIT_MAX_NM if requested is None else bool(requested)


def _inventory(detectors, cancel=None):
    import tifffile

    if not 1 <= len(detectors) <= 2:
        raise ValueError("One or two detector directories are required")
    folders = [Path(folder).resolve(strict=True) for folder in detectors]
    if len(set(folders)) != len(folders):
        raise ValueError("The detector directories must be separate directories")
    stacks = []
    for folder in folders:
        if not folder.is_dir():
            raise ValueError(f"Not a directory: {folder}")
        stacks.append([path.name for path in list_slice_files(folder)])
    # The detectors are paired by file order, as the filenames of different detectors often differ.
    if len(stacks[0]) < 2:
        raise ValueError("At least two TIFFs are required")
    if any(len(names) != len(stacks[0]) for names in stacks[1:]):
        counts = ", ".join(f"{len(names)} in {folder}" for names, folder in zip(stacks, folders))
        raise ValueError(f"The detector directories must hold the same number of TIFFs ({counts})")
    records, shape, dtype = [], None, None
    for position, name in enumerate(stacks[0]):
        if cancel is not None and cancel():
            raise AlignmentCancelled("Alignment cancelled during input inspection")
        channels = []
        for folder, names in zip(folders, stacks):
            path = folder / names[position]
            before = _stat(path)
            with tifffile.TiffFile(path) as tif:
                page = tif.pages[0]
                if len(tif.pages) != 1 or len(page.shape) != 2 or page.dtype.name not in INPUT_DTYPES:
                    raise ValueError(f"Expected one uint8 or uint16 grayscale plane: {path}")
                if dtype is None:
                    dtype = page.dtype.name
                if page.dtype.name != dtype:
                    raise ValueError(f"All planes must have one type ({dtype}): {path} is {page.dtype.name}")
                if shape is None:
                    shape = page.shape
                if page.shape != shape:
                    raise ValueError(f"All planes must have equal dimensions: {path}")
            if before != _stat(path):
                raise RuntimeError(f"Input changed during inspection: {path}")
            channels.append(dict(path=str(path), stat=before))
        records.append(dict(name=name, channels=channels))
    inventory = dict(detectors=[str(folder) for folder in folders], shape=list(shape), dtype=dtype, slices=records)
    return folders, inventory


def tiff_options(xy_nm, compress):
    """tifffile.imwrite settings of every output slice: lossless deflate (zlib) or none, and the pixel size."""
    return dict(
        photometric="minisblack",
        compression="zlib" if compress else None,
        compressionargs={"level": 1} if compress else None,
        metadata=None,
        resolution=(10000000 / xy_nm,) * 2,
        resolutionunit="CENTIMETER",
    )


def _identity(
    inventory,
    *,
    xy_nm,
    deformations,
    allow_unresolved,
    even_z_nm,
    compress,
    align_with,
    fine_fit,
    multi_separation,
    band_correction,
    remove_lean,
    keep_clipped,
    constants,
    folders,
    bits,
    windows,
    window_quantiles,
):
    """The run record (``run.json``): everything a resumed run must share with the one it resumes."""
    package = Path(__file__).parent
    code = hashlib.sha256()
    for path in sorted(package.rglob("*.py")):
        code.update(str(path.relative_to(package)).encode())
        code.update(path.read_bytes())
    versions = {
        name: importlib.metadata.version(name)
        for name in (
            "numpy",
            "scipy",
            "opencv-python-headless",
            "cvxpy",
            "clarabel",
            "scikit-image",
            "tifffile",
            "torch",
        )
    }
    return dict(
        format="fastfib-paired-alignment-v1",
        inputs=inventory,
        xy_nm=xy_nm,
        # Detectors (indices into each slice's channels) whose images take the two roles of the method.
        align_with=list(align_with),
        deformations=deformations,
        fine_fit=fine_fit,
        multi_separation=multi_separation,
        band_correction=band_correction,
        remove_lean=remove_lean,
        keep_clipped=keep_clipped,
        allow_unresolved_rigid=allow_unresolved,
        even_z_nm=even_z_nm,
        compress=compress,
        constants=constants,
        # Saved bit depth; the intensity windows of 16-bit input by detector (None for 8-bit input).
        bits=bits,
        windows=windows,
        window_quantiles=list(window_quantiles),
        # Where each detector's stacks go: "aligned" (original positions; with even spacing an
        # intermediate unless kept) and "even" (with even spacing), by detector index.
        folders=folders,
        code_sha256=code.hexdigest(),
        versions=versions,
    )


@contextlib.contextmanager
def _gpu_sharing(root):
    """Use NVIDIA's native sharing service without changing the caller's env."""
    command = shutil.which("nvidia-cuda-mps-control")
    if not command or os.environ.get("CUDA_MPS_PIPE_DIRECTORY"):
        yield {}
        return
    with tempfile.TemporaryDirectory(prefix="fastfib-mps-") as pipes:
        logs = root / "logs" / "mps"
        logs.mkdir(exist_ok=True)
        sharing = dict(CUDA_MPS_PIPE_DIRECTORY=pipes, CUDA_MPS_LOG_DIRECTORY=str(logs))
        visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        if visible and not all(item.strip().startswith(("GPU-", "MIG-")) for item in visible.split(",")):
            import torch

            # UUIDs retain the selected physical devices after MPS renumbers them,
            # including in PyTorch's NVML-based device discovery.
            sharing["CUDA_VISIBLE_DEVICES"] = ",".join(
                "GPU-" + str(torch.cuda.get_device_properties(i).uuid).removeprefix("GPU-")
                for i in range(torch.cuda.device_count())
            )
        env = dict(os.environ, **sharing)
        subprocess.run([command, "-d"], env=env, check=True, capture_output=True, text=True)
        try:
            yield sharing
        finally:
            subprocess.run(
                [command],
                input="quit\n",
                env=env,
                text=True,
                check=True,
                capture_output=True,
                timeout=30,
            )


def _initialize(root, cuda_env=None, gpu_slots=None, gpu_share=None):
    global _ROOT, _RUN, _LIMITS, _GEOMETRY, _CORRECTION
    from . import settings

    _ROOT = Path(root)
    _RUN = json.loads((_ROOT / "run.json").read_text())
    settings.apply(_RUN["constants"])
    _GEOMETRY = _CORRECTION = None
    if cuda_env:
        os.environ.update(cuda_env)
    # Set before importing numerical modules in spawned workers, and also constrain
    # libraries a caller's __main__ may already have loaded during process startup.
    for name in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[name] = "1"
    import cv2
    from threadpoolctl import threadpool_limits
    from . import algorithm  # noqa: F401
    from .numerics import set_gpu_slots

    set_gpu_slots(gpu_slots)
    if gpu_share:
        import torch

        # A worker's cache of device memory stays within its share: at the limit the cache is
        # reused or returned instead of growing, so the workers of one device fit together.
        torch.cuda.set_per_process_memory_fraction(gpu_share, worker_device())
    cv2.setNumThreads(1)
    _LIMITS = threadpool_limits(limits=1)


def _images(indices, detectors=None, raw=False):
    """[detector][slice] planes of the slices ``indices``, for ``detectors`` (default: all).

    The planes are the ones the measuring code works on: uint8. 16-bit input is converted with its
    intensity window (``intensity.measuring_copy``) unless ``raw``, which keeps the stored values
    for rendering the output.
    """
    import tifffile

    windows = None if raw else _RUN["windows"]
    slices = _RUN["inputs"]["slices"]
    detectors = range(len(slices[0]["channels"])) if detectors is None else detectors
    images = [[] for _ in detectors]
    for index in indices:
        for channel, detector in enumerate(detectors):
            record = slices[index]["channels"][detector]
            path = Path(record["path"])
            if _stat(path) != record["stat"]:
                raise RuntimeError(f"Input changed since preflight: {path}")
            image = tifffile.imread(path)
            if windows is not None:
                image = measuring_copy(image, windows[str(detector)])
            images[channel].append(image)
            if _stat(path) != record["stat"]:
                raise RuntimeError(f"Input changed while reading: {path}")
    return images


def _roles(images):
    """The two role lists of the method: aligning on one detector gives it both (the same list)."""
    return [images[0], images[-1]]


def _align_images(indices):
    """[role][slice] planes the method works on."""
    return _roles(_images(indices, _RUN["align_with"]))


def _single():
    return len(_RUN["align_with"]) == 1


def _artifact(path):
    """Checkpoint key of a written file: relative to the run when inside it, else absolute."""
    path = Path(path)
    return str(path.relative_to(_ROOT)) if path.is_relative_to(_ROOT) else str(path)


def _settled(index, corrected):
    """[score, fit] images of one slice as it currently is: raw, or with its accepted correction."""
    import numpy as np
    from .render import render

    planes = [row[0] for row in _images((index,), _RUN["align_with"])]
    if index in corrected:
        with np.load(_ROOT / "checkpoints" / f"correct-{index:07d}.npz") as saved:
            deviation = saved["deviation"]
        planes = [render(a, deviation, [0, 0], a.shape, device=worker_device()) for a in planes]
    return [planes[0], planes[-1]]


def _corrected(indices):
    """Slices with accepted corrections applied, all padded to one common frame."""
    global _CORRECTION
    import numpy as np
    from .render import render

    if _CORRECTION is None:
        _CORRECTION = json.loads((_ROOT / "correction.json").read_text())
    origin, shape = _CORRECTION["origin_yx"], _CORRECTION["shape_yx"]
    images = [[] for _ in _RUN["align_with"]]
    for index in indices:
        planes = [row[0] for row in _images((index,), _RUN["align_with"])]
        if index in _CORRECTION["applied"]:
            with np.load(_ROOT / "checkpoints" / f"correct-{index:07d}.npz") as saved:
                field = saved["field"]
            planes = [render(a, field, origin, shape, device=worker_device()) for a in planes]
        else:
            padded = []
            for a in planes:  # padding leaves the pixels of an unchanged slice exactly as they are
                out = np.full(shape, 255, np.uint8)
                out[
                    -origin[0] : a.shape[0] - origin[0],
                    -origin[1] : a.shape[1] - origin[1],
                ] = a
                padded.append(out)
            planes = padded
        for channel, plane in enumerate(planes):
            images[channel].append(plane)
    return _roles(images)


def _checkpoint(stage, index):
    return _ROOT / "checkpoints" / f"{stage}-{index:07d}.json"


def _save_arrays(stage, index, arrays):
    import numpy as np

    path = _ROOT / "checkpoints" / f"{stage}-{index:07d}.npz"
    temp = path.with_suffix(".partial")
    with temp.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    temp.replace(path)
    return path


def _worker(task):
    """Run one task in a worker; returns the per-task warnings it counted (see ``numerics.warn``)."""
    stage, index, payload = task
    with (_ROOT / "logs" / f"worker-{os.getpid()}.log").open("a", buffering=1) as log:
        with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            return _work(stage, index, payload)


def _local_field(root, record, h):
    """The row field (h, 2) of a geometry record beyond its offset: zero, or the one it references."""
    import numpy as np

    if not record.get("local_field"):
        return np.zeros((h, 2))
    with np.load(root / record["local_field"]) as data:
        return data[record["field_key"]].astype(float)


def _slice_field(root, record, h):
    """Where every source row of a geometry record's slice goes: its offset plus its row field."""
    import numpy as np

    field = np.tile(record["offset_yx"], (h, 1))
    if record.get("local_field"):
        with np.load(root / record["local_field"]) as saved:
            field += saved[record["field_key"]]
    return field


def _extent(field, h, w):
    """(lowest, highest) aligned Y and X that a slice of h x w px placed by ``field`` reaches."""
    import numpy as np

    return field.min(0), np.array([np.max(np.arange(h) + field[:, 0]), w - 1 + field[:, 1].max()])


def _frame(low, high):
    """(origin, shape) of the output frame around the extents ``low``..``high``, with a pixel to spare."""
    import numpy as np

    origin = np.floor(low).astype(int) - 1
    return origin, np.ceil(high).astype(int) - origin + 2


def _checkerboard(y0, y1, w):
    """One colour of a checkerboard of NOISE_TILE px over rows y0..y1 and w columns (the other is ~)."""
    import numpy as np

    return (np.add.outer(np.arange(y0, y1) // NOISE_TILE, np.arange(w) // NOISE_TILE) % 2) == 0


def _work(stage, index, payload):
    global _GEOMETRY
    import numpy as np
    import tifffile
    from . import algorithm as alg
    from . import deformation
    from .render import render
    from ._kernels.field import sample_field

    start = time.monotonic()
    take_warnings()  # a failed earlier task's count does not belong to this one
    artifacts = []
    # Every rigid measurement is made on the slices as corrected (deformation runs first).
    if stage.startswith("far"):
        from ._kernels.dense_selection import direct_shift
        from ._kernels.regional_candidates import InsufficientSupport

        try:
            result = direct_shift(_corrected((index, index + int(stage[3:]))), payload, radius=FAR_RADIUS)
        except InsufficientSupport:
            result = dict(resolved=False, reason="insufficient_support")
    elif stage.startswith("vote"):
        # The same pair matched band by band around its whole-image shift; on request also on
        # two halves of the pixels with nothing in common, whose difference is the random error.
        result = _band_shifts(
            _corrected((index, index + int(stage[4:]))),
            payload["center"],
            payload["halves"],
        )
    elif stage.startswith("render"):
        # The slices as the current geometry places them, for the band matches of one pass.
        geometry = json.loads((_ROOT / payload["geometry"]).read_text())
        field = _slice_field(_ROOT, geometry["slices"][index], _RUN["inputs"]["shape"][0])
        rows = _images((index,), _RUN["align_with"])
        for ch, row in zip(("role0", "role1"), rows):
            path = _ROOT / payload["folder"] / ch / f"{index:07d}.tif"
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_name(path.name + ".partial")
            tifffile.imwrite(
                temporary,
                render(
                    row[0],
                    field,
                    geometry["origin_yx"],
                    geometry["shape_yx"],
                    device=worker_device(),
                ),
                compression="zlib",
                compressionargs={"level": 1},
                maxworkers=1,
                metadata=None,
            )
            temporary.replace(path)
        result = dict(rendered=True)
    elif stage.startswith("band"):
        # Band by band, where the later slice sits against the earlier one after the alignment so
        # far; on request also on the two halves of the pixels, for the repeatable part.
        from ._kernels.dense_selection import direct_shift
        from ._kernels.regional_candidates import InsufficientSupport

        images = _roles(
            [
                [
                    tifffile.imread(_ROOT / payload["folder"] / ch / f"{j:07d}.tif")
                    for j in (index, index + payload["k"])
                ]
                for ch in ("role0", "role1")[: len(_RUN["align_with"])]
            ]
        )
        height, (h, w) = payload["height"], images[0][0].shape

        def match(crop, pixels=None):
            try:
                r = direct_shift(crop, [0.0, 0.0], radius=8, pixels=pixels)
            except InsufficientSupport:
                return None
            return r["shift_yx"] if r["resolved"] else None

        shifts, halves = [], []
        for y in range(0, h - height + 1, height):
            y0 = max(0, y - BAND_PAD)
            crop = [[a[y0 : y + height + BAND_PAD] for a in row] for row in images]
            shifts.append(match(crop))
            if payload["halves"]:
                board = _checkerboard(y0, y0 + len(crop[0][0]), w)
                halves.append([match(crop, board), match(crop, ~board)])
        result = dict(shifts_yx=shifts, halves_yx=halves if payload["halves"] else None)
    elif stage in ("proposals2", "proposals"):
        # "proposals": every pair as acquired. Padding both slices alike moves nothing, so this
        # needs no frame and is made while the fits still run. "proposals2": the pairs with a
        # corrected slice, again, on the slices as corrected.
        pair = (index, index + 1)
        images = _align_images(pair) if stage == "proposals" else _corrected(pair)

        def propose(role):
            try:
                return alg.multiscale_proposals(*images[role], _RUN["keep_clipped"])
            except (RuntimeError, ValueError) as exc:
                slices = _RUN["inputs"]["slices"]
                detector = Path(_RUN["inputs"]["detectors"][_RUN["align_with"][role]]).name
                raise RuntimeError(
                    f"Rigid proposals failed on detector {detector} for slices"
                    f" {slices[index]['name']} -> {slices[index + 1]['name']}: {exc}"
                ) from exc

        multiscale = [propose(0)]
        # One detector in both roles: its second proposals are the same as its first.
        multiscale.append(multiscale[0] if _single() else propose(1))
        result = dict(
            patches=alg.patch_proposals(images, _RUN["xy_nm"]),
            multiscale=multiscale,
        )
    elif stage == "outer":
        result = alg.patch_proposals(_corrected((index - 1, index + 1)), _RUN["xy_nm"])
    elif stage == "rigid":
        result = alg.select_rigid(_corrected((index, index + 1)), payload, index)
    elif stage == "fit":
        try:
            fitted = deformation.fit(_align_images((index - 1, index, index + 1)), _RUN["xy_nm"], worker_device())
        except ValueError as exc:
            # A scientific fit/support failure retains the rigid result, explicitly.
            result = dict(status="fit_failed", error=str(exc))
        else:
            result = dict(
                status="fit_failed",
                outer_yx=fitted["outer"].tolist(),
                optimizer=fitted["optimizer"],
            )
            if "field" in fitted:
                gain = deformation.accepted(fitted["sums"], fitted["counts"])
                result.update(
                    status="rejected" if gain is None else "accepted",
                    best_band_reduction=gain,
                    choice=fitted["choice"],
                )
                keys = ("outer", "rigid", "field", "sums", "counts", "domains")
                artifacts.append(_save_arrays(stage, index, {k: fitted[k] for k in keys}))
    elif stage == "correct":
        with np.load(_ROOT / "checkpoints" / f"fit-{index:07d}.npz") as saved:
            saved = dict(saved)
        corrected = set(payload["corrected"])
        from .numerics import set_threads

        # Few slices are settled at a time: each uses the cores the others leave idle.
        set_threads(payload["threads"])
        try:
            field, deviation, result = deformation.settle(
                index,
                len(_RUN["inputs"]["slices"]),
                set(payload["waiting"]),
                corrected,
                lambda j: _settled(j, corrected),
                saved,
                _RUN["xy_nm"],
                worker_device(),
                _RUN["fine_fit"],
            )
        finally:
            set_threads(1)
        result["status"] = "withheld" if field is None else "applied"
        if field is not None:
            artifacts.append(_save_arrays(stage, index, dict(field=field, deviation=deviation)))
    elif stage == "export":
        if _GEOMETRY is None:
            _GEOMETRY = json.loads((_ROOT / "geometry.json").read_text())
        geometry = _GEOMETRY
        field = _slice_field(_ROOT, geometry["slices"][index], _RUN["inputs"]["shape"][0])
        detectors = sorted(int(k) for k in _RUN["folders"]["aligned"])
        images = _images((index,), detectors, raw=True)
        origin, shape = geometry["origin_yx"], geometry["shape_yx"]
        input_bits = bits_of(_RUN["inputs"]["dtype"])
        bits = _RUN["bits"]
        # The aligned stack is the output, or with even spacing the intermediate the depths are
        # estimated from and the evenly spaced stack is blended from: it keeps the fractions.
        intermediate = _RUN["even_z_nm"] is not None
        plain = input_bits == 8 and bits == 8 and not intermediate
        entries = []
        for detector, row in zip(detectors, images, strict=True):
            image = row[0]
            window = (_RUN["windows"] or {}).get(str(detector))

            code = intermediate_coding(input_bits) if intermediate else coding(input_bits, bits, window)
            if plain:
                pixels = render(image, field, origin, shape, device=worker_device())
            else:
                pixels = render(image, field, origin, shape, device=worker_device(), code=code)
            # Each detector's aligned slices keep that detector's own filenames.
            path = (
                Path(_RUN["folders"]["aligned"][str(detector)])
                / Path(_RUN["inputs"]["slices"][index]["channels"][detector]["path"]).name
            )
            temporary = path.with_name(path.name + ".partial")
            tifffile.imwrite(
                temporary,
                pixels,
                maxworkers=1,
                **tiff_options(_RUN["xy_nm"], _RUN["compress"]),
            )
            readback = tifffile.imread(temporary)
            if not np.array_equal(readback, pixels, equal_nan=readback.dtype.kind == "f"):
                raise RuntimeError(f"TIFF readback differs: {path}")
            rng = np.random.default_rng(135 + index)
            y, x = rng.integers(0, shape[0], 2048), rng.integers(0, shape[1], 2048)
            mask = alg.valid_mask(image).astype(np.uint8)
            values, valid = sample_field(image, mask, field, y + origin[0], x + origin[1])
            if plain:
                expected = np.where(valid, np.clip(np.rint(values), 0, 254), 255).astype(np.uint8)
                matches = np.array_equal(readback[y, x], expected)
            else:
                expected = apply(code, values, valid)
                if expected.dtype.kind == "f":
                    # Two float64 evaluations of the same interpolation agree to far below 0.01.
                    matches = np.allclose(readback[y, x], expected, rtol=0, atol=0.01, equal_nan=True)
                else:
                    matches = np.array_equal(readback[y, x], expected)
            if not matches:
                raise RuntimeError(f"Render verification failed: {path}")
            temporary.replace(path)
            artifacts.append(path)
            entries.append(dict(detector=detector, file=_artifact(path), verified_pixels=2048))
        result = dict(channels=entries)
    else:
        raise ValueError(f"Unknown stage: {stage}")
    warnings = take_warnings()
    checkpoint = dict(
        result=result,
        warnings=warnings,
        seconds=time.monotonic() - start,
        artifacts={_artifact(p): _hash(p) for p in artifacts},
    )
    _write(_checkpoint(stage, index), dict(checkpoint, sha256=_digest(checkpoint)))
    return warnings


def _cached(root, stage, index):
    """The verified checkpoint of a completed task, or None when the task has not completed."""
    path = root / "checkpoints" / f"{stage}-{index:07d}.json"
    if not path.exists():
        return None
    record = json.loads(path.read_text())
    expected = record.pop("sha256")
    if _digest(record) != expected:
        raise RuntimeError(f"Damaged checkpoint metadata: {path}")
    for relative, expected in record["artifacts"].items():
        artifact = root / relative
        if not artifact.is_file() or _hash(artifact) != expected:
            raise RuntimeError(f"Damaged checkpoint artifact: {artifact}. Restore it or start a new output directory.")
    return record


def _stage(pool, root, stage, tasks, workers, cancel, progress, max_pending=None, failed=None, warnings=None):
    """Run ``tasks`` on ``pool``; ``failed`` optionally returns an error raised elsewhere, which stops it.

    The per-task warnings of every task, run now or completed before, are added to ``warnings``.
    """
    start = time.monotonic()
    total, done, pending = len(tasks), 0, []
    remaining = iter(tasks)
    exhausted = False
    if progress:
        progress(stage, 0, total)
    # Pool otherwise replaces a crashed worker and silently loses its running job.
    # Python <=3.13 has no public worker-health API; retain these Process handles.
    processes = tuple(pool._pool)
    while not exhausted or pending:
        if any(process.exitcode is not None for process in processes):
            raise RuntimeError("Alignment worker exited unexpectedly; inspect logs and available memory, then resume")
        if cancel is not None and cancel():
            raise AlignmentCancelled("Alignment cancelled; use resume to continue")
        if failed is not None and failed() is not None:
            raise failed()
        while not exhausted and len(pending) < (max_pending or workers * 2):
            if cancel is not None and cancel():
                raise AlignmentCancelled("Alignment cancelled; use resume to continue")
            try:
                index, payload = next(remaining)
            except StopIteration:
                exhausted = True
                break
            cached = _cached(root, stage, index)
            if cached is not None:
                if warnings is not None:
                    warnings.update(cached["warnings"])
                done += 1
                if progress:
                    progress(stage, done, total)
            else:
                pending.append(pool.apply_async(_worker, ((stage, index, payload),)))
        ready = [job for job in pending if job.ready()]
        for job in ready:
            counted = job.get()
            if warnings is not None:
                warnings.update(counted)
            pending.remove(job)
            done += 1
            if progress:
                progress(stage, done, total)
        if pending and not ready:
            time.sleep(0.1)
    return dict(seconds=time.monotonic() - start, tasks=total)


def _finish_kept(folder, files, run, window, workers):
    """Rewrite a kept intermediate stack (fractions kept) in the output's bit depth."""
    import tifffile

    from .intensity import decode_intermediate

    input_bits = bits_of(run["inputs"]["dtype"])

    def convert(name):
        path = Path(folder) / name
        values, valid = decode_intermediate(tifffile.imread(path), input_bits)
        pixels = apply(coding(input_bits, run["bits"], window), values, valid)
        temporary = path.with_name(path.name + ".partial")
        tifffile.imwrite(temporary, pixels, **tiff_options(run["xy_nm"], run["compress"]))
        temporary.replace(path)

    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=max(1, min(16, workers or os.cpu_count() or 1))) as executor:
        list(executor.map(convert, files))


def _even_spacing(root, run, workers, cancel, progress, timings):
    """Estimate slice depths from the aligned stacks of the detectors the method works on, write the
    evenly spaced stacks of the written detectors and remove the intermediate ``unspaced`` folder;
    return (summary for the report, slices written)."""
    from .depth import estimate_depths, export_even

    aligned, even = run["folders"]["aligned"], run["folders"]["even"]
    names = [Path(folder).name for folder in run["inputs"]["detectors"]]
    names = [n if names.count(n) == 1 else f"{n}_{k + 1}" for k, n in enumerate(names)]

    def files(k):
        """The aligned slices of detector ``k``, in slice order (its own filenames)."""
        return [Path(s["channels"][int(k)]["path"]).name for s in run["inputs"]["slices"]]

    for name in ("depths", "even"):
        if cancel is not None and cancel():
            raise AlignmentCancelled("Alignment cancelled; use resume to continue")
        start = time.monotonic()
        if progress:
            progress(name, 0, 1)
        if name == "depths":
            report = estimate_depths(
                root,
                run["even_z_nm"],
                xy_nm=run["xy_nm"],
                stacks={names[k]: (aligned[str(k)], files(k)) for k in run["align_with"]},
                workers=workers,
            )
        else:
            written_detectors = sorted(even, key=int)
            windows = run["windows"] or {}
            written = export_even(
                root,
                [(aligned[k], even[k], files(k)) for k in written_detectors],
                workers=workers,
                compress=run["compress"],
                input_bits=bits_of(run["inputs"]["dtype"]),
                bits=run["bits"],
                windows=[windows.get(k) for k in written_detectors],
            )
            # Stacks kept at the original positions are saved like the output, not as the intermediate.
            # The export checkpoints hash the intermediate files: drop them first, so that a run stopped
            # while a kept stack is rewritten renders it again on resume.
            for checkpoint in (root / "checkpoints").glob("export-*.json"):
                checkpoint.unlink()
            kept = [k for k in written_detectors if not Path(aligned[k]).is_relative_to(root / "unspaced")]
            for k in kept:
                if cancel is not None and cancel():
                    raise AlignmentCancelled("Alignment cancelled; use resume to continue")
                _finish_kept(aligned[k], files(k), run, windows.get(k), workers)
        timings[name] = dict(seconds=time.monotonic() - start, tasks=1)
        if progress:
            progress(name, 1, 1)
    if (root / "unspaced").exists():
        shutil.rmtree(root / "unspaced")
    summary = {
        key: report[key]
        for key in (
            "z_nm",
            "total_depth_nm",
            "thickness_nm_percentiles_1_25_50_75_99",
            "channel_agreement_by_smoothing_width",
            "damaged_slices",
            "suspect_steps",
        )
    }
    return summary, len(written)


def _far_pairs(n):
    """(separation, first slice) of the direct matches between slices that are not adjacent."""
    return [(k, i) for k in SEPARATIONS for i in range(0, n - k, max(1, k // 2))]


def _noise_pairs(first):
    """The slices, spread evenly over ``first``, on which the noise of a match is measured."""
    import numpy as np

    first = np.asarray(first)
    if len(first) <= NOISE_PAIRS:
        return first.tolist()
    return first[np.linspace(0, len(first) - 1, NOISE_PAIRS).round().astype(int)].tolist()


def _band_shifts(images, center, halves=False, device=None):
    """Shift of the later slice against the earlier one in each of VOTE_BANDS equal bands of rows.

    Each band (with BAND_PAD rows of its neighbours) is cut from the earlier slice, and the rows
    that ``center`` brings onto it from the later slice; the cut pair is matched like a whole
    pair, within VOTE_RADIUS px of ``center``. A band that cannot be matched is None. With
    ``halves`` every band is also matched on the two colours of a checkerboard of NOISE_TILE px.
    """
    import numpy as np
    from ._kernels.dense_selection import direct_shift
    from ._kernels.regional_candidates import InsufficientSupport

    h, w = images[0][0].shape
    dy = int(round(center[0]))
    local = [center[0] - dy, center[1]]
    edges = np.linspace(0, h, VOTE_BANDS + 1).round().astype(int)

    def match(crop, pixels=None):
        try:
            r = direct_shift(crop, local, radius=VOTE_RADIUS, device=device, pixels=pixels)
        except InsufficientSupport:
            return None
        return [r["shift_yx"][0] + dy, r["shift_yx"][1]] if r["resolved"] else None

    shifts, parts = [], []
    for y0, y1 in zip(edges[:-1], edges[1:], strict=True):
        # earlier row y lies on later row y - dy
        a0, a1 = max(y0 - BAND_PAD, 0, dy), min(y1 + BAND_PAD, h, h + dy)
        if a1 - a0 < 2 * BAND_PAD:
            shifts.append(None)
            parts.append([None, None])
            continue
        crop = [[row[0][a0:a1], row[1][a0 - dy : a1 - dy]] for row in images]
        shifts.append(match(crop))
        if halves:
            board = _checkerboard(a0, a1, w)
            parts.append([match(crop, board), match(crop, ~board)])
    return dict(shifts_yx=shifts, halves_yx=parts if halves else None)


def _vote(shifts):
    """Middle value [y, x] of the bands' shifts, or None when fewer than VOTE_MIN bands matched.

    Every band counts the same whatever its contrast: one strongly contrasted part of the image
    that moves differently from the rest cannot decide where the slice goes.
    """
    import numpy as np

    matched = [s for s in shifts if s is not None]
    if len(matched) < VOTE_MIN:
        return None
    return np.median(matched, axis=0).tolist()


def _noise(halves):
    """Noise [y, x] in px of the matches of one separation, or None when it cannot be measured.

    ``halves`` are the pairs of shifts matched on the two halves of the pixels; the noise is the
    median size of their difference. It ranks separations and axes against each other; it is not
    an error bar of a match on all pixels.
    """
    import numpy as np

    differences = [np.subtract(a, b) for a, b in halves if a is not None and b is not None]
    if len(differences) < MIN_NOISE_PAIRS:
        return None
    return np.maximum(np.median(np.abs(differences), axis=0), MIN_NOISE_PX).tolist()


def _solve_positions(n, measurements):
    """Slice positions that agree best with all shift measurements (i, j, shift_yx, noise_yx).

    Y and X are solved separately by least squares with the first slice at zero, every
    measurement weighted by 1 / noise of its axis. The solve is repeated with each measurement
    down-weighted by 1 / sqrt(1 + r^2), r its residual in units of max(ROBUST_PX, 3 noise) per
    axis: a measurement that disagrees with the others (a damaged slice, a wrong match) loses its
    influence instead of displacing every later slice.
    Returns (positions[n, 2], residual of every measurement in px).
    """
    import numpy as np
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import spsolve

    if n < 2:
        return np.zeros((n, 2)), np.zeros(0)
    i = np.array([m[0] for m in measurements])
    j = np.array([m[1] for m in measurements])
    shift = np.array([m[2] for m in measurements], float)
    noise = np.array([m[3] for m in measurements], float)
    scale = np.maximum(ROBUST_PX, 3 * noise)
    rows = np.arange(len(measurements))
    factor = np.ones(len(measurements))
    positions = np.zeros((n, 2))
    for _ in range(30):
        for axis in (0, 1):
            weight = factor / noise[:, axis]
            matrix = coo_matrix(
                (np.r_[-weight, weight], (np.r_[rows, rows], np.r_[i, j])),
                shape=(len(measurements), n),
            ).tocsc()[:, 1:]
            positions[1:, axis] = spsolve((matrix.T @ matrix).tocsc(), matrix.T @ (weight * shift[:, axis]))
        residual = positions[j] - positions[i] - shift
        factor = 1 / np.sqrt(1 + ((residual / scale) ** 2).sum(1))
    return positions, np.hypot(*residual.T)


def _band_deviations(shifts, n, bands):
    """Where each band of each slice sits against the middle of its neighbours on both sides.

    ``shifts[i, k]`` is the band shifts [bands, 2] (NaN where unmatched) of slice i+k against slice
    i. For slice i and reach k the estimate is (shift(i-k, i) - shift(i, i+k)) / 2; the median over
    k is returned. Being symmetric, it is blind to any steady trend along the stack and to inclined
    structures: only what one slice does differently from both its sides is seen.
    """
    import numpy as np
    import warnings

    deviation = np.zeros((n, bands, 2))
    for i in range(n):
        estimates = [
            (shifts[i - k, k] - shifts[i, k]) / 2
            for k in range(1, BAND_REACH + 1)
            if (i - k, k) in shifts and (i, k) in shifts
        ]
        if estimates:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                deviation[i] = np.nanmedian(np.array(estimates), 0)
    return deviation


def _lean(placement, width):
    """The slow drift of a placement path (n x 2): at every slice, the value at that slice of a straight
    line fitted with Gaussian weights of ``width`` slices around it, relative to the path's mean."""
    import numpy as np

    n = len(placement)
    lean = np.empty((n, 2))
    index = np.arange(n, dtype=float)
    for start in range(0, n, 512):
        d = index[None, :] - index[start : start + 512, None]
        w = np.exp(-0.5 * (d / width) ** 2)
        s0, s1, s2 = w.sum(1), (w * d).sum(1), (w * d * d).sum(1)
        for axis in (0, 1):
            t0, t1 = w @ placement[:, axis], (w * d) @ placement[:, axis]
            lean[start : start + 512, axis] = (s2 * t0 - s1 * t1) / (s0 * s2 - s1 * s1)
    return lean - lean.mean(0)


def _remove_lean(root, geometry, shape):
    """Subtract the slow drift of the whole-slice placements (offset plus mean row field) from every
    offset; the frame becomes the union of where the moved slices land. Returns the record."""
    import numpy as np

    h, w = shape
    locals_ = [_local_field(root, record, h) for record in geometry["slices"]]
    placement = np.array(
        [np.asarray(r["offset_yx"], float) + local.mean(0) for r, local in zip(geometry["slices"], locals_)]
    )
    lean = _lean(placement, LEAN_SLICES) if len(placement) > 1 else np.zeros((len(placement), 2))
    low, high = np.full(2, np.inf), np.full(2, -np.inf)
    for record, local, step in zip(geometry["slices"], locals_, lean):
        offset = np.asarray(record["offset_yx"], float) - step
        record["offset_yx"] = offset.tolist()
        lowest, highest = _extent(offset + local, h, w)
        low, high = np.minimum(low, lowest), np.maximum(high, highest)
    origin, frame = _frame(low, high)
    geometry.update(origin_yx=origin.tolist(), shape_yx=frame.tolist())
    return dict(
        width_slices=LEAN_SLICES,
        removed_px_yx=lean.tolist(),
        removed_range_px_yx=(lean.max(0) - lean.min(0)).tolist() if len(lean) else [0, 0],
    )


def _band_weights(full, half_a, half_b):
    """The repeatable share [bands, 2] of the band deviations, between 0 and 1.

    ``full``, ``half_a``, ``half_b`` are the deviations [slices, bands, 2] of the same slices
    measured on all pixels and on two halves of the pixels with nothing in common. What the two
    halves share is the deviation itself; the rest of the variance of ``full`` is noise of the
    match. Too few measured slices leave a band unsupported: weight 0, no correction.
    """
    import numpy as np

    weights = np.zeros(full.shape[1:])
    for band in range(full.shape[1]):
        for axis in (0, 1):
            a, b, f = half_a[:, band, axis], half_b[:, band, axis], full[:, band, axis]
            ok = np.isfinite(a) & np.isfinite(b) & np.isfinite(f)
            if ok.sum() < BAND_MIN_NOISE_SLICES:
                continue
            shared = np.mean((a[ok] - a[ok].mean()) * (b[ok] - b[ok].mean()))
            total = np.var(f[ok])
            if total > 0:
                weights[band, axis] = float(np.clip(shared / total, 0, 1))
    return weights


def _assemble(root, run, positions, rigid, fits, outcomes):
    import numpy as np

    base = np.asarray(positions, float)
    h, w = run["inputs"]["shape"]
    radius = round(100 / run["xy_nm"])
    records, low, high = [], np.full(2, np.inf), np.full(2, -np.inf)
    for i, pose in enumerate(base):
        record = dict(
            name=run["inputs"]["slices"][i]["name"],
            offset_yx=pose.tolist(),
            status=outcomes.get(i, fits.get(i, {})).get(
                "status", "endpoint_not_tested" if run["deformations"] else "rigid_only"
            ),
        )
        field = np.tile(pose, (h, 1))
        if record["status"] == "applied":
            # The rigid shifts next to this slice were estimated on its corrected image.
            path = root / "checkpoints" / f"correct-{i:07d}.npz"
            with np.load(path) as data:
                field = field + data["field"]
                boundary = bool(np.any(np.abs(data["deviation"]) >= radius - 1e-6))
            record.update(
                local_field=str(path.relative_to(root)),
                field_key="field",
                search_boundary=boundary,
            )
        if not np.isfinite(field).all() or np.any(np.diff(np.arange(h) + field[:, 0]) <= 0):
            raise ValueError(f"Invalid assembled field at slice {i}")
        lowest, highest = _extent(field, h, w)
        low, high = np.minimum(low, lowest), np.maximum(high, highest)
        records.append(record)
    origin, shape = _frame(low, high)
    geometry = dict(
        origin_yx=origin.tolist(),
        shape_yx=shape.tolist(),
        slices=records,
        convention="Source row y maps to (y + dy[y], x + dx[y]); origin is output pixel (0,0) in aligned coordinates.",
    )
    _write(root / "geometry.json", geometry)
    with (root / "decisions.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            (
                "index",
                "filename",
                "deformation_status",
                "search_boundary",
                "rigid_resolved",
            )
        )
        for i, record in enumerate(records):
            writer.writerow(
                (
                    i,
                    record["name"],
                    record["status"],
                    record.get("search_boundary", False),
                    rigid[i - 1]["resolved"] if i else True,
                )
            )
    return geometry


def align_dataset(
    detectors,
    output,
    *,
    xy_nm,
    align_with=None,
    outputs=None,
    unspaced_outputs=None,
    workers=None,
    resume=False,
    overwrite=False,
    deformations=True,
    fine_fit=None,
    multi_separation=True,
    band_correction=True,
    remove_lean=False,
    keep_clipped=False,
    allow_unresolved_rigid=False,
    z_nm=None,
    compress=False,
    bits=None,
    window_quantiles=DEFAULT_QUANTILES,
    constants=None,
    cancel=None,
    progress=None,
):
    """Align one detector's uint8 or uint16 TIFF stack, or two paired ones; return the completion report.

    A CUDA GPU is required; without one the run stops before reading the inputs.

    ``detectors`` are one or two input directories (primary first). ``align_with`` lists the detectors
    (indices) the method works on, default all; with one, it takes both roles of the method. ``output``
    is the run's own directory (record, checkpoints, logs). ``outputs`` maps the index of every detector
    to write to its directory (default: every detector, in ``output`` under its input folder name).

    With ``z_nm`` (the nominal thickness of one milling step) the depth of every slice is estimated from
    the aligned stacks of the ``align_with`` detectors and the stacks resampled to evenly spaced depths
    are written (``depths.json``); ``unspaced_outputs`` then optionally maps written detectors to
    directories that keep their stack at the original slice positions too. Without ``z_nm`` only the
    aligned stack at the original slice positions is written.

    ``xy_nm`` is the stored (square) pixel size and ``z_nm`` the nominal milling step, in nm; the
    method was validated at 1 and 5 nm pixels. ``fine_fit`` refines accepted deformations row by
    row (default: on for pixels of at most 2 nm).

    ``deformations``, ``multi_separation`` (solve all positions from direct matches at several
    separations, band by band; off: positions add up the adjacent whole-image shifts) and
    ``band_correction`` switch those steps; ``remove_lean`` (off by default) subtracts the slow drift
    of the slice positions, a local straight line over about 300 slices, from the result: whether
    that drift is sample motion or apparent depends on the sample. ``keep_clipped`` (off by default)
    lets the rigid proposals use pixels at <=1 or >=254, which they otherwise treat like padding
    together with every pixel within 12 px; detectors with many scattered clipped pixels (ESB)
    can otherwise leave nothing to compare. ``constants`` overrides method constants (see
    ``settings.CONSTANTS``). Defaults are the validated method. ``compress`` writes the TIFFs with
    lossless deflate (off by default). ``bits`` is the saved bit depth, 8 or 16 (default: the input's):
    8-bit input saved as 16-bit is stored ×257; 16-bit input saved as 8-bit is stretched with its
    intensity window. 16-bit input is measured on an 8-bit version made with that window (the
    ``window_quantiles`` of each detector's valid pixels) and rendered from the 16-bit originals.
    ``cancel`` is an optional zero-argument predicate. ``progress(stage, done,
    total)`` executes in the caller. Call from a guarded main when using spawn.
    Existing output is never replaced without explicit overwrite of a directory this runner wrote.
    """
    from . import settings as method_settings

    values = method_settings.checked(constants)
    with method_settings.applied(values):
        return _align(
            detectors,
            output,
            xy_nm=xy_nm,
            align_with=align_with,
            outputs=outputs,
            unspaced_outputs=unspaced_outputs,
            workers=workers,
            resume=resume,
            overwrite=overwrite,
            deformations=deformations,
            fine_fit=fine_fit,
            multi_separation=multi_separation,
            band_correction=band_correction,
            remove_lean=remove_lean,
            keep_clipped=keep_clipped,
            allow_unresolved_rigid=allow_unresolved_rigid,
            z_nm=z_nm,
            compress=compress,
            bits=bits,
            window_quantiles=window_quantiles,
            constants=values,
            cancel=cancel,
            progress=progress,
        )


def _windows(inventory, root, align_with, outputs, bits, quantiles, resume, cancel):
    """Intensity windows of 16-bit input, by detector: of the detectors the method measures, and of
    the written ones when they are saved as 8-bit. None for 8-bit input. A resumed run keeps its own."""
    if inventory["dtype"] == "uint8":
        return None
    previous = root / "run.json"
    if resume and previous.is_file():
        recorded = json.loads(previous.read_text())
        if (
            recorded.get("inputs") == inventory
            and recorded.get("window_quantiles") == list(quantiles)
            and recorded.get("windows")
        ):
            return recorded["windows"]
    needed = sorted(set(align_with) | (set(outputs) if bits == 8 else set()))
    threads = max(1, min(32, os.cpu_count() or 1))
    windows = {}
    for k in needed:
        if cancel is not None and cancel():
            raise AlignmentCancelled("Alignment cancelled while measuring the intensity window")
        paths = [s["channels"][k]["path"] for s in inventory["slices"]]
        windows[str(k)] = list(window_of(paths, quantiles, workers=threads))
    return windows


def _validate_claim(folder, root, overwrite, resume):
    """Validate that ``folder`` can be claimed before any existing output or ``root`` is deleted."""
    if folder.is_symlink():
        raise ValueError(f"Output directory cannot be a symbolic link: {folder}")
    if folder.exists() and not folder.is_relative_to(root):
        if folder.is_dir() and not any(folder.iterdir()):
            if not overwrite and not resume:
                raise FileExistsError(f"Output exists: {folder}; use resume or explicit overwrite")
            return
        marker = folder / MARKER
        if not marker.is_file():
            raise ValueError(f"Refusing to modify an output directory not written by an alignment run: {folder}")
        if not overwrite:
            if not resume:
                raise FileExistsError(f"Output exists: {folder}; use resume or explicit overwrite")
            if json.loads(marker.read_text()).get("run") != str(root):
                raise ValueError(f"Output belongs to another alignment run: {folder}")


def _claim(folder, root, overwrite, resume):
    """Prepare a stack directory of this run: new, or one an alignment run wrote (replaced or resumed)."""
    _validate_claim(folder, root, overwrite, resume)
    if folder.exists() and not folder.is_relative_to(root) and overwrite:
        shutil.rmtree(folder)
    folder.mkdir(parents=True, exist_ok=True)
    _write(folder / MARKER, dict(run=str(root)))


def _align(
    detectors,
    output,
    *,
    xy_nm,
    align_with,
    outputs,
    unspaced_outputs,
    workers,
    resume,
    overwrite,
    deformations,
    fine_fit,
    multi_separation,
    band_correction,
    remove_lean,
    keep_clipped,
    allow_unresolved_rigid,
    z_nm,
    compress,
    bits,
    window_quantiles,
    constants,
    cancel,
    progress,
):
    start = time.monotonic()
    if isinstance(xy_nm, bool) or not isinstance(xy_nm, (int, float)) or not 0 < xy_nm < float("inf"):
        raise ValueError("xy_nm must be a finite, positive pixel size in nm")
    xy_nm = float(xy_nm)
    fine_fit = fine_fit_choice(xy_nm, fine_fit)
    if resume and overwrite:
        raise ValueError("resume and overwrite are mutually exclusive")
    if z_nm is not None and (
        isinstance(z_nm, bool) or not isinstance(z_nm, (int, float)) or not 0 < z_nm < float("inf")
    ):
        raise ValueError("z_nm must be a finite, positive slice thickness in nm")
    if remove_lean and not LEAN_SLICES > 0:
        raise ValueError("lean_slices must be positive")
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("The alignment requires a CUDA GPU, and none is available")
    requested_workers = workers
    folders, inventory = _inventory(detectors, cancel)
    input_bits = bits_of(inventory["dtype"])
    bits = input_bits if bits is None else bits
    if bits not in (8, 16):
        raise ValueError("bits must be 8 or 16")
    lower, upper = (float(q) for q in window_quantiles)
    if not 0.0 <= lower < upper <= 1.0:
        raise ValueError("Window quantiles must satisfy 0 ≤ lower < upper ≤ 1")
    count = len(folders)
    align_with = list(range(count)) if align_with is None else sorted(set(align_with))
    if not align_with or any(not 0 <= k < count for k in align_with):
        raise ValueError(f"align_with must list detectors among 0..{count - 1}")
    if z_nm is not None:
        from .depth import settings

        needed = 4 * max(settings(xy_nm, z_nm)[1])
        if len(inventory["slices"]) < needed:
            raise ValueError(
                f"{len(inventory['slices'])} slices are too few for even spacing (at least {needed} needed)"
            )
    raw_output = Path(output).absolute()
    if raw_output.is_symlink():
        raise ValueError("Output cannot be a symbolic link")
    root = raw_output.resolve()
    # Where every stack goes.
    if outputs is None:
        names = [folder.name for folder in folders]
        outputs = {k: root / (name if names.count(name) == 1 else f"{name}_{k + 1}") for k, name in enumerate(names)}
    raw_outputs = {int(k): Path(v).absolute() for k, v in outputs.items()}
    raw_unspaced = {int(k): Path(v).absolute() for k, v in (unspaced_outputs or {}).items()}
    for folder in (*raw_outputs.values(), *raw_unspaced.values()):
        if folder.is_symlink():
            raise ValueError(f"Output directory cannot be a symbolic link: {folder}")
    outputs = {k: v.resolve() for k, v in raw_outputs.items()}
    unspaced_outputs = {k: v.resolve() for k, v in raw_unspaced.items()}
    if not outputs or any(not 0 <= k < count for k in outputs):
        raise ValueError(f"outputs must map detectors among 0..{count - 1} to directories")
    if unspaced_outputs and z_nm is None:
        raise ValueError("Stacks at the original positions are kept separately only with even spacing")
    if any(k not in outputs for k in unspaced_outputs):
        raise ValueError("Only written detectors can keep their stack at the original positions")
    if any(v.is_relative_to(root / "unspaced") for v in unspaced_outputs.values()):
        raise ValueError(f"Kept stacks cannot go inside {root / 'unspaced'}, which the run removes")
    if z_nm is None:
        aligned = dict(outputs)
        even = {}
    else:
        # The depth needs the aligned stacks of the detectors the method works on.
        aligned = {
            k: unspaced_outputs.get(k, root / "unspaced" / f"detector{k + 1}")
            for k in sorted(set(outputs) | set(align_with))
        }
        even = dict(outputs)
    destinations = [*aligned.values(), *even.values()]
    if len(set(destinations)) != len(destinations) or any(
        a != b and (a in b.parents or b in a.parents) for a in destinations for b in destinations
    ):
        raise ValueError("Output directories must be distinct and not inside each other")
    input_paths = folders + [Path(r["path"]).resolve() for s in inventory["slices"] for r in s["channels"]]
    for target in (root, *destinations):
        if any(target == p or target in p.parents or p in target.parents for p in input_paths):
            raise ValueError("Output must not overlap any input directory or input file")
    if root.exists() and not resume and not overwrite:
        # Checked again under the lock; here so that a 16-bit stack is not read for a run that cannot start.
        raise FileExistsError(f"Output exists: {root}; use resume or explicit overwrite")
    windows = _windows(inventory, root, align_with, outputs, bits, window_quantiles, resume, cancel)
    run = _identity(
        inventory,
        xy_nm=xy_nm,
        deformations=deformations,
        allow_unresolved=allow_unresolved_rigid,
        even_z_nm=None if z_nm is None else float(z_nm),
        compress=bool(compress),
        align_with=align_with,
        fine_fit=fine_fit,
        multi_separation=bool(multi_separation),
        band_correction=bool(band_correction),
        remove_lean=bool(remove_lean),
        keep_clipped=bool(keep_clipped),
        constants=constants,
        folders=dict(
            aligned={str(k): str(v) for k, v in aligned.items()},
            even={str(k): str(v) for k, v in even.items()},
        ),
        bits=bits,
        windows=windows,
        window_quantiles=window_quantiles,
    )
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    if workers is None:
        # Conservative per-worker allowance; no whole-volume image allocation.
        available = os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
        try:
            available = next(
                int(line.split()[1]) * 1024
                for line in Path("/proc/meminfo").read_text().splitlines()
                if line.startswith("MemAvailable:")
            )
            physical = set()
            for cpu in os.sched_getaffinity(0):
                topology = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
                physical.add(
                    (
                        (topology / "physical_package_id").read_text().strip(),
                        (topology / "core_id").read_text().strip(),
                    )
                )
            cpus = min(cpus, len(physical))
        except (OSError, AttributeError, StopIteration, ValueError):
            pass
        # Respect Linux container limits as well as the host's free memory.
        try:
            cgroup = Path("/sys/fs/cgroup")
            limit = (cgroup / "memory.max").read_text().strip()
            if limit != "max":
                available = min(available, int(limit) - int((cgroup / "memory.current").read_text()))
            quota, period = (cgroup / "cpu.max").read_text().split()
            if quota != "max":
                cpus = min(cpus, max(1, int(quota) // int(period)))
        except (OSError, ValueError):
            pass  # Non-cgroup hosts use the affinity and memory estimates above.
        allowance = max(2 << 30, inventory["shape"][0] * inventory["shape"][1] * 160)
        # Twelve workers per device when the slices are small enough (see the memory rule below).
        limit = torch.cuda.device_count() * 12
        workers = max(1, min(limit, cpus, len(inventory["slices"]), available // allowance))
    if not isinstance(workers, int) or workers < 1:
        raise ValueError("workers must be a positive integer")
    root.parent.mkdir(parents=True, exist_ok=True)
    with (root.parent / ("." + root.name + ".alignment.lock")).open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Another alignment owns {root}") from exc
        if root.exists():
            marker = root / "run.json"
            if not marker.is_file() or json.loads(marker.read_text()).get("format") != run["format"]:
                raise ValueError("Refusing to modify an output directory not owned by this runner")
            if not overwrite:
                if not resume:
                    raise FileExistsError(f"Output exists: {root}; use resume or explicit overwrite")
                if json.loads(marker.read_text()) != run:
                    raise ValueError("Resume requires identical inputs, settings, numerical versions and code")
        elif resume:
            raise FileNotFoundError(f"No run to resume: {root}")
        # Validate every destination before deleting root or any earlier destination.
        for folder in destinations:
            _validate_claim(folder, root, overwrite, resume)
        if root.exists() and overwrite:
            shutil.rmtree(root)
        root.mkdir(exist_ok=True)
        for name in ("checkpoints", "logs"):
            folder = root / name
            if folder.is_symlink():
                raise ValueError(f"Output subdirectory cannot be a symlink: {folder}")
            folder.mkdir(exist_ok=True)
        for folder in destinations:
            _claim(folder, root, overwrite, resume)
        _write(root / "run.json", run)
        _write(root / "status.json", dict(status="running", workers=workers))
        pool = None
        resources = contextlib.ExitStack()
        timings = {"preflight": dict(seconds=time.monotonic() - start, tasks=len(inventory["slices"]))}
        try:
            cuda_env = resources.enter_context(_gpu_sharing(root))
            context = multiprocessing.get_context("spawn")
            # A worker needs about 320 bytes of device memory per pixel of a slice at its peak
            # (2.6 GiB for 2000 x 4064). No more workers share a device than fit in 80% of it
            # (the rest is their fixed overhead), and each keeps its cache within its share.
            devices = torch.cuda.device_count()
            memory = min(torch.cuda.get_device_properties(i).total_memory for i in range(devices))
            need = max(1 << 30, inventory["shape"][0] * inventory["shape"][1] * 320)
            workers = min(workers, devices * max(1, int(0.8 * memory) // need))
            sharing = -(-workers // devices)
            gpu_slots = [context.Semaphore(sharing) for _ in range(devices)]
            gpu_share = 0.8 / sharing
            pool = context.Pool(
                workers,
                initializer=_initialize,
                initargs=(str(root), cuda_env, gpu_slots, gpu_share),
            )
            n = len(inventory["slices"])

            early = dict(thread=None, error=None, pool=None, warnings=collections.Counter())
            counted = collections.Counter()  # per-task warnings of every stage (numerics.warn)

            def stage(name, tasks):
                timings[name] = _stage(
                    pool,
                    root,
                    name,
                    tasks,
                    workers,
                    cancel,
                    progress,
                    max_pending=workers if name not in ("fit", "correct") else None,
                    # The early proposals run beside these stages; their error stops them at once.
                    failed=lambda: early["error"],
                    warnings=counted,
                )

            def load(name, i):
                return json.loads((root / "checkpoints" / f"{name}-{i:07d}.json").read_text())["result"]

            from .algorithm import PATCH_CONFIG, proposal_centers
            from ._kernels.patch_surfaces import choose_neighbor_context
            from .deformation import MAX_REFERENCE

            def split_centers(proposals):
                return sorted(
                    {
                        j
                        for i, p in enumerate(proposals)
                        if any(r["split"] for r in p["patches"])
                        for j in (i, i + 1)
                        if 0 < j < n - 1
                    }
                )

            def rigid_centers(proposals, outer_of, pairs):
                chosen = [
                    choose_neighbor_context(
                        [p["patches"][k] for p in proposals],
                        lambda i, k=k: outer_of(i)[k],
                        xy_nm,
                        PATCH_CONFIG,
                    )[0]
                    for k in range(3)
                ]
                centers = []
                for i in pairs:
                    values = [[0, 0]]
                    for row in proposals[i]["patches"] + [c[i] for c in chosen]:
                        values.extend(proposal_centers(row))
                    for channel in proposals[i]["multiscale"]:
                        values.extend(channel)
                    centers.append((i, values))
                return centers

            def require_resolved(rows):
                unresolved = [i for i, row in enumerate(rows) if not row["resolved"]]
                _write(
                    root / "rigid.json",
                    dict(pairs=rows, unresolved_pair_indices=unresolved),
                )
                if unresolved and not allow_unresolved_rigid:
                    raise RuntimeError(
                        f"{len(unresolved)} unresolved rigid pairs; see rigid.json. No export produced. "
                        "Explicit allow_unresolved_rigid is required to retain their zero-shift fallback in a new run."
                    )
                return unresolved

            fits, outcomes, applied = {}, {}, []
            # Proposals of every pair as acquired are made on spare cores while the fits, which
            # wait on the devices, run; pairs with a corrected slice are proposed again later.
            spare = min(workers, len(os.sched_getaffinity(0)) - workers)
            if deformations and spare >= 8:
                import threading

                early["pool"] = context.Pool(
                    spare,
                    initializer=_initialize,
                    initargs=(str(root), None, None, None),
                )
                resources.callback(early["pool"].terminate)

                def propose_early():
                    try:
                        timings["proposals"] = _stage(
                            early["pool"],
                            root,
                            "proposals",
                            [(i, None) for i in range(n - 1)],
                            spare,
                            cancel,
                            None,
                            max_pending=spare,
                            warnings=early["warnings"],
                        )
                    except BaseException as error:  # reported by the main thread
                        early["error"] = error

                early["thread"] = threading.Thread(target=propose_early, daemon=True)
                early["thread"].start()
            if deformations:
                stage("fit", [(i, None) for i in range(1, n - 1)])
                fits = {i: load("fit", i) for i in range(1, n - 1)}
                # Strongest first: a slice waits while a stronger accepted slice within two
                # slices of it is undecided, and then sees that slice as it was corrected.
                waiting = {i for i, r in fits.items() if r["status"] == "accepted"}
                strength = {i: (fits[i]["best_band_reduction"], -i) for i in waiting}
                spent = dict(seconds=0.0, tasks=0)
                while waiting:
                    wave = [
                        i
                        for i in sorted(waiting)
                        if not any(strength[j] > strength[i] for j in range(i - 2, i + 3) if j != i and j in waiting)
                    ]
                    stage(
                        "correct",
                        [
                            (
                                i,
                                dict(
                                    threads=max(1, min(16, workers // len(wave))),
                                    waiting=[
                                        j
                                        for j in range(i - MAX_REFERENCE, i + MAX_REFERENCE + 1)
                                        if j != i and j in waiting
                                    ],
                                    corrected=[
                                        j for j in range(i - MAX_REFERENCE, i + MAX_REFERENCE + 1) if j in applied
                                    ],
                                ),
                            )
                            for i in wave
                        ],
                    )
                    spent = {k: spent[k] + timings["correct"][k] for k in spent}
                    for i in wave:
                        outcomes[i] = load("correct", i)
                        if outcomes[i]["status"] == "applied":
                            applied.append(i)
                    waiting -= set(wave)
                timings["correct"] = spent
                applied.sort()
            # The frame in which every rigid measurement is made: corrected slices rendered with
            # their field, all slices padded alike.
            import numpy as np

            h, w = inventory["shape"]
            patch = round(500 / xy_nm)
            low, high = np.zeros(2), np.array([h - 1.0, w - 1.0])
            for i in applied:
                with np.load(root / "checkpoints" / f"correct-{i:07d}.npz") as data:
                    field = data["field"]
                lowest, highest = _extent(field, h, w)
                low, high = np.minimum(low, lowest), np.maximum(high, highest)
            origin = np.floor(low / patch).astype(int) * patch
            extra = np.ceil((high - [h - 1, w - 1]) / patch).astype(int) * patch
            _write(
                root / "correction.json",
                dict(
                    applied=applied,
                    origin_yx=origin.tolist(),
                    shape_yx=(np.array([h, w]) + extra - origin).tolist(),
                ),
            )
            if early["thread"] is None:
                stage("proposals", [(i, None) for i in range(n - 1)])
            else:
                early["thread"].join()
                early["pool"].terminate()
                if early["error"] is not None:
                    raise early["error"]
                counted.update(early["warnings"])
            touched = {j for i in applied for j in (i - 1, i) if 0 <= j < n - 1}
            stage("proposals2", [(i, None) for i in sorted(touched)])
            proposals = [load("proposals2" if i in touched else "proposals", i) for i in range(n - 1)]
            stage("outer", [(i, None) for i in split_centers(proposals)])
            stage(
                "rigid",
                rigid_centers(proposals, lambda i: load("outer", i), range(n - 1)),
            )
            rigid = [load("rigid", i) for i in range(n - 1)]
            unresolved = require_resolved(rigid)
            # Slices further apart are matched directly around the shift the adjacent pairs add
            # up to, and all positions are solved together.
            chain = np.vstack([np.zeros(2), np.cumsum([r["shift_yx"] for r in rigid], axis=0)])
            if multi_separation:
                far = _far_pairs(n)
                spent = dict(seconds=0.0, tasks=0)
                for k in SEPARATIONS:
                    tasks = [(i, (chain[i + k] - chain[i]).tolist()) for kk, i in far if kk == k]
                    if tasks:
                        stage(f"far{k}", tasks)
                        done = timings.pop(f"far{k}")
                        spent = {key: spent[key] + done[key] for key in spent}
                timings["far"] = spent
                far_records = [dict(load(f"far{k}", i), first=i, second=i + k) for k, i in far]
                # Every shift is measured again band by band and replaced by the middle value of the
                # bands, so that each part of the image counts the same. How noisy that value is at
                # each separation and along each axis is measured on this stack (the same on two
                # halves of the pixels): every measurement is weighted by it.
                noise, spent = {}, dict(seconds=0.0, tasks=0)
                for k in (1, *SEPARATIONS):
                    records = (
                        {i: r for i, r in enumerate(rigid) if r["resolved"]}
                        if k == 1
                        else {r["first"]: r for r in far_records if r["second"] - r["first"] == k and r["resolved"]}
                    )
                    picks = set(_noise_pairs(sorted(records)))
                    if records:
                        stage(
                            f"vote{k}",
                            [(i, dict(center=r["shift_yx"], halves=i in picks)) for i, r in sorted(records.items())],
                        )
                        done = timings.pop(f"vote{k}")
                        spent = {key: spent[key] + done[key] for key in spent}
                    halves = []
                    for i, r in records.items():
                        bands = load(f"vote{k}", i)
                        vote = _vote(bands["shifts_yx"])
                        r.update(
                            whole_image_shift_yx=r["shift_yx"],
                            band_shifts_yx=bands["shifts_yx"],
                            voted=vote is not None,
                        )
                        if vote is not None:
                            r["shift_yx"] = vote
                        if i in picks:
                            halves.append([_vote([b[c] for b in bands["halves_yx"]]) for c in (0, 1)])
                    noise[k] = _noise(halves)
                timings["vote"] = spent
                if noise[1] is None:  # too few slices to measure: adjacent pairs alone, equal weights
                    noise = {1: [1.0, 1.0]}
                measurements = [
                    (
                        i,
                        i + 1,
                        r["shift_yx"],
                        np.multiply(noise[1], 1 if r.get("voted") else 1e3),
                    )
                    for i, r in enumerate(rigid)
                ]
                used_far = [
                    r for r in far_records if r.get("voted") and noise.get(r["second"] - r["first"]) is not None
                ]
                measurements += [
                    (
                        r["first"],
                        r["second"],
                        r["shift_yx"],
                        noise[r["second"] - r["first"]],
                    )
                    for r in used_far
                ]
                positions, residual = _solve_positions(n, measurements)
                for record, value in zip(rigid, residual[: n - 1], strict=True):
                    record["disagreement_px"] = float(value)
                for record, value in zip(used_far, residual[n - 1 :], strict=True):
                    record["disagreement_px"] = float(value)
                # Whether shifts add up: two matches k apart against the match 2k apart. A mean far
                # from zero is a systematic difference between separations, which weights cannot remove.
                by = {(r["first"], r["second"]): r["shift_yx"] for r in far_records if r["resolved"]}
                by.update({(i, i + 1): r["shift_yx"] for i, r in enumerate(rigid) if r["resolved"]})
                closure = {}
                for k in (1, *SEPARATIONS):
                    gaps = [
                        np.add(by[i, i + k], by[i + k, i + 2 * k]) - by[i, i + 2 * k]
                        for i in range(0, n - 2 * k, k)
                        if all(p in by for p in ((i, i + k), (i + k, i + 2 * k), (i, i + 2 * k)))
                    ]
                    if gaps:
                        closure[str(k)] = dict(
                            triples=len(gaps),
                            mean_yx=np.mean(gaps, 0).tolist(),
                            median_size_yx=np.median(np.abs(gaps), 0).tolist(),
                        )
                _write(
                    root / "rigid.json",
                    dict(
                        pairs=rigid,
                        unresolved_pair_indices=unresolved,
                        far=far_records,
                        noise_px_yx={str(k): v for k, v in noise.items()},
                        closure_px=closure,
                        positions_yx=positions.tolist(),
                    ),
                )
            else:
                # Positions add up the adjacent whole-image shifts (steps 2-4 only).
                positions = chain
                for record in rigid:
                    record["disagreement_px"] = 0.0
                _write(
                    root / "rigid.json",
                    dict(
                        pairs=rigid,
                        unresolved_pair_indices=unresolved,
                        multi_separation=False,
                        positions_yx=positions.tolist(),
                    ),
                )
            geometry = _assemble(root, run, positions, rigid, fits, outcomes)
            # A slice can be stretched against its neighbours (the image is scanned row by row
            # while the sample drifts): band by band, what a slice does differently from both its
            # sides is measured on the aligned slices and removed as a smooth change of shift from
            # top to bottom, scaled by its repeatable share. Coarse bands first, then finer ones.
            (root / "bands").mkdir(exist_ok=True)
            band_report, spent = [], dict(seconds=0.0, tasks=0)

            def band_stage(name, tasks):
                stage(name, tasks)
                done = timings.pop(name)
                for key in spent:
                    spent[key] += done[key]

            for number, count in enumerate(BAND_PASSES if band_correction else ()):
                folder, plan = f"bands/pass{number}", f"bands/geometry-{number}.json"
                _write(root / plan, geometry)
                height = -(-geometry["shape_yx"][0] // count)
                starts = np.arange(0, geometry["shape_yx"][0] - height + 1, height)
                sampled = list(range(BAND_REACH, n - BAND_REACH))
                if len(sampled) > BAND_NOISE_SLICES:
                    sampled = [
                        sampled[j] for j in np.linspace(0, len(sampled) - 1, BAND_NOISE_SLICES).round().astype(int)
                    ]
                band_stage(
                    f"render{number}",
                    [(i, dict(geometry=plan, folder=folder)) for i in range(n)],
                )
                shifts, halves = {}, ({}, {})
                for k in range(1, BAND_REACH + 1):
                    need = {j for i in sampled for j in (i - k, i)}
                    name = f"band{number}k{k}"
                    band_stage(
                        name,
                        [
                            (
                                i,
                                dict(
                                    folder=folder,
                                    height=int(height),
                                    k=k,
                                    halves=i in need,
                                ),
                            )
                            for i in range(n - k)
                        ],
                    )

                    def table(values):
                        return np.array(
                            [v if v is not None else [np.nan, np.nan] for v in values],
                            float,
                        ).reshape(len(starts), 2)

                    for i in range(n - k):
                        measured = load(name, i)
                        shifts[i, k] = table(measured["shifts_yx"])
                        if i in need:
                            for side in (0, 1):
                                halves[side][i, k] = table([v[side] for v in measured["halves_yx"]])
                deviation = _band_deviations(shifts, n, len(starts))
                border = (
                    np.isnan(deviation[1:-1, :, 0]).mean(0) > BAND_MAX_UNMATCHED
                    if n > 2
                    else np.ones(len(starts), bool)
                )
                weights = (
                    _band_weights(
                        deviation[sampled],
                        _band_deviations(halves[0], n, len(starts))[sampled],
                        _band_deviations(halves[1], n, len(starts))[sampled],
                    )
                    if sampled
                    else np.zeros((len(starts), 2))
                )
                weights[border] = 0
                centres = starts + height / 2
                h = inventory["shape"][0]
                largest, kept = np.zeros((n, 2)), 0
                low, high = np.full(2, np.inf), np.full(2, -np.inf)
                for i, record in enumerate(geometry["slices"]):
                    local = _local_field(root, record, h)
                    row = np.arange(h) + record["offset_yx"][0] + local[:, 0] - geometry["origin_yx"][0]
                    change = np.zeros((h, 2))
                    for axis in (0, 1):
                        ok = np.isfinite(deviation[i, :, axis]) & (weights[:, axis] > 0)
                        if ok.sum() >= 2:
                            # measured as a shift: opposite in sign to the field (see render)
                            change[:, axis] = np.interp(
                                row,
                                centres[ok],
                                weights[ok, axis] * deviation[i, ok, axis],
                            )
                    if np.any(np.diff(np.arange(h) + local[:, 0] + change[:, 0]) <= 0):
                        change[:], kept = 0, kept + 1  # would fold rows: left as it is
                    if change.any():
                        local = local + change
                        path = root / "checkpoints" / f"bands{number}-{i:07d}.npz"
                        with path.open("wb") as stream:
                            np.savez_compressed(stream, field=local)
                        record.update(local_field=str(path.relative_to(root)), field_key="field")
                    largest[i] = np.abs(change).max(0)
                    lowest, highest = _extent(np.asarray(record["offset_yx"], float) + local, h, inventory["shape"][1])
                    low, high = np.minimum(low, lowest), np.maximum(high, highest)
                origin, frame = _frame(low, high)
                geometry.update(origin_yx=origin.tolist(), shape_yx=frame.tolist())
                band_report.append(
                    dict(
                        band_rows=int(height),
                        bands=len(starts),
                        border_bands=np.flatnonzero(border).tolist(),
                        repeatable_share_yx=weights.tolist(),
                        deviation_median_px_yx=np.nan_to_num(np.nanmedian(np.abs(deviation), 0)).tolist() if n else [],
                        largest_change_median_px_yx=np.median(largest, 0).tolist(),
                        largest_change_px_yx=largest.max(0).tolist(),
                        slices_left_unchanged_to_keep_row_order=kept,
                    )
                )
            timings["bands"] = spent
            _write(root / "bands.json", dict(passes=band_report))
            if remove_lean:
                # Optional, off by default: whether the slow drift is sample motion or apparent
                # depends on the sample (docs/methods/paired-alignment.md).
                _write(root / "lean.json", _remove_lean(root, geometry, inventory["shape"]))
            _write(root / "geometry.json", geometry)
            shutil.rmtree(root / "bands")
            stage("export", [(i, None) for i in range(n)])
            # Confirm inputs did not change after their last worker read.
            for item in inventory["slices"]:
                for record in item["channels"]:
                    if _stat(Path(record["path"])) != record["stat"]:
                        raise RuntimeError(f"Input changed during alignment: {record['path']}")
            pool.close()
            pool.join()
            pool = None
            resources.close()
            exported, depth = n, None
            if z_nm is not None:
                depth, exported = _even_spacing(root, run, requested_workers, cancel, progress, timings)
            warnings = dict(
                unresolved_rigid=len(unresolved),
                adjacent_shifts_overruled=sum(r["disagreement_px"] > 1 for r in rigid),
                deformations_withheld=sum(r["status"] == "withheld" for r in outcomes.values()),
                deformation_fit_failed=sum(r["status"] == "fit_failed" for r in fits.values()),
                fine_fit_failed=sum(
                    outcomes[i].get("refinement", {}).get("status") == "fine_fit_failed" for i in applied
                ),
                fields_at_search_boundary=sum(r.get("search_boundary", False) for r in geometry["slices"]),
                # Per-task problems the run continued past (see the worker logs):
                # error measurements redone on the CPU because a GPU ran out of memory,
                row_errors_recomputed_on_cpu=counted["row_errors_recomputed_on_cpu"],
                # matches left at their Lanczos shift because the lowest-error step failed,
                lowest_error_failed=counted["lowest_error_failed"],
                # corrected slices not checked against the slices two away.
                two_away_check_skipped=counted["two_away_check_skipped"],
            )
            report = dict(
                status="complete_with_warnings" if any(warnings.values()) else "complete",
                slices=n,
                exported_tiffs=len(outputs) * exported + (len(unspaced_outputs) * n if z_nm is not None else 0),
                applied_deformations=len(applied),
                warnings=warnings,
                workers=workers,
                gpu_sharing="managed"
                if cuda_env
                else "external"
                if os.environ.get("CUDA_MPS_PIPE_DIRECTORY")
                else "none",
                elapsed_seconds=time.monotonic() - start,
                stages=timings,
                output=str(root),
                outputs={str(k): str(v) for k, v in outputs.items()},
                unspaced_outputs={str(k): str(v) for k, v in unspaced_outputs.items()},
                align_with=align_with,
                shape_yx=geometry["shape_yx"],
                evenly_spaced=depth is not None,
            )
            if depth is not None:
                report["depth"] = depth
            _write(root / "status.json", report)
            return report
        except BaseException as exc:
            _write(
                root / "status.json",
                dict(
                    status="cancelled" if isinstance(exc, (AlignmentCancelled, KeyboardInterrupt)) else "failed",
                    error=f"{type(exc).__name__}: {exc}",
                    stages=timings,
                    elapsed_seconds=time.monotonic() - start,
                ),
            )
            raise
        finally:
            if pool is not None:
                pool.terminate()
                pool.join()
            resources.close()
