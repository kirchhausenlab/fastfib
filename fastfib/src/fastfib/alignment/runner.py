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


SEPARATIONS = (2, 4, 8, 16)
FAR_RADIUS = 12
ROBUST_PX = 0.25
NOISE_PAIRS = 48
BAND_PASSES = (8, 16)
BAND_REACH = 3
BAND_PAD = 16
BAND_NOISE_SLICES = 96
BAND_MIN_NOISE_SLICES = 16
BAND_MAX_UNMATCHED = 0.2
VOTE_BANDS = 8
VOTE_MIN = 3
VOTE_RADIUS = 8
NOISE_TILE = 128
MIN_NOISE_PAIRS = 8
MIN_NOISE_PX = 0.005
LEAN_SLICES = 300.0


class AlignmentCancelled(RuntimeError):
    pass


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


FINE_FIT_MAX_NM = 2
MARKER = ".fastfib-alignment"


def fine_fit_choice(xy_nm, requested):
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
        bits=bits,
        windows=windows,
        window_quantiles=list(window_quantiles),
        folders=folders,
        code_sha256=code.hexdigest(),
        versions=versions,
    )


@contextlib.contextmanager
def _gpu_sharing(root):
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
    for name in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[name] = "1"
    import importlib
    import cv2
    from threadpoolctl import threadpool_limits
    from .numerics import set_gpu_slots

    importlib.import_module(".algorithm", __package__)

    set_gpu_slots(gpu_slots)
    if gpu_share:
        import torch

        torch.cuda.set_per_process_memory_fraction(gpu_share, worker_device())
    cv2.setNumThreads(1)
    _LIMITS = threadpool_limits(limits=1)


def _images(indices, detectors=None, raw=False):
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
    return [images[0], images[-1]]


def _align_images(indices):
    return _roles(_images(indices, _RUN["align_with"]))


def _single():
    return len(_RUN["align_with"]) == 1


def _artifact(path):
    path = Path(path)
    return str(path.relative_to(_ROOT)) if path.is_relative_to(_ROOT) else str(path)


def _settled(index, corrected):
    import numpy as np
    from .render import render

    planes = [row[0] for row in _images((index,), _RUN["align_with"])]
    if index in corrected:
        with np.load(_ROOT / "checkpoints" / f"correct-{index:07d}.npz") as saved:
            deviation = saved["deviation"]
        planes = [render(a, deviation, [0, 0], a.shape, device=worker_device()) for a in planes]
    return [planes[0], planes[-1]]


def _corrected(indices):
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
            for a in planes:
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
    stage, index, payload = task
    with (_ROOT / "logs" / f"worker-{os.getpid()}.log").open("a", buffering=1) as log:
        with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            return _work(stage, index, payload)


def _local_field(root, record, h):
    import numpy as np

    if not record.get("local_field"):
        return np.zeros((h, 2))
    with np.load(root / record["local_field"]) as data:
        return data[record["field_key"]].astype(float)


def _slice_field(root, record, h):
    import numpy as np

    field = np.tile(record["offset_yx"], (h, 1))
    if record.get("local_field"):
        with np.load(root / record["local_field"]) as saved:
            field += saved[record["field_key"]]
    return field


def _extent(field, h, w):
    import numpy as np

    return field.min(0), np.array([np.max(np.arange(h) + field[:, 0]), w - 1 + field[:, 1].max()])


def _frame(low, high):
    import numpy as np

    origin = np.floor(low).astype(int) - 1
    return origin, np.ceil(high).astype(int) - origin + 2


def _checkerboard(y0, y1, w):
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
    take_warnings()
    artifacts = []
    if stage.startswith("far"):
        from ._kernels.dense_selection import direct_shift
        from ._kernels.regional_candidates import InsufficientSupport

        try:
            result = direct_shift(_corrected((index, index + int(stage[3:]))), payload, radius=FAR_RADIUS)
        except InsufficientSupport:
            result = dict(resolved=False, reason="insufficient_support")
    elif stage.startswith("vote"):
        result = _band_shifts(
            _corrected((index, index + int(stage[4:]))),
            payload["center"],
            payload["halves"],
        )
    elif stage.startswith("render"):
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
    start = time.monotonic()
    total, done, pending = len(tasks), 0, []
    remaining = iter(tasks)
    exhausted = False
    if progress:
        progress(stage, 0, total)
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
    from .depth import estimate_depths, export_even

    aligned, even = run["folders"]["aligned"], run["folders"]["even"]
    names = [Path(folder).name for folder in run["inputs"]["detectors"]]
    names = [n if names.count(n) == 1 else f"{n}_{k + 1}" for k, n in enumerate(names)]

    def files(k):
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
    return [(k, i) for k in SEPARATIONS for i in range(0, n - k, max(1, k // 2))]


def _noise_pairs(first):
    import numpy as np

    first = np.asarray(first)
    if len(first) <= NOISE_PAIRS:
        return first.tolist()
    return first[np.linspace(0, len(first) - 1, NOISE_PAIRS).round().astype(int)].tolist()


def _band_shifts(images, center, halves=False, device=None):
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
    import numpy as np

    matched = [s for s in shifts if s is not None]
    if len(matched) < VOTE_MIN:
        return None
    return np.median(matched, axis=0).tolist()


def _noise(halves):
    import numpy as np

    differences = [np.subtract(a, b) for a, b in halves if a is not None and b is not None]
    if len(differences) < MIN_NOISE_PAIRS:
        return None
    return np.maximum(np.median(np.abs(differences), axis=0), MIN_NOISE_PX).tolist()


def _solve_positions(n, measurements):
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
        try:
            cgroup = Path("/sys/fs/cgroup")
            limit = (cgroup / "memory.max").read_text().strip()
            if limit != "max":
                available = min(available, int(limit) - int((cgroup / "memory.current").read_text()))
            quota, period = (cgroup / "cpu.max").read_text().split()
            if quota != "max":
                cpus = min(cpus, max(1, int(quota) // int(period)))
        except (OSError, ValueError):
            pass
        allowance = max(2 << 30, inventory["shape"][0] * inventory["shape"][1] * 160)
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
            counted = collections.Counter()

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
                    except BaseException as error:
                        early["error"] = error

                early["thread"] = threading.Thread(target=propose_early, daemon=True)
                early["thread"].start()
            if deformations:
                stage("fit", [(i, None) for i in range(1, n - 1)])
                fits = {i: load("fit", i) for i in range(1, n - 1)}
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
                if noise[1] is None:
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
                            change[:, axis] = np.interp(
                                row,
                                centres[ok],
                                weights[ok, axis] * deviation[i, ok, axis],
                            )
                    if np.any(np.diff(np.arange(h) + local[:, 0] + change[:, 0]) <= 0):
                        change[:], kept = 0, kept + 1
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
                _write(root / "lean.json", _remove_lean(root, geometry, inventory["shape"]))
            _write(root / "geometry.json", geometry)
            shutil.rmtree(root / "bands")
            stage("export", [(i, None) for i in range(n)])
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
                row_errors_recomputed_on_cpu=counted["row_errors_recomputed_on_cpu"],
                lowest_error_failed=counted["lowest_error_failed"],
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
