from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Iterable, Literal, Sequence

import numpy as np
import tifffile

from fastfib.slices import list_slice_files
from fastfib_server.fs_roots import PathRejected, configured_fs_roots, filter_paths_within_roots, require_path
from fastfib_server.tiff_inspection import (
    TiffPreprocessInfo,
    inspect_tiff_preprocess_info,
    remember_stack_preprocess_capabilities,
    summarize_preprocess_infos,
)


# Types Preprocess reads; Align and Denoise read a subset of them (see CONSUMER_DTYPES).
SUPPORTED_DTYPES = ("uint8", "int8", "uint16", "int16", "float32")
Consumer = Literal["preprocess", "align", "denoise"]
CONSUMER_DTYPES: dict[str, tuple[str, ...]] = {
    "preprocess": SUPPORTED_DTYPES,
    "align": ("uint8", "uint16"),
    "denoise": ("uint8",),
}
_CONSUMER_NAMES = {"preprocess": "Preprocess", "align": "Align", "denoise": "Denoise"}
# What Preprocess turns each type into for the step that cannot read it.
_PREPROCESS_TARGET = {
    ("align", "int8"): "to uint8",
    ("align", "int16"): "to uint16",
    ("align", "float32"): "to 8-bit or 16-bit",
}


def dtype_reason(name: str, dtype: str | None, consumer: Consumer) -> str | None:
    """Why ``consumer`` cannot read a folder of ``dtype``, or None when it can."""
    if dtype is None or dtype in CONSUMER_DTYPES[consumer]:
        return None
    if dtype not in SUPPORTED_DTYPES:
        return f"{name} is {dtype}, which FastFIB does not support (supported: {', '.join(SUPPORTED_DTYPES)})."
    needs = " or ".join(CONSUMER_DTYPES[consumer])
    target = _PREPROCESS_TARGET.get((consumer, dtype), "to 8-bit")
    return f"{name} is {dtype}; {_CONSUMER_NAMES[consumer]} needs {needs}. Preprocess can convert it {target}."


def layout_reason(name: str, info: TiffPreprocessInfo, consumer: Consumer) -> str | None:
    """Why a TIFF's layout (pages, samples per pixel) does not suit ``consumer``, or None."""
    if info.samples_per_pixel != 1:
        return f"{name} is a colour image ({info.samples_per_pixel} values per pixel); FastFIB needs grayscale."
    if consumer == "preprocess":
        # Reduced-resolution previews (Fibics) are read for the bounding box and otherwise ignored.
        if info.full_page_count != 1:
            return f"{name} has {info.full_page_count} full-resolution planes; FastFIB needs one plane per TIFF."
        return None
    if info.page_count != 1:
        return (
            f"{name} has {info.page_count} pages (e.g. reduced-resolution previews); "
            f"{_CONSUMER_NAMES[consumer]} needs one plane per TIFF. Preprocess writes one."
        )
    return None


def list_top_level_tiffs(dir_path: Path, allowed_roots: Sequence[Path] | None = None) -> list[Path]:
    """The slices of a dataset folder, in FastFIB's slice order (see ``fastfib.slices``)."""
    return filter_paths_within_roots(list_slice_files(dir_path), allowed_roots)


def _read_first_pixel_value(path: Path) -> int | float | None:
    """Read the raw top-left sample from the first full-resolution TIFF page."""
    data = tifffile.imread(
        path,
        key=0,
        selection=(slice(0, 1), slice(0, 1)),
        maxworkers=1,
        ioworkers=1,
    )
    array = np.asarray(data)
    if array.size != 1:
        return None

    value = array.reshape(-1)[0]
    if np.issubdtype(array.dtype, np.integer) or np.issubdtype(array.dtype, np.bool_):
        return int(value)
    if np.issubdtype(array.dtype, np.floating):
        result = float(value)
        return result if np.isfinite(result) else None
    return None


def validate_datasets(
    paths: Sequence[str],
    *,
    allowed_roots: Sequence[Path] | None = None,
    max_workers: int | None = None,
    max_errors_per_dataset: int = 25,
    round_down_shapes: bool = False,
    consumer: Consumer = "preprocess",
) -> dict:
    """
    Validate dataset directories containing TIFF stacks.

    Returns a JSON-serializable dict suitable for both CLI and FastAPI responses.
    ``consumer`` is the step that will read the data: it sets the accepted types and
    whether reduced-resolution preview pages are allowed.
    """
    if not paths:
        return {
            "valid": False,
            "reasons": ["No dataset paths provided."],
            "datasets": [],
        }

    results: list[dict] = []
    global_reasons: list[str] = []

    worker_count = max_workers
    if worker_count is None:
        cpu = os.cpu_count() or 1
        worker_count = max(4, min(16, cpu * 2))

    with ThreadPoolExecutor(max_workers=worker_count) as executor:
        tiff_files_by_index: list[list[Path] | None] = []
        expected_shape_by_index: list[tuple[int, int] | None] = []
        tiff_infos_by_index: list[list[TiffPreprocessInfo | None] | None] = []

        def append_tracking(
            tiff_files: list[Path] | None,
            expected_shape: tuple[int, int] | None,
            infos: list[TiffPreprocessInfo | None] | None,
        ) -> None:
            tiff_files_by_index.append(tiff_files)
            expected_shape_by_index.append(expected_shape)
            tiff_infos_by_index.append(infos)

        for path_text in paths:
            dataset: dict = {
                "path": path_text,
                "resolvedPath": None,
                "valid": True,
                "reasons": [],
                "tifCount": None,
                "shape2d": None,
                "dtype": None,
                "firstPixelValue": None,
                "preprocessCapabilities": summarize_preprocess_infos([]).to_dict(),
            }

            try:
                resolved = require_path(path_text, allowed_roots, "dir", "Path")
            except PathRejected as exc:
                dataset["valid"] = False
                dataset["reasons"].append(str(exc.detail))
                results.append(dataset)
                append_tracking(None, None, None)
                continue
            dataset["resolvedPath"] = str(resolved)

            try:
                tiff_files = list_top_level_tiffs(resolved, allowed_roots=allowed_roots)
            except PermissionError:
                dataset["valid"] = False
                dataset["reasons"].append("Permission denied while scanning directory.")
                results.append(dataset)
                append_tracking(None, None, None)
                continue
            except OSError as exc:
                dataset["valid"] = False
                dataset["reasons"].append(f"Failed to scan directory: {exc}.")
                results.append(dataset)
                append_tracking(None, None, None)
                continue

            dataset["tifCount"] = len(tiff_files)
            if not tiff_files:
                dataset["valid"] = False
                dataset["reasons"].append("Directory contains no .tif/.tiff files (top-level).")
                results.append(dataset)
                append_tracking(tiff_files, None, [])
                continue

            try:
                first_info = inspect_tiff_preprocess_info(tiff_files[0])
                expected_shape = first_info.shape2d
            except Exception as exc:
                dataset["valid"] = False
                dataset["reasons"].append(f"Failed to read TIFF metadata for {tiff_files[0].name!r}: {exc}")
                results.append(dataset)
                append_tracking(tiff_files, None, [None] * len(tiff_files))
                continue

            infos: list[TiffPreprocessInfo | None] = [None] * len(tiff_files)
            infos[0] = first_info
            dataset["shape2d"] = [expected_shape[0], expected_shape[1]]
            dataset["dtype"] = first_info.dtype
            unreadable = dtype_reason(resolved.name, first_info.dtype, consumer) or layout_reason(
                tiff_files[0].name, first_info, consumer
            )
            if unreadable:
                dataset["valid"] = False
                dataset["reasons"].append(unreadable)
                results.append(dataset)
                append_tracking(tiff_files, None, infos)
                continue
            try:
                dataset["firstPixelValue"] = _read_first_pixel_value(tiff_files[0])
            except Exception:
                # This is only a convenience hint for preprocessing defaults. A
                # failed sample read must not invalidate otherwise readable data.
                dataset["firstPixelValue"] = None
            results.append(dataset)
            append_tracking(tiff_files, expected_shape, infos)

        futures: dict[Future[TiffPreprocessInfo], tuple[int, int, Path]] = {}
        futures_by_dataset: dict[int, list[Future[TiffPreprocessInfo]]] = {}
        stopped: set[int] = set()

        for idx, tiff_files in enumerate(tiff_files_by_index):
            expected_shape = expected_shape_by_index[idx]
            if expected_shape is None or not tiff_files or len(tiff_files) <= 1:
                continue
            for file_index, path in enumerate(tiff_files[1:], start=1):
                future = executor.submit(inspect_tiff_preprocess_info, path)
                futures[future] = (idx, file_index, path)
                futures_by_dataset.setdefault(idx, []).append(future)

        for future in as_completed(futures):
            idx, file_index, path = futures[future]
            if idx in stopped:
                future.cancel()
                continue

            dataset = results[idx]
            expected_shape = expected_shape_by_index[idx]
            if expected_shape is None:
                continue

            try:
                info = future.result()
                shape = info.shape2d
                infos = tiff_infos_by_index[idx]
                if infos is not None:
                    infos[file_index] = info
            except Exception as exc:
                dataset["valid"] = False
                dataset["reasons"].append(f"Failed to read TIFF metadata for {path.name!r}: {exc}")
            else:
                if round_down_shapes:
                    height_ok = abs(shape[0] - expected_shape[0]) <= 1
                    width_ok = abs(shape[1] - expected_shape[1]) <= 1
                    match = height_ok and width_ok
                else:
                    match = shape == expected_shape

                unsuitable = layout_reason(path.name, info, consumer)
                if unsuitable:
                    dataset["valid"] = False
                    dataset["reasons"].append(unsuitable)
                    stopped.add(idx)
                elif info.dtype != dataset["dtype"]:
                    dataset["valid"] = False
                    dataset["reasons"].append(
                        f"Inconsistent TIFF dtype: expected {dataset['dtype']}, got {info.dtype} for {path.name!r}."
                    )
                    stopped.add(idx)
                elif not match:
                    dataset["valid"] = False
                    dataset["reasons"].append(
                        (
                            f"Inconsistent TIFF shape: expected {expected_shape}, got {shape} for {path.name!r}."
                            if not round_down_shapes
                            else f"Inconsistent TIFF shape: expected {expected_shape} (+/-1px), got {shape} for {path.name!r}."
                        )
                    )
                    stopped.add(idx)

            if len(dataset["reasons"]) >= max_errors_per_dataset:
                dataset["valid"] = False
                dataset["reasons"].append("Too many errors; stopping early.")
                stopped.add(idx)

            if idx in stopped:
                for pending in futures_by_dataset.get(idx, []):
                    if pending is not future:
                        pending.cancel()

        for idx, infos in enumerate(tiff_infos_by_index):
            if infos is not None:
                capabilities = summarize_preprocess_infos(infos)
                results[idx]["preprocessCapabilities"] = capabilities.to_dict()
                tiff_files = tiff_files_by_index[idx]
                complete_infos = [info for info in infos if info is not None]
                if tiff_files is not None and len(complete_infos) == len(tiff_files):
                    remember_stack_preprocess_capabilities(tiff_files, complete_infos, capabilities)

    dataset_xyz: list[tuple[int, int, int] | None] = []
    for dataset in results:
        count = dataset.get("tifCount")
        shape2d = dataset.get("shape2d")
        if count is None or shape2d is None:
            dataset_xyz.append(None)
            continue
        dataset_xyz.append((int(shape2d[1]), int(shape2d[0]), int(count)))

    expected_xyz: tuple[int, int, int] | None = dataset_xyz[0] if dataset_xyz else None
    xyz_match = True

    if len(results) >= 2:
        if any(value is None for value in dataset_xyz):
            global_reasons.append(
                "Cannot compare XYZ shapes because one or more datasets could not be counted or had unknown 2D shape."
            )
        else:
            expected_x, expected_y, expected_z = expected_xyz  # type: ignore[misc]
            for current in dataset_xyz:  # type: ignore[assignment]
                x, y, z = current
                if z != expected_z:
                    xyz_match = False
                    break
                if round_down_shapes:
                    if abs(x - expected_x) > 1 or abs(y - expected_y) > 1:
                        xyz_match = False
                        break
                else:
                    if x != expected_x or y != expected_y:
                        xyz_match = False
                        break

            if not xyz_match:
                per_path = ", ".join(
                    f"{dataset['path']}: [{xyz[0]}, {xyz[1]}, {xyz[2]}]"
                    for dataset, xyz in zip(results, dataset_xyz, strict=True)
                )
                tolerance = " (+/-1px on X/Y)" if round_down_shapes else ""
                global_reasons.append(
                    f"XYZ shape mismatch across datasets (expected [{expected_x}, {expected_y}, {expected_z}]{tolerance}): {per_path}."
                )

    dtypes = {dataset["dtype"] for dataset in results if dataset.get("dtype") is not None}
    if len(dtypes) > 1:
        per_path = ", ".join(f"{dataset['path']}: {dataset['dtype']}" for dataset in results if dataset.get("dtype"))
        global_reasons.append(f"TIFF dtype mismatch across datasets; all must share one dtype: {per_path}.")

    expected_count: int | None = expected_xyz[2] if expected_xyz is not None else None

    overall_valid = all(d["valid"] for d in results) and xyz_match and not global_reasons
    return {
        "valid": overall_valid,
        "reasons": global_reasons,
        "tifCountExpected": expected_count,
        "xyzShapeExpected": [expected_xyz[0], expected_xyz[1], expected_xyz[2]] if expected_xyz is not None else None,
        "datasets": results,
    }


def _parse_paths_from_argv(values: Iterable[str]) -> list[str]:
    paths: list[str] = []
    for value in values:
        text = value.strip()
        if not text:
            continue
        paths.append(text)
    return paths


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="fastfib-validate-datasets",
        description="Validate dataset directories containing TIFF files.",
    )
    parser.add_argument(
        "paths",
        nargs="+",
        help="Dataset directory paths (absolute paths recommended).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Thread count for reading TIFF metadata (default: auto).",
    )
    parser.add_argument(
        "--pretty",
        action="store_true",
        help="Pretty-print JSON output.",
    )
    parser.add_argument(
        "--use-fs-roots",
        action="store_true",
        help="Restrict paths to FASTFIB_FS_ROOTS (same rule as the web API).",
    )
    parser.add_argument(
        "--round-down-shapes",
        action="store_true",
        help="Allow TIFF shapes to differ by up to 1 pixel in each direction.",
    )
    parser.add_argument(
        "--consumer",
        choices=sorted(CONSUMER_DTYPES),
        default="preprocess",
        help="Step that will read the data; sets the accepted types and page rule (default: preprocess).",
    )
    args = parser.parse_args(argv)

    roots: Sequence[Path] | None = None
    if args.use_fs_roots:
        roots = configured_fs_roots().roots

    result = validate_datasets(
        _parse_paths_from_argv(args.paths),
        allowed_roots=roots,
        max_workers=args.workers,
        round_down_shapes=args.round_down_shapes,
        consumer=args.consumer,
    )

    indent = 2 if args.pretty else None
    print(json.dumps(result, indent=indent, sort_keys=False))
    raise SystemExit(0 if result["valid"] else 2)
