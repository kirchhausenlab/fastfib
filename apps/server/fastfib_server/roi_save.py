from __future__ import annotations

import json
import math
import os
import re
import shutil
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import numpy as np
from scipy import ndimage
import tifffile

from fastfib_server.intensity import (
    DEFAULT_QUANTILES,
    Mapping,
    Window,
    compute_window,
    default_output_bits,
    finish,
    integer_tables,
    needs_window,
    plan_mapping,
    saturating_input,
    table_index,
    to_output_units,
)
from fastfib.outputs import OutputNotReplaceable, claim_output, remove_for_replacement, replace_problem
from fastfib_server.records import RECORDS_DIR
from fastfib_server.fs_roots import outputs_overlap_problem
from fastfib_server.masking import MaskCval, check_mask_cval, format_mask_cval
from fastfib_server.tiff_inspection import FIBICS_XML_TAG, inspect_stack_preprocess_capabilities
from fastfib_server.validate_datasets import SUPPORTED_DTYPES, list_top_level_tiffs


@dataclass(frozen=True)
class RoiBounds:
    x0: int
    x1: int
    y0: int
    y1: int
    z0: int
    z1: int


@dataclass(frozen=True)
class DatasetSavePlan:
    source_dir: Path
    output_dir: Path
    # Planned at; the folder itself is made (replacing an existing one under overwrite) by
    # ``save_roi_fast`` once every check and window measurement has passed.
    output_dir_created_at_ms: int
    save_to: str
    tiff_paths: list[Path]
    first_shape2d: tuple[int, int]
    canonical_shape2d: tuple[int, int] | None
    source_compression: int | None
    source_predictor: int | None
    source_is_uncompressed: bool
    source_page_count: int
    source_has_extra_metadata: bool
    copy_metadata_risky: bool
    first_dtype: np.dtype
    write_options: dict[str, Any]


def is_safe_save_to_name(name: str) -> bool:
    """A folder name for an output in a save folder; ``fastfib`` is the folder of the outputs' records."""
    text = name.strip()
    if not text:
        return False
    if text in {".", "..", RECORDS_DIR}:
        return False
    if any(sep in text for sep in ("/", "\\", "\x00")):
        return False
    return True


def _resolution_from_page(page: tifffile.TiffPage) -> tuple[tuple[Any, Any] | None, Any | None]:
    tags = page.tags
    x = tags.get("XResolution")
    y = tags.get("YResolution")
    unit = tags.get("ResolutionUnit")
    if x is None or y is None:
        return None, unit.value if unit is not None else None
    return (x.value, y.value), unit.value if unit is not None else None


def _build_risky_extratags(page: tifffile.TiffPage) -> list[tuple[int, Any, int, Any, bool]]:
    excluded = {
        254,  # NewSubfileType
        256,  # ImageWidth
        257,  # ImageLength
        258,  # BitsPerSample
        259,  # Compression
        262,  # PhotometricInterpretation
        266,  # FillOrder
        273,  # StripOffsets
        274,  # Orientation
        277,  # SamplesPerPixel
        278,  # RowsPerStrip
        279,  # StripByteCounts
        282,  # XResolution (handled separately)
        283,  # YResolution (handled separately)
        284,  # PlanarConfiguration
        296,  # ResolutionUnit (handled separately)
        305,  # Software (let tifffile write its own)
        306,  # DateTime (let tifffile write its own)
        320,  # ColorMap
        322,  # TileWidth
        323,  # TileLength
        324,  # TileOffsets
        325,  # TileByteCounts
        338,  # ExtraSamples
        339,  # SampleFormat
        513,  # JPEGInterchangeFormat
        514,  # JPEGInterchangeFormatLength
    }

    extratags: list[tuple[int, Any, int, Any, bool]] = []
    for tag in page.tags.values():
        code = int(tag.code)
        if code in excluded:
            continue
        try:
            extratags.append((code, tag.dtype, int(tag.count), tag.value, False))
        except Exception:
            continue
    return extratags


def _predictor_from_page(page: tifffile.TiffPage) -> int | None:
    tag = page.tags.get("Predictor")
    if tag is None:
        return None
    try:
        value = int(tag.value)
    except (TypeError, ValueError):
        return None
    if value in {1, 2, 3}:
        return value
    return None


def _has_non_default_metadata(page: tifffile.TiffPage) -> bool:
    """Whether ``page`` carries resolution or extra tags beyond tifffile's own default writer output."""
    resolution, unit = _resolution_from_page(page)
    if resolution not in (None, ((1, 1), (1, 1))) or unit not in (None, 1):
        return True
    for code, _dtype, _count, value, _writeonce in _build_risky_extratags(page):
        if code == 270 and isinstance(value, str) and value.startswith('{"shape":'):
            continue
        return True
    return False


def _compression_from_page(page: tifffile.TiffPage) -> tuple[int | None, int | None]:
    """The source page's Compression and Predictor tag values (None when absent or unreadable), for roi.txt."""
    tag = page.tags.get("Compression")
    predictor = _predictor_from_page(page)
    if tag is None:
        return None, predictor
    try:
        return int(tag.value), predictor
    except (TypeError, ValueError):
        return None, predictor


def _preflight_tiff_decode(path: Path, *, expected_dtype: np.dtype, roi: RoiBounds) -> None:
    try:
        array = _read_tiff_crop(
            path,
            roi_y=slice(int(roi.y0), int(roi.y1)),
            roi_x=slice(int(roi.x0), int(roi.x1)),
        )
    except Exception as exc:
        raise ValueError(f"Unable to decode TIFF pixels for preprocessing: {path}: {exc}") from exc

    if array.dtype != expected_dtype:
        raise ValueError(
            f"Unexpected dtype {array.dtype} (expected {expected_dtype}) while decoding preprocessing input {path}."
        )
    if roi.x0 < 0 or roi.y0 < 0 or roi.x1 <= roi.x0 or roi.y1 <= roi.y0:
        raise ValueError(f"Invalid ROI bounds: x={roi.x0}..{roi.x1}, y={roi.y0}..{roi.y1}")
    expected_crop_shape = (int(roi.y1 - roi.y0), int(roi.x1 - roi.x0))
    if array.shape != expected_crop_shape:
        raise ValueError(f"Unexpected ROI decode shape {array.shape} (expected {expected_crop_shape}) for {path}")


def _validate_interpolation_scale(value: float, name: str) -> float:
    scale = float(value)
    if not math.isfinite(scale) or scale <= 0 or scale > 10:
        raise ValueError(f"{name} must be greater than 0 and at most 10.0.")
    return scale


def _scaled_dim(size: int, scale: float) -> int:
    return max(1, int(math.floor((float(size) * float(scale)) + 0.5)))


def build_save_plans(
    datasets: Iterable[tuple[Path, str]],
    *,
    save_dir: Path,
    roi: RoiBounds,
    invert_lut: bool,
    overwrite: bool,
    round_down_shapes: bool,
    copy_metadata_risky: bool,
    mask_cval: MaskCval = None,
    allowed_roots: Sequence[Path] | None = None,
) -> list[DatasetSavePlan]:
    datasets = list(datasets)
    problem = outputs_overlap_problem(
        [(save_dir / save_to).resolve() for _, save_to in datasets],
        [source_dir.resolve() for source_dir, _ in datasets],
    )
    if problem:
        raise ValueError(problem)
    plans: list[DatasetSavePlan] = []
    output_dirs: set[Path] = set()
    for source_dir, save_to in datasets:
        tiffs = list_top_level_tiffs(source_dir, allowed_roots=allowed_roots)
        if not tiffs:
            raise ValueError(f"Dataset directory contains no .tif/.tiff files: {source_dir}")

        with tifffile.TiffFile(tiffs[0]) as tif:
            page = tif.pages[0]
            source_page_count = len(tif.pages)
            shape = tuple(int(x) for x in page.shape)
            if len(shape) == 3:
                first_shape2d = (shape[-2], shape[-1])
            else:
                first_shape2d = (shape[0], shape[1])
            first_dtype = np.dtype(page.dtype)
            source_compression, source_predictor = _compression_from_page(page)
            source_is_uncompressed = source_compression is not None and source_compression == int(
                tifffile.COMPRESSION.NONE
            )

            # Keep default tifffile writer settings to match reference save behavior.
            source_has_extra_metadata = _has_non_default_metadata(page)
            write_options: dict[str, Any] = {}
            if copy_metadata_risky:
                resolution, unit = _resolution_from_page(page)
                if resolution is not None:
                    write_options["resolution"] = resolution
                if unit is not None:
                    write_options["resolutionunit"] = unit
                write_options["extratags"] = _build_risky_extratags(page)
        if str(first_dtype) not in SUPPORTED_DTYPES:
            raise ValueError(
                f"{source_dir} is {first_dtype}, which FastFIB does not support "
                f"(supported: {', '.join(SUPPORTED_DTYPES)})."
            )
        check_mask_cval(mask_cval, first_dtype)
        if roi.z0 < 0 or roi.z1 <= roi.z0:
            raise ValueError(f"Invalid z range: {roi.z0}..{roi.z1}")
        if roi.z1 > len(tiffs):
            raise ValueError(f"Requested z1={roi.z1} exceeds dataset depth={len(tiffs)} for {source_dir}")

        z_slice = tiffs[roi.z0 : roi.z1]
        output_dir = save_dir / save_to
        if output_dir in output_dirs:
            raise ValueError(f"Duplicate ROI save output directory: {output_dir}")
        output_dirs.add(output_dir)

        canonical_shape2d: tuple[int, int] | None = None
        if round_down_shapes:
            # The smallest plane of the whole stack, as the bounding-box analysis uses: the planes
            # may differ by a pixel, and the ROI must fit inside every one of them.
            infos, _ = inspect_stack_preprocess_capabilities(tiffs)
            canonical_shape2d = (
                min(int(info.shape2d[0]) for info in infos),
                min(int(info.shape2d[1]) for info in infos),
            )

        _preflight_tiff_decode(z_slice[0], expected_dtype=first_dtype, roi=roi)

        plans.append(
            DatasetSavePlan(
                source_dir=source_dir,
                output_dir=output_dir,
                output_dir_created_at_ms=int(time.time() * 1000),
                save_to=save_to,
                tiff_paths=z_slice,
                first_shape2d=first_shape2d,
                canonical_shape2d=canonical_shape2d,
                source_compression=source_compression,
                source_predictor=source_predictor,
                source_is_uncompressed=source_is_uncompressed,
                source_page_count=source_page_count,
                source_has_extra_metadata=source_has_extra_metadata,
                copy_metadata_risky=bool(copy_metadata_risky),
                first_dtype=first_dtype,
                write_options=write_options,
            )
        )

    for plan in plans:
        if plan.output_dir.exists() and not overwrite:
            raise FileExistsError(str(plan.output_dir))
    return plans


def write_roi_metadata_txt(
    plan: DatasetSavePlan,
    record_dir: Path,
    *,
    roi: RoiBounds,
    invert_lut: bool,
    copy_metadata_risky: bool,
    mask_cval: MaskCval,
    added_padding: int,
    conversion: dict | None = None,
    interpolate_x: float = 1.0,
    interpolate_y: float = 1.0,
    workers_used: int | None = None,
    elapsed_ms: int | None = None,
) -> None:
    payload = {
        "source_dir": str(plan.source_dir),
        "output_dir": str(plan.output_dir),
        "output_dir_created_at_ms": int(plan.output_dir_created_at_ms),
        "save_to": plan.save_to,
        "roi": {"x0": roi.x0, "x1": roi.x1, "y0": roi.y0, "y1": roi.y1, "z0": roi.z0, "z1": roi.z1},
        "mask_cval": format_mask_cval(mask_cval),
        "added_padding": int(added_padding),
        "input_dtype": str(plan.first_dtype),
        "conversion": conversion,
        "interpolate_x": float(interpolate_x),
        "interpolate_y": float(interpolate_y),
        "invert_lut": bool(invert_lut),
        "copy_metadata_risky": bool(copy_metadata_risky),
        "source_compression": plan.source_compression,
        "source_predictor": plan.source_predictor,
        "workers_used": workers_used,
        "elapsed_ms": elapsed_ms,
        "canonical_shape2d": list(plan.canonical_shape2d) if plan.canonical_shape2d is not None else None,
        "created_at_ms": int(time.time() * 1000),
    }
    # In the output's record folder (fastfib_server.records), so that the output holds only its slices.
    (record_dir / "roi.txt").write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n", encoding="utf-8")


@dataclass(frozen=True)
class _PreparedDataset:
    plan: DatasetSavePlan
    roi_y: slice
    roi_x: slice
    crop_h: int
    crop_w: int
    padding: int
    interp_h: int
    interp_w: int
    out_h: int
    out_w: int
    write_kwargs: dict[str, Any]
    expected_dtype: np.dtype
    mapping: Mapping
    # Integer input: output value, and unrounded float32 value (NaN at the cval), per input value.
    final_table: np.ndarray | None
    float_table: np.ndarray | None
    # Exact maps: the input value moved from the mask value down one level (saturated pixels).
    saturating_value: int | None
    needs_interpolation: bool
    # The output is the input file, unchanged (same values, the cval is already the mask value): the
    # file is copied as it is, without decoding.
    can_copy: bool


def _prepare_datasets(
    plans: list[DatasetSavePlan],
    *,
    roi: RoiBounds,
    invert_lut: bool,
    mask_cval: MaskCval,
    added_padding: int,
    output_bits: int | None = None,
    windows: dict[int, Window] | None = None,
    interpolate_x: float = 1.0,
    interpolate_y: float = 1.0,
) -> list[_PreparedDataset]:
    padding = max(0, int(added_padding))
    scale_x = _validate_interpolation_scale(interpolate_x, "interpolate_x")
    scale_y = _validate_interpolation_scale(interpolate_y, "interpolate_y")
    crop_h = int(roi.y1 - roi.y0)
    crop_w = int(roi.x1 - roi.x0)
    roi_y = slice(int(roi.y0), int(roi.y1))
    roi_x = slice(int(roi.x0), int(roi.x1))

    prepared: list[_PreparedDataset] = []
    for index, plan in enumerate(plans):
        canonical = plan.canonical_shape2d
        effective_shape = canonical if canonical is not None else plan.first_shape2d
        eff_h, eff_w = int(effective_shape[0]), int(effective_shape[1])

        if roi.x0 < 0 or roi.y0 < 0 or roi.x1 > eff_w or roi.y1 > eff_h:
            raise ValueError(
                f"ROI {roi.x0}:{roi.x1},{roi.y0}:{roi.y1} exceeds canonical shape {eff_w}x{eff_h} for {plan.source_dir}"
            )

        expected_dtype = np.dtype(plan.first_dtype)
        bits = output_bits if output_bits is not None else default_output_bits(expected_dtype)
        mapping = plan_mapping(
            expected_dtype,
            bits,
            invert=invert_lut,
            window=(windows or {}).get(index),
        )
        final_table = float_table = None
        if np.issubdtype(expected_dtype, np.integer):
            final_table, float_table = integer_tables(mapping, mask_cval)

        interp_h = _scaled_dim(crop_h, scale_y)
        interp_w = _scaled_dim(crop_w, scale_x)
        out_h = interp_h + 2 * padding
        out_w = interp_w + 2 * padding
        needs_interpolation = interp_h != crop_h or interp_w != crop_w
        is_full_roi_no_pad = (
            roi.x0 == 0
            and roi.y0 == 0
            and roi.x1 == eff_w
            and roi.y1 == eff_h
            and padding == 0
            and not needs_interpolation
        )
        prepared.append(
            _PreparedDataset(
                plan=plan,
                roi_y=roi_y,
                roi_x=roi_x,
                crop_h=crop_h,
                crop_w=crop_w,
                padding=padding,
                interp_h=interp_h,
                interp_w=interp_w,
                out_h=out_h,
                out_w=out_w,
                write_kwargs=_output_write_options(plan.write_options, mapping),
                expected_dtype=expected_dtype,
                mapping=mapping,
                final_table=final_table,
                float_table=float_table,
                saturating_value=saturating_input(mapping, mask_cval),
                needs_interpolation=needs_interpolation,
                can_copy=(
                    mapping.is_identity
                    and mask_cval is not None
                    and not math.isnan(mask_cval)
                    and int(mask_cval) == mapping.mask_value
                    and is_full_roi_no_pad
                    and plan.source_is_uncompressed
                    and plan.source_page_count == 1
                    and (plan.copy_metadata_risky or not plan.source_has_extra_metadata)
                    and canonical is None
                ),
            )
        )
    return prepared


def _output_write_options(options: dict[str, Any], mapping: Mapping) -> dict[str, Any]:
    """Copied tags that describe the values (Fibics mask value, sample range) follow the conversion."""
    extratags = options.get("extratags")
    if not extratags:
        return dict(options)
    updated = []
    for code, dtype, count, value, writeonce in extratags:
        # MinSampleValue, MaxSampleValue, SMinSampleValue, SMaxSampleValue
        if code in (280, 281, 340, 341) and not mapping.is_identity:
            continue
        if code == FIBICS_XML_TAG and isinstance(value, str):
            value = re.sub(
                r"(<TransparentPixelValue>)[^<]*(</TransparentPixelValue>)",
                rf"\g<1>{mapping.mask_value}\g<2>",
                value,
            )
            count = len(value.encode("utf-8")) + 1
        updated.append((code, dtype, count, value, writeonce))
    return {**options, "extratags": updated}


def _convert_crop(crop: np.ndarray, ds: _PreparedDataset, cval: MaskCval) -> np.ndarray:
    """One slice's ROI in output values (resized when asked), masked pixels at the mask value."""
    if crop.ndim != 2:
        raise ValueError(f"Expected 2D TIFF crop, got shape={crop.shape}")
    if crop.dtype != ds.expected_dtype:
        raise ValueError(f"Unexpected dtype {crop.dtype} (expected {ds.expected_dtype}) for ROI save input.")
    if crop.shape != (ds.crop_h, ds.crop_w):
        raise ValueError(f"Unexpected ROI crop shape {crop.shape} (expected {ds.crop_h}x{ds.crop_w}).")
    if ds.final_table is not None and not ds.needs_interpolation:
        # Integer input, no resize: one table lookup does the whole conversion.
        return ds.final_table[table_index(crop)]
    if ds.float_table is not None:
        values = ds.float_table[table_index(crop)]
    else:
        values = to_output_units(crop, ds.mapping, cval)
    if ds.needs_interpolation:
        # Masked pixels are NaN: the bilinear zoom reads the full 2×2 neighbourhood of every output
        # pixel, so any output pixel that touches a masked input comes out NaN and is masked.
        zoom = (float(ds.interp_h) / float(crop.shape[0]), float(ds.interp_w) / float(crop.shape[1]))
        values = ndimage.zoom(values, zoom, order=1, mode="nearest", prefilter=False, output=np.float32)
    return finish(values, ds.mapping)


def _pad(image: np.ndarray, ds: _PreparedDataset) -> np.ndarray:
    if ds.padding <= 0:
        return image
    out = np.full((ds.out_h, ds.out_w), ds.mapping.mask_value, dtype=ds.mapping.output_dtype)
    out[ds.padding : ds.padding + ds.interp_h, ds.padding : ds.padding + ds.interp_w] = image
    return out


def _reference_worker_count(num_indices: int) -> int:
    cpu = os.cpu_count() or 1
    ref_workers = max(1, min(32, cpu // 2))
    return max(1, min(ref_workers, max(1, int(num_indices))))


def _read_tiff_crop(path: Path, *, roi_y: slice, roi_x: slice) -> np.ndarray:
    y0 = int(roi_y.start or 0)
    y1 = int(roi_y.stop or 0)
    x0 = int(roi_x.start or 0)
    x1 = int(roi_x.stop or 0)
    with tifffile.TiffFile(path) as tif:
        if not tif.pages:
            raise ValueError(f"TIFF contains no image pages: {path}")
        page = tif.pages[0]
        shape = tuple(int(value) for value in page.shape)
        if len(shape) != 2:
            raise ValueError(f"Expected 2D TIFF, got shape={shape} for {path}")
        if y0 < 0 or x0 < 0 or y1 <= y0 or x1 <= x0 or shape[0] < y1 or shape[1] < x1:
            raise ValueError(f"ROI {x0}:{x1},{y0}:{y1} exceeds image shape {shape}")

    array = tifffile.imread(
        path,
        key=0,
        selection=(slice(y0, y1), slice(x0, x1)),
        maxworkers=1,
        ioworkers=1,
    )
    result = np.asarray(array)
    if result.ndim != 2:
        raise ValueError(f"Expected 2D TIFF crop, got shape={result.shape} for {path}")
    return result


def _prepared_worker_memory_bytes(prepared: list[_PreparedDataset]) -> int:
    if prepared and all(ds.can_copy for ds in prepared):
        return 16 * 1024 * 1024

    total = 32 * 1024 * 1024  # Decoder, encoder, and Python overhead.
    for ds in prepared:
        crop_pixels = ds.crop_h * ds.crop_w
        out_itemsize = int(ds.mapping.output_dtype.itemsize)
        total += crop_pixels * int(ds.expected_dtype.itemsize)
        if ds.final_table is None:
            # Float input: float64 arithmetic, then float32 values.
            total += crop_pixels * 12
        elif ds.needs_interpolation:
            total += crop_pixels * 4
        if ds.needs_interpolation or ds.final_table is None:
            # The resized float32 copy and its NaN mask.
            total += ds.interp_h * ds.interp_w * 5
        total += ds.interp_h * ds.interp_w * out_itemsize
        if ds.padding > 0:
            total += ds.out_h * ds.out_w * out_itemsize
    return max(total, 1)


# Memory the slice workers may use together.
ROI_MEMORY_BUDGET_BYTES = 2048 * 1024 * 1024


def _roi_worker_count(
    prepared: list[_PreparedDataset],
    num_indices: int,
    *,
    max_workers: int | None = None,
) -> int:
    cpu_limit = _reference_worker_count(num_indices)
    memory_limit = max(1, ROI_MEMORY_BUDGET_BYTES // _prepared_worker_memory_bytes(prepared))
    worker_count = min(cpu_limit, memory_limit)
    if max_workers is not None and int(max_workers) > 0:
        worker_count = min(worker_count, int(max_workers))
    return max(1, int(worker_count))


@dataclass
class RoiSaveResult:
    workers: int
    # Per dataset: the conversion (types, formula, window) and the saturated pixels moved down one level.
    conversions: list[dict]


def _make_output_dirs(plans: list[DatasetSavePlan], *, overwrite: bool) -> None:
    """Create the output folders. An existing one is replaced only on ``overwrite`` and only when an
    earlier Save ROI wrote it (see ``fastfib.outputs``); every folder is checked before any is deleted."""
    for plan in plans:
        if plan.output_dir.exists() or plan.output_dir.is_symlink():
            if not overwrite:
                raise FileExistsError(str(plan.output_dir))
            problem = replace_problem(plan.output_dir, "roi")
            if problem:
                raise OutputNotReplaceable(problem)
    for plan in plans:
        remove_for_replacement(plan.output_dir, "roi")
        claim_output(plan.output_dir, "roi")


def save_roi_fast(
    plans: list[DatasetSavePlan],
    *,
    roi: RoiBounds,
    invert_lut: bool,
    mask_cval: MaskCval,
    added_padding: int,
    stop_event: threading.Event,
    overwrite: bool = False,
    output_bits: int | None = None,
    window_quantiles: tuple[float, float] = DEFAULT_QUANTILES,
    interpolate_x: float = 1.0,
    interpolate_y: float = 1.0,
    # on_progress(dataset_idx, delta, last_path)
    on_progress: Callable[[int, int, Path], None] | None = None,
    # on_stage(text): a step before the slices are written, such as measuring the window.
    on_stage: Callable[[str], None] | None = None,
    # on_before_replace(): invoked right before existing outputs are replaced (after checks and window).
    on_before_replace: Callable[[], None] | None = None,
    max_workers: int | None = None,
) -> RoiSaveResult:
    if not plans:
        return RoiSaveResult(workers=0, conversions=[])

    n_indices = len(plans[0].tiff_paths)
    for plan in plans[1:]:
        if len(plan.tiff_paths) != n_indices:
            raise ValueError("All ROI save plans must have the same number of z-slices.")

    # The intensity window is measured only for the conversions that stretch one.
    windows: dict[int, Window] = {}
    roi_y, roi_x = slice(int(roi.y0), int(roi.y1)), slice(int(roi.x0), int(roi.x1))
    for index, plan in enumerate(plans):
        dtype = np.dtype(plan.first_dtype)
        bits = output_bits if output_bits is not None else default_output_bits(dtype)
        if not needs_window(dtype, bits):
            continue
        if on_stage is not None:
            on_stage(f"Measuring the intensity window of {plan.source_dir.name}")
        windows[index] = compute_window(
            lambda i, paths=plan.tiff_paths: _read_tiff_crop(paths[i], roi_y=roi_y, roi_x=roi_x),
            len(plan.tiff_paths),
            dtype=dtype,
            cval=mask_cval,
            quantiles=window_quantiles,
            workers=_reference_worker_count(len(plan.tiff_paths)),
            stop=stop_event.is_set,
        )

    prepared = _prepare_datasets(
        plans,
        roi=roi,
        invert_lut=invert_lut,
        mask_cval=mask_cval,
        added_padding=added_padding,
        output_bits=output_bits,
        windows=windows,
        interpolate_x=interpolate_x,
        interpolate_y=interpolate_y,
    )
    if stop_event.is_set():
        return RoiSaveResult(workers=0, conversions=[ds.mapping.to_dict() for ds in prepared])
    # Only now are existing records and outputs replaced: a failed check or window above leaves them untouched.
    if on_before_replace is not None:
        on_before_replace()
    _make_output_dirs(plans, overwrite=overwrite)
    if n_indices <= 0:
        return RoiSaveResult(workers=0, conversions=[ds.mapping.to_dict() for ds in prepared])

    worker_count = _roi_worker_count(prepared, n_indices, max_workers=max_workers)

    error_lock = threading.Lock()
    first_error: Exception | None = None
    saturated = [0] * len(prepared)
    # Set by the first failed slice, to stop the others; ``stop_event`` stays the caller's.
    failed = threading.Event()

    def stopping() -> bool:
        return stop_event.is_set() or failed.is_set()

    def set_error(exc: Exception) -> None:
        nonlocal first_error
        with error_lock:
            if first_error is None:
                first_error = exc
                failed.set()

    def loop(index: int) -> None:
        if stopping():
            return
        for dataset_idx, ds in enumerate(prepared):
            if stopping():
                return
            src_path = ds.plan.tiff_paths[index]
            dst_path = ds.plan.output_dir / src_path.name
            can_copy_slice = ds.can_copy
            if can_copy_slice and index > 0:
                with tifffile.TiffFile(src_path) as tif:
                    page = tif.pages[0]
                    shape = tuple(int(x) for x in page.shape)
                    slice_shape2d = (shape[-2], shape[-1]) if len(shape) == 3 else (shape[0], shape[1])
                    slice_dtype = np.dtype(page.dtype)
                    if slice_shape2d != ds.plan.first_shape2d:
                        raise ValueError(
                            f"Unexpected TIFF shape {slice_shape2d} (expected {ds.plan.first_shape2d}) for {src_path}"
                        )
                    if slice_dtype != ds.expected_dtype:
                        raise ValueError(
                            f"Unexpected TIFF dtype {slice_dtype} (expected {ds.expected_dtype}) for {src_path}"
                        )
                    slice_comp, _ = _compression_from_page(page)
                    slice_has_extra = False if ds.plan.copy_metadata_risky else _has_non_default_metadata(page)
                    can_copy_slice = (
                        len(tif.pages) == 1
                        and slice_comp is not None
                        and slice_comp == int(tifffile.COMPRESSION.NONE)
                        and not slice_has_extra
                    )
            if can_copy_slice:
                # Always a copy, never a hard link: editing the saved file must not edit the source.
                # Its times are the source's; its permissions are those of a new file (the umask), not the source's.
                shutil.copyfile(src_path, dst_path)
                source_stat = os.stat(src_path)
                os.utime(dst_path, ns=(source_stat.st_atime_ns, source_stat.st_mtime_ns))
            else:
                crop = _read_tiff_crop(src_path, roi_y=ds.roi_y, roi_x=ds.roi_x)
                if ds.saturating_value is not None:
                    count = int(np.count_nonzero(crop == ds.saturating_value))
                    if count:
                        with error_lock:
                            saturated[dataset_idx] += count
                out = _pad(_convert_crop(crop, ds, mask_cval), ds)
                tifffile.imwrite(dst_path, out, **ds.write_kwargs)

            if on_progress is not None:
                on_progress(dataset_idx, 1, src_path)

    from concurrent.futures import ThreadPoolExecutor, as_completed

    with ThreadPoolExecutor(max_workers=worker_count) as ex:
        futures = [ex.submit(loop, index) for index in range(n_indices)]
        for fut in as_completed(futures):
            if stopping():
                continue
            try:
                fut.result()
            except Exception as exc:
                set_error(exc)

    if first_error is not None:
        raise first_error
    conversions = [
        {**ds.mapping.to_dict(), "saturated_pixels_moved_down": saturated[i]} for i, ds in enumerate(prepared)
    ]
    return RoiSaveResult(workers=worker_count, conversions=conversions)
