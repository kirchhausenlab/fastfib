from __future__ import annotations

import json
import asyncio
import os
import struct
import tempfile
import time
import urllib.parse
import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import tifffile
import zarr
from fastapi import HTTPException

from fastfib_server import jobs_api
from fastfib_server.neuroglancer.api import (
    ConversionRequestModel,
    DescriptionRequest,
    HashtagsRequest,
    OpenDatasetRequest,
    _run_conversion_job,
    open_endpoint,
    start_conversion_endpoint,
    update_description_endpoint,
    update_hashtags_endpoint,
    validate_endpoint,
)
from fastfib_server.neuroglancer import api as api_module, catalog, convert as convert_module
from fastfib_server.neuroglancer import manifest as manifest_module
from fastfib_server.neuroglancer.convert import (
    convert_dataset,
    estimate_conversion_work_units,
    merged_conversion_settings,
)
from fastfib_server.neuroglancer.covers import cover_level, regenerate_dataset_covers
from fastfib_server.neuroglancer.io import (
    normalize_u8,
    open_tiff_2d_memmap,
    write_png_gray,
    read_tiff_metadata,
    read_tiff_region,
)
from fastfib_server.neuroglancer.manifest import (
    default_conversion_settings,
    manifest_path,
    read_manifest,
    write_manifest,
    zarr_root,
)
from fastfib_server.neuroglancer.serve import resolve_served_file, serve_dataset_file
from fastfib_server.neuroglancer.shards import ShardWriter
from fastfib_server.neuroglancer.viewer import build_viewer_state
from fastfib_server.neuroglancer.validation import (
    BoxInput,
    ConversionInput,
    LayerInput,
    VoxelSizeNm,
    rebind_cached_validation,
    validate_conversion_input,
    validation_to_json,
)


def _write_stack(path: Path, arrays: list[np.ndarray]) -> None:
    path.mkdir(parents=True, exist_ok=True)
    for idx, array in enumerate(arrays):
        tifffile.imwrite(path / f"{idx:03d}.tif", array)


def _request(
    root: Path,
    *,
    layers: list[LayerInput],
    slug: str = "dataset",
    include_tiffs: bool = False,
    boxes: tuple[BoxInput, ...] = (),
) -> ConversionInput:
    return ConversionInput(
        include_tiffs=include_tiffs,
        boxes=boxes,
        dataset_name="Dataset",
        output_slug=slug,
        voxel_size_nm_xyz=VoxelSizeNm(x=5, y=5, z=1),
        layers=layers,
        chunk_shape_zyx=(1, 16, 16),
        shard_shape_zyx=(2, 32, 32),
        compressor="none",
        verify_samples=0,
    )


async def _response_body(response) -> bytes:
    if hasattr(response, "body"):
        return bytes(response.body)
    chunks = []
    async for chunk in response.body_iterator:
        chunks.append(chunk)
    return b"".join(chunks)


def _fake_request(method: str, headers: dict[str, str] | None = None):
    return SimpleNamespace(method=method, headers=headers or {}, base_url="http://127.0.0.1:8000/")


def _image_plane(z_index: int, height: int, width: int, dtype: np.dtype) -> np.ndarray:
    base = (
        z_index * 1009
        + np.arange(height, dtype=np.uint32)[:, None] * 17
        + np.arange(width, dtype=np.uint32)[None, :] * 3
    )
    dtype = np.dtype(dtype)
    if np.issubdtype(dtype, np.integer):
        info = np.iinfo(dtype)
        base = base % (int(info.max) + 1)
        return base.astype(dtype)
    return (base.astype(np.float32) / np.float32(13.0)).astype(dtype)


def _segmentation_plane(z_index: int, height: int, width: int) -> np.ndarray:
    arr = np.zeros((height, width), dtype=np.uint32)
    arr[::2, ::2] = z_index + 1
    arr[1::2, 1::2] = 100 + z_index
    arr[:, -1] = 999
    return arr


def _reference_downsample_image_plane(block: np.ndarray, dtype: np.dtype) -> np.ndarray:
    out_y = (block.shape[1] + 1) // 2
    out_x = (block.shape[2] + 1) // 2
    acc = np.zeros((out_y, out_x), dtype=np.float64)
    count = np.zeros((out_y, out_x), dtype=np.float64)
    for zoff in range(block.shape[0]):
        plane = block[zoff]
        for yoff in range(2):
            for xoff in range(2):
                part = plane[yoff::2, xoff::2]
                if part.size == 0:
                    continue
                acc[: part.shape[0], : part.shape[1]] += part
                count[: part.shape[0], : part.shape[1]] += 1
    out = acc / np.maximum(count, 1)
    if np.issubdtype(dtype, np.integer):
        info = np.iinfo(dtype)
        out = np.clip(np.rint(out), info.min, info.max)
    return out.astype(dtype, copy=False)


def _reference_downsample_image_block(block: np.ndarray, dtype: np.dtype) -> np.ndarray:
    planes = []
    for src_z0 in range(0, block.shape[0], 2):
        src_z1 = min(block.shape[0], src_z0 + 2)
        planes.append(_reference_downsample_image_plane(block[src_z0:src_z1], dtype))
    return np.stack(planes, axis=0)


def _reference_pyramid(stack: np.ndarray, *, kind: str) -> list[np.ndarray]:
    levels = [stack]
    current = stack
    while max(current.shape) > 64 and len(levels) < 12:
        dtype = current.dtype
        if kind == "segmentation":
            current = current[::2, ::2, ::2].astype(dtype, copy=False)
        else:
            current = _reference_downsample_image_block(current, dtype)
        levels.append(current)
    return levels


class NeuroglancerValidationTests(unittest.TestCase):
    def test_tiff_metadata_read_does_not_load_pixels(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            tiff_path = root / "plane.tif"
            tifffile.imwrite(tiff_path, np.zeros((8, 9), dtype=np.uint16))

            with patch("tifffile.TiffPage.asarray", side_effect=AssertionError("pixel data loaded")):
                shape, dtype = read_tiff_metadata(tiff_path)

        self.assertEqual(shape, (8, 9))
        self.assertEqual(dtype, np.dtype("uint16"))

    def test_compressed_tiff_region_falls_back_from_memmap(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "compressed.tif"
            array = np.arange(16 * 18, dtype=np.uint16).reshape(16, 18)
            tifffile.imwrite(path, array, compression="deflate")

            mapped = open_tiff_2d_memmap(path)
            region = read_tiff_region(path, slice(3, 11), slice(5, 14))

        self.assertIsNone(mapped)
        self.assertTrue(np.array_equal(region, array[3:11, 5:14]))

    def test_validation_accepts_matching_multiple_layers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            raw = root / "raw"
            seg = root / "seg"
            _write_stack(raw, [np.zeros((8, 8), dtype=np.uint8), np.ones((8, 8), dtype=np.uint8)])
            _write_stack(seg, [np.zeros((8, 8), dtype=np.uint32), np.ones((8, 8), dtype=np.uint32)])

            result = validate_conversion_input(
                _request(
                    root,
                    layers=[
                        LayerInput(name="raw", kind="image", source_dir=str(raw)),
                        LayerInput(name="segmentation", kind="segmentation", source_dir=str(seg)),
                    ],
                ),
                library_root=root / "ng",
                allowed_roots=[root],
            )

        self.assertTrue(result.valid)
        self.assertEqual(result.shape_zyx, (2, 8, 8))
        self.assertEqual([layer.dtype.name for layer in result.layers], ["uint8", "uint32"])

    def test_validation_rejects_a_layer_larger_than_the_first(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            raw = root / "raw"
            seg = root / "seg"
            _write_stack(raw, [np.zeros((8, 8), dtype=np.uint8)])
            _write_stack(seg, [np.zeros((9, 8), dtype=np.uint32)])

            result = validate_conversion_input(
                _request(
                    root,
                    layers=[
                        LayerInput(name="raw", kind="image", source_dir=str(raw)),
                        LayerInput(name="segmentation", kind="segmentation", source_dir=str(seg)),
                    ],
                ),
                library_root=root / "ng",
                allowed_roots=[root],
            )

        self.assertFalse(result.valid)
        self.assertTrue(any("outside the dataset's extent [8, 8, 1]" in reason for reason in result.reasons))

    def test_a_smaller_layer_fits_inside_the_first_at_its_offset(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            raw, crop = root / "raw", root / "crop"
            _write_stack(raw, [np.zeros((8, 10), dtype=np.uint8)] * 4)
            _write_stack(crop, [np.zeros((3, 4), dtype=np.uint8)] * 2)

            def validate(offset_xyz):
                return validate_conversion_input(
                    _request(
                        root,
                        layers=[
                            LayerInput(name="raw", kind="image", source_dir=str(raw)),
                            LayerInput(name="crop", kind="segmentation", source_dir=str(crop), offset_xyz=offset_xyz),
                        ],
                    ),
                    library_root=root / "ng",
                    allowed_roots=[root],
                )

            # Touching the far corner fits: x 6+4 = 10, y 5+3 = 8, z 2+2 = 4.
            fits = validate((6, 5, 2))
            too_far = validate((7, 5, 2))
            # A smaller layer without an offset sits at the origin.
            at_origin = validate((0, 0, 0))

        self.assertTrue(fits.valid, fits.reasons)
        self.assertEqual(fits.shape_zyx, (4, 8, 10))
        self.assertEqual([layer.offset_zyx for layer in fits.layers], [(0, 0, 0), (2, 5, 6)])
        payload = validation_to_json(fits)
        self.assertEqual(payload["xyzShape"], [10, 8, 4])
        self.assertEqual([layer["xyzOffset"] for layer in payload["layers"]], [[0, 0, 0], [6, 5, 2]])
        self.assertEqual([layer["xyzShape"] for layer in payload["layers"]], [[10, 8, 4], [4, 3, 2]])
        self.assertFalse(too_far.valid)
        self.assertIn("Layer 'crop': XYZ shape [4, 3, 2] at offset [7, 5, 2] ends at [11, 8, 4]", too_far.reasons[0])
        self.assertTrue(at_origin.valid, at_origin.reasons)

    def test_layer_offsets_are_checked_before_sources_are_opened(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            raw = root / "raw"
            _write_stack(raw, [np.zeros((8, 8), dtype=np.uint8)])
            cases = {
                "the first layer sets the dataset's extent and must have offset 0, 0, 0": [((1, 0, 0), (0, 0, 0))],
                "offset values must not be negative": [((0, 0, 0), (0, -1, 0))],
                "the offset must be three whole numbers": [((0, 0, 0), (0, 1.5, 0))],
            }
            results = {}
            with patch("fastfib_server.neuroglancer.validation.read_tiff_metadata") as read_metadata:
                for expected, [(first, second)] in cases.items():
                    results[expected] = validate_conversion_input(
                        _request(
                            root,
                            layers=[
                                LayerInput(name="raw", kind="image", source_dir=str(raw), offset_xyz=first),
                                LayerInput(name="crop", kind="image", source_dir=str(raw), offset_xyz=second),
                            ],
                        ),
                        library_root=root / "ng",
                        allowed_roots=[root],
                    )
            read_metadata.assert_not_called()

        for expected, result in results.items():
            self.assertFalse(result.valid)
            self.assertIn(expected, result.reasons[0])

    def test_cached_validation_checks_new_offsets_against_the_extent(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            raw, crop = root / "raw", root / "crop"
            _write_stack(raw, [np.zeros((8, 8), dtype=np.uint8)] * 2)
            _write_stack(crop, [np.zeros((4, 4), dtype=np.uint8)] * 2)

            def request(offset_xyz):
                return _request(
                    root,
                    layers=[
                        LayerInput(name="raw", kind="image", source_dir=str(raw)),
                        LayerInput(name="crop", kind="image", source_dir=str(crop), offset_xyz=offset_xyz),
                    ],
                )

            cached = validate_conversion_input(request((0, 0, 0)), library_root=root / "ng", allowed_roots=[root])
            with patch("fastfib_server.neuroglancer.validation.read_tiff_metadata") as read_metadata:
                moved = rebind_cached_validation(
                    request((4, 4, 0)), cached, library_root=root / "ng", allowed_roots=[root]
                )
                outside = rebind_cached_validation(
                    request((5, 0, 0)), cached, library_root=root / "ng", allowed_roots=[root]
                )
            read_metadata.assert_not_called()

        self.assertTrue(moved.valid, moved.reasons)
        self.assertEqual(moved.layers[1].offset_zyx, (0, 4, 4))
        self.assertFalse(outside.valid)
        self.assertIn("outside the dataset's extent", outside.reasons[0])

    def test_boxes_and_colors_are_checked_before_sources_are_opened(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            raw = root / "raw"
            _write_stack(raw, [np.zeros((8, 8), dtype=np.uint8)])
            box = BoxInput(name="crop", offset_xyz=(0, 0, 0), size_xyz=(2, 2, 1))
            cases = {
                "Box 'raw': the name is already used by a layer or another box": ([replace(box, name="raw")], None),
                "Box 'crop': the name is already used": ([box, box], None),
                "Box #1 has an unsafe name": ([replace(box, name="a/b")], None),
                "Box #1 cannot be named 'metadata'": ([replace(box, name="metadata")], None),
                "Box 'crop': offset values must not be negative": ([replace(box, offset_xyz=(0, -1, 0))], None),
                "Box 'crop': size values must be at least 1 voxel": ([replace(box, size_xyz=(2, 0, 1))], None),
                "Box 'crop': the offset and size must be three whole numbers": (
                    [replace(box, size_xyz=(2, 1.5, 1))],
                    None,
                ),
                "Layer 'labels': the color must be written #RRGGBB": ([], ("segmentation", "#12345")),
                "Layer 'labels': a color applies only to segmentation layers": ([], ("image", "#ffffff")),
            }
            results = {}
            with patch("fastfib_server.neuroglancer.validation.read_tiff_metadata") as read_metadata:
                for expected, (boxes, labels) in cases.items():
                    kind, color = labels or ("segmentation", None)
                    results[expected] = validate_conversion_input(
                        _request(
                            root,
                            layers=[
                                LayerInput(name="raw", kind="image", source_dir=str(raw)),
                                LayerInput(name="labels", kind=kind, source_dir=str(raw), color=color),
                            ],
                            boxes=tuple(boxes),
                        ),
                        library_root=root / "ng",
                        allowed_roots=[root],
                    )
            read_metadata.assert_not_called()

        for expected, result in results.items():
            self.assertFalse(result.valid, expected)
            self.assertIn(expected, result.reasons[0])

    def test_a_box_must_fit_inside_the_first_layer(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            raw, labels = root / "raw", root / "labels"
            _write_stack(raw, [np.zeros((8, 10), dtype=np.uint8)] * 4)
            _write_stack(labels, [np.zeros((3, 4), dtype=np.uint8)] * 2)

            def request(offset_xyz):
                return _request(
                    root,
                    layers=[
                        LayerInput(name="raw", kind="image", source_dir=str(raw)),
                        LayerInput(name="labels", kind="segmentation", source_dir=str(labels), color=" #F28C28 "),
                    ],
                    boxes=(BoxInput(name="crop", offset_xyz=offset_xyz, size_xyz=(4, 3, 2)),),
                )

            # Touching the far corner fits: x 6+4 = 10, y 5+3 = 8, z 2+2 = 4.
            fits = validate_conversion_input(request((6, 5, 2)), library_root=root / "ng", allowed_roots=[root])
            too_far = validate_conversion_input(request((7, 5, 2)), library_root=root / "ng", allowed_roots=[root])
            with patch("fastfib_server.neuroglancer.validation.read_tiff_metadata") as read_metadata:
                rebound_outside = rebind_cached_validation(
                    request((6, 6, 2)), fits, library_root=root / "ng", allowed_roots=[root]
                )
            read_metadata.assert_not_called()

        self.assertTrue(fits.valid, fits.reasons)
        self.assertEqual(
            [(box.name, box.offset_zyx, box.shape_zyx) for box in fits.boxes], [("crop", (2, 5, 6), (2, 3, 4))]
        )
        payload = validation_to_json(fits)
        self.assertEqual(payload["boxes"], [{"name": "crop", "xyzOffset": [6, 5, 2], "xyzShape": [4, 3, 2]}])
        # Colors are stored lowercase, and only on the layer that has one.
        self.assertEqual([layer["color"] for layer in payload["layers"]], [None, "#f28c28"])
        self.assertFalse(too_far.valid)
        self.assertIn("Box 'crop': XYZ size [4, 3, 2] at offset [7, 5, 2] ends at [11, 8, 4]", too_far.reasons[0])
        self.assertFalse(rebound_outside.valid)
        self.assertIn("Box 'crop'", rebound_outside.reasons[0])

    def test_validation_fails_fast_on_first_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            raw = root / "raw"
            _write_stack(raw, [np.zeros((8, 8), dtype=np.float64)])

            result = validate_conversion_input(
                _request(
                    root,
                    slug="../bad",
                    layers=[
                        LayerInput(name="bad/name", kind="image", source_dir=str(raw)),
                        LayerInput(name="bad/name", kind="image", source_dir=str(raw)),
                    ],
                ),
                library_root=root / "ng",
                allowed_roots=[root],
            )

        self.assertFalse(result.valid)
        self.assertEqual(len(result.reasons), 1)
        self.assertIn("Save name", result.reasons[0])

    def test_validation_stops_source_inspection_at_first_bad_tiff(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            raw = root / "raw"
            _write_stack(raw, [np.zeros((8, 8), dtype=np.uint8) for _ in range(20)])
            calls: list[str] = []

            def metadata(path: Path):
                calls.append(path.name)
                if path.name == "001.tif":
                    raise ValueError("broken")
                return (8, 8), np.dtype("uint8")

            with patch("fastfib_server.neuroglancer.validation.read_tiff_metadata", side_effect=metadata):
                result = validate_conversion_input(
                    _request(root, layers=[LayerInput(name="raw", kind="image", source_dir=str(raw))]),
                    library_root=root / "ng",
                    allowed_roots=[root],
                )

        self.assertFalse(result.valid)
        self.assertIn("001.tif", result.reasons[0])
        self.assertLessEqual(len(calls), 3)

    def test_cached_validation_rebinds_metadata_without_reopening_tiffs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            raw = root / "raw"
            _write_stack(raw, [np.zeros((8, 8), dtype=np.uint8) for _ in range(2)])
            request = _request(root, layers=[LayerInput(name="raw", kind="image", source_dir=str(raw))])
            validation = validate_conversion_input(request, library_root=root / "ng", allowed_roots=[root])
            updated = replace(
                request,
                dataset_name="Renamed",
                output_slug="renamed",
                voxel_size_nm_xyz=VoxelSizeNm(x=7, y=8, z=9),
                layers=[LayerInput(name="labels", kind="segmentation", source_dir=str(raw))],
                chunk_shape_zyx=(2, 8, 8),
            )

            with patch(
                "fastfib_server.neuroglancer.validation.read_tiff_metadata",
                side_effect=AssertionError("TIFF metadata was reopened"),
            ):
                rebound = rebind_cached_validation(
                    updated,
                    validation,
                    library_root=root / "other-ng",
                    allowed_roots=[root],
                )

        self.assertIsNotNone(rebound)
        assert rebound is not None
        self.assertTrue(rebound.valid)
        self.assertEqual(rebound.layers[0].name, "labels")
        self.assertEqual(rebound.layers[0].kind, "segmentation")
        self.assertEqual(rebound.output_dir.name, "renamed")

    def test_cached_validation_is_rejected_when_source_file_changes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            raw = root / "raw"
            _write_stack(raw, [np.zeros((8, 8), dtype=np.uint8)])
            request = _request(root, layers=[LayerInput(name="raw", kind="image", source_dir=str(raw))])
            validation = validate_conversion_input(request, library_root=root / "ng", allowed_roots=[root])
            path = raw / "000.tif"
            before = path.stat()
            tifffile.imwrite(path, np.ones((8, 8), dtype=np.uint8))
            os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns + 1_000_000))

            rebound = rebind_cached_validation(
                request,
                validation,
                library_root=root / "ng",
                allowed_roots=[root],
            )

        self.assertIsNone(rebound)


class NeuroglancerCatalogTests(unittest.TestCase):
    def test_default_library_is_the_lab_folder_where_it_exists(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lab = Path(tmp).resolve() / "lab"
            home = Path(tmp).resolve() / "home"
            lab.mkdir()
            home.mkdir()
            unset = {key: value for key, value in os.environ.items() if key != "FASTFIB_NEUROGLANCER_ROOT"}
            with (
                patch.dict(os.environ, unset, clear=True),
                patch.object(manifest_module, "LAB_LIBRARY_ROOT", lab),
                patch.object(Path, "home", return_value=home),
            ):
                self.assertEqual(api_module.get_library_root(), lab)
                # The setting, when present, decides.
                with patch.dict(os.environ, {"FASTFIB_NEUROGLANCER_ROOT": str(home)}):
                    self.assertEqual(api_module.get_library_root(), home)
                # A machine without the lab folder uses the user's own.
                lab.rmdir()
                self.assertEqual(api_module.get_library_root(), home / "FastFIB" / "neuroglancer")

    def test_catalog_lists_ready_datasets_and_reports_unreadable_ones(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            ready = root / "ready_ds"
            old = root / "old_ds"
            failed = root / "failed_ds"
            ignored = root / "ignored"
            ready.mkdir()
            old.mkdir()
            failed.mkdir()
            ignored.mkdir()
            base = {
                "schema_version": 2,
                "dataset_id": "ready_ds",
                "slug": "ready_ds",
                "display_name": "Ready",
                "created_at": "2026-05-26T00:00:00Z",
                "updated_at": "2026-05-26T00:00:00Z",
                "status": "ready",
                "voxel_size_nm_xyz": {"x": 1, "y": 1, "z": 1},
                "shape_xyz": {"x": 1, "y": 1, "z": 1},
                "layers": [],
                "conversion": default_conversion_settings(),
                "cover_images": [],
                "hashtags": ["#mitochondria"],
                "description": "Serial section from the **control** sample.",
            }
            write_manifest(manifest_path(ready), base)
            old_manifest = dict(
                base,
                dataset_id="old_ds",
                slug="old_ds",
                display_name="Old",
                updated_at="2026-05-25T00:00:00Z",
                hashtags=["#golgi"],
            )
            old_manifest.pop("description")
            write_manifest(manifest_path(old), old_manifest)
            failed_manifest = dict(
                base, dataset_id="failed_ds", slug="failed_ds", display_name="Failed", status="failed"
            )
            write_manifest(manifest_path(failed), failed_manifest)
            manifest_path(ignored).parent.mkdir(parents=True)
            manifest_path(ignored).write_text("{not json", encoding="utf-8")

            unsupported = root / "v1_ds"
            unsupported.mkdir()
            write_manifest(manifest_path(unsupported), dict(base, schema_version=1, dataset_id="v1_ds", slug="v1_ds"))

            manifests, unreadable = catalog.read_dataset_manifests(root)

            def select(**options):
                return catalog.select_dataset_manifests(manifests, **options)

            ready_items = select(sort="name")
            tagged_items = select(text_filter="#mitochondria", sort="name")
            described_items = select(text_filter="control sample", sort="name")
            modified_asc = select(sort="updated", order="asc")
            modified_desc = select(sort="updated", order="desc")

        # Not ready: left out. Unreadable or of another schema: reported, with why.
        self.assertEqual([item["slug"] for item in ready_items], ["old_ds", "ready_ds"])
        self.assertEqual([entry["datasetId"] for entry in unreadable], ["ignored", "v1_ds"])
        self.assertIn("Expecting property name", unreadable[0]["error"])
        self.assertEqual(unreadable[1]["error"], "Unsupported manifest schema version.")
        self.assertEqual(unreadable[1]["path"], str(manifest_path(unsupported)))
        self.assertEqual([item["slug"] for item in tagged_items], ["ready_ds"])
        self.assertEqual([item["slug"] for item in described_items], ["ready_ds"])
        self.assertEqual(old_manifest.get("description"), None)
        self.assertEqual(next(item for item in ready_items if item["slug"] == "old_ds")["description"], "")
        self.assertEqual([item["slug"] for item in modified_asc], ["old_ds", "ready_ds"])
        self.assertEqual([item["slug"] for item in modified_desc], ["ready_ds", "old_ds"])

    def test_voxel_hashtags_and_hashtag_filter(self) -> None:
        def manifest(slug: str, voxel: dict, hashtags: list[str]) -> dict:
            return {
                "slug": slug,
                "display_name": slug,
                "status": "ready",
                "voxel_size_nm_xyz": voxel,
                "hashtags": hashtags,
                "layers": [],
            }

        iso = manifest("iso", {"x": 1.0, "y": 1.0, "z": 1.0}, ["#Mito", "#1X1X1NM"])
        aniso = manifest("aniso", {"x": 5, "y": 5, "z": 7.5}, ["#mito", "#ER"])
        coarse = manifest("coarse", {"x": 10, "y": 10, "z": 10}, [])
        items = [iso, aniso, coarse]

        self.assertEqual(catalog.voxel_hashtag(iso), "#1x1x1nm")
        self.assertEqual(catalog.voxel_hashtag(aniso), "#5x5x7.5nm")
        self.assertIsNone(catalog.voxel_hashtag({"voxel_size_nm_xyz": {"x": 1}}))
        self.assertEqual(catalog.dataset_hashtags(iso), ["#1x1x1nm", "#Mito"])

        def slugs(**kwargs) -> list[str]:
            return [item["slug"] for item in catalog.select_dataset_manifests(items, **kwargs)]

        self.assertEqual(slugs(hashtags=["#MITO"]), ["aniso", "iso"])
        self.assertEqual(slugs(hashtags=["#mito", "#er"]), ["aniso"])
        self.assertEqual(slugs(hashtags=["#10x10x10nm"]), ["coarse"])
        self.assertEqual(slugs(text_filter="7.5"), ["aniso"])
        self.assertEqual(
            catalog.library_hashtags(items),
            [
                {"tag": "#10x10x10nm", "count": 1, "voxel": True},
                {"tag": "#1x1x1nm", "count": 1, "voxel": True},
                {"tag": "#5x5x7.5nm", "count": 1, "voxel": True},
                {"tag": "#ER", "count": 1, "voxel": False},
                {"tag": "#Mito", "count": 2, "voxel": False},
            ],
        )

    def test_datasets_endpoint_filters_by_repeated_hashtag_query(self) -> None:
        from fastapi.testclient import TestClient

        from fastfib_server.app import app

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            for slug, voxel, hashtags in (("a", 1, ["#Mito"]), ("b", 5, ["#Mito", "#ER"])):
                (root / slug).mkdir()
                write_manifest(
                    manifest_path(root / slug),
                    {
                        "schema_version": 2,
                        "dataset_id": slug,
                        "slug": slug,
                        "display_name": slug,
                        "status": "ready",
                        "voxel_size_nm_xyz": {"x": voxel, "y": voxel, "z": voxel},
                        "hashtags": hashtags,
                        "layers": [],
                    },
                )
            with patch.dict(os.environ, {"FASTFIB_NEUROGLANCER_ROOT": str(root), "FASTFIB_FS_ROOTS": str(root)}):
                client = TestClient(app)
                both = client.get(
                    "/api/neuroglancer/datasets", params=[("hashtag", "#mito"), ("hashtag", "#5x5x5nm")]
                ).json()
                mito = client.get("/api/neuroglancer/datasets", params={"hashtag": "#Mito"}).json()

        self.assertEqual([item["slug"] for item in both["datasets"]], ["b"])
        self.assertEqual(both["datasets"][0]["voxel_hashtag"], "#5x5x5nm")
        self.assertEqual([item["slug"] for item in mito["datasets"]], ["a", "b"])
        self.assertEqual([entry["tag"] for entry in both["hashtags"]], ["#1x1x1nm", "#5x5x5nm", "#ER", "#Mito"])

    def test_update_hashtags_endpoint_writes_manifest_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            ds = root / "ds"
            ds.mkdir()
            write_manifest(
                manifest_path(ds),
                {
                    "schema_version": 2,
                    "dataset_id": "ds",
                    "slug": "ds",
                    "display_name": "DS",
                    "created_at": "2026-05-26T00:00:00Z",
                    "updated_at": "2026-05-26T00:00:00Z",
                    "status": "ready",
                    "voxel_size_nm_xyz": {"x": 1, "y": 1, "z": 1},
                    "shape_xyz": {"x": 1, "y": 1, "z": 1},
                    "layers": [],
                    "conversion": default_conversion_settings(),
                    "cover_images": [],
                    "hashtags": [],
                },
            )

            updated = update_hashtags_endpoint(
                "ds", HashtagsRequest(hashtags=["mitochondria", "#golgi", "#golgi"]), library_root=str(root)
            )
            loaded = json.loads((manifest_path(ds)).read_text(encoding="utf-8"))

        self.assertEqual(updated["hashtags"], ["#mitochondria", "#golgi"])
        self.assertEqual(loaded["hashtags"], ["#mitochondria", "#golgi"])
        self.assertNotEqual(loaded["updated_at"], "2026-05-26T00:00:00Z")

    def test_update_description_endpoint_writes_markdown_manifest_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            ds = root / "ds"
            ds.mkdir()
            write_manifest(
                manifest_path(ds),
                {
                    "schema_version": 2,
                    "dataset_id": "ds",
                    "slug": "ds",
                    "display_name": "DS",
                    "created_at": "2026-05-26T00:00:00Z",
                    "updated_at": "2026-05-26T00:00:00Z",
                    "status": "ready",
                    "voxel_size_nm_xyz": {"x": 1, "y": 1, "z": 1},
                    "shape_xyz": {"x": 1, "y": 1, "z": 1},
                    "layers": [],
                    "conversion": default_conversion_settings(),
                    "cover_images": [],
                    "hashtags": [],
                },
            )

            updated = update_description_endpoint(
                "ds",
                DescriptionRequest(description="  First paragraph.\r\n\r\n**Important** details.  "),
                library_root=str(root),
            )
            loaded = json.loads((manifest_path(ds)).read_text(encoding="utf-8"))

        expected = "First paragraph.\n\n**Important** details."
        self.assertEqual(updated["description"], expected)
        self.assertEqual(loaded["description"], expected)
        self.assertNotEqual(loaded["updated_at"], "2026-05-26T00:00:00Z")


class NeuroglancerRangeServingTests(unittest.TestCase):
    def test_range_serving_get_head_suffix_invalid_and_traversal(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            ds = root / "ds"
            # Files are served from the export's .zarr folder; the TIFF copies beside it are not.
            zarr_root(ds).mkdir(parents=True)
            (zarr_root(ds) / "blob.bin").write_bytes(b"0123456789")
            (root / "ds" / "ds_tiff").mkdir()
            (root / "ds" / "ds_tiff" / "a.tif").write_bytes(b"tif")
            write_manifest(
                manifest_path(ds),
                {
                    "schema_version": 2,
                    "dataset_id": "ds",
                    "slug": "ds",
                    "display_name": "DS",
                    "created_at": "2026-05-26T00:00:00Z",
                    "updated_at": "2026-05-26T00:00:00Z",
                    "status": "ready",
                    "voxel_size_nm_xyz": {"x": 1, "y": 1, "z": 1},
                    "shape_xyz": {"x": 1, "y": 1, "z": 1},
                    "layers": [],
                    "conversion": default_conversion_settings(),
                    "cover_images": [],
                },
            )
            full = serve_dataset_file(root, "ds", "blob.bin", _fake_request("GET"))
            head = serve_dataset_file(root, "ds", "blob.bin", _fake_request("HEAD"))
            partial = serve_dataset_file(root, "ds", "blob.bin", _fake_request("GET", {"range": "bytes=2-5"}))
            suffix = serve_dataset_file(root, "ds", "blob.bin", _fake_request("GET", {"range": "bytes=-3"}))
            options = serve_dataset_file(root, "ds", "blob.bin", _fake_request("OPTIONS"))
            (zarr_root(ds) / "metadata" / "cover").mkdir(parents=True)
            (zarr_root(ds) / "metadata" / "cover" / "raw.png").write_bytes(b"png")
            cover = serve_dataset_file(root, "ds", "metadata/cover/raw.png", _fake_request("GET"))
            with self.assertRaises(HTTPException) as invalid_cm:
                serve_dataset_file(root, "ds", "blob.bin", _fake_request("GET", {"range": "bytes=50-60"}))

            self.assertEqual(asyncio.run(_response_body(full)), b"0123456789")
            self.assertEqual(head.status_code, 200)
            self.assertEqual(head.headers["accept-ranges"], "bytes")
            self.assertEqual(partial.status_code, 206)
            self.assertEqual(asyncio.run(_response_body(partial)), b"2345")
            self.assertEqual(partial.headers["content-range"], "bytes 2-5/10")
            self.assertEqual(asyncio.run(_response_body(suffix)), b"789")
            self.assertEqual(invalid_cm.exception.status_code, 416)
            self.assertEqual(options.status_code, 204)
            self.assertNotIn("cache-control", full.headers)
            self.assertEqual(cover.headers["cache-control"], "no-cache")
            # Other origins may read the data only when the server is told to allow one.
            for response in (full, head, partial, options):
                self.assertNotIn("access-control-allow-origin", response.headers)
            self.assertNotIn("Access-Control-Allow-Origin", invalid_cm.exception.headers)
            with patch.dict(os.environ, {"FASTFIB_NEUROGLANCER_CORS_ORIGIN": "https://viewer.example"}):
                allowed = serve_dataset_file(root, "ds", "blob.bin", _fake_request("GET"))
                preflight = serve_dataset_file(root, "ds", "blob.bin", _fake_request("OPTIONS"))
            for response in (allowed, preflight):
                self.assertEqual(response.headers["access-control-allow-origin"], "https://viewer.example")
                self.assertEqual(response.headers["vary"], "Origin")
            with self.assertRaises(HTTPException):
                resolve_served_file(root, "ds", "../secret.txt")
            with self.assertRaises(HTTPException):
                resolve_served_file(root, "ds", "../ds_tiff/a.tif")
            with self.assertRaises(HTTPException) as bad_id_cm:
                serve_dataset_file(root, "bad!", "blob.bin", _fake_request("GET"))
            self.assertEqual(bad_id_cm.exception.status_code, 400)


class NeuroglancerConversionTests(unittest.TestCase):
    def test_convert_dataset_validates_when_no_validation_is_provided(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            raw = root / "raw"
            _write_stack(raw, [np.zeros((8, 8), dtype=np.uint8)])
            request = _request(
                root, layers=[LayerInput(name="raw", kind="image", source_dir=str(raw))], slug="validates"
            )

            with patch(
                "fastfib_server.neuroglancer.convert.validate_conversion_input",
                wraps=validate_conversion_input,
            ) as mocked_validate:
                convert_dataset(request, library_root=root / "ng", allowed_roots=[root])

        self.assertEqual(mocked_validate.call_count, 1)

    def test_convert_dataset_reuses_validation_without_rescanning(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            raw = root / "raw"
            _write_stack(raw, [np.zeros((8, 8), dtype=np.uint8)])
            request = _request(root, layers=[LayerInput(name="raw", kind="image", source_dir=str(raw))], slug="reuse")
            library_root = root / "ng"
            validation = validate_conversion_input(request, library_root=library_root, allowed_roots=[root])

            with patch(
                "fastfib_server.neuroglancer.convert.validate_conversion_input",
                side_effect=AssertionError("validation was repeated"),
            ):
                convert_dataset(request, library_root=library_root, allowed_roots=[root], validation=validation)

            self.assertTrue((manifest_path(library_root / "reuse")).is_file())

    def test_convert_dataset_rejects_prevalidated_conflicts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            raw = root / "raw"
            _write_stack(raw, [np.zeros((8, 8), dtype=np.uint8)])
            request = _request(
                root, layers=[LayerInput(name="raw", kind="image", source_dir=str(raw))], slug="conflict"
            )
            library_root = root / "ng"
            validation = validate_conversion_input(request, library_root=library_root, allowed_roots=[root])
            validation = replace(validation, conflicts=[{"outputDir": str(validation.output_dir), "slug": "conflict"}])

            with self.assertRaises(FileExistsError):
                convert_dataset(request, library_root=library_root, allowed_roots=[root], validation=validation)

            self.assertEqual(list(library_root.glob(".conflict.converting.*")), [])

    def test_convert_dataset_keeps_final_overwrite_guard_with_stale_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            raw = root / "raw"
            _write_stack(raw, [np.zeros((8, 8), dtype=np.uint8)])
            request = _request(
                root, layers=[LayerInput(name="raw", kind="image", source_dir=str(raw))], slug="late_conflict"
            )
            library_root = root / "ng"
            validation = validate_conversion_input(request, library_root=library_root, allowed_roots=[root])
            validation.output_dir.mkdir(parents=True)

            with self.assertRaises(FileExistsError):
                convert_dataset(request, library_root=library_root, allowed_roots=[root], validation=validation)

            self.assertTrue(validation.output_dir.is_dir())

    def test_a_folder_that_is_not_a_dataset_is_never_replaced(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            raw = root / "raw"
            _write_stack(raw, [np.zeros((8, 8), dtype=np.uint8)])
            library_root = root / "ng"
            foreign = library_root / "my_folder"
            foreign.mkdir(parents=True)
            (foreign / "notes.txt").write_text("not a dataset")
            request = replace(
                _request(root, layers=[LayerInput(name="raw", kind="image", source_dir=str(raw))], slug="my_folder"),
                overwrite=True,
            )

            validation = validate_conversion_input(request, library_root=library_root, allowed_roots=[root])
            self.assertFalse(validation.valid)
            self.assertIn("is not a FastFIB Neuroglancer dataset", validation.reasons[0])
            with self.assertRaisesRegex(ValueError, "is not a FastFIB Neuroglancer dataset"):
                convert_dataset(request, library_root=library_root, allowed_roots=[root])
            self.assertEqual((foreign / "notes.txt").read_text(), "not a dataset")

            # Folder turned foreign after validation (the job waited in the queue): still not replaced.
            other = replace(request, output_slug="late")
            validation = validate_conversion_input(other, library_root=library_root, allowed_roots=[root])
            self.assertTrue(validation.valid)
            late = library_root / "late"
            late.mkdir()
            (late / "notes.txt").write_text("appeared later")
            with self.assertRaisesRegex(ValueError, "is not a FastFIB Neuroglancer dataset"):
                convert_dataset(other, library_root=library_root, allowed_roots=[root], validation=validation)
            self.assertEqual((late / "notes.txt").read_text(), "appeared later")
            self.assertEqual(list(library_root.glob(".late.*")), [])

    def test_the_dataset_folder_cannot_be_or_hold_a_source(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            raw = root / "raw"
            _write_stack(raw, [np.zeros((8, 8), dtype=np.uint8)])
            layers = [LayerInput(name="raw", kind="image", source_dir=str(raw))]
            # Saved as the source folder itself, inside the source folder, and around it.
            for library_root, slug in ((root, "raw"), (raw, "inside"), (root.parent, root.name)):
                with self.subTest(library_root=library_root, slug=slug):
                    request = replace(_request(root, layers=layers, slug=slug), overwrite=True)
                    validation = validate_conversion_input(request, library_root=library_root, allowed_roots=[root])
                    self.assertFalse(validation.valid)
                    self.assertIn("must not contain or lie inside an input folder", validation.reasons[0])
                    with self.assertRaisesRegex(ValueError, "must not contain or lie inside an input folder"):
                        convert_dataset(request, library_root=library_root, allowed_roots=[root])
            self.assertTrue((raw / "000.tif").is_file())

    def test_overwrite_keeps_the_old_dataset_until_the_new_one_is_in_place(self) -> None:
        from fastfib_server.neuroglancer import convert as convert_module

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            raw = root / "raw"
            _write_stack(raw, [np.zeros((8, 8), dtype=np.uint8)])
            library_root = root / "ng"
            request = _request(root, layers=[LayerInput(name="raw", kind="image", source_dir=str(raw))], slug="swap")
            convert_dataset(request, library_root=library_root, allowed_roots=[root])
            final_dir = library_root / "swap"
            (final_dir / "old_marker.txt").write_text("old dataset")

            # The move of the new dataset into place fails: the old one is back, complete.
            real_replace = Path.replace

            def failing_replace(self: Path, target):
                if ".converting." in self.name:
                    raise OSError("simulated failure while moving the new dataset in")
                return real_replace(self, target)

            with patch.object(Path, "replace", failing_replace):
                with self.assertRaisesRegex(OSError, "simulated failure"):
                    convert_dataset(replace(request, overwrite=True), library_root=library_root, allowed_roots=[root])
            self.assertEqual((final_dir / "old_marker.txt").read_text(), "old dataset")
            self.assertTrue(manifest_path(final_dir).is_file())
            self.assertEqual(list(library_root.glob(".swap.*")), [])

            # A successful overwrite leaves only the new dataset.
            convert_dataset(replace(request, overwrite=True), library_root=library_root, allowed_roots=[root])
            self.assertFalse((final_dir / "old_marker.txt").exists())
            self.assertTrue(manifest_path(final_dir).is_file())
            self.assertEqual(list(library_root.glob(".swap.*")), [])

            # A conversion killed between the two renames left the old dataset aside: it is put back.
            aside = library_root / ".swap.replaced.1.1"
            real_replace(final_dir, aside)
            convert_module._recover_replaced_datasets(library_root, "swap", final_dir)
            self.assertTrue(manifest_path(final_dir).is_file())
            self.assertFalse(aside.exists())

    def test_overwrite_preserves_user_authored_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            raw = root / "raw"
            _write_stack(raw, [np.zeros((8, 8), dtype=np.uint8)])
            library_root = root / "ng"
            request = _request(
                root, layers=[LayerInput(name="raw", kind="image", source_dir=str(raw))], slug="annotated"
            )
            convert_dataset(request, library_root=library_root, allowed_roots=[root])

            annotated_manifest = manifest_path(library_root / "annotated")
            annotated = json.loads(annotated_manifest.read_text(encoding="utf-8"))
            annotated["hashtags"] = ["#important"]
            annotated["description"] = "Preserve this **Markdown** description."
            write_manifest(annotated_manifest, annotated)

            overwrite_request = replace(request, overwrite=True)
            overwritten = convert_dataset(overwrite_request, library_root=library_root, allowed_roots=[root])
            loaded = json.loads(annotated_manifest.read_text(encoding="utf-8"))

        self.assertEqual(overwritten["hashtags"], ["#important"])
        self.assertEqual(overwritten["description"], "Preserve this **Markdown** description.")
        self.assertEqual(loaded["hashtags"], ["#important"])
        self.assertEqual(loaded["description"], "Preserve this **Markdown** description.")

    def test_conversion_writes_and_overwrite_replaces_given_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            raw = root / "raw"
            _write_stack(raw, [np.zeros((8, 8), dtype=np.uint8)])
            library_root = root / "ng"
            request = replace(
                _request(root, layers=[LayerInput(name="raw", kind="image", source_dir=str(raw))], slug="described"),
                description="First *notes*.",
                hashtags=("#mito",),
            )
            first = convert_dataset(request, library_root=library_root, allowed_roots=[root])
            self.assertEqual((first["description"], first["hashtags"]), ("First *notes*.", ["#mito"]))

            # A new description replaces the old one; hashtags left empty keep the existing ones.
            second = convert_dataset(
                replace(request, overwrite=True, description="Second notes.", hashtags=()),
                library_root=library_root,
                allowed_roots=[root],
            )
            self.assertEqual((second["description"], second["hashtags"]), ("Second notes.", ["#mito"]))

    def test_conversion_request_rejects_invalid_metadata(self) -> None:
        payload = ConversionRequestModel(
            dataset_name="Dataset",
            output_slug="dataset",
            voxel_size_nm_xyz={"x": 1, "y": 1, "z": 1},
            layers=[{"name": "raw", "kind": "image", "source_dir": "/data/raw"}],
            hashtags=["#bad tag!"],
        )
        with self.assertRaises(HTTPException) as cm:
            api_module._conversion_input(payload)
        self.assertEqual(cm.exception.status_code, 400)

    def test_failed_conversion_removes_staging_directory_by_default(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            raw = root / "raw"
            _write_stack(raw, [np.zeros((8, 8), dtype=np.uint8)])
            request = _request(root, layers=[LayerInput(name="raw", kind="image", source_dir=str(raw))], slug="cleanup")
            library_root = root / "ng"

            with patch.dict("os.environ", {"FASTFIB_KEEP_FAILED_NEUROGLANCER_STAGING": ""}, clear=False):
                with patch("fastfib_server.neuroglancer.convert._write_layer", side_effect=RuntimeError("boom")):
                    with self.assertRaises(RuntimeError):
                        convert_dataset(request, library_root=library_root, allowed_roots=[root])

            staging_dirs = list(library_root.glob(".cleanup.converting.*"))

        self.assertEqual(staging_dirs, [])

    def test_conversion_removes_stale_staging_directories_for_slug(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            raw = root / "raw"
            _write_stack(raw, [np.zeros((8, 8), dtype=np.uint8)])
            library_root = root / "ng"
            stale = library_root / ".cleanup.converting.old"
            stale.mkdir(parents=True)
            old_time = time.time() - 3 * 24 * 60 * 60
            stale.touch()
            os.utime(stale, (old_time, old_time))

            convert_dataset(
                _request(root, layers=[LayerInput(name="raw", kind="image", source_dir=str(raw))], slug="cleanup"),
                library_root=library_root,
                allowed_roots=[root],
            )

            self.assertFalse(stale.exists())

    def test_progress_work_units_match_shard_and_pyramid_callbacks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            raw = root / "raw"
            seg = root / "seg"
            _write_stack(raw, [np.zeros((66, 66), dtype=np.uint8), np.ones((66, 66), dtype=np.uint8)])
            _write_stack(seg, [np.zeros((66, 66), dtype=np.uint32), np.ones((66, 66), dtype=np.uint32)])
            request = _request(
                root,
                layers=[
                    LayerInput(name="raw", kind="image", source_dir=str(raw)),
                    LayerInput(name="segmentation", kind="segmentation", source_dir=str(seg)),
                ],
                slug="progress",
            )
            request = replace(request, verify_samples=3)
            validation = validate_conversion_input(request, library_root=root / "ng", allowed_roots=[root])
            progress: list[int] = []

            convert_dataset(
                request,
                library_root=root / "ng",
                allowed_roots=[root],
                on_progress=lambda _idx, delta, _message: progress.append(delta),
            )

            total = estimate_conversion_work_units(validation.layers, merged_conversion_settings(request))

        self.assertEqual(sum(progress), total)

    def test_level0_preserves_source_stack_for_multiple_odd_shards(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            raw = root / "raw"
            arrays = [_image_plane(idx, 65, 67, np.dtype("uint16")) for idx in range(3)]
            _write_stack(raw, arrays)

            convert_dataset(
                _request(root, layers=[LayerInput(name="raw", kind="image", source_dir=str(raw))], slug="level0"),
                library_root=root / "ng",
                allowed_roots=[root],
            )

            group = zarr.open_group(str(zarr_root(root / "ng" / "level0") / "raw"), mode="r")
            level0 = np.asarray(group["0"][:])

        self.assertTrue(np.array_equal(level0, np.stack(arrays, axis=0)))

    def test_level0_compressed_fallback_decodes_each_tiff_once(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            raw = root / "raw"
            arrays = [_image_plane(idx, 65, 65, np.dtype("uint8")) for idx in range(3)]
            _write_stack(raw, arrays)

            with (
                patch.object(convert_module, "open_tiff_2d_memmap", return_value=None),
                patch.object(convert_module, "read_tiff_2d", wraps=convert_module.read_tiff_2d) as mocked_read,
            ):
                convert_dataset(
                    _request(
                        root, layers=[LayerInput(name="raw", kind="image", source_dir=str(raw))], slug="read_count"
                    ),
                    library_root=root / "ng",
                    allowed_roots=[root],
                )

        # The cover comes from the converted pyramid, so no source plane is decoded twice.
        self.assertEqual(mocked_read.call_count, len(arrays))

    def test_level0_memmap_path_does_not_decode_source_planes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            raw = root / "raw"
            arrays = [_image_plane(idx, 65, 65, np.dtype("uint8")) for idx in range(3)]
            _write_stack(raw, arrays)

            with patch.object(convert_module, "read_tiff_2d", wraps=convert_module.read_tiff_2d) as mocked_read:
                convert_dataset(
                    _request(root, layers=[LayerInput(name="raw", kind="image", source_dir=str(raw))], slug="mapped"),
                    library_root=root / "ng",
                    allowed_roots=[root],
                )

        self.assertEqual(mocked_read.call_count, 0)

    def test_image_pyramid_matches_reference_for_integer_and_float_data(self) -> None:
        for dtype in (np.dtype("uint8"), np.dtype("uint16"), np.dtype("float32")):
            with self.subTest(dtype=dtype.name):
                with tempfile.TemporaryDirectory() as tmp:
                    root = Path(tmp).resolve()
                    raw = root / "raw"
                    arrays = [_image_plane(idx, 131, 133, dtype) for idx in range(5)]
                    stack = np.stack(arrays, axis=0)
                    _write_stack(raw, arrays)

                    convert_dataset(
                        _request(
                            root, layers=[LayerInput(name="raw", kind="image", source_dir=str(raw))], slug="pyramid"
                        ),
                        library_root=root / "ng",
                        allowed_roots=[root],
                    )

                    group = zarr.open_group(str(zarr_root(root / "ng" / "pyramid") / "raw"), mode="r")
                    expected_levels = _reference_pyramid(stack, kind="image")

                    self.assertEqual(len(list(group.array_keys())), len(expected_levels))
                    for level, expected in enumerate(expected_levels):
                        actual = np.asarray(group[str(level)][:])
                        self.assertEqual(actual.dtype, expected.dtype)
                        self.assertEqual(actual.shape, expected.shape)
                        self.assertTrue(np.array_equal(actual, expected), f"mismatch at level {level}")

    def test_segmentation_pyramid_matches_reference_for_odd_dimensions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            seg = root / "seg"
            arrays = [_segmentation_plane(idx, 131, 133) for idx in range(5)]
            stack = np.stack(arrays, axis=0)
            _write_stack(seg, arrays)

            convert_dataset(
                _request(
                    root,
                    layers=[LayerInput(name="segmentation", kind="segmentation", source_dir=str(seg))],
                    slug="seg_pyramid",
                ),
                library_root=root / "ng",
                allowed_roots=[root],
            )

            group = zarr.open_group(str(zarr_root(root / "ng" / "seg_pyramid") / "segmentation"), mode="r")
            expected_levels = _reference_pyramid(stack, kind="segmentation")

            self.assertEqual(len(list(group.array_keys())), len(expected_levels))
            for level, expected in enumerate(expected_levels):
                actual = np.asarray(group[str(level)][:])
                self.assertEqual(actual.dtype, expected.dtype)
                self.assertEqual(actual.shape, expected.shape)
                self.assertTrue(np.array_equal(actual, expected), f"mismatch at level {level}")

    def test_pyramid_spanning_many_slabs_matches_reference(self) -> None:
        # Shard depths 3 (odd: levels carry a plane over to the next slab) and 4, 23 planes, both read paths.
        cases = [
            ("image", np.dtype("uint8"), 3, True),
            ("image", np.dtype("float32"), 4, True),
            ("image", np.dtype("int16"), 3, False),
            ("segmentation", np.dtype("uint32"), 3, True),
            ("segmentation", np.dtype("uint32"), 4, False),
            # tifffile reads uint64 as numpy's ulonglong variant, which zarr rejects unless normalized.
            ("segmentation", np.dtype("uint64"), 3, True),
        ]
        for kind, dtype, shard_z, mapped in cases:
            with self.subTest(kind=kind, dtype=dtype.name, shard_z=shard_z, mapped=mapped):
                with tempfile.TemporaryDirectory() as tmp:
                    root = Path(tmp).resolve()
                    src = root / "src"
                    if kind == "segmentation":
                        arrays = [
                            _segmentation_plane(idx, 131, 133).astype(dtype)
                            * dtype.type(2**33 if dtype.itemsize == 8 else 1)
                            for idx in range(23)
                        ]
                    else:
                        arrays = [_image_plane(idx, 131, 133, dtype) for idx in range(23)]
                    _write_stack(src, arrays)
                    request = replace(
                        _request(root, layers=[LayerInput(name="layer", kind=kind, source_dir=str(src))], slug="many"),
                        chunk_shape_zyx=(shard_z, 16, 16),
                        shard_shape_zyx=(shard_z, 32, 48),
                        compressor="zstd",
                    )
                    with patch.object(
                        convert_module,
                        "open_tiff_2d_memmap",
                        wraps=convert_module.open_tiff_2d_memmap if mapped else (lambda _path: None),
                    ):
                        convert_dataset(request, library_root=root / "ng", allowed_roots=[root])

                    group = zarr.open_group(str(zarr_root(root / "ng" / "many") / "layer"), mode="r")
                    expected_levels = _reference_pyramid(np.stack(arrays, axis=0), kind=kind)
                    self.assertEqual(len(list(group.array_keys())), len(expected_levels))
                    for level, expected in enumerate(expected_levels):
                        actual = np.asarray(group[str(level)][:])
                        self.assertEqual(actual.dtype, expected.dtype)
                        self.assertTrue(np.array_equal(actual, expected, equal_nan=True), f"level {level}")

    def test_integer_rounding_matches_float_rint(self) -> None:
        # Every possible 2x2x2 sum for 8/16-bit types; the extremes and random sums for 32-bit ones.
        rng = np.random.default_rng(5)
        for dtype, acc_dtype in convert_module._INTEGER_ACCUMULATORS.items():
            info = np.iinfo(dtype)
            for shift in (1, 2, 3):
                low, high = int(info.min) << shift, int(info.max) << shift
                if dtype.itemsize <= 2:
                    sums = np.arange(low, high + 1, dtype=np.int64)
                else:
                    edges = [np.arange(v - 5000, v + 5001) for v in (low + 5000, (low + high) // 2, high - 5000)]
                    sums = np.concatenate([*edges, rng.integers(low, high + 1, 1_000_000)])
                with self.subTest(dtype=dtype.name, shift=shift):
                    expected = np.clip(np.rint(sums.astype(np.float64) / (1 << shift)), info.min, info.max)
                    actual = convert_module._rounded_shift(sums.astype(acc_dtype), shift)
                    self.assertTrue(np.array_equal(actual.astype(dtype), expected.astype(dtype)))

    def test_integer_downsample_matches_float_reference(self) -> None:
        rng = np.random.default_rng(7)
        for dtype in convert_module._INTEGER_ACCUMULATORS:
            info = np.iinfo(dtype)
            for shape in [(1, 1, 1), (2, 3, 1), (5, 7, 9), (4, 6, 8), (3, 64, 129)]:
                with self.subTest(dtype=dtype.name, shape=shape):
                    block = rng.integers(info.min, int(info.max) + 1, shape, dtype=dtype)
                    block.reshape(-1)[:: max(1, block.size // 5)] = info.max  # extreme sums
                    self.assertTrue(
                        np.array_equal(
                            convert_module._downsample_image_block(block, dtype),
                            _reference_downsample_image_block(block, dtype),
                        )
                    )

    def test_shard_writer_files_match_zarr_python_byte_for_byte(self) -> None:
        shape = (21, 37, 50)
        rng = np.random.default_rng(3)
        for dtype in [np.dtype(name) for name in manifest_module.SUPPORTED_DTYPES]:
            for compressor in ("zstd", "none"):
                with self.subTest(dtype=dtype.name, compressor=compressor):
                    if dtype.kind == "f":
                        data = rng.normal(0, 100, shape).astype(dtype)
                        data[0, 0, :5] = np.nan
                        data[1, 1, :5] = -0.0
                    else:
                        info = np.iinfo(dtype)
                        data = rng.integers(max(info.min, -1000), min(info.max, 1000), shape).astype(dtype)
                    data[:, :, :20] = 0  # whole chunks and shards equal to the fill value
                    data[8:16] = 0
                    settings = {
                        "chunk_shape_zyx": [4, 8, 8],
                        "shard_shape_zyx": [8, 16, 24],
                        "compressor": compressor,
                        "compressor_level": 1,
                    }
                    with tempfile.TemporaryDirectory() as tmp:
                        root = Path(tmp)
                        expected_group = zarr.open_group(str(root / "expected"), mode="w", zarr_format=3)
                        expected = convert_module._create_array(
                            expected_group, "0", shape=shape, dtype=dtype, settings=settings
                        )
                        expected[:] = data
                        actual_group = zarr.open_group(str(root / "actual"), mode="w", zarr_format=3)
                        actual = convert_module._create_array(
                            actual_group, "0", shape=shape, dtype=dtype, settings=settings
                        )
                        with ThreadPoolExecutor(max_workers=4) as pool:
                            writer = ShardWriter(actual, root / "actual" / "0", pool)
                            futures = []
                            for z0 in range(0, shape[0], 8):
                                futures += writer.submit_slab(z0, data[z0 : z0 + 8])
                            for future in futures:
                                future.result()

                        def files(base: Path) -> dict[str, bytes]:
                            return {str(p.relative_to(base)): p.read_bytes() for p in base.rglob("*") if p.is_file()}

                        expected_files = files(root / "expected" / "0")
                        self.assertGreater(len(expected_files), 2)
                        self.assertEqual(files(root / "actual" / "0"), expected_files)

    def test_conversion_writes_zarr_v3_ome_metadata_and_preserves_labels(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            raw = root / "raw"
            seg = root / "seg"
            raw_arrays = [np.full((66, 66), idx, dtype=np.uint16) for idx in range(2)]
            seg_arrays = []
            for idx in range(2):
                arr = np.zeros((66, 66), dtype=np.uint32)
                arr[::2, ::2] = idx + 1
                arr[1::2, 1::2] = 7
                seg_arrays.append(arr)
            _write_stack(raw, raw_arrays)
            _write_stack(seg, seg_arrays)

            manifest = convert_dataset(
                _request(
                    root,
                    layers=[
                        LayerInput(name="raw", kind="image", source_dir=str(raw)),
                        LayerInput(name="segmentation", kind="segmentation", source_dir=str(seg)),
                    ],
                    slug="converted",
                ),
                library_root=root / "ng",
                allowed_roots=[root],
            )

            package = root / "ng" / "converted"
            loaded = json.loads((manifest_path(package)).read_text(encoding="utf-8"))
            raw_group = zarr.open_group(str(zarr_root(package) / "raw"), mode="r")
            seg_group = zarr.open_group(str(zarr_root(package) / "segmentation"), mode="r")
            raw0 = raw_group["0"]
            seg1 = seg_group["1"]
            seg_values = set(np.unique(np.asarray(seg1[:])))

            self.assertEqual(manifest["status"], "ready")
            self.assertEqual(loaded["status"], "ready")
            self.assertEqual(raw0.dtype, np.dtype("uint16"))
            self.assertEqual(raw0.shape, (2, 66, 66))
            self.assertIn("multiscales", raw_group.attrs["ome"])
            self.assertEqual(raw_group.attrs["ome"]["version"], "0.5")
            self.assertEqual(
                raw_group.attrs["ome"]["multiscales"][0]["coordinateTransformations"], [{"type": "identity"}]
            )
            self.assertEqual(seg1.dtype, np.dtype("uint32"))
            self.assertTrue(seg_values.issubset({0, 1, 2, 7}))
            self.assertTrue((zarr_root(package) / "metadata" / "cover" / "raw.png").is_file())
            self.assertTrue((zarr_root(package) / "metadata" / "cover" / "segmentation.png").is_file())
            self.assertFalse((zarr_root(package) / "metadata" / "cover" / "dataset.png").exists())
            self.assertEqual(
                loaded["cover_images"],
                [
                    {"layer_id": "raw", "relative_path": "metadata/cover/raw.png"},
                    {"layer_id": "segmentation", "relative_path": "metadata/cover/segmentation.png"},
                ],
            )
            # The export holds only its .zarr folder (no TIFFs asked for); the .zarr is a plain group.
            self.assertEqual(sorted(p.name for p in package.iterdir()), ["converted.zarr"])
            self.assertEqual(
                json.loads((zarr_root(package) / "zarr.json").read_text()),
                {"zarr_format": 3, "node_type": "group", "attributes": {}},
            )
            self.assertEqual(
                sorted(p.name for p in zarr_root(package).iterdir()), ["metadata", "raw", "segmentation", "zarr.json"]
            )
            self.assertFalse((zarr_root(package) / "metadata" / "zarr.json").exists())
            self.assertEqual(loaded["schema_version"], 2)
            self.assertEqual([layer["relative_path"] for layer in loaded["layers"]], ["raw", "segmentation"])
            self.assertNotIn("size_bytes", loaded)
            root_group = zarr.open_group(str(zarr_root(package)), mode="r")
            self.assertEqual(sorted(name for name, _ in root_group.groups()), ["raw", "segmentation"])
            # Layers at the origin keep the scale-only transformations and record a zero offset.
            for group in (raw_group, seg_group):
                for dataset in group.attrs["ome"]["multiscales"][0]["datasets"]:
                    self.assertEqual([t["type"] for t in dataset["coordinateTransformations"]], ["scale"])
            self.assertEqual([layer["offset_xyz"] for layer in loaded["layers"]], [{"x": 0, "y": 0, "z": 0}] * 2)

    def test_a_layer_at_an_offset_is_stored_with_its_own_shape_and_a_translation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            raw, crop = root / "raw", root / "crop"
            _write_stack(raw, [np.full((70, 90), idx, dtype=np.uint8) for idx in range(5)])
            crop_arrays = [np.arange(30 * 20, dtype=np.uint16).reshape(30, 20) + idx for idx in range(3)]
            _write_stack(crop, crop_arrays)

            manifest = convert_dataset(
                _request(
                    root,
                    layers=[
                        LayerInput(name="raw", kind="image", source_dir=str(raw)),
                        LayerInput(name="crop", kind="segmentation", source_dir=str(crop), offset_xyz=(60, 40, 2)),
                    ],
                    slug="placed",
                    include_tiffs=True,
                ),
                library_root=root / "ng",
                allowed_roots=[root],
            )

            package = root / "ng" / "placed"
            crop_group = zarr.open_group(str(zarr_root(package) / "crop"), mode="r")
            raw_group = zarr.open_group(str(zarr_root(package) / "raw"), mode="r")
            crop_levels = crop_group.attrs["ome"]["multiscales"][0]["datasets"]
            crop0 = np.asarray(crop_group["0"][:])
            tiffs = sorted(p.name for p in (package / "placed_tiff" / "crop").iterdir())

        # The dataset keeps the first layer's extent; the crop keeps its own shape and data.
        self.assertEqual(manifest["shape_xyz"], {"x": 90, "y": 70, "z": 5})
        self.assertEqual(
            [layer["shape_xyz"] for layer in manifest["layers"]],
            [{"x": 90, "y": 70, "z": 5}, {"x": 20, "y": 30, "z": 3}],
        )
        self.assertEqual(
            [layer["offset_xyz"] for layer in manifest["layers"]],
            [{"x": 0, "y": 0, "z": 0}, {"x": 60, "y": 40, "z": 2}],
        )
        np.testing.assert_array_equal(crop0, np.stack(crop_arrays))
        # Every level carries the same translation, the offset in nm (voxel 5 x 5 x 1 nm, ZYX order).
        for level, dataset in enumerate(crop_levels):
            self.assertEqual(
                dataset["coordinateTransformations"],
                [
                    {"type": "scale", "scale": [1.0 * 2**level, 5.0 * 2**level, 5.0 * 2**level]},
                    {"type": "translation", "translation": [2.0, 200.0, 300.0]},
                ],
            )
        for dataset in raw_group.attrs["ome"]["multiscales"][0]["datasets"]:
            self.assertEqual([t["type"] for t in dataset["coordinateTransformations"]], ["scale"])
        self.assertEqual(len(tiffs), 3)

    def test_command_line_places_layers_with_layer_offset(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            raw, crop = root / "raw", root / "crop"
            _write_stack(raw, [np.zeros((40, 40), dtype=np.uint8)] * 3)
            _write_stack(crop, [np.ones((10, 10), dtype=np.uint8)] * 2)
            base = [
                "--dataset-name",
                "Placed",
                "--output-slug",
                "placed",
                "--voxel-size",
                "1,1,1",
                "--library-root",
                str(root / "ng"),
                "--layer",
                f"raw:image:{raw}",
                "--layer",
                f"crop:segmentation:{crop}",
            ]

            with patch("builtins.print"):
                convert_module.main([*base, "--layer-offset", "crop:30,25,1"])
            loaded = read_manifest(manifest_path(root / "ng" / "placed"))
            with self.assertRaises(SystemExit) as unknown, patch("builtins.print"):
                convert_module.main([*base, "--layer-offset", "seg:1,1,1"])
            with self.assertRaises(SystemExit) as malformed, patch("builtins.print"):
                convert_module.main([*base, "--layer-offset", "crop:1,1"])

        self.assertEqual(loaded["layers"][1]["offset_xyz"], {"x": 30, "y": 25, "z": 1})
        self.assertIn("names no --layer: seg", str(unknown.exception))
        self.assertIn("name:x,y,z", str(malformed.exception))

    def test_boxes_and_colors_are_written_to_the_manifest_only_when_given(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            raw, labels = root / "raw", root / "labels"
            _write_stack(raw, [np.zeros((40, 50), dtype=np.uint8)] * 3)
            _write_stack(labels, [np.ones((10, 10), dtype=np.uint8)] * 2)
            layers = [
                LayerInput(name="raw", kind="image", source_dir=str(raw)),
                LayerInput(name="labels", kind="segmentation", source_dir=str(labels), offset_xyz=(5, 6, 1)),
            ]

            marked = convert_dataset(
                _request(
                    root,
                    layers=[layers[0], replace(layers[1], color="#00AAFF")],
                    slug="marked",
                    boxes=(BoxInput(name="crop", offset_xyz=(5, 6, 1), size_xyz=(10, 10, 2)),),
                ),
                library_root=root / "ng",
                allowed_roots=[root],
            )
            plain = convert_dataset(
                _request(root, layers=layers, slug="plain"), library_root=root / "ng", allowed_roots=[root]
            )
            stored = read_manifest(manifest_path(root / "ng" / "marked"))
            box_files = list((root / "ng" / "marked").rglob("*crop*"))

        self.assertEqual(
            stored["boxes"],
            [
                {
                    "id": "crop",
                    "name": "crop",
                    "offset_xyz": {"x": 5, "y": 6, "z": 1},
                    "shape_xyz": {"x": 10, "y": 10, "z": 2},
                }
            ],
        )
        self.assertEqual(marked["boxes"], stored["boxes"])
        self.assertEqual(
            [layer["rendering"] for layer in stored["layers"]],
            [
                {"default_visible": True, "volume_render": False},
                {"default_visible": True, "volume_render": True, "hide_zero": True, "color": "#00aaff"},
            ],
        )
        # A box has no data, no cover and no TIFFs.
        self.assertEqual(box_files, [])
        self.assertEqual([cover["layer_id"] for cover in stored["cover_images"]], ["raw", "labels"])
        self.assertNotIn("boxes", plain)
        self.assertNotIn("color", plain["layers"][1]["rendering"])

    def test_command_line_adds_boxes_and_layer_colors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            raw, labels = root / "raw", root / "labels"
            _write_stack(raw, [np.zeros((40, 40), dtype=np.uint8)] * 3)
            _write_stack(labels, [np.ones((40, 40), dtype=np.uint8)] * 3)
            base = [
                "--dataset-name",
                "Marked",
                "--output-slug",
                "marked",
                "--voxel-size",
                "1,1,1",
                "--library-root",
                str(root / "ng"),
                "--layer",
                f"raw:image:{raw}",
                "--layer",
                f"labels:segmentation:{labels}",
            ]

            with patch("builtins.print"):
                convert_module.main(
                    [
                        *base,
                        "--box",
                        "crop:30,25,1:10,15,2",
                        "--box",
                        "inset:0,0,0:5,5,1",
                        "--layer-color",
                        "labels:#FF8800",
                    ]
                )
            loaded = read_manifest(manifest_path(root / "ng" / "marked"))
            errors = {}
            for expected, extra in {
                "name:x,y,z:w,h,d": ["--box", "crop:1,1,1:2,2"],
                "--box given twice for 'crop'": ["--box", "crop:0,0,0:1,1,1", "--box", "crop:1,1,1:1,1,1"],
                "--layer-color names no --layer: seg": ["--layer-color", "seg:#ff8800"],
                "--layer-color given twice for layer 'labels'": [
                    "--layer-color",
                    "labels:#ff8800",
                    "--layer-color",
                    "labels:#008800",
                ],
                "name:#RRGGBB": ["--layer-color", "labels"],
            }.items():
                with self.assertRaises(SystemExit) as raised, patch("builtins.print"):
                    convert_module.main([*base, "--overwrite", *extra])
                errors[expected] = str(raised.exception)
            # A color the validation refuses stops the conversion with its reason.
            with self.assertRaises(ValueError) as refused, patch("builtins.print"):
                convert_module.main([*base, "--overwrite", "--layer-color", "raw:#ff8800"])

        self.assertEqual(
            [(box["id"], box["offset_xyz"], box["shape_xyz"]) for box in loaded["boxes"]],
            [
                ("crop", {"x": 30, "y": 25, "z": 1}, {"x": 10, "y": 15, "z": 2}),
                ("inset", {"x": 0, "y": 0, "z": 0}, {"x": 5, "y": 5, "z": 1}),
            ],
        )
        self.assertEqual(loaded["layers"][1]["rendering"]["color"], "#ff8800")
        for expected, message in errors.items():
            self.assertIn(expected, message)
        self.assertIn("a color applies only to segmentation layers", str(refused.exception))

    def test_tiffs_are_copied_per_layer_when_asked(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            raw = root / "raw"
            _write_stack(raw, [np.full((40, 40), idx, dtype=np.uint8) for idx in range(3)])
            (raw / "roi.txt").write_text("not a TIFF")
            sources = sorted(raw.glob("*.tif*"))

            convert_dataset(
                _request(
                    root,
                    layers=[LayerInput(name="raw", kind="image", source_dir=str(raw))],
                    slug="with_tiffs",
                    include_tiffs=True,
                ),
                library_root=root / "ng",
                allowed_roots=[root],
            )

            package = root / "ng" / "with_tiffs"
            self.assertEqual(sorted(p.name for p in package.iterdir()), ["with_tiffs.zarr", "with_tiffs_tiff"])
            copies = sorted((package / "with_tiffs_tiff" / "raw").iterdir())
            # The layer's own TIFFs, by name and byte for byte; real copies, not links; nothing else.
            self.assertEqual([p.name for p in copies], [p.name for p in sources])
            for source, copy in zip(sources, copies, strict=True):
                self.assertEqual(copy.read_bytes(), source.read_bytes())
                self.assertFalse(copy.is_symlink())
                self.assertNotEqual(copy.stat().st_ino, source.stat().st_ino)
                self.assertEqual(copy.stat().st_nlink, 1)
            self.assertEqual(read_manifest(manifest_path(package))["status"], "ready")

    def test_metadata_is_not_a_layer_id(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            raw = root / "raw"
            _write_stack(raw, [np.zeros((8, 8), dtype=np.uint8)])
            result = validate_conversion_input(
                _request(root, layers=[LayerInput(name="metadata", kind="image", source_dir=str(raw))]),
                library_root=root / "ng",
                allowed_roots=[root],
            )
            self.assertFalse(result.valid)
            self.assertIn("reserved", result.reasons[0])


class NeuroglancerCoverTests(unittest.TestCase):
    def test_cover_contrast_ignores_the_no_data_mask(self) -> None:
        rng = np.random.default_rng(0)
        for mask_value in (255, 0):
            plane = rng.integers(60, 101, size=(64, 96)).astype(np.uint8)
            plane[:, :30] = mask_value
            cover = normalize_u8(plane)
            content = cover[:, 40:]
            self.assertLessEqual(int(content.min()), 5)
            self.assertGreaterEqual(int(content.max()), 250)
            self.assertTrue(np.all(cover[:, :30] == mask_value))

    def test_cover_contrast_stretches_uint16_content_without_its_mask(self) -> None:
        plane = np.full((64, 64), 65535, dtype=np.uint16)
        plane[8:56, 8:56] = np.linspace(1000, 2000, 48 * 48).reshape(48, 48).astype(np.uint16)
        cover = normalize_u8(plane)
        self.assertEqual(int(cover[8:56, 8:56].min()), 0)
        self.assertEqual(int(cover[8:56, 8:56].max()), 255)
        self.assertTrue(np.all(cover[:8] == 255))

    def test_cover_is_shrunk_smoothly_to_the_cover_size(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cover.png"
            plane = np.tile(np.arange(835, dtype=np.uint16) % 200 + 100, (373, 1))
            write_png_gray(path, plane)
            width, height = struct.unpack(">II", path.read_bytes()[16:24])
            self.assertEqual((width, height), (768, 343))
            small = Path(tmp) / "small.png"
            write_png_gray(small, plane[:300, :500])
            self.assertEqual(struct.unpack(">II", small.read_bytes()[16:24]), (500, 300))

    def test_cover_level_is_the_coarsest_spanning_the_cover_size(self) -> None:
        shapes = [(761, 2576, 6152), (381, 1288, 3076), (191, 644, 1538), (96, 322, 769), (48, 161, 385)]
        self.assertEqual(cover_level(shapes), 3)
        self.assertEqual(cover_level([(2, 66, 66), (1, 33, 33)]), 0)

    def test_regenerated_covers_match_the_conversion_covers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            raw = root / "raw"
            _write_stack(raw, [np.full((40, 40), 255, dtype=np.uint8) for _ in range(4)])
            for idx, path in enumerate(sorted(raw.iterdir())):
                plane = tifffile.imread(path)
                plane[5:35, 5:35] = np.arange(30 * 30).reshape(30, 30) % 40 + 60 + idx
                tifffile.imwrite(path, plane)
            manifest = convert_dataset(
                _request(root, layers=[LayerInput(name="raw", kind="image", source_dir=str(raw))], slug="covered"),
                library_root=root / "ng",
                allowed_roots=[root],
            )
            package = root / "ng" / "covered"
            original = {name: (zarr_root(package) / "metadata" / "cover" / name).read_bytes() for name in ("raw.png",)}
            for name in original:
                (zarr_root(package) / "metadata" / "cover" / name).write_bytes(b"stale")

            written = regenerate_dataset_covers(package, manifest)

            self.assertEqual([path.name for path in written], ["raw.png"])
            for name, data in original.items():
                self.assertEqual((zarr_root(package) / "metadata" / "cover" / name).read_bytes(), data)
            self.assertEqual(json.loads((manifest_path(package)).read_text(encoding="utf-8")), manifest)


class NeuroglancerOpenTests(unittest.TestCase):
    def test_open_uses_browser_public_base_url_for_sources(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            ds = root / "ds"
            ds.mkdir()
            write_manifest(
                manifest_path(ds),
                {
                    "schema_version": 2,
                    "dataset_id": "ds",
                    "slug": "ds",
                    "display_name": "DS",
                    "created_at": "2026-05-26T00:00:00Z",
                    "updated_at": "2026-05-26T00:00:00Z",
                    "status": "ready",
                    "voxel_size_nm_xyz": {"x": 5, "y": 5, "z": 1},
                    "shape_xyz": {"x": 8, "y": 8, "z": 2},
                    "layers": [
                        {
                            "id": "raw",
                            "name": "raw",
                            "kind": "image",
                            "relative_path": "raw",
                            "dtype": "uint8",
                            "shape_xyz": {"x": 8, "y": 8, "z": 2},
                            "multiscale_levels": 1,
                            "rendering": {"default_visible": True, "volume_render": False},
                        }
                    ],
                    "conversion": default_conversion_settings(),
                    "cover_images": [],
                },
            )
            with patch.dict(
                "os.environ",
                {
                    "FASTFIB_NEUROGLANCER_ROOT": str(root),
                    "FASTFIB_PUBLIC_BASE_URL": "http://backend.example.test:8000",
                },
                clear=False,
            ):
                body = open_endpoint(
                    OpenDatasetRequest(dataset_id="ds", layer_ids=["raw"], public_base_url="https://gui.example.test"),
                    _fake_request("POST"),
                )

        source = body["state"]["layers"][0]["source"]
        self.assertTrue(source["url"].startswith("https://gui.example.test/api/neuroglancer/data/ds/"))
        self.assertIn("|zarr3:", source["url"])
        self.assertEqual(source["subsources"], {"bounds": False})
        self.assertEqual(body["state"]["layout"], "4panel")
        self.assertNotIn("showSlices", body["state"])
        self.assertNotIn("crossSectionScale", body["state"])
        self.assertNotIn("projectionScale", body["state"])
        self.assertEqual(body["state"]["position"], [3.5, 3.5, 0.5])
        self.assertEqual(body["url"], "https://gui.example.test/neuroglancer/viewer?dataset_id=ds&layer_id=raw")
        self.assertLess(len(body["url"]), 100)
        self.assertNotIn("shader", body["url"])
        self.assertNotIn("http://backend.example.test:8000", body["url"])
        self.assertNotIn("http://backend.example.test:8000", source["url"])

    def test_open_with_empty_layer_list_returns_no_layers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            ds = root / "ds"
            ds.mkdir()
            write_manifest(
                manifest_path(ds),
                {
                    "schema_version": 2,
                    "dataset_id": "ds",
                    "slug": "ds",
                    "display_name": "DS",
                    "created_at": "2026-05-26T00:00:00Z",
                    "updated_at": "2026-05-26T00:00:00Z",
                    "status": "ready",
                    "voxel_size_nm_xyz": {"x": 1, "y": 1, "z": 1},
                    "shape_xyz": {"x": 8, "y": 8, "z": 2},
                    "layers": [
                        {
                            "id": "raw",
                            "name": "raw",
                            "kind": "image",
                            "relative_path": "raw",
                            "dtype": "uint8",
                            "shape_xyz": {"x": 8, "y": 8, "z": 2},
                            "multiscale_levels": 1,
                            "rendering": {"default_visible": True, "volume_render": False},
                        }
                    ],
                    "conversion": default_conversion_settings(),
                    "cover_images": [],
                },
            )
            with patch.dict("os.environ", {"FASTFIB_NEUROGLANCER_ROOT": str(root)}, clear=False):
                body = open_endpoint(OpenDatasetRequest(dataset_id="ds", layer_ids=[]), _fake_request("POST"))

        self.assertEqual(body["state"]["layers"], [])

    def test_viewer_state_colors_segmentations_and_draws_boxes(self) -> None:
        layer = {
            "id": "labels",
            "name": "labels",
            "kind": "segmentation",
            "relative_path": "labels",
            "dtype": "uint8",
            "shape_xyz": {"x": 4, "y": 4, "z": 2},
            "multiscale_levels": 1,
            "rendering": {"default_visible": True, "volume_render": True, "hide_zero": True, "color": "#ff8000"},
        }
        manifest = {
            "slug": "ds",
            "voxel_size_nm_xyz": {"x": 5, "y": 5, "z": 1},
            "shape_xyz": {"x": 8, "y": 8, "z": 2},
            "layers": [layer, {**layer, "id": "plain", "name": "plain", "rendering": {}}],
            "boxes": [
                {
                    "id": "crop",
                    "name": "crop",
                    "offset_xyz": {"x": 1, "y": 2, "z": 0},
                    "shape_xyz": {"x": 3, "y": 4, "z": 2},
                },
                {
                    "id": "other",
                    "name": "other",
                    "offset_xyz": {"x": 0, "y": 0, "z": 0},
                    "shape_xyz": {"x": 1, "y": 1, "z": 1},
                },
            ],
        }

        state = build_viewer_state(
            manifest,
            base_url="https://gui.example.test",
            layer_ids=["labels", "plain", "crop"],
            include_segmentation_volume=True,
        )

        by_name = {item["name"]: item for item in state["layers"]}
        self.assertEqual(list(by_name), ["labels", "labels_3d", "plain", "plain_3d", "crop"])
        self.assertEqual(by_name["labels"]["segmentDefaultColor"], "#ff8000")
        self.assertIn("vec4(1, 0.502, 0, opacity)", by_name["labels_3d"]["shader"])
        # Without a color, Neuroglancer colors each label itself and the 3D helper stays green.
        self.assertNotIn("segmentDefaultColor", by_name["plain"])
        self.assertIn("vec4(0, 0.85, 0.45, opacity)", by_name["plain_3d"]["shader"])
        # A box is an annotation layer in voxel coordinates, like the state's dimensions; unselected boxes are left out.
        self.assertEqual(
            by_name["crop"],
            {
                "type": "annotation",
                "name": "crop",
                "source": {"url": "local://annotations", "transform": {"outputDimensions": state["dimensions"]}},
                "annotations": [
                    {
                        "type": "axis_aligned_bounding_box",
                        "id": "crop",
                        "pointA": [1.0, 2.0, 0.0],
                        "pointB": [4.0, 6.0, 2.0],
                        "description": "crop",
                    }
                ],
            },
        )
        self.assertEqual(state["dimensions"], {"x": [5.0, "nm"], "y": [5.0, "nm"], "z": [1.0, "nm"]})

    def test_open_uses_requested_library_root_for_session_override(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            ds = root / "ds"
            ds.mkdir()
            write_manifest(
                manifest_path(ds),
                {
                    "schema_version": 2,
                    "dataset_id": "ds",
                    "slug": "ds",
                    "display_name": "DS",
                    "created_at": "2026-05-26T00:00:00Z",
                    "updated_at": "2026-05-26T00:00:00Z",
                    "status": "ready",
                    "voxel_size_nm_xyz": {"x": 1, "y": 1, "z": 1},
                    "shape_xyz": {"x": 8, "y": 8, "z": 2},
                    "layers": [
                        {
                            "id": "raw",
                            "name": "raw",
                            "kind": "image",
                            "relative_path": "raw",
                            "dtype": "uint8",
                            "shape_xyz": {"x": 8, "y": 8, "z": 2},
                            "multiscale_levels": 1,
                            "rendering": {"default_visible": True, "volume_render": False},
                        }
                    ],
                    "conversion": default_conversion_settings(),
                    "cover_images": [],
                },
            )

            body = open_endpoint(
                OpenDatasetRequest(
                    dataset_id="ds",
                    layer_ids=["raw"],
                    library_root=str(root),
                    public_base_url="https://gui.example.test",
                ),
                _fake_request("POST"),
            )

        source = body["state"]["layers"][0]["source"]
        parsed = urllib.parse.urlparse(body["url"])
        query = urllib.parse.parse_qs(parsed.query)
        self.assertEqual(query["library_root"], [str(root)])
        self.assertTrue(source["url"].startswith("https://gui.example.test/api/neuroglancer/data-root/"))
        self.assertIn("/ds/raw/|zarr3:", source["url"])


class NeuroglancerJobTests(unittest.TestCase):
    def setUp(self) -> None:
        with jobs_api._jobs_lock:
            jobs_api._jobs.clear()

    def test_neuroglancer_jobs_are_client_scoped_and_cancelable(self) -> None:
        now = int(time.time() * 1000)
        job = jobs_api.NeuroglancerConvertJobState(
            job_id="ng1",
            owner_client_id="client-1234",
            status="running",
            created_at_ms=now,
            finished_at_ms=None,
            processed=1,
            total=5,
            error=None,
            current="raw",
            dataset_id="ds",
            display_name="DS",
            library_root="/tmp/ng",
            output_dir="/tmp/ng/ds",
            layers=[{"name": "raw", "kind": "image", "source_dir": "/tmp/raw"}],
        )
        other = jobs_api.NeuroglancerConvertJobState(
            job_id="ng2",
            owner_client_id="other-client",
            status="running",
            created_at_ms=now,
            finished_at_ms=None,
            processed=0,
            total=1,
            error=None,
            current=None,
            dataset_id="other",
            display_name="Other",
            library_root="/tmp/ng",
            output_dir="/tmp/ng/other",
            layers=[],
        )
        with jobs_api._jobs_lock:
            jobs_api._jobs[job.job_id] = job
            jobs_api._jobs[other.job_id] = other

        listed = jobs_api.list_jobs(x_fastfib_clientid="client-1234")["jobs"]
        cancel = jobs_api.cancel_job(jobs_api.CancelJobRequest(job_id="ng1"), x_fastfib_clientid="client-1234")

        self.assertEqual(len(listed), 1)
        self.assertEqual(listed[0]["type"], "neuroglancer-convert")
        self.assertEqual(cancel["status"], "stopping")
        self.assertTrue(job.stop_event.is_set())

    def test_conversion_job_reuses_start_validation_without_rescanning(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            raw = root / "raw"
            _write_stack(raw, [np.zeros((8, 8), dtype=np.uint8)])
            request = _request(
                root, layers=[LayerInput(name="raw", kind="image", source_dir=str(raw))], slug="job_reuse"
            )
            library_root = root / "ng"
            validation = validate_conversion_input(request, library_root=library_root, allowed_roots=[root])
            now = int(time.time() * 1000)
            job = jobs_api.NeuroglancerConvertJobState(
                job_id="ng-job-reuse",
                owner_client_id="client-1234",
                status="running",
                created_at_ms=now,
                finished_at_ms=None,
                processed=0,
                total=0,
                error=None,
                current=None,
                dataset_id=request.output_slug,
                display_name=request.dataset_name,
                library_root=str(library_root),
                output_dir=str(validation.output_dir),
                layers=[],
            )

            with patch(
                "fastfib_server.neuroglancer.api.validate_conversion_input",
                side_effect=AssertionError("validation was repeated"),
            ):
                _run_conversion_job(job, request, library_root, [root], validation)

        self.assertEqual(job.status, "completed")
        self.assertEqual(job.current, "Ready")
        self.assertIsNone(job.error)

    def test_start_reuses_validation_token_after_metadata_edits(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            raw = root / "raw"
            library_root = root / "ng"
            _write_stack(raw, [np.zeros((8, 8), dtype=np.uint8)])
            payload = ConversionRequestModel(
                dataset_name="Dataset",
                output_slug="dataset",
                voxel_size_nm_xyz={"x": 1, "y": 1, "z": 1},
                layers=[{"name": "raw", "kind": "image", "source_dir": str(raw)}],
                library_root=str(library_root),
            )
            with patch("fastfib_server.neuroglancer.api._allowed_roots", return_value=[root]):
                validation_body = validate_endpoint(payload, x_fastfib_clientid="client-1234")
            token = validation_body["validationId"]
            updated = ConversionRequestModel(
                dataset_name="Renamed",
                output_slug="renamed",
                voxel_size_nm_xyz={"x": 7, "y": 8, "z": 9},
                layers=[{"name": "labels", "kind": "segmentation", "source_dir": str(raw)}],
                library_root=str(library_root),
                validation_id=token,
            )

            with (
                patch("fastfib_server.neuroglancer.api._allowed_roots", return_value=[root]),
                patch(
                    "fastfib_server.neuroglancer.api.validate_conversion_input",
                    side_effect=AssertionError("full validation was repeated"),
                ),
                patch("fastfib_server.neuroglancer.api.jobs_api.launch_or_queue_job") as launch,
            ):
                response = start_conversion_endpoint(updated, x_fastfib_clientid="client-1234", queue=True)

        self.assertEqual(response.status_code, 200)
        self.assertEqual(launch.call_count, 1)

    def test_layer_offsets_pass_from_the_request_to_validation_and_the_job(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            raw, crop = root / "raw", root / "crop"
            library_root = root / "ng"
            _write_stack(raw, [np.zeros((8, 8), dtype=np.uint8)] * 2)
            _write_stack(crop, [np.zeros((2, 3), dtype=np.uint8)])
            payload = ConversionRequestModel(
                dataset_name="Dataset",
                output_slug="dataset",
                voxel_size_nm_xyz={"x": 1, "y": 1, "z": 1},
                layers=[
                    {"name": "raw", "kind": "image", "source_dir": str(raw)},
                    {
                        "name": "crop",
                        "kind": "segmentation",
                        "source_dir": str(crop),
                        "offset_xyz": {"x": 5, "y": 6, "z": 1},
                    },
                ],
                library_root=str(library_root),
            )
            with patch("fastfib_server.neuroglancer.api._allowed_roots", return_value=[root]):
                body = validate_endpoint(payload, x_fastfib_clientid="client-1234")
                with patch("fastfib_server.neuroglancer.api.jobs_api.launch_or_queue_job") as launch:
                    start_conversion_endpoint(
                        payload.model_copy(update={"validation_id": body["validationId"]}),
                        x_fastfib_clientid="client-1234",
                        queue=True,
                    )

        self.assertTrue(body["valid"], body["reasons"])
        self.assertEqual([layer["xyzOffset"] for layer in body["layers"]], [[0, 0, 0], [5, 6, 1]])
        job = launch.call_args.args[0]
        self.assertEqual([layer["offset_xyz"] for layer in job.layers], [[0, 0, 0], [5, 6, 1]])
        # A request without offsets places every layer at the origin; negative offsets are refused.
        self.assertEqual(
            api_module._conversion_input(payload.model_copy(update={"layers": payload.layers[:1]}))
            .layers[0]
            .offset_xyz,
            (0, 0, 0),
        )
        with self.assertRaises(ValueError):
            ConversionRequestModel(
                dataset_name="Dataset",
                output_slug="dataset",
                voxel_size_nm_xyz={"x": 1, "y": 1, "z": 1},
                layers=[{"name": "raw", "kind": "image", "source_dir": "/data", "offset_xyz": {"x": -1}}],
            )

    def test_boxes_and_colors_pass_from_the_request_to_validation_and_the_job(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            raw = root / "raw"
            library_root = root / "ng"
            _write_stack(raw, [np.zeros((8, 8), dtype=np.uint8)] * 2)
            payload = ConversionRequestModel(
                dataset_name="Dataset",
                output_slug="dataset",
                voxel_size_nm_xyz={"x": 1, "y": 1, "z": 1},
                layers=[
                    {"name": "raw", "kind": "image", "source_dir": str(raw)},
                    {"name": "labels", "kind": "segmentation", "source_dir": str(raw), "color": "#12AB34"},
                ],
                boxes=[{"name": "crop", "offset_xyz": {"x": 1, "y": 2, "z": 0}, "size_xyz": {"x": 3, "y": 4, "z": 2}}],
                library_root=str(library_root),
            )
            with patch("fastfib_server.neuroglancer.api._allowed_roots", return_value=[root]):
                body = validate_endpoint(payload, x_fastfib_clientid="client-1234")
                with patch("fastfib_server.neuroglancer.api.jobs_api.launch_or_queue_job") as launch:
                    start_conversion_endpoint(
                        payload.model_copy(update={"validation_id": body["validationId"]}),
                        x_fastfib_clientid="client-1234",
                        queue=True,
                    )

        self.assertTrue(body["valid"], body["reasons"])
        self.assertEqual(body["boxes"], [{"name": "crop", "xyzOffset": [1, 2, 0], "xyzShape": [3, 4, 2]}])
        self.assertEqual([layer["color"] for layer in body["layers"]], [None, "#12ab34"])
        job = launch.call_args.args[0]
        self.assertEqual(job.boxes, [{"name": "crop", "offset_xyz": [1, 2, 0], "size_xyz": [3, 4, 2]}])
        self.assertEqual([layer["color"] for layer in job.layers], [None, "#12ab34"])
        self.assertEqual(job.details()["boxes"], job.boxes)
        # A request without boxes has none; a box needs a size of at least one voxel.
        self.assertEqual(api_module._conversion_input(payload.model_copy(update={"boxes": []})).boxes, ())
        with self.assertRaises(ValueError):
            ConversionRequestModel(
                dataset_name="Dataset",
                output_slug="dataset",
                voxel_size_nm_xyz={"x": 1, "y": 1, "z": 1},
                layers=[{"name": "raw", "kind": "image", "source_dir": "/data"}],
                boxes=[{"name": "crop", "size_xyz": {"x": 0, "y": 1, "z": 1}}],
            )


if __name__ == "__main__":
    unittest.main()
