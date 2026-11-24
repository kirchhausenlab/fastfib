from __future__ import annotations

import json
import math
import os
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy import ndimage
import tifffile

from fastfib.outputs import mark_output
from fastfib_server import intensity, masking, roi_save


def _write_tiff(path: Path, array: np.ndarray) -> None:
    tifffile.imwrite(path, array)


def _make_dataset(root: Path, name: str, count: int = 2) -> Path:
    dataset = root / name
    dataset.mkdir(parents=True, exist_ok=True)
    for i in range(count):
        arr = np.arange(0, 64, dtype=np.uint8).reshape(8, 8) + i
        _write_tiff(dataset / f"{i:03d}.tif", arr)
    return dataset


class RoiSaveHelperTests(unittest.TestCase):
    def test_is_safe_save_to_name(self) -> None:
        self.assertTrue(roi_save.is_safe_save_to_name("good_name"))
        self.assertFalse(roi_save.is_safe_save_to_name(""))
        self.assertFalse(roi_save.is_safe_save_to_name(".."))
        self.assertFalse(roi_save.is_safe_save_to_name("bad/name"))
        self.assertFalse(roi_save.is_safe_save_to_name("bad\\name"))

    def test_mask_cval_parsing_and_range(self) -> None:
        self.assertIsNone(masking.parse_mask_cval(None))
        self.assertIsNone(masking.parse_mask_cval(" none "))
        self.assertTrue(math.isnan(masking.parse_mask_cval("NaN")))
        self.assertEqual(masking.parse_mask_cval("255"), 255.0)
        masking.check_mask_cval(-999.0, np.dtype(np.int16))
        masking.check_mask_cval(1.5, np.dtype(np.float32))
        for cval, dtype in ((-5.0, np.uint8), (999.0, np.uint8), (1.5, np.uint16), (math.nan, np.uint8)):
            with self.subTest(cval=cval, dtype=dtype), self.assertRaises(ValueError):
                masking.check_mask_cval(cval, np.dtype(dtype))
        floats = np.array([1.0, np.nan, np.inf, 4.0], dtype=np.float32)
        np.testing.assert_array_equal(masking.masked_pixels(floats, None), [False, True, True, False])
        np.testing.assert_array_equal(masking.masked_pixels(floats, 4.0), [False, True, True, True])
        self.assertIsNone(masking.masked_pixels(np.arange(3, dtype=np.uint8), None))

    def test_read_tiff_crop_uses_windowed_selection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "plane.tif"
            source = np.arange(100, dtype=np.uint8).reshape(10, 10)
            _write_tiff(path, source)
            crop = roi_save._read_tiff_crop(path, roi_y=slice(2, 8), roi_x=slice(3, 9))
        np.testing.assert_array_equal(crop, source[2:8, 3:9])


class RoiSavePlanTests(unittest.TestCase):
    def test_build_save_plans_and_write_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = _make_dataset(root, "src", count=3)
            save_dir = root / "save"
            save_dir.mkdir()
            roi = roi_save.RoiBounds(x0=0, x1=8, y0=0, y1=8, z0=0, z1=2)

            plans = roi_save.build_save_plans(
                [(src, "out")],
                save_dir=save_dir,
                roi=roi,
                invert_lut=False,
                overwrite=False,
                round_down_shapes=True,
                copy_metadata_risky=False,
            )
            self.assertEqual(len(plans), 1)
            plan = plans[0]
            self.assertEqual(len(plan.tiff_paths), 2)
            self.assertEqual(plan.canonical_shape2d, (8, 8))
            # Planning makes no folder: the save does, once its checks have passed.
            self.assertFalse(plan.output_dir.exists())
            plan.output_dir.mkdir()
            record_dir = root / "save" / "fastfib" / "out"
            record_dir.mkdir(parents=True)

            roi_save.write_roi_metadata_txt(
                plan,
                record_dir,
                roi=roi,
                invert_lut=False,
                copy_metadata_risky=False,
                mask_cval=0.0,
                added_padding=0,
                conversion={"output_dtype": "uint8"},
                workers_used=2,
                elapsed_ms=123,
            )
            # In the record, not among the output's slices.
            self.assertFalse((plan.output_dir / "roi.txt").exists())
            payload = json.loads((record_dir / "roi.txt").read_text(encoding="utf-8"))
            self.assertEqual(payload["save_to"], "out")
            self.assertEqual(payload["workers_used"], 2)
            self.assertEqual(payload["interpolate_x"], 1.0)
            self.assertEqual(payload["interpolate_y"], 1.0)
            self.assertEqual(payload["mask_cval"], "0")
            self.assertEqual(payload["input_dtype"], "uint8")
            self.assertEqual(payload["conversion"], {"output_dtype": "uint8"})

    def test_build_save_plans_rejects_invalid_z(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = _make_dataset(root, "src", count=2)
            save_dir = root / "save"
            save_dir.mkdir()
            roi = roi_save.RoiBounds(x0=0, x1=8, y0=0, y1=8, z0=0, z1=5)

            with self.assertRaises(ValueError):
                roi_save.build_save_plans(
                    [(src, "out")],
                    save_dir=save_dir,
                    roi=roi,
                    invert_lut=False,
                    overwrite=False,
                    round_down_shapes=False,
                    copy_metadata_risky=False,
                )

    def test_prepare_dataset_rejects_out_of_bounds_roi(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = _make_dataset(root, "src", count=1)
            save_dir = root / "save"
            save_dir.mkdir()
            roi = roi_save.RoiBounds(x0=0, x1=8, y0=0, y1=8, z0=0, z1=1)
            plan = roi_save.build_save_plans(
                [(src, "out")],
                save_dir=save_dir,
                roi=roi,
                invert_lut=False,
                overwrite=False,
                round_down_shapes=False,
                copy_metadata_risky=False,
            )[0]

            bad_roi = roi_save.RoiBounds(x0=0, x1=99, y0=0, y1=8, z0=0, z1=1)
            with self.assertRaises(ValueError):
                roi_save._prepare_datasets(
                    [plan],
                    roi=bad_roi,
                    invert_lut=False,
                    mask_cval=0,
                    added_padding=0,
                )

    def test_build_save_plans_decodes_all_inputs_before_creating_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            first = _make_dataset(root, "first", count=1)
            second = _make_dataset(root, "second", count=1)
            save_dir = root / "save"
            save_dir.mkdir()
            roi = roi_save.RoiBounds(x0=0, x1=8, y0=0, y1=8, z0=0, z1=1)
            real_preflight = roi_save._preflight_tiff_decode

            def fail_second(path: Path, *, expected_dtype: np.dtype, roi: roi_save.RoiBounds) -> None:
                if path.parent == second:
                    raise ValueError("decode unavailable")
                real_preflight(path, expected_dtype=expected_dtype, roi=roi)

            with (
                patch("fastfib_server.roi_save._preflight_tiff_decode", side_effect=fail_second),
                self.assertRaisesRegex(ValueError, "decode unavailable"),
            ):
                roi_save.build_save_plans(
                    [(first, "out-first"), (second, "out-second")],
                    save_dir=save_dir,
                    roi=roi,
                    invert_lut=False,
                    overwrite=False,
                    round_down_shapes=False,
                    copy_metadata_risky=False,
                )

            self.assertFalse((save_dir / "out-first").exists())
            self.assertFalse((save_dir / "out-second").exists())


class RoiSaveExecutionTests(unittest.TestCase):
    def test_an_output_cannot_be_or_hold_an_input(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            src = _make_dataset(root, "src")
            roi = roi_save.RoiBounds(x0=0, x1=4, y0=0, y1=4, z0=0, z1=1)
            for save_dir, save_to in ((root, "src"), (src, "out"), (root.parent, root.name)):
                with self.subTest(save_dir=save_dir, save_to=save_to):
                    with self.assertRaisesRegex(ValueError, "must not contain or lie inside an input folder"):
                        roi_save.build_save_plans(
                            [(src, save_to)],
                            save_dir=save_dir,
                            roi=roi,
                            invert_lut=False,
                            overwrite=True,
                            round_down_shapes=False,
                            copy_metadata_risky=False,
                        )
            self.assertEqual(len(list(src.glob("*.tif"))), 2)

    def test_a_failed_slice_raises_and_leaves_the_stop_event_to_the_caller(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = _make_dataset(root, "src")
            save_dir = root / "save"
            save_dir.mkdir()
            roi = roi_save.RoiBounds(x0=0, x1=4, y0=0, y1=4, z0=0, z1=2)
            plans = roi_save.build_save_plans(
                [(src, "out")],
                save_dir=save_dir,
                roi=roi,
                invert_lut=False,
                overwrite=False,
                round_down_shapes=False,
                copy_metadata_risky=False,
            )
            stop_event = threading.Event()

            def broken_progress(*_args) -> None:
                raise RuntimeError("progress boom")

            with self.assertRaisesRegex(RuntimeError, "progress boom"):
                roi_save.save_roi_fast(
                    plans,
                    roi=roi,
                    invert_lut=False,
                    mask_cval=None,
                    added_padding=0,
                    stop_event=stop_event,
                    on_progress=broken_progress,
                    max_workers=1,
                )
            # The stop event means "stopped by its owner"; a failure does not set it.
            self.assertFalse(stop_event.is_set())

    def test_save_roi_fast_writes_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = _make_dataset(root, "src", count=3)
            save_dir = root / "save"
            save_dir.mkdir()
            roi = roi_save.RoiBounds(x0=1, x1=7, y0=2, y1=8, z0=0, z1=3)
            plan = roi_save.build_save_plans(
                [(src, "out")],
                save_dir=save_dir,
                roi=roi,
                invert_lut=False,
                overwrite=False,
                round_down_shapes=False,
                copy_metadata_risky=False,
            )[0]

            progress: list[tuple[int, int, str]] = []

            def on_progress(dataset_idx: int, delta: int, src_path: Path) -> None:
                progress.append((dataset_idx, delta, src_path.name))

            roi_save.save_roi_fast(
                [plan],
                roi=roi,
                invert_lut=False,
                mask_cval=0,
                added_padding=1,
                stop_event=threading.Event(),
                on_progress=on_progress,
                max_workers=2,
            )

            out_files = sorted(plan.output_dir.glob("*.tif"))
            self.assertEqual(len(out_files), 3)
            with tifffile.TiffFile(out_files[0]) as tif:
                arr = tif.asarray()
            # ROI 6x6 with padding 1 on each side.
            self.assertEqual(arr.shape, (8, 8))
            self.assertTrue(progress)

    def test_save_roi_fast_interpolates_before_padding_and_preserves_dtype(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "src"
            src.mkdir(parents=True, exist_ok=True)
            source = np.array([[0, 10], [20, 30]], dtype=np.uint16)
            _write_tiff(src / "000.tif", source)
            save_dir = root / "save"
            save_dir.mkdir()
            roi = roi_save.RoiBounds(x0=0, x1=2, y0=0, y1=2, z0=0, z1=1)
            plan = roi_save.build_save_plans(
                [(src, "out")],
                save_dir=save_dir,
                roi=roi,
                invert_lut=False,
                overwrite=False,
                round_down_shapes=False,
                copy_metadata_risky=False,
            )[0]

            roi_save.save_roi_fast(
                [plan],
                roi=roi,
                invert_lut=False,
                mask_cval=7,
                added_padding=1,
                interpolate_x=2.0,
                interpolate_y=1.0,
                stop_event=threading.Event(),
                max_workers=1,
            )

            with tifffile.TiffFile(plan.output_dir / "000.tif") as tif:
                arr = tif.asarray()

            expected = ndimage.zoom(
                source.astype(np.float32),
                (1.0, 2.0),
                order=1,
                mode="nearest",
                prefilter=False,
                output=np.float32,
            )
            np.rint(expected, out=expected)
            expected = expected.astype(np.uint16)

            self.assertEqual(arr.dtype, source.dtype)
            self.assertEqual(arr.shape, (4, 6))
            np.testing.assert_array_equal(arr[1:3, 1:5], expected)
            # Padding is masked, and masked pixels take the 16-bit mask value whatever the cval.
            for edge in (arr[0, :], arr[-1, :], arr[:, 0], arr[:, -1]):
                self.assertTrue(np.all(edge == 65535))

    def test_uint16_to_8_bit_stretches_the_window_of_valid_pixels(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "src"
            src.mkdir()
            # 16-bit data using only a small part of the range; 7 is the mask.
            source = np.array([[100, 7], [550, 1000]], dtype=np.uint16)
            _write_tiff(src / "000.tif", source)
            save_dir = root / "save"
            save_dir.mkdir()
            roi = roi_save.RoiBounds(x0=0, x1=2, y0=0, y1=2, z0=0, z1=1)
            plan = roi_save.build_save_plans(
                [(src, "out")],
                save_dir=save_dir,
                roi=roi,
                invert_lut=False,
                overwrite=False,
                round_down_shapes=False,
                copy_metadata_risky=False,
                mask_cval=7.0,
            )[0]

            result = roi_save.save_roi_fast(
                [plan],
                roi=roi,
                invert_lut=False,
                mask_cval=7.0,
                added_padding=1,
                output_bits=8,
                window_quantiles=(0.0, 1.0),
                stop_event=threading.Event(),
                max_workers=1,
            )

            out = tifffile.imread(plan.output_dir / "000.tif")
        self.assertEqual(out.dtype, np.dtype(np.uint8))
        np.testing.assert_array_equal(out[1:3, 1:3], [[0, 255], [127, 254]])
        self.assertTrue(np.all(out[0, :] == 255))
        window = result.conversions[0]["window"]
        self.assertEqual((window["lo"], window["hi"]), (100.0, 1000.0))
        self.assertEqual(window["valid_pixels"], 3)

    def test_save_roi_fast_reads_lzw_compressed_input(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "src"
            src.mkdir()
            source = np.arange(64, dtype=np.uint16).reshape(8, 8)
            tifffile.imwrite(src / "000.tif", source, compression="lzw")
            save_dir = root / "save"
            save_dir.mkdir()
            roi = roi_save.RoiBounds(x0=1, x1=7, y0=1, y1=7, z0=0, z1=1)
            plan = roi_save.build_save_plans(
                [(src, "out")],
                save_dir=save_dir,
                roi=roi,
                invert_lut=False,
                overwrite=False,
                round_down_shapes=False,
                copy_metadata_risky=False,
            )[0]

            roi_save.save_roi_fast(
                [plan],
                roi=roi,
                invert_lut=False,
                mask_cval=0,
                added_padding=0,
                stop_event=threading.Event(),
                max_workers=1,
            )

            np.testing.assert_array_equal(tifffile.imread(plan.output_dir / "000.tif"), source[1:7, 1:7])


class CopiedSliceTests(unittest.TestCase):
    def test_a_copied_slice_keeps_the_source_times_but_gets_new_file_permissions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "src"
            src.mkdir()
            source_file = src / "000.tif"
            tifffile.imwrite(source_file, np.arange(64, dtype=np.uint8).reshape(8, 8))
            os.utime(source_file, (1_000_000_000, 1_000_000_000))
            source_file.chmod(0o440)
            (root / "save").mkdir()
            roi = roi_save.RoiBounds(x0=0, x1=8, y0=0, y1=8, z0=0, z1=1)
            plan = roi_save.build_save_plans(
                [(src, "out")],
                save_dir=root / "save",
                roi=roi,
                invert_lut=False,
                overwrite=False,
                round_down_shapes=False,
                copy_metadata_risky=False,
                mask_cval=255,
            )[0]
            umask = os.umask(0o002)
            try:
                roi_save.save_roi_fast(
                    [plan],
                    roi=roi,
                    invert_lut=False,
                    mask_cval=255,
                    added_padding=0,
                    stop_event=threading.Event(),
                    max_workers=1,
                )
            finally:
                os.umask(umask)
            copied = plan.output_dir / "000.tif"
            self.assertEqual(copied.read_bytes(), source_file.read_bytes())
            self.assertEqual(copied.stat().st_mtime, 1_000_000_000)
            # Writable by the group under umask 002 (and by everyone under the server's --world-writable).
            self.assertEqual(copied.stat().st_mode & 0o777, 0o664)


def _save(source: np.ndarray, **options) -> tuple[np.ndarray, roi_save.RoiSaveResult, roi_save.DatasetSavePlan]:
    """Save one plane through the whole Preprocess path; returns the output, the result and the plan."""
    tmp = tempfile.mkdtemp()
    root = Path(tmp)
    src = root / "src"
    src.mkdir()
    tifffile.imwrite(src / "000.tif", source, **options.pop("write", {}))
    save_dir = root / "save"
    save_dir.mkdir()
    h, w = source.shape
    roi = roi_save.RoiBounds(x0=0, x1=w, y0=0, y1=h, z0=0, z1=1)
    plan = roi_save.build_save_plans(
        [(src, "out")],
        save_dir=save_dir,
        roi=roi,
        invert_lut=options.get("invert_lut", False),
        overwrite=False,
        round_down_shapes=False,
        copy_metadata_risky=options.pop("copy_metadata_risky", False),
        mask_cval=options.get("mask_cval"),
    )[0]
    result = roi_save.save_roi_fast(
        [plan],
        roi=roi,
        invert_lut=options.pop("invert_lut", False),
        mask_cval=options.pop("mask_cval", None),
        added_padding=options.pop("added_padding", 0),
        stop_event=threading.Event(),
        max_workers=1,
        **options,
    )
    return tifffile.imread(plan.output_dir / "000.tif"), result, plan


class ConversionTests(unittest.TestCase):
    def test_exact_rows_of_the_mapping_table(self) -> None:
        cases = [
            # dtype, bits, invert, input values, expected outputs
            (np.uint8, 8, False, [0, 100, 254, 255], [0, 100, 254, 254]),
            (np.uint8, 8, True, [0, 1, 100, 255], [254, 254, 155, 0]),
            (np.int8, 8, False, [-128, 0, 126, 127], [0, 128, 254, 254]),
            (np.int8, 8, True, [-128, 0, 127], [254, 127, 0]),
            (np.uint8, 16, False, [0, 1, 254, 255], [0, 257, 65278, 65534]),
            (np.uint8, 16, True, [0, 255], [65534, 0]),
            (np.int8, 16, False, [-128, 0], [0, 257 * 128]),
            (np.uint16, 16, False, [0, 1000, 65535], [0, 1000, 65534]),
            (np.uint16, 16, True, [0, 65535], [65534, 0]),
            (np.int16, 16, False, [-32768, 0, 32767], [0, 32768, 65534]),
            (np.int16, 16, True, [-32768, 32767], [65534, 0]),
        ]
        for dtype, bits, invert, values, expected in cases:
            with self.subTest(dtype=np.dtype(dtype).name, bits=bits, invert=invert):
                mapping = intensity.plan_mapping(np.dtype(dtype), bits, invert=invert, window=None)
                final, _ = intensity.integer_tables(mapping, None)
                index = intensity.table_index(np.array(values, dtype=dtype))
                np.testing.assert_array_equal(final[index], expected)

    def test_saturated_pixels_move_down_one_level_and_are_counted(self) -> None:
        source = np.array([[0, 255], [255, 10]], dtype=np.uint8)
        out, result, _ = _save(source, mask_cval=None)
        np.testing.assert_array_equal(out, [[0, 254], [254, 10]])
        self.assertEqual(result.conversions[0]["saturated_pixels_moved_down"], 2)
        # With the cval at 0 and Invert LUT, the black mask becomes 255 and nothing saturates.
        out, result, _ = _save(source, mask_cval=0.0, invert_lut=True)
        np.testing.assert_array_equal(out, [[255, 0], [0, 245]])
        self.assertEqual(result.conversions[0]["saturated_pixels_moved_down"], 0)

    def test_resize_masks_every_pixel_whose_support_touches_the_mask(self) -> None:
        source = np.full((6, 6), 100, dtype=np.uint8)
        source[2, 2] = 0
        out, _, _ = _save(source, mask_cval=0.0, interpolate_x=1.5, interpolate_y=1.5)
        values = source.astype(np.float32)
        values[2, 2] = np.nan
        zoomed = ndimage.zoom(values, (1.5, 1.5), order=1, mode="nearest", prefilter=False)
        np.testing.assert_array_equal(out == 255, np.isnan(zoomed))
        self.assertGreater(int((out == 255).sum()), 1)
        self.assertTrue(np.all(out[out != 255] == 100))

    def test_float32_input_uses_its_window_and_masks_non_finite_pixels(self) -> None:
        source = np.array([[1000.0, 1000.5], [np.nan, 1001.0]], dtype=np.float32)
        out, result, _ = _save(source, mask_cval=None, output_bits=16, window_quantiles=(0.0, 1.0))
        self.assertEqual(out.dtype, np.dtype(np.uint16))
        np.testing.assert_array_equal(out, [[0, 32767], [65535, 65534]])
        self.assertEqual(result.conversions[0]["window"]["lo"], 1000.0)
        self.assertEqual(result.conversions[0]["window"]["hi"], 1001.0)

    def test_window_failures_are_explicit(self) -> None:
        with self.assertRaisesRegex(ValueError, "every pixel is masked"):
            _save(np.full((2, 2), 9, dtype=np.uint16), mask_cval=9.0, output_bits=8)
        with self.assertRaisesRegex(ValueError, "window is empty"):
            _save(np.full((2, 2), 9, dtype=np.uint16), mask_cval=None, output_bits=8)

    def test_overwrite_keeps_the_old_output_when_the_window_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "src"
            src.mkdir()
            _write_tiff(src / "000.tif", np.full((2, 2), 9, dtype=np.uint16))
            old = root / "save" / "out"
            old.mkdir(parents=True)
            mark_output(old, "roi")
            (old / "keep.txt").write_text("previous result")
            roi = roi_save.RoiBounds(x0=0, x1=2, y0=0, y1=2, z0=0, z1=1)
            plans = roi_save.build_save_plans(
                [(src, "out")],
                save_dir=root / "save",
                roi=roi,
                invert_lut=False,
                overwrite=True,
                round_down_shapes=False,
                copy_metadata_risky=False,
            )
            with self.assertRaisesRegex(ValueError, "window is empty"):
                roi_save.save_roi_fast(
                    plans,
                    roi=roi,
                    invert_lut=False,
                    mask_cval=None,
                    added_padding=0,
                    output_bits=8,
                    overwrite=True,
                    stop_event=threading.Event(),
                    max_workers=1,
                )
            self.assertEqual((old / "keep.txt").read_text(), "previous result")

    def test_copied_fibics_metadata_follows_the_new_mask_value(self) -> None:
        xml = (
            "<Fibics><Application><SupportsTransparency>True</SupportsTransparency>"
            "<TransparentPixelValue>0</TransparentPixelValue></Application></Fibics>"
        )
        out, _, plan = _save(
            np.array([[0, 5], [6, 7]], dtype=np.uint8),
            mask_cval=0.0,
            invert_lut=True,
            copy_metadata_risky=True,
            write={"extratags": [(51023, "s", 0, xml, False), (281, "H", 1, 7, False)]},
        )
        with tifffile.TiffFile(plan.output_dir / "000.tif") as tif:
            tags = tif.pages[0].tags
            self.assertIn("<TransparentPixelValue>255</TransparentPixelValue>", tags[51023].value)
            self.assertNotIn(281, tags)

    def test_an_unchanged_plane_is_copied_never_linked(self) -> None:
        source = np.array([[255, 5], [6, 7]], dtype=np.uint8)
        _, _, plan = _save(source, mask_cval=255.0)
        saved, original = plan.output_dir / "000.tif", plan.tiff_paths[0]
        # Nothing changes in this save, so the file is taken as it is, but as a separate file.
        self.assertEqual(saved.read_bytes(), original.read_bytes())
        self.assertNotEqual(os.stat(saved).st_ino, os.stat(original).st_ino)
        self.assertEqual(os.stat(original).st_nlink, 1)
        tifffile.imwrite(saved, np.zeros((2, 2), dtype=np.uint8))
        np.testing.assert_array_equal(tifffile.imread(original), source)

    def test_overwrite_replaces_a_save_roi_output_and_nothing_else(self) -> None:
        from fastfib.outputs import OutputNotReplaceable, marked_kind

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "src"
            src.mkdir()
            _write_tiff(src / "000.tif", np.arange(4, dtype=np.uint8).reshape(2, 2))
            save_dir = root / "save"
            save_dir.mkdir()
            roi = roi_save.RoiBounds(x0=0, x1=2, y0=0, y1=2, z0=0, z1=1)

            def save(name: str) -> Path:
                plans = roi_save.build_save_plans(
                    [(src, name)],
                    save_dir=save_dir,
                    roi=roi,
                    invert_lut=False,
                    overwrite=True,
                    round_down_shapes=False,
                    copy_metadata_risky=False,
                )
                roi_save.save_roi_fast(
                    plans,
                    roi=roi,
                    invert_lut=False,
                    mask_cval=None,
                    added_padding=0,
                    overwrite=True,
                    stop_event=threading.Event(),
                    max_workers=1,
                )
                return plans[0].output_dir

            out = save("out")
            self.assertEqual(marked_kind(out), "roi")
            (out / "left_over.tif").write_bytes(b"from the first save")
            save("out")
            self.assertFalse((out / "left_over.tif").exists())
            self.assertTrue((out / "000.tif").is_file())

            foreign = save_dir / "my_raw_data"
            foreign.mkdir()
            (foreign / "raw_0001.tif").write_bytes(b"raw")
            with self.assertRaisesRegex(OutputNotReplaceable, "was not written by FastFIB"):
                save("my_raw_data")
            self.assertEqual([p.name for p in foreign.iterdir()], ["raw_0001.tif"])

    def test_round_down_uses_the_smallest_plane_of_the_stack(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "src"
            src.mkdir()
            # The first plane is the largest: its shape alone would let an ROI run past the others.
            for index, shape in enumerate(((8, 8), (7, 8), (8, 7))):
                _write_tiff(src / f"{index:03d}.tif", np.zeros(shape, dtype=np.uint8))
            (root / "save").mkdir()

            def plans(x1: int, y1: int, name: str = "out"):
                return roi_save.build_save_plans(
                    [(src, name)],
                    save_dir=root / "save",
                    roi=roi_save.RoiBounds(x0=0, x1=x1, y0=0, y1=y1, z0=0, z1=3),
                    invert_lut=False,
                    overwrite=False,
                    round_down_shapes=True,
                    copy_metadata_risky=False,
                )

            plan = plans(7, 7)[0]
            self.assertEqual(plan.canonical_shape2d, (7, 7))
            roi = roi_save.RoiBounds(x0=0, x1=7, y0=0, y1=7, z0=0, z1=3)
            roi_save.save_roi_fast(
                [plan],
                roi=roi,
                invert_lut=False,
                mask_cval=None,
                added_padding=0,
                stop_event=threading.Event(),
                max_workers=1,
            )
            for index in range(3):
                self.assertEqual(tifffile.imread(plan.output_dir / f"{index:03d}.tif").shape, (7, 7))
            with self.assertRaisesRegex(ValueError, "exceeds canonical shape 7x7"):
                roi_save.save_roi_fast(
                    plans(8, 8, "too_large"),
                    roi=roi_save.RoiBounds(x0=0, x1=8, y0=0, y1=8, z0=0, z1=3),
                    invert_lut=False,
                    mask_cval=None,
                    added_padding=0,
                    stop_event=threading.Event(),
                    max_workers=1,
                )


if __name__ == "__main__":
    unittest.main()
