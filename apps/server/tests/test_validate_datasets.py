from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import tifffile

from fastfib_server import validate_datasets as vd


def _write_tiff(path: Path, shape: tuple[int, int], value: int = 1, dtype: type = np.uint8) -> None:
    data = np.full(shape, value, dtype=dtype)
    tifffile.imwrite(path, data)


class ValidateDatasetsHelpersTests(unittest.TestCase):
    def test_list_top_level_tiffs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_tiff(root / "a.tif", (2, 2))
            _write_tiff(root / "b.tiff", (2, 2))
            (root / "nope.txt").write_text("x", encoding="utf-8")
            nested = root / "nested"
            nested.mkdir()
            _write_tiff(nested / "c.tif", (2, 2))

            listed = vd.list_top_level_tiffs(root)

        self.assertEqual({p.name for p in listed}, {"a.tif", "b.tiff"})


class ValidateDatasetsTests(unittest.TestCase):
    def test_validate_datasets_requires_paths(self) -> None:
        payload = vd.validate_datasets([])
        self.assertFalse(payload["valid"])
        self.assertIn("No dataset paths provided.", payload["reasons"])

    def test_validate_datasets_rejects_nul_path(self) -> None:
        payload = vd.validate_datasets(["bad\x00path"])
        self.assertFalse(payload["valid"])
        self.assertIn("Path is not a valid path (NUL byte).", payload["datasets"][0]["reasons"])

    def test_validate_datasets_requires_absolute_path_with_roots(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            roots = [Path(tmp).resolve()]
            payload = vd.validate_datasets(["relative/path"], allowed_roots=roots)

        self.assertFalse(payload["valid"])
        self.assertIn("Path must be absolute.", payload["datasets"][0]["reasons"])

    def test_validate_datasets_reports_empty_dataset(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dataset = Path(tmp) / "dataset"
            dataset.mkdir()
            payload = vd.validate_datasets([str(dataset)])

        self.assertFalse(payload["valid"])
        self.assertIn("contains no .tif/.tiff", payload["datasets"][0]["reasons"][0])

    def test_validate_datasets_reports_inconsistent_shape(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dataset = Path(tmp) / "dataset"
            dataset.mkdir()
            _write_tiff(dataset / "000.tif", (8, 8))
            _write_tiff(dataset / "001.tif", (9, 8))

            payload = vd.validate_datasets([str(dataset)], max_workers=2)

        self.assertFalse(payload["valid"])
        reasons = payload["datasets"][0]["reasons"]
        self.assertTrue(any("Inconsistent TIFF shape" in reason for reason in reasons))

    def test_validate_datasets_reports_dtype_and_requires_one_dtype(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            eight, sixteen, mixed = (Path(tmp) / name for name in ("eight", "sixteen", "mixed"))
            for folder in (eight, sixteen, mixed):
                folder.mkdir()
            _write_tiff(eight / "000.tif", (8, 8))
            _write_tiff(sixteen / "000.tif", (8, 8), dtype=np.uint16)
            _write_tiff(mixed / "000.tif", (8, 8))
            _write_tiff(mixed / "001.tif", (8, 8), dtype=np.uint16)

            same = vd.validate_datasets([str(eight), str(eight)], max_workers=2)
            across = vd.validate_datasets([str(eight), str(sixteen)], max_workers=2)
            within = vd.validate_datasets([str(mixed)], max_workers=2)

        self.assertTrue(same["valid"])
        self.assertEqual([item["dtype"] for item in same["datasets"]], ["uint8", "uint8"])
        self.assertFalse(across["valid"])
        self.assertTrue(all(item["valid"] for item in across["datasets"]))
        self.assertTrue(any("dtype mismatch across datasets" in reason for reason in across["reasons"]))
        self.assertFalse(within["valid"])
        self.assertTrue(any("Inconsistent TIFF dtype" in reason for reason in within["datasets"][0]["reasons"]))

    def test_each_step_accepts_its_own_types(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            folders = {}
            for dtype in ("uint8", "int8", "uint16", "int16", "float32", "float64", "uint32"):
                folder = Path(tmp) / dtype
                folder.mkdir()
                _write_tiff(folder / "000.tif", (8, 8), dtype=np.dtype(dtype).type)
                folders[dtype] = str(folder)

            def reasons(dtype: str, consumer: str) -> list[str]:
                payload = vd.validate_datasets([folders[dtype]], max_workers=1, consumer=consumer)
                self.assertEqual(payload["valid"], not payload["datasets"][0]["reasons"])
                return payload["datasets"][0]["reasons"]

            for dtype in ("uint8", "int8", "uint16", "int16", "float32"):
                self.assertEqual(reasons(dtype, "preprocess"), [])
            self.assertEqual(reasons("uint16", "align"), [])
            self.assertEqual(reasons("uint8", "denoise"), [])
            self.assertEqual(
                reasons("int16", "align"),
                ["int16 is int16; Align needs uint8 or uint16. Preprocess can convert it to uint16."],
            )
            self.assertEqual(
                reasons("float32", "align"),
                ["float32 is float32; Align needs uint8 or uint16. Preprocess can convert it to 8-bit or 16-bit."],
            )
            self.assertEqual(
                reasons("uint16", "denoise"),
                ["uint16 is uint16; Denoise needs uint8. Preprocess can convert it to 8-bit."],
            )
            for consumer in ("preprocess", "align", "denoise"):
                self.assertEqual(
                    reasons("float64", consumer),
                    [
                        "float64 is float64, which FastFIB does not support "
                        "(supported: uint8, int8, uint16, int16, float32)."
                    ],
                )
            self.assertIn("uint32 is uint32, which FastFIB does not support", reasons("uint32", "preprocess")[0])

    def test_page_and_colour_rules(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            previews, planes, colour = (Path(tmp) / name for name in ("previews", "planes", "colour"))
            for folder in (previews, planes, colour):
                folder.mkdir()
            for index in range(2):
                with tifffile.TiffWriter(previews / f"{index:03d}.tif") as writer:
                    writer.write(np.zeros((20, 30), dtype=np.uint8))
                    writer.write(np.zeros((10, 15), dtype=np.uint8), subfiletype=1)
            _write_tiff(planes / "000.tif", (8, 8))
            with tifffile.TiffWriter(planes / "001.tif") as writer:
                writer.write(np.zeros((8, 8), dtype=np.uint8))
                writer.write(np.zeros((8, 8), dtype=np.uint8))
            tifffile.imwrite(colour / "000.tif", np.zeros((8, 8, 3), dtype=np.uint8), photometric="rgb")

            def reasons(folder: Path, consumer: str) -> list[str]:
                return vd.validate_datasets([str(folder)], max_workers=1, consumer=consumer)["datasets"][0]["reasons"]

            # Preprocess reads Fibics-style reduced-resolution previews; Align and Denoise need one page.
            self.assertEqual(reasons(previews, "preprocess"), [])
            self.assertEqual(
                reasons(previews, "align"),
                [
                    "000.tif has 2 pages (e.g. reduced-resolution previews); Align needs one plane per TIFF. "
                    "Preprocess writes one."
                ],
            )
            self.assertEqual(
                reasons(planes, "preprocess"),
                ["001.tif has 2 full-resolution planes; FastFIB needs one plane per TIFF."],
            )
            self.assertEqual(
                reasons(colour, "denoise"),
                ["000.tif is a colour image (3 values per pixel); FastFIB needs grayscale."],
            )

    def test_validate_datasets_reports_preprocess_capabilities(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dataset = Path(tmp) / "dataset"
            dataset.mkdir()
            full = np.zeros((20, 30), dtype=np.uint8)
            reduced = np.zeros((10, 15), dtype=np.uint8)
            for index in range(2):
                with tifffile.TiffWriter(dataset / f"{index:03d}.tif") as writer:
                    writer.write(full)
                    writer.write(reduced, subfiletype=1)

            payload = vd.validate_datasets([str(dataset)], max_workers=2)

        capability = payload["datasets"][0]["preprocessCapabilities"]
        self.assertEqual(capability["reducedPage"]["status"], "available")
        self.assertEqual(capability["reducedPage"]["pageIndex"], 1)

    def test_validate_datasets_reports_raw_first_plane_corner_pixel(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dataset = Path(tmp) / "dataset"
            dataset.mkdir()
            first = np.zeros((8, 9), dtype=np.uint16)
            first[0, 0] = 255
            second = np.zeros((8, 9), dtype=np.uint16)
            tifffile.imwrite(dataset / "001.tif", second)
            tifffile.imwrite(dataset / "000.tif", first)

            payload = vd.validate_datasets([str(dataset)], max_workers=2)

        self.assertTrue(payload["valid"])
        self.assertEqual(payload["datasets"][0]["firstPixelValue"], 255)

    def test_validate_datasets_corner_pixel_hint_is_best_effort(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dataset = Path(tmp) / "dataset"
            dataset.mkdir()
            _write_tiff(dataset / "000.tif", (8, 8), value=255)

            with patch.object(vd, "_read_first_pixel_value", side_effect=RuntimeError("sample failed")):
                payload = vd.validate_datasets([str(dataset)], max_workers=1)

        self.assertTrue(payload["valid"])
        self.assertIsNone(payload["datasets"][0]["firstPixelValue"])

    def test_validate_datasets_round_down_shapes_tolerates_1px(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d1 = Path(tmp) / "d1"
            d2 = Path(tmp) / "d2"
            d1.mkdir()
            d2.mkdir()
            _write_tiff(d1 / "000.tif", (8, 8))
            _write_tiff(d1 / "001.tif", (9, 8))
            _write_tiff(d2 / "000.tif", (8, 8))
            _write_tiff(d2 / "001.tif", (8, 9))

            payload = vd.validate_datasets([str(d1), str(d2)], max_workers=2, round_down_shapes=True)

        self.assertTrue(payload["valid"])
        self.assertEqual(payload["reasons"], [])

    def test_validate_datasets_reports_xyz_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d1 = Path(tmp) / "d1"
            d2 = Path(tmp) / "d2"
            d1.mkdir()
            d2.mkdir()
            _write_tiff(d1 / "000.tif", (8, 8))
            _write_tiff(d1 / "001.tif", (8, 8))
            _write_tiff(d2 / "000.tif", (8, 8))

            payload = vd.validate_datasets([str(d1), str(d2)], max_workers=2)

        self.assertFalse(payload["valid"])
        self.assertTrue(any("XYZ shape mismatch" in reason for reason in payload["reasons"]))


if __name__ == "__main__":
    unittest.main()
