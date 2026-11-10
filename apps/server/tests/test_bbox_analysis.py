from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
import tifffile

from fastfib_server import bbox_analysis as ba


class BboxHelpersTests(unittest.TestCase):
    def test_parse_paths_from_argv_strips_empty(self) -> None:
        paths = ba._parse_paths_from_argv([" a.tif ", "", " b.tif"])
        self.assertEqual(paths, [Path("a.tif"), Path("b.tif")])

    def test_compress_bboxes_to_runs(self) -> None:
        runs = ba.compress_bboxes_to_runs(
            [
                (1, 2, 3, 4),
                (1, 2, 3, 4),
                None,
                None,
                (5, 6, 7, 8),
            ]
        )
        self.assertEqual(
            [r.to_dict() for r in runs],
            [
                {"kind": "bbox", "z0": 0, "z1": 2, "x0": 1, "y0": 2, "x1": 3, "y1": 4},
                {"kind": "empty", "z0": 2, "z1": 4, "x0": None, "y0": None, "x1": None, "y1": None},
                {"kind": "bbox", "z0": 4, "z1": 5, "x0": 5, "y0": 6, "x1": 7, "y1": 8},
            ],
        )


class BboxTiffTests(unittest.TestCase):
    def test_bbox_for_tiff_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "plane.tif"
            arr = np.zeros((8, 8), dtype=np.uint8)
            arr[2:6, 3:7] = 5
            tifffile.imwrite(path, arr)

            ba._init_worker(cval=0)
            bbox = ba._bbox_for_tiff_path(str(path))

        self.assertEqual(bbox, (3, 2, 7, 6))

    def test_bbox_for_tiff_path_honors_canonical_shape(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "plane.tif"
            arr = np.zeros((10, 10), dtype=np.uint8)
            arr[8:, 8:] = 9
            tifffile.imwrite(path, arr)

            ba._init_worker(cval=0, canonical_h=8, canonical_w=8)
            bbox = ba._bbox_for_tiff_path(str(path))

        self.assertIsNone(bbox)

    def test_bbox_for_tiff_path_uses_reduced_page_and_maps_with_margin(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "plane.tif"
            full = np.zeros((100, 120), dtype=np.uint8)
            reduced = np.zeros((10, 12), dtype=np.uint8)
            reduced[3:7, 4:9] = 5
            with tifffile.TiffWriter(path) as writer:
                writer.write(full)
                writer.write(reduced, subfiletype=1)

            ba._init_worker(cval=0, reduced_page_index=1, reduced_safety_margin=2)
            bbox = ba._bbox_for_tiff_path(str(path))

        self.assertEqual(bbox, (20, 10, 110, 90))

    def test_full_resolution_bbox_does_not_use_full_array_imread(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "plane.tif"
            arr = np.zeros((20, 24), dtype=np.uint8)
            arr[7:18, 4:21] = 9
            tifffile.imwrite(path, arr, rowsperstrip=2, compression="deflate")

            ba._init_worker(cval=0)
            with patch("fastfib_server.bbox_analysis.tifffile.imread", side_effect=AssertionError("full read")):
                bbox = ba._bbox_for_tiff_path(str(path))

        self.assertEqual(bbox, (4, 7, 21, 18))


class AnalyzeStackTests(unittest.TestCase):
    def test_analyze_tiff_stack_uses_pool_results(self) -> None:
        class FakePool:
            def __init__(self, *, initializer, initargs, **_: object) -> None:
                initializer(*initargs)

            def __enter__(self) -> "FakePool":
                return self

            def __exit__(self, exc_type, exc, tb) -> None:
                return None

            def imap(self, fn, iterable, chunksize=1):
                return [fn(value) for value in iterable]

        class FakeContext:
            def Pool(self, **kwargs):  # noqa: N802
                return FakePool(**kwargs)

        with tempfile.TemporaryDirectory() as tmp:
            p0 = Path(tmp) / "0.tif"
            p1 = Path(tmp) / "1.tif"
            p2 = Path(tmp) / "2.tif"
            arr0 = np.zeros((6, 6), dtype=np.uint8)
            arr1 = np.zeros((6, 6), dtype=np.uint8)
            arr2 = np.zeros((6, 6), dtype=np.uint8)
            arr0[1:3, 2:5] = 10
            arr1[1:3, 2:5] = 10
            arr2[4:6, 0:2] = 10
            tifffile.imwrite(p0, arr0)
            tifffile.imwrite(p1, arr1)
            tifffile.imwrite(p2, arr2)

            with patch("multiprocessing.get_context", return_value=FakeContext()):
                runs = ba.analyze_tiff_stack([p0, p1, p2], cval=0, workers=2, chunksize=1)

        self.assertEqual(
            [r.to_dict() for r in runs],
            [
                {"kind": "bbox", "z0": 0, "z1": 2, "x0": 2, "y0": 1, "x1": 5, "y1": 3},
                {"kind": "bbox", "z0": 2, "z1": 3, "x0": 0, "y0": 4, "x1": 2, "y1": 6},
            ],
        )

    def test_main_prints_json_payload(self) -> None:
        fake_runs = [ba.BBoxRun(z0=0, z1=2, bbox=(1, 2, 3, 4))]
        out = io.StringIO()
        with patch("fastfib_server.bbox_analysis.analyze_tiff_stack", return_value=fake_runs):
            with redirect_stdout(out):
                ba.main(["a.tif", "b.tif", "--pretty"])
        payload = json.loads(out.getvalue())
        self.assertEqual(payload["count"], 1)
        self.assertEqual(payload["runs"][0]["x0"], 1)


if __name__ == "__main__":
    unittest.main()
