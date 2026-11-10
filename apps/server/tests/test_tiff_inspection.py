from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import tifffile

from fastfib_server.tiff_inspection import (
    TiffPreprocessInfo,
    inspect_tiff_preprocess_info,
    summarize_preprocess_infos,
)


def _fibics_xml(*, width: int, height: int, cval: int, bbox: tuple[int, int, int, int]) -> str:
    x0, y0, x1, y1 = bbox
    return (
        '<Fibics version="1.0"><Application>'
        "<SupportsTransparency>true</SupportsTransparency>"
        f"<TransparentPixelValue>{cval}</TransparentPixelValue>"
        "</Application><Image>"
        f"<Width>{width}</Width><Height>{height}</Height>"
        f"<BoundingBox.Left>{x0}</BoundingBox.Left>"
        f"<BoundingBox.Right>{x1 - 1}</BoundingBox.Right>"
        f"<BoundingBox.Top>{y0}</BoundingBox.Top>"
        f"<BoundingBox.Bottom>{y1 - 1}</BoundingBox.Bottom>"
        "</Image></Fibics>"
    )


def _write_multipage(path: Path) -> None:
    full = np.zeros((100, 120), dtype=np.uint8)
    reduced = np.zeros((10, 12), dtype=np.uint8)
    xml = _fibics_xml(width=120, height=100, cval=0, bbox=(11, 22, 91, 88))
    with tifffile.TiffWriter(path) as writer:
        writer.write(full, extratags=[(51023, "s", 0, xml, False)])
        writer.write(reduced, subfiletype=1)


class TiffInspectionTests(unittest.TestCase):
    def test_detects_reduced_page_and_fibics_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "plane.tif"
            _write_multipage(path)
            info = inspect_tiff_preprocess_info(path)

        self.assertEqual(info.shape2d, (100, 120))
        self.assertEqual(info.reduced_page_index, 1)
        self.assertEqual(info.reduced_shape2d, (10, 12))
        self.assertEqual(info.fibics_cval, 0)
        self.assertEqual(info.fibics_bbox, (11, 22, 91, 88))

    def test_summarizes_runs_and_requires_consistent_reduced_pages(self) -> None:
        first = TiffPreprocessInfo(
            shape2d=(100, 120),
            reduced_page_index=1,
            reduced_shape2d=(10, 12),
            fibics_cval=0,
            fibics_bbox=(1, 2, 3, 4),
        )
        second = TiffPreprocessInfo(
            shape2d=(100, 120),
            reduced_page_index=1,
            reduced_shape2d=(10, 12),
            fibics_cval=0,
            fibics_bbox=(5, 6, 7, 8),
        )
        capabilities = summarize_preprocess_infos([first, first, second])
        self.assertEqual(capabilities.reduced_status, "available")
        self.assertTrue(capabilities.fibics_available)
        self.assertEqual(len(capabilities.fibics_runs or []), 2)

        partial = summarize_preprocess_infos([first, TiffPreprocessInfo(shape2d=(100, 120))])
        self.assertEqual(partial.reduced_status, "inconsistent")
        self.assertFalse(partial.fibics_available)

    def test_empty_summary_has_no_fibics_metadata(self) -> None:
        capabilities = summarize_preprocess_infos([])
        self.assertFalse(capabilities.fibics_available)
        self.assertEqual(capabilities.reduced_status, "absent")


if __name__ == "__main__":
    unittest.main()
