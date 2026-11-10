"""The one slice order: natural, case-insensitive, and the same in every listing of a folder."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import tifffile

from fastfib.data.utils import get_metadata
from fastfib.slices import list_slice_files, slice_order_key


def _touch(folder: Path, names: list[str]) -> None:
    for name in names:
        (folder / name).write_bytes(b"")


def test_digit_runs_sort_as_numbers(tmp_path: Path) -> None:
    _touch(tmp_path, ["s_10.tif", "s_9.tif", "s_100.tif", "s_1.tif"])
    assert [p.name for p in list_slice_files(tmp_path)] == ["s_1.tif", "s_9.tif", "s_10.tif", "s_100.tif"]


def test_letter_case_does_not_reorder(tmp_path: Path) -> None:
    _touch(tmp_path, ["B2.tif", "a10.tif", "A9.tif", "b1.TIF"])
    assert [p.name for p in list_slice_files(tmp_path)] == ["A9.tif", "a10.tif", "b1.TIF", "B2.tif"]


def test_suffix_in_any_case_and_only_files(tmp_path: Path) -> None:
    _touch(tmp_path, ["1.TIF", "2.Tiff", "3.tif", "notes.txt", "4.png"])
    (tmp_path / "5.tif").mkdir()
    assert [p.name for p in list_slice_files(tmp_path)] == ["1.TIF", "2.Tiff", "3.tif"]


def test_equal_natural_keys_have_a_fixed_order() -> None:
    names = ["s_01.tif", "s_1.tif", "S_1.tif"]
    ordered = sorted(names, key=slice_order_key)
    assert ordered == sorted(reversed(names), key=slice_order_key)
    assert len({slice_order_key(name) for name in names}) == len(names)


def test_denoise_reads_planes_in_slice_order(tmp_path: Path) -> None:
    # Plain text order would put s_10 before s_9 and give 3D denoising the wrong Z neighbours.
    for index in (9, 10, 11):
        tifffile.imwrite(tmp_path / f"s_{index}.tif", np.full((4, 4), index, dtype=np.uint8))
    metadata = get_metadata(tmp_path)
    assert [path.name for path in metadata["file_list"]] == ["s_9.tif", "s_10.tif", "s_11.tif"]
    assert metadata["shape"] == (3, 4, 4)
