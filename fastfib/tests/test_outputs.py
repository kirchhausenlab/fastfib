"""FastFIB deletes only folders it wrote, and each operation only its own."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from fastfib.data.utils import save_data
from fastfib.outputs import (
    MARKER_NAME,
    OutputNotReplaceable,
    claim_output,
    mark_output,
    marked_kind,
    remove_for_replacement,
    replace_problem,
)


def test_absent_and_empty_paths_can_be_replaced(tmp_path: Path) -> None:
    assert replace_problem(tmp_path / "missing", "denoise") is None
    empty = tmp_path / "empty"
    empty.mkdir()
    assert replace_problem(empty, "denoise") is None
    remove_for_replacement(empty, "denoise")
    assert not empty.exists()


def test_an_unmarked_folder_with_content_stays(tmp_path: Path) -> None:
    folder = tmp_path / "raw"
    folder.mkdir()
    (folder / "0001.tif").write_bytes(b"raw")
    assert "was not written by FastFIB" in replace_problem(folder, "roi")
    with pytest.raises(OutputNotReplaceable):
        remove_for_replacement(folder, "roi")
    with pytest.raises(OutputNotReplaceable):
        claim_output(folder, "roi")
    assert (folder / "0001.tif").read_bytes() == b"raw"
    assert not (folder / MARKER_NAME).exists()


def test_each_operation_replaces_only_its_own_output(tmp_path: Path) -> None:
    folder = claim_output(tmp_path / "cell_roi", "roi")
    (folder / "0001.tif").write_bytes(b"cropped")
    assert marked_kind(folder) == "roi"
    assert replace_problem(folder, "roi") is None
    problem = replace_problem(folder, "denoise")
    assert "was written by Save ROI, not by Denoise" in problem
    with pytest.raises(OutputNotReplaceable):
        remove_for_replacement(folder, "denoise")
    assert (folder / "0001.tif").is_file()
    remove_for_replacement(folder, "roi")
    assert not folder.exists()


def test_links_and_files_are_never_replaced(tmp_path: Path) -> None:
    target = tmp_path / "target"
    target.mkdir()
    mark_output(target, "denoise")
    link = tmp_path / "link"
    link.symlink_to(target, target_is_directory=True)
    assert "symbolic link" in replace_problem(link, "denoise")
    file = tmp_path / "file"
    file.write_bytes(b"x")
    assert "is a file" in replace_problem(file, "denoise")


def test_an_unreadable_marker_counts_as_no_marker(tmp_path: Path) -> None:
    folder = tmp_path / "odd"
    folder.mkdir()
    (folder / MARKER_NAME).write_text("not json")
    assert marked_kind(folder) is None
    assert "was not written by FastFIB" in replace_problem(folder, "denoise")


def _inference_cfg(output_dir: Path) -> SimpleNamespace:
    return SimpleNamespace(
        output_dir=str(output_dir), inference_dir="", max_save_workers=1, output_bits=8, compress=False
    )


def test_denoised_planes_mark_their_folder_and_refuse_a_foreign_one(tmp_path: Path) -> None:
    data = np.zeros((2, 3, 3), dtype=np.float32)
    metadata = {"file_list": [Path("a_1.tif"), Path("a_2.tif")]}
    stats = {"min": 0.0, "max": 1.0}

    out = tmp_path / "denoised"
    save_data(_inference_cfg(out), "output", data, metadata, stats)
    assert marked_kind(out) == "denoise"
    assert sorted(p.name for p in out.glob("*.tif")) == ["a_1.tif", "a_2.tif"]

    foreign = tmp_path / "raw"
    foreign.mkdir()
    (foreign / "raw_1.tif").write_bytes(b"raw")
    with pytest.raises(OutputNotReplaceable):
        save_data(_inference_cfg(foreign), "output", data, metadata, stats)
    assert [p.name for p in foreign.iterdir()] == ["raw_1.tif"]
