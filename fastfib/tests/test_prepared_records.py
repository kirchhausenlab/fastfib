"""The records of prepared data are JSON and come back exactly as written."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import tifffile
from omegaconf import OmegaConf

from fastfib.commands.preprocess import compute_mean_std, compute_stats
from fastfib.data.dataset import custom_decoder
from fastfib.data.prepared import (
    SAMPLE_METADATA_KEY,
    read_global_stats,
    read_volume_metadata,
    sample_metadata,
    write_global_stats,
    write_volume_metadata,
)
from fastfib.data.utils import get_metadata, get_volume_pad


def test_statistics_survive_the_file_bit_for_bit(tmp_path: Path) -> None:
    rng = np.random.default_rng(3)
    planes = [rng.integers(0, 256, size=(37, 41), dtype=np.uint8) for _ in range(5)]
    mean, std = compute_mean_std([compute_stats(plane) for plane in planes])
    other_mean, other_std = compute_mean_std([compute_stats(plane[::2]) for plane in planes])
    stats = {"mean": [mean, other_mean], "std": [std, other_std]}

    path = tmp_path / "global_stats_000.json"
    write_global_stats(path, stats)
    back = read_global_stats(path)

    for key in ("mean", "std"):
        for written, read in zip(stats[key], back[key]):
            assert type(read) is float
            assert np.float64(read).tobytes() == np.float64(written).tobytes()


def test_volume_layout_round_trip(tmp_path: Path) -> None:
    volume = tmp_path / "volume"
    volume.mkdir()
    for index in (9, 10, 11, 12):
        tifffile.imwrite(volume / f"s_{index}.tif", np.zeros((20, 24), dtype=np.uint8))
    args = OmegaConf.create({"patch_shape": [2, 8, 8], "patch_overlap": [1, 2, 2], "patch_extra_pad": [0, 1, 1]})
    metadata = get_volume_pad(args, get_metadata(volume))

    path = tmp_path / "metadata_000_0.json"
    write_volume_metadata(path, metadata)
    back = read_volume_metadata(path)

    assert back["path"] == volume
    assert back["file_list"] == metadata["file_list"]
    assert back["dtype"] == np.dtype(np.uint8)
    assert back["shape"] == (4, 20, 24) and isinstance(back["shape"], tuple)
    assert back["patch_shape"] == [2, 8, 8]
    assert back["pad"] == [list(pair) for pair in metadata["pad"]]
    assert back["extra_pad"] == [0, 1, 1]
    assert len(back["axes"]) == 3
    for axis, original in zip(back["axes"], metadata["axes"]):
        assert len(axis) == len(original)
        for chunk, original_chunk in zip(axis, original):
            assert chunk.dtype == np.int64
            np.testing.assert_array_equal(chunk, original_chunk)


def test_sample_record_decodes_to_integer_arrays() -> None:
    z, y, x = np.arange(-1, 3), np.arange(10, 20), np.arange(-2, 6)
    encoded = json.dumps(sample_metadata(7, z, y, x)).encode()
    record = custom_decoder(f"volume_7_0_0_0.{SAMPLE_METADATA_KEY}", encoded)
    assert record["experiment_index"] == 7
    for key, original in (("z_coords", z), ("y_coords", y), ("x_coords", x)):
        assert record[key].dtype == np.int64
        np.testing.assert_array_equal(record[key], original)


def test_a_pickled_record_is_not_read() -> None:
    with pytest.raises(NotImplementedError):
        custom_decoder("volume_0_0_0_0.metadata.pth", b"\x80\x04N.")
