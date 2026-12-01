"""The small records data preparation writes beside the shards, as JSON.

Three records describe a prepared volume: its layout (``metadata_<i>_<detector>.json``), its
normalisation statistics (``global_stats_<i>.json``) and, inside every shard sample, where the patch
sits (``metadata.json``). They are plain numbers, lists and paths, so they are written as JSON and
reading them never runs code. Floats are written with their shortest exact representation: a value
read back equals the value written.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

SAMPLE_METADATA_KEY = "metadata.json"
_COORDS_SUFFIX = "_coords"


def volume_metadata_name(experiment: str, detector: int) -> str:
    return f"metadata_{experiment}_{detector}.json"


def global_stats_name(experiment: str) -> str:
    return f"global_stats_{experiment}.json"


def _write_json(path: str | os.PathLike, payload) -> None:
    path = Path(path)
    part = path.with_name(path.name + ".part")
    part.write_text(json.dumps(payload, allow_nan=False), encoding="utf-8")
    os.replace(part, path)


def _int_list(values) -> list[int]:
    return [int(value) for value in values]


def write_volume_metadata(path: str | os.PathLike, metadata: dict) -> None:
    """The layout of one detector's volume: its files, shape and patch grid."""
    _write_json(
        path,
        {
            "path": str(metadata["path"]),
            "file_list": [str(item) for item in metadata["file_list"]],
            "dtype": np.dtype(metadata["dtype"]).name,
            "shape": _int_list(metadata["shape"]),
            "patch_shape": _int_list(metadata["patch_shape"]),
            "pad": [_int_list(pair) for pair in metadata["pad"]],
            "extra_pad": _int_list(metadata["extra_pad"]),
            # Per axis, the coordinates of every patch position.
            "axes": [[_int_list(chunk) for chunk in axis] for axis in metadata["axes"]],
        },
    )


def read_volume_metadata(path: str | os.PathLike) -> dict:
    record = json.loads(Path(path).read_text(encoding="utf-8"))
    return {
        "path": Path(record["path"]),
        "file_list": [Path(item) for item in record["file_list"]],
        "dtype": np.dtype(record["dtype"]),
        "shape": tuple(record["shape"]),
        "patch_shape": list(record["patch_shape"]),
        "pad": [list(pair) for pair in record["pad"]],
        "extra_pad": list(record["extra_pad"]),
        "axes": [[np.asarray(chunk, dtype=np.int64) for chunk in axis] for axis in record["axes"]],
    }


def write_global_stats(path: str | os.PathLike, stats: dict) -> None:
    """Mean and standard deviation of each detector over the valid pixels of one volume."""
    _write_json(
        path,
        {"mean": [float(value) for value in stats["mean"]], "std": [float(value) for value in stats["std"]]},
    )


def read_global_stats(path: str | os.PathLike) -> dict:
    record = json.loads(Path(path).read_text(encoding="utf-8"))
    return {"mean": [float(value) for value in record["mean"]], "std": [float(value) for value in record["std"]]}


def sample_metadata(experiment_index: int, z_coords, y_coords, x_coords) -> dict:
    """The record stored with one shard sample (JSON values)."""
    return {
        "experiment_index": int(experiment_index),
        "z_coords": _int_list(z_coords),
        "y_coords": _int_list(y_coords),
        "x_coords": _int_list(x_coords),
    }


def decode_sample_metadata(value: bytes) -> dict:
    """A shard sample's record; its coordinate lists come back as integer arrays."""
    record = json.loads(value)
    return {
        key: np.asarray(item, dtype=np.int64) if key.endswith(_COORDS_SUFFIX) else item for key, item in record.items()
    }
