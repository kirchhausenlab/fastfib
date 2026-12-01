from __future__ import annotations

import datetime as dt
import json
import os
import re
import threading
from pathlib import Path
from typing import Any, Literal

SCHEMA_VERSION = 2
FORMAT_NAME = "ome-zarr-0.5-zarr-v3-sharded"
SUPPORTED_DTYPES = ("uint8", "int8", "uint16", "int16", "uint32", "int32", "uint64", "float32")
LAYER_KINDS = ("image", "segmentation")
SAFE_SLUG_RE = re.compile(r"^[A-Za-z0-9._-]+$")
HASHTAG_RE = re.compile(r"^#[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
DESCRIPTION_MAX_LENGTH = 10_000

LayerKind = Literal["image", "segmentation"]


# The Kirchhausen lab's shared library. A machine that has this folder uses it by default; any other
# machine uses the user's own folder. The Linux launcher applies the same rule.
LAB_LIBRARY_ROOT = Path("/nfs/scratch2/shared/neuroglancer/datasets")


def default_library_root() -> Path:
    """The library used when ``FASTFIB_NEUROGLANCER_ROOT`` is unset: the lab's shared library where
    that folder exists, otherwise ``~/FastFIB/neuroglancer``."""
    if LAB_LIBRARY_ROOT.is_dir():
        return LAB_LIBRARY_ROOT
    return Path.home() / "FastFIB" / "neuroglancer"


# Layout of an export ``<name>/``: ``<name>.zarr/`` (a plain Zarr v3 group holding one OME-Zarr per
# layer, ``<layer id>/``, and ``metadata/`` with the manifest and the layer covers) and, only when TIFFs
# are included, ``<name>_tiff/<layer id>/``. Manifest paths are relative to the ``.zarr`` folder.
METADATA_DIR = "metadata"
RESERVED_LAYER_IDS = frozenset({METADATA_DIR})


def zarr_root(export_dir: Path, name: str | None = None) -> Path:
    """The ``.zarr`` folder of an export (``name`` when the folder is still a temporary one)."""
    return export_dir / f"{name or export_dir.name}.zarr"


def tiff_root(export_dir: Path, name: str | None = None) -> Path:
    return export_dir / f"{name or export_dir.name}_tiff"


def manifest_path(export_dir: Path, name: str | None = None) -> Path:
    return zarr_root(export_dir, name) / METADATA_DIR / "manifest.json"


def cover_relative_path(layer_id: str) -> str:
    return f"{METADATA_DIR}/cover/{layer_id}.png"


def write_root_group(zarr_dir: Path) -> None:
    """The ``.zarr`` folder's own ``zarr.json``: a plain group, so Zarr tools open it and list the layers."""
    zarr_dir.mkdir(parents=True, exist_ok=True)
    (zarr_dir / "zarr.json").write_text(
        json.dumps({"zarr_format": 3, "node_type": "group", "attributes": {}}, indent=2) + "\n", encoding="utf-8"
    )


def utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def is_safe_slug(value: str) -> bool:
    if not value:
        return False
    if value in {".", ".."}:
        return False
    if value.startswith("."):
        return False
    if "\x00" in value or "/" in value or "\\" in value:
        return False
    return bool(SAFE_SLUG_RE.fullmatch(value))


def normalize_hashtag(value: str) -> str:
    text = value.strip()
    if not text:
        return ""
    if text.startswith("#"):
        text = text[1:].strip()
    tag = f"#{text}"
    if not HASHTAG_RE.fullmatch(tag):
        raise ValueError("Hashtags may contain only letters, numbers, underscores, hyphens, and dots.")
    return tag


def normalize_hashtags(values: list[Any]) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for value in values:
        if not isinstance(value, str):
            raise ValueError("Hashtags must be strings.")
        tag = normalize_hashtag(value)
        if not tag:
            continue
        key = tag.casefold()
        if key in seen:
            continue
        if len(result) >= 64:
            raise ValueError("A dataset may have at most 64 hashtags.")
        seen.add(key)
        result.append(tag)
    return result


def normalize_description(value: Any) -> str:
    if value is None:
        return ""
    if not isinstance(value, str):
        raise ValueError("Description must be a string.")
    text = value.replace("\r\n", "\n").replace("\r", "\n").strip()
    if "\x00" in text:
        raise ValueError("Description must not contain NUL characters.")
    if len(text) > DESCRIPTION_MAX_LENGTH:
        raise ValueError(f"Description may contain at most {DESCRIPTION_MAX_LENGTH:,} characters.")
    return text


def shape_xyz_dict(shape_zyx: tuple[int, int, int]) -> dict[str, int]:
    z, y, x = shape_zyx
    return {"x": int(x), "y": int(y), "z": int(z)}


def voxel_size_dict(x: float, y: float, z: float) -> dict[str, float]:
    return {"x": float(x), "y": float(y), "z": float(z)}


def default_conversion_settings() -> dict[str, Any]:
    return {
        "format": FORMAT_NAME,
        "chunk_shape_zyx": [16, 256, 256],
        "shard_shape_zyx": [128, 1024, 1024],
        "compressor": "zstd",
        "compressor_level": 1,
        "pyramid_downsampling": "2x",
        "image_downsampling": "mean",
        "segmentation_downsampling": "nearest",
        "verify_samples": 8,
    }


def read_manifest(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    if not isinstance(payload, dict):
        raise ValueError("Manifest root must be an object.")
    if payload.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("Unsupported manifest schema version.")
    slug = payload.get("slug")
    if not isinstance(slug, str) or not is_safe_slug(slug):
        raise ValueError("Manifest has an invalid slug.")
    layers = payload.get("layers")
    if not isinstance(layers, list):
        raise ValueError("Manifest layers must be a list.")
    raw_hashtags = payload.get("hashtags", [])
    if not isinstance(raw_hashtags, list):
        raise ValueError("Manifest hashtags must be a list.")
    payload["hashtags"] = normalize_hashtags(raw_hashtags)
    payload["description"] = normalize_description(payload.get("description", ""))
    return payload


def write_manifest(path: Path, manifest: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, sort_keys=False)
        f.write("\n")
    tmp.replace(path)


def make_base_manifest(
    *,
    dataset_id: str,
    slug: str,
    display_name: str,
    voxel_size_nm_xyz: dict[str, float],
    shape_zyx: tuple[int, int, int],
    layers: list[dict[str, Any]],
    conversion: dict[str, Any],
    status: str,
    created_at: str | None = None,
    error: str | None = None,
    boxes: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    now = utc_now_iso()
    manifest: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "dataset_id": dataset_id,
        "slug": slug,
        "display_name": display_name,
        "created_at": created_at or now,
        "updated_at": now,
        "status": status,
        "voxel_size_nm_xyz": voxel_size_nm_xyz,
        "shape_xyz": shape_xyz_dict(shape_zyx),
        "layers": layers,
        # Labelled boxes with no data (see validation.BoxInput); the key is absent when there are none.
        **({"boxes": boxes} if boxes else {}),
        "conversion": conversion,
        "cover_images": [],
        "hashtags": [],
        "description": "",
    }
    if error:
        manifest["error"] = error
    return manifest
