from __future__ import annotations

import re
import threading
from pathlib import Path
from typing import Any, Literal

from fastfib_server.neuroglancer.manifest import (
    HASHTAG_RE,
    is_safe_slug,
    manifest_path,
    normalize_description,
    normalize_hashtags,
    read_manifest,
    utc_now_iso,
    write_manifest,
)

SortKey = Literal["created", "updated", "name", "status"]
SortOrder = Literal["asc", "desc"]

_MANIFEST_LOCKS_GUARD = threading.Lock()
_MANIFEST_LOCKS: dict[Path, threading.Lock] = {}


def _manifest_lock(path: Path) -> threading.Lock:
    key = path.resolve()
    with _MANIFEST_LOCKS_GUARD:
        lock = _MANIFEST_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _MANIFEST_LOCKS[key] = lock
        return lock


def dataset_dir_for_slug(library_root: Path, dataset_id: str) -> Path:
    if not is_safe_slug(dataset_id):
        raise ValueError("Invalid dataset id.")
    dataset_dir = (library_root / dataset_id).resolve()
    dataset_dir.relative_to(library_root)
    return dataset_dir


def _read_dataset_manifest(library_root: Path, dataset_id: str) -> tuple[Path, dict[str, Any]]:
    """The manifest file of a dataset and its content; the manifest must name the dataset asked for."""
    path = manifest_path(dataset_dir_for_slug(library_root, dataset_id))
    manifest = read_manifest(path)
    if manifest.get("slug") != dataset_id and manifest.get("dataset_id") != dataset_id:
        raise ValueError("Manifest dataset id does not match requested dataset.")
    return path, manifest


def load_dataset_manifest(library_root: Path, dataset_id: str) -> dict[str, Any]:
    return _read_dataset_manifest(library_root, dataset_id)[1]


def update_dataset_hashtags(library_root: Path, dataset_id: str, hashtags: list[str]) -> dict[str, Any]:
    path = manifest_path(dataset_dir_for_slug(library_root, dataset_id))
    with _manifest_lock(path):
        path, manifest = _read_dataset_manifest(library_root, dataset_id)
        manifest["hashtags"] = normalize_hashtags(hashtags)
        manifest["updated_at"] = utc_now_iso()
        write_manifest(path, manifest)
        return {**manifest, "voxel_hashtag": voxel_hashtag(manifest)}


def update_dataset_description(library_root: Path, dataset_id: str, description: str) -> dict[str, Any]:
    path = manifest_path(dataset_dir_for_slug(library_root, dataset_id))
    with _manifest_lock(path):
        path, manifest = _read_dataset_manifest(library_root, dataset_id)
        manifest["description"] = normalize_description(description)
        manifest["updated_at"] = utc_now_iso()
        write_manifest(path, manifest)
        return {**manifest, "voxel_hashtag": voxel_hashtag(manifest)}


def _dataset_name(manifest: dict[str, Any]) -> str:
    return str(manifest.get("display_name") or manifest.get("slug") or "")


def _description_search_text(manifest: dict[str, Any]) -> str:
    description = str(manifest.get("description") or "")
    return " ".join(re.sub(r"[^\w\s.-]+", " ", description).split())


def voxel_hashtag(manifest: dict[str, Any]) -> str | None:
    """Hashtag of a dataset's XYZ voxel size, e.g. ``#1x1x1nm`` or ``#5x5x7.5nm``."""
    voxel = manifest.get("voxel_size_nm_xyz")
    if not isinstance(voxel, dict):
        return None
    try:
        sizes = [float(voxel[axis]) for axis in ("x", "y", "z")]
    except (KeyError, TypeError, ValueError):
        return None
    tag = "#" + "x".join(f"{size:g}" for size in sizes) + "nm"
    return tag if HASHTAG_RE.match(tag) else None


def dataset_hashtags(manifest: dict[str, Any]) -> list[str]:
    """The voxel-size hashtag followed by the dataset's own hashtags, without case-insensitive repeats."""
    tags: list[str] = []
    seen: set[str] = set()
    for tag in [voxel_hashtag(manifest), *(str(tag) for tag in manifest.get("hashtags", []))]:
        if tag and tag.casefold() not in seen:
            seen.add(tag.casefold())
            tags.append(tag)
    return tags


def library_hashtags(manifests: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Every hashtag in use with its dataset count; ``voxel`` marks the voxel-size ones."""
    counts: dict[str, dict[str, Any]] = {}
    for manifest in manifests:
        voxel = (voxel_hashtag(manifest) or "").casefold()
        for tag in dataset_hashtags(manifest):
            entry = counts.setdefault(tag.casefold(), {"tag": tag, "count": 0, "voxel": False})
            entry["count"] += 1
            entry["voxel"] = entry["voxel"] or tag.casefold() == voxel
    return sorted(counts.values(), key=lambda entry: (not entry["voxel"], entry["tag"].casefold()))


def read_dataset_manifests(library_root: Path) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """The library's ready datasets (manifests with their derived ``voxel_hashtag``) and its unreadable ones.

    An unreadable dataset is a folder whose manifest cannot be read or has another schema version; it
    is listed as ``{"datasetId": <folder>, "path": <manifest>, "error": <why>}``. Manifests of datasets
    that are not ready are left out.
    """
    if not library_root.exists() or not library_root.is_dir():
        return [], []
    items: list[dict[str, Any]] = []
    unreadable: list[dict[str, str]] = []
    for child in sorted(library_root.iterdir(), key=lambda path: path.name):
        if not child.is_dir() or child.name.startswith("."):
            continue
        path = manifest_path(child)
        if not path.is_file():
            continue
        try:
            manifest = read_manifest(path)
        except Exception as exc:
            unreadable.append({"datasetId": child.name, "path": str(path), "error": str(exc)})
            continue
        if str(manifest.get("status") or "") != "ready":
            continue
        manifest["voxel_hashtag"] = voxel_hashtag(manifest)
        items.append(manifest)
    return items, unreadable


def select_dataset_manifests(
    manifests: list[dict[str, Any]],
    *,
    text_filter: str | None = None,
    hashtags: list[str] | None = None,
    sort: SortKey = "name",
    order: SortOrder = "asc",
) -> list[dict[str, Any]]:
    """Datasets matching the text and carrying every hashtag in ``hashtags`` (case-insensitive), sorted."""
    needle = (text_filter or "").strip().casefold()
    required = {tag.strip().casefold() for tag in hashtags or [] if tag.strip()}
    items: list[dict[str, Any]] = []
    for manifest in manifests:
        tags = dataset_hashtags(manifest)
        if required and not required <= {tag.casefold() for tag in tags}:
            continue
        if needle:
            haystack = " ".join(
                [
                    str(manifest.get("display_name") or ""),
                    str(manifest.get("slug") or ""),
                    str(manifest.get("description") or ""),
                    _description_search_text(manifest),
                    " ".join(str(layer.get("name") or "") for layer in manifest.get("layers", [])),
                    " ".join(tags),
                ]
            ).casefold()
            if needle not in haystack:
                continue
        items.append(manifest)

    reverse = order == "desc"
    if sort == "created":
        items.sort(key=lambda m: (str(m.get("created_at") or ""), _dataset_name(m).casefold()), reverse=reverse)
    elif sort == "name":
        items.sort(key=lambda m: (_dataset_name(m).casefold(), str(m.get("slug") or "")), reverse=reverse)
    elif sort == "status":
        items.sort(key=lambda m: (str(m.get("status") or ""), _dataset_name(m).casefold()), reverse=reverse)
    else:
        items.sort(
            key=lambda m: (str(m.get("updated_at") or m.get("created_at") or ""), _dataset_name(m).casefold()),
            reverse=reverse,
        )
    return items
