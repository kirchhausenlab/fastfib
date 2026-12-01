"""Dataset cover images: the middle XY plane of a converted layer, as an 8-bit PNG.

Covers are read from the converted OME-Zarr pyramid, so they can be rebuilt for an
existing dataset without its source TIFFs or a reconversion.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import zarr

from fastfib_server.neuroglancer.catalog import dataset_dir_for_slug, read_dataset_manifests
from fastfib_server.neuroglancer.io import COVER_MAX_DIM, write_png_gray
from fastfib_server.neuroglancer.manifest import cover_relative_path, zarr_root


def cover_level(shapes_zyx: Sequence[Sequence[int]], max_dim: int = COVER_MAX_DIM) -> int:
    """The coarsest pyramid level whose XY planes still span at least ``max_dim`` pixels; the cover is shrunk from it."""
    level = 0
    for index, shape in enumerate(shapes_zyx):
        if max(int(shape[1]), int(shape[2])) >= max_dim:
            level = index
    return level


def write_layer_cover(arrays: Sequence[Any], cover_path: Path) -> None:
    """Write the cover of one layer from its pyramid arrays (level 0 first)."""
    level = cover_level([array.shape for array in arrays])
    array = arrays[level]
    plane = np.asarray(array[int(array.shape[0]) // 2])
    write_png_gray(cover_path, plane)


def _pyramid_arrays(layer_dir: Path) -> list[Any]:
    group = zarr.open_group(str(layer_dir), mode="r")
    arrays = []
    while str(len(arrays)) in group:
        arrays.append(group[str(len(arrays))])
    if not arrays:
        raise ValueError(f"No pyramid levels in {layer_dir}.")
    return arrays


def regenerate_dataset_covers(package_dir: Path, manifest: dict[str, Any]) -> list[Path]:
    """Rewrite the cover PNG of every layer of a ready dataset from its converted pyramid.

    The manifest is not changed.
    """
    written = []
    zarr_dir = zarr_root(package_dir)
    for layer in manifest.get("layers") or []:
        cover_path = zarr_dir / cover_relative_path(layer["id"])
        write_layer_cover(_pyramid_arrays(zarr_dir / layer["relative_path"]), cover_path)
        written.append(cover_path)
    return written


def main(argv: list[str] | None = None) -> None:
    from fastfib_server.neuroglancer.manifest import default_library_root

    parser = argparse.ArgumentParser(
        prog="fastfib-neuroglancer-covers",
        description="Rebuild the cover images of converted datasets from their OME-Zarr layers.",
    )
    parser.add_argument("datasets", nargs="*", help="Folder names of the datasets; all ready datasets when omitted.")
    parser.add_argument("--library-root", default=os.environ.get("FASTFIB_NEUROGLANCER_ROOT"))
    args = parser.parse_args(argv)

    root = (Path(args.library_root).expanduser() if args.library_root else default_library_root()).resolve()
    ready, unreadable = read_dataset_manifests(root)
    manifests = {manifest["slug"]: manifest for manifest in ready}
    for entry in unreadable:
        print(f"{entry['datasetId']}: unreadable manifest {entry['path']}: {entry['error']}", file=sys.stderr)
    slugs = args.datasets or sorted(manifests)
    failures = 0
    for slug in slugs:
        manifest = manifests.get(slug)
        if manifest is None:
            print(f"{slug}: not a ready dataset in {root}", file=sys.stderr)
            failures += 1
            continue
        try:
            written = regenerate_dataset_covers(dataset_dir_for_slug(root, slug), manifest)
        except Exception as exc:
            print(f"{slug}: failed: {exc}", file=sys.stderr)
            failures += 1
            continue
        print(f"{slug}: wrote {len(written)} cover(s)")
    if failures:
        raise SystemExit(f"{failures} dataset(s) failed.")


if __name__ == "__main__":
    main()
