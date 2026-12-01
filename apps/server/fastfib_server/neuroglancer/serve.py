from __future__ import annotations

import email.utils
import mimetypes
import os
from pathlib import Path
from typing import Iterator

from fastapi import HTTPException, Request
from fastapi.responses import Response, StreamingResponse

from fastfib_server.neuroglancer.catalog import dataset_dir_for_slug
from fastfib_server.neuroglancer.manifest import METADATA_DIR, manifest_path, zarr_root


CORS_ORIGIN_ENV = "FASTFIB_NEUROGLANCER_CORS_ORIGIN"


def cors_headers() -> dict[str, str]:
    """Headers that let a page of another origin read dataset files. None by default: FastFIB's own
    viewer is served from the same origin as the data. Set ``FASTFIB_NEUROGLANCER_CORS_ORIGIN`` to the
    origin of an external Neuroglancer (or ``*`` for any page) to allow it."""
    origin = (os.environ.get(CORS_ORIGIN_ENV) or "").strip()
    if not origin:
        return {}
    headers = {
        "Access-Control-Allow-Origin": origin,
        "Access-Control-Allow-Methods": "GET, HEAD, OPTIONS",
        "Access-Control-Allow-Headers": "Range, Content-Type",
        "Access-Control-Expose-Headers": "Accept-Ranges, Content-Range, Content-Length, ETag, Last-Modified",
    }
    if origin != "*":
        headers["Vary"] = "Origin"
    return headers


def file_headers(path: Path, size: int) -> dict[str, str]:
    stat = path.stat()
    headers = cors_headers()
    headers.update(
        {
            "Accept-Ranges": "bytes",
            "Content-Length": str(size),
            "Last-Modified": email.utils.formatdate(stat.st_mtime, usegmt=True),
            "ETag": f'"{stat.st_mtime_ns:x}-{stat.st_size:x}"',
        }
    )
    return headers


def resolve_served_file(library_root: Path, dataset_id: str, path: str) -> Path:
    """A file of a dataset's ``.zarr`` folder (``path`` is relative to it, as in the manifest)."""
    try:
        dataset_dir = dataset_dir_for_slug(library_root, dataset_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not manifest_path(dataset_dir).is_file():
        raise HTTPException(status_code=404, detail="Unknown dataset.")
    if "\x00" in path:
        raise HTTPException(status_code=400, detail="Invalid path.")
    root = zarr_root(dataset_dir).resolve()
    requested = (root / path).resolve()
    try:
        requested.relative_to(root)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail="Path not found.") from exc

    if requested.is_dir():
        requested = (requested / "zarr.json").resolve()
        try:
            requested.relative_to(root)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail="Path not found.") from exc
    if not requested.is_file():
        raise HTTPException(status_code=404, detail="Path not found.")
    return requested


def parse_range_header(range_header: str | None, size: int) -> tuple[int, int] | None:
    if not range_header:
        return None
    value = range_header.strip()
    if not value.startswith("bytes="):
        raise ValueError("Only byte ranges are supported.")
    spec = value[len("bytes=") :].strip()
    if "," in spec or "-" not in spec:
        raise ValueError("Only single byte ranges are supported.")
    start_text, end_text = spec.split("-", 1)
    if start_text == "":
        if end_text == "":
            raise ValueError("Invalid byte range.")
        suffix = int(end_text)
        if suffix <= 0:
            raise ValueError("Invalid byte range.")
        start = max(0, size - suffix)
        end = size - 1
    else:
        start = int(start_text)
        end = size - 1 if end_text == "" else int(end_text)
    if start < 0 or end < start or start >= size:
        raise ValueError("Unsatisfiable byte range.")
    return start, min(end, size - 1)


def iter_file_range(path: Path, start: int, end: int, block_size: int = 1024 * 1024) -> Iterator[bytes]:
    remaining = end - start + 1
    with path.open("rb") as f:
        f.seek(start)
        while remaining > 0:
            chunk = f.read(min(block_size, remaining))
            if not chunk:
                break
            remaining -= len(chunk)
            yield chunk


def serve_dataset_file(library_root: Path, dataset_id: str, path: str, request: Request) -> Response:
    if request.method == "OPTIONS":
        return Response(status_code=204, headers=cors_headers())

    file_path = resolve_served_file(library_root, dataset_id, path)
    root = zarr_root(dataset_dir_for_slug(library_root, dataset_id)).resolve()
    size = file_path.stat().st_size
    headers = file_headers(file_path, size)
    if file_path.relative_to(root).as_posix().startswith(f"{METADATA_DIR}/cover/"):
        # Covers can be rebuilt in place; revalidate them instead of reusing a heuristically cached copy.
        headers["Cache-Control"] = "no-cache"
    media_type = mimetypes.guess_type(str(file_path))[0] or "application/octet-stream"
    range_header = request.headers.get("range")

    try:
        byte_range = parse_range_header(range_header, size)
    except Exception as exc:
        invalid_headers = cors_headers()
        invalid_headers.update({"Accept-Ranges": "bytes", "Content-Range": f"bytes */{size}"})
        raise HTTPException(status_code=416, detail=str(exc), headers=invalid_headers) from exc

    if request.method == "HEAD":
        if byte_range is not None:
            start, end = byte_range
            headers["Content-Range"] = f"bytes {start}-{end}/{size}"
            headers["Content-Length"] = str(end - start + 1)
            return Response(status_code=206, headers=headers, media_type=media_type)
        return Response(status_code=200, headers=headers, media_type=media_type)

    if byte_range is not None:
        start, end = byte_range
        headers["Content-Range"] = f"bytes {start}-{end}/{size}"
        headers["Content-Length"] = str(end - start + 1)
        return StreamingResponse(
            iter_file_range(file_path, start, end),
            status_code=206,
            headers=headers,
            media_type=media_type,
        )

    return StreamingResponse(
        iter_file_range(file_path, 0, max(0, size - 1)) if size else iter((b"",)),
        status_code=200,
        headers=headers,
        media_type=media_type,
    )
