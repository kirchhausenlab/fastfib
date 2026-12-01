"""Filesystem roots: the folders the server may read and write, and the one check of a requested path.

``FASTFIB_FS_ROOTS`` lists the allowed roots (``os.pathsep``-separated); unset means ``/``. Every path a
request names goes through :func:`require_path`.
"""

from __future__ import annotations

import os
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from fastapi import HTTPException

ENV = "FASTFIB_FS_ROOTS"

PathKind = Literal["dir", "file", "any"]


@dataclass(frozen=True)
class FsRoots:
    roots: list[Path]
    # Configured entries that are not absolute, existing folders.
    invalid: list[str]


def configured_fs_roots() -> FsRoots:
    raw = (os.environ.get(ENV) or "").strip()
    if not raw:
        return FsRoots(roots=[Path(os.path.realpath("/"))], invalid=[])

    roots: list[Path] = []
    invalid: list[str] = []
    for part in raw.split(os.pathsep):
        text = part.strip()
        if not text:
            continue
        configured = Path(text).expanduser()
        if not configured.is_absolute():
            invalid.append(text)
            continue
        try:
            resolved = Path(os.path.realpath(configured))
        except OSError:
            invalid.append(text)
            continue
        if not resolved.is_dir():
            invalid.append(text)
            continue
        roots.append(resolved)

    roots.sort(key=lambda p: (len(str(p)), str(p)), reverse=True)
    return FsRoots(roots=roots, invalid=invalid)


def resolve_path(path_text: str) -> Path:
    """``path_text`` with ``~`` expanded and every symlink resolved."""
    return Path(os.path.realpath(Path(path_text).expanduser()))


def root_of(path: Path, roots: Sequence[Path]) -> Path | None:
    """The root that holds the resolved ``path``, or None."""
    return next((root for root in roots if path.is_relative_to(root)), None)


def filter_paths_within_roots(paths: Sequence[Path], roots: Sequence[Path] | None) -> list[Path]:
    """Keep only paths whose resolved target lies within ``roots`` (skips escaping symlinks)."""
    if roots is None:
        return list(paths)
    kept: list[Path] = []
    for path in paths:
        if path.is_symlink():
            try:
                target = Path(os.path.realpath(path))
            except OSError:
                continue
            if root_of(target, roots) is None:
                continue
        kept.append(path)
    return kept


class PathRejected(HTTPException):
    """A requested path that :func:`require_path` refused; ``detail`` says why."""


def require_path(path_text: str, roots: Sequence[Path] | None, kind: PathKind, label: str) -> Path:
    """The resolved path of ``path_text``, or :class:`PathRejected`.

    The path must be absolute and lie inside one of ``roots`` (``None``: no roots, for command-line
    use, where relative paths are allowed too). ``kind`` "dir" or "file" also requires an existing
    folder or file; "any" checks only where the path is.
    """
    if "\x00" in path_text:
        raise PathRejected(status_code=400, detail=f"{label} is not a valid path (NUL byte).")
    if roots is not None and not Path(path_text).expanduser().is_absolute():
        raise PathRejected(status_code=400, detail=f"{label} must be absolute.")
    resolved = resolve_path(path_text)
    if roots is not None and root_of(resolved, roots) is None:
        raise PathRejected(
            status_code=503 if not roots else 403,
            detail=no_roots_message() if not roots else f"{label} is outside configured filesystem roots.",
        )
    if kind == "any":
        return resolved
    if not resolved.exists():
        raise PathRejected(status_code=404, detail=f"{label} does not exist.")
    if kind == "dir" and not resolved.is_dir():
        raise PathRejected(status_code=404, detail=f"{label} is not a directory.")
    if kind == "file" and not resolved.is_file():
        raise PathRejected(status_code=404, detail=f"{label} is not a file.")
    return resolved


def outputs_overlap_problem(outputs: Iterable[Path], inputs: Iterable[Path]) -> str | None:
    """Why outputs cannot be written: one is, contains or lies inside an input folder (overwriting it
    would delete input data). All paths resolved."""
    inputs = list(inputs)
    for target in outputs:
        for directory in inputs:
            if target.is_relative_to(directory) or directory.is_relative_to(target):
                return f"Output {target} must not contain or lie inside an input folder ({directory})."
    return None


def no_roots_message() -> str:
    """Why no path is allowed when ``FASTFIB_FS_ROOTS`` names no usable folder."""
    configured = configured_fs_roots()
    if configured.invalid:
        listed = ", ".join(repr(text) for text in configured.invalid)
        return f"None of the configured filesystem roots ({ENV}) is an absolute, existing folder: {listed}."
    return f"No filesystem roots are configured; set {ENV} ({os.pathsep}-separated)."
