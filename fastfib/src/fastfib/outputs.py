from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Iterable

MARKER_NAME = ".fastfib-output"

KINDS = {
    "run": "a FastFIB command",
    "roi": "Save ROI",
    "denoise": "Denoise",
    "record": "FastFIB as the record of an output",
}


class OutputNotReplaceable(ValueError):
    pass


def _require_kind(kind: str) -> None:
    if kind not in KINDS:
        raise ValueError(f"Unknown output kind: {kind!r}")


def mark_output(folder: str | os.PathLike, kind: str) -> None:
    _require_kind(kind)
    folder = Path(folder)
    part = folder / f"{MARKER_NAME}.part"
    part.write_text(json.dumps({"written_by": "FastFIB", "kind": kind}) + "\n", encoding="utf-8")
    os.replace(part, folder / MARKER_NAME)


def marked_kind(folder: str | os.PathLike) -> str | None:
    try:
        record = json.loads((Path(folder) / MARKER_NAME).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    kind = record.get("kind") if isinstance(record, dict) else None
    return kind if isinstance(kind, str) else None


def _is_empty_dir(folder: Path) -> bool:
    with os.scandir(folder) as entries:
        return next(entries, None) is None


def replace_problem(path: str | os.PathLike, kind: str) -> str | None:
    _require_kind(kind)
    path = Path(path)
    if path.is_symlink():
        return f"{path} is a symbolic link; FastFIB does not replace it."
    if not path.exists():
        return None
    if not path.is_dir():
        return f"{path} is a file, not a folder; FastFIB does not replace it."
    if _is_empty_dir(path):
        return None
    written_by = marked_kind(path)
    if written_by == kind:
        return None
    if written_by in KINDS:
        return (
            f"{path} was written by {KINDS[written_by]}, not by {KINDS[kind]}; FastFIB does not replace it. "
            "Choose another name, or delete the folder yourself."
        )
    return (
        f"{path} was not written by FastFIB (it has no {MARKER_NAME} file); FastFIB does not delete it. "
        "Choose another name, or delete the folder yourself."
    )


def inputs_inside_problem(folder: str | os.PathLike, inputs: Iterable[str | os.PathLike]) -> str | None:
    resolved = Path(folder).resolve()
    for item in inputs:
        if item is None or str(item).strip() == "":
            continue
        candidate = Path(item).resolve()
        if candidate == resolved or candidate.is_relative_to(resolved):
            return f"{folder} contains an input of this run ({item}); FastFIB does not delete it."
    return None


def remove_for_replacement(path: str | os.PathLike, kind: str) -> None:
    problem = replace_problem(path, kind)
    if problem:
        raise OutputNotReplaceable(problem)
    path = Path(path)
    if path.exists():
        shutil.rmtree(path)


def claim_output(folder: str | os.PathLike, kind: str) -> Path:
    problem = replace_problem(folder, kind)
    if problem:
        raise OutputNotReplaceable(problem)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    mark_output(folder, kind)
    return folder
