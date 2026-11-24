"""Which folders FastFIB may delete: only those it wrote, each replaced only by the operation that wrote it.

An operation that writes a folder it may later replace (a run folder of the command line, a Save ROI
output, a denoised volume, the server's record folder of an output) puts a small marker file in it. Before replacing a folder, the same
operation asks :func:`replace_problem`: a folder that is absent, empty, or carries that operation's
marker can go; anything else stays, and the caller reports why.

Alignment, Pretrain and Neuroglancer conversion know their folders by the record each already writes
(``.fastfib-alignment``, ``pretrain_config.yaml``, the dataset manifest) and apply the same rule with it.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Iterable

MARKER_NAME = ".fastfib-output"

# kind -> how the operation is named in messages
KINDS = {
    "run": "a FastFIB command",
    "roi": "Save ROI",
    "denoise": "Denoise",
    # The server's record of an output, in the save folder's fastfib/ (fastfib_server.records).
    "record": "FastFIB as the record of an output",
}


class OutputNotReplaceable(ValueError):
    """The folder is not this operation's to delete."""


def _require_kind(kind: str) -> None:
    if kind not in KINDS:
        raise ValueError(f"Unknown output kind: {kind!r}")


def mark_output(folder: str | os.PathLike, kind: str) -> None:
    """Record that ``kind`` wrote ``folder`` (an existing folder)."""
    _require_kind(kind)
    folder = Path(folder)
    part = folder / f"{MARKER_NAME}.part"
    part.write_text(json.dumps({"written_by": "FastFIB", "kind": kind}) + "\n", encoding="utf-8")
    os.replace(part, folder / MARKER_NAME)


def marked_kind(folder: str | os.PathLike) -> str | None:
    """The kind recorded in ``folder``'s marker; None without a readable marker."""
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
    """Why a new ``kind`` output cannot take the place of ``path``; None when it can."""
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
    """Why ``folder`` cannot be deleted for a new run: it is, or contains, one of the run's inputs."""
    resolved = Path(folder).resolve()
    for item in inputs:
        if item is None or str(item).strip() == "":
            continue
        candidate = Path(item).resolve()
        if candidate == resolved or candidate.is_relative_to(resolved):
            return f"{folder} contains an input of this run ({item}); FastFIB does not delete it."
    return None


def remove_for_replacement(path: str | os.PathLike, kind: str) -> None:
    """Delete ``path`` so a new ``kind`` output can be written there; refuse what is not ``kind``'s."""
    problem = replace_problem(path, kind)
    if problem:
        raise OutputNotReplaceable(problem)
    path = Path(path)
    if path.exists():
        shutil.rmtree(path)


def claim_output(folder: str | os.PathLike, kind: str) -> Path:
    """Make ``folder`` a ``kind`` output: create it when absent and mark it. A folder that already holds
    something else is refused, so that nothing FastFIB did not write is ever marked as its own."""
    problem = replace_problem(folder, kind)
    if problem:
        raise OutputNotReplaceable(problem)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    mark_output(folder, kind)
    return folder
