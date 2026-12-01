"""The record folder of each output: ``<save folder>/fastfib/<output name>/``.

Every output folder a job writes in a save folder has a record folder of the same name under
``fastfib/``, holding what the job wrote about that output (settings, logs, models). Files a job
shares between several of its outputs live in the record of its first output; the records of the
others link to them with relative symbolic links.

An output and its record are replaced together. When the records of other outputs link into a record
that is replaced, the files they link to first move into the first of those records (the others are
relinked to it, and a note says where the files came from), so each record keeps describing the output
it belongs to.

A record folder carries the ``record`` marker of ``fastfib.outputs``; FastFIB replaces only those.
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Iterable

from fastfib.outputs import OutputNotReplaceable, claim_output, marked_kind, remove_for_replacement, replace_problem

RECORDS_DIR = "fastfib"
# Written in a record that receives files from a replaced record.
MOVED_NOTE = "MOVED.txt"


def records_root(save_dir: str | os.PathLike) -> Path:
    return Path(save_dir) / RECORDS_DIR


def record_dir(save_dir: str | os.PathLike, output_name: str) -> Path:
    """The record folder of the output ``save_dir/output_name``."""
    return records_root(save_dir) / output_name


def root_problem(save_dir: str | os.PathLike) -> str | None:
    """Why the save folder's ``fastfib/`` cannot hold records; None when it can (or does not exist yet)."""
    root = records_root(save_dir)
    if root.is_symlink():
        return f"{root} is a symbolic link; FastFIB keeps its records only in a real folder there."
    if root.exists() and not root.is_dir():
        return f"{root} is a file; FastFIB needs that name for the folder of its records."
    return None


def replace_records_problem(save_dir: str | os.PathLike, output_names: Iterable[str]) -> str | None:
    """Why the records of ``output_names`` cannot be (re)written; None when they can."""
    problem = root_problem(save_dir)
    if problem:
        return problem
    for name in output_names:
        problem = replace_problem(record_dir(save_dir, name), "record")
        if problem:
            return problem
    return None


def existing_records(save_dir: str | os.PathLike, output_names: Iterable[str]) -> list[Path]:
    """The record folders of ``output_names`` that exist."""
    paths = [record_dir(save_dir, name) for name in output_names]
    return [path for path in paths if path.exists() or path.is_symlink()]


def replace_records(save_dir: str | os.PathLike, output_names: list[str], *, overwrite: bool) -> list[Path]:
    """Give each of ``output_names`` a new, empty record folder and return them, in order.

    Every existing record is checked before any is changed: one FastFIB did not write is refused, and
    without ``overwrite`` so is any existing one. Files that other records link to are handed over to
    those records before a record is deleted.
    """
    problem = replace_records_problem(save_dir, output_names)
    if problem:
        raise OutputNotReplaceable(problem)
    existing = existing_records(save_dir, output_names)
    if existing and not overwrite:
        raise FileExistsError(str(existing[0]))
    root = records_root(save_dir)
    replaced = set(output_names)
    for name in output_names:
        _hand_over(root / name, root, replaced)
        remove_for_replacement(root / name, "record")
    return [claim_output(root / name, "record") for name in output_names]


def share(owner: Path, entry: str, records: Iterable[Path]) -> None:
    """Link ``entry`` of the record ``owner`` into each other record of ``records``."""
    for record in records:
        if record == owner:
            continue
        os.symlink(os.path.relpath(owner / entry, record), record / entry)


def _links_into(old: Path, root: Path, replaced: set[str]) -> dict[str, list[Path]]:
    """Per entry of the record ``old``: the links to it in the other records that stay, in name order."""
    links: dict[str, list[Path]] = {}
    for sibling in sorted(root.iterdir(), key=lambda path: path.name):
        if sibling.name in replaced or sibling.is_symlink() or not sibling.is_dir() or marked_kind(sibling) != "record":
            continue
        for entry in sorted(sibling.iterdir(), key=lambda path: path.name):
            if not entry.is_symlink():
                continue
            target = Path(os.path.normpath(entry.parent / os.readlink(entry)))
            if target.parent == old and (target.exists() or target.is_symlink()):
                links.setdefault(target.name, []).append(entry)
    return links


def _hand_over(old: Path, root: Path, replaced: set[str]) -> None:
    """Move what other records link to out of ``old``, into the first of them; relink the rest."""
    if old.is_symlink() or not old.is_dir():
        return
    when = time.strftime("%Y-%m-%d %H:%M:%S")
    for entry_name, links in _links_into(old, root, replaced).items():
        receiver, *others = links
        source = old / entry_name
        receiver.unlink()
        os.rename(source, receiver)
        for link in others:
            part = link.with_name(link.name + ".part")
            if part.is_symlink() or part.exists():
                part.unlink()
            os.symlink(os.path.relpath(receiver, link.parent), part)
            os.replace(part, link)
        with (receiver.parent / MOVED_NOTE).open("a", encoding="utf-8") as note:
            note.write(
                f"{when}: {entry_name} moved here from {source} when that record was replaced. "
                f"Paths written in its files that begin with {source} now refer to {receiver}.\n"
            )
