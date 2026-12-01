from __future__ import annotations

import os
import re
from pathlib import Path

TIFF_SUFFIXES = (".tif", ".tiff")

_DIGITS = re.compile(r"(\d+)")


def slice_order_key(name: str) -> tuple:
    parts = _DIGITS.split(name.casefold())
    natural = tuple((1, int(part)) if index % 2 else (0, part) for index, part in enumerate(parts))
    return natural, name


def is_slice_file_name(name: str) -> bool:
    return Path(name).suffix.casefold() in TIFF_SUFFIXES


def list_slice_files(folder: str | os.PathLike) -> list[Path]:
    files: list[Path] = []
    with os.scandir(folder) as entries:
        for entry in entries:
            if not is_slice_file_name(entry.name):
                continue
            try:
                if not entry.is_file():
                    continue
            except OSError:
                continue
            files.append(Path(entry.path))
    files.sort(key=lambda path: slice_order_key(path.name))
    return files
