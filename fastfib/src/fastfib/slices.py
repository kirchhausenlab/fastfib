"""The slice files of a volume folder, in the one order every part of FastFIB uses.

A volume is a folder of TIFF planes. Its slices are the regular ``.tif``/``.tiff`` files directly
inside it (the suffix in any letter case), in natural, case-insensitive name order: ``s_9`` comes
before ``s_10``, and ``B2`` after ``a10``. Preprocess, Align, Denoise, training and Neuroglancer
all list a folder with :func:`list_slice_files`, so a slice has the same Z position everywhere.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

TIFF_SUFFIXES = (".tif", ".tiff")

_DIGITS = re.compile(r"(\d+)")


def slice_order_key(name: str) -> tuple:
    """Sort key of a slice file name: digit runs compare as numbers, letters without case.

    Names that differ only in case or in leading zeros compare equal on that rule; the exact name
    then decides, so the order never depends on how the folder was listed.
    """
    parts = _DIGITS.split(name.casefold())
    # ``split`` with one capturing group alternates text (even positions) and digit runs (odd).
    natural = tuple((1, int(part)) if index % 2 else (0, part) for index, part in enumerate(parts))
    return natural, name


def is_slice_file_name(name: str) -> bool:
    return Path(name).suffix.casefold() in TIFF_SUFFIXES


def list_slice_files(folder: str | os.PathLike) -> list[Path]:
    """The slice files directly inside ``folder``, in slice order. Entries that cannot be examined
    are skipped; a folder that cannot be listed raises."""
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
