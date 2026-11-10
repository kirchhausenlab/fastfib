from __future__ import annotations

import re
from pathlib import Path

__all__ = ["__version__"]

# The version of a FastFIB release is its tag. The release build writes the tag to VERSION at the
# release root, and nothing else states a version: a development checkout has no such file.
DEVELOPMENT_VERSION = "0.0.0+dev"
_VERSION_FILE = Path(__file__).resolve().parents[3] / "VERSION"
_TAG = re.compile(r"v(\d+(?:\.\d+)*)")


def read_version(version_file: Path = _VERSION_FILE) -> str:
    """The release version (the tag without its ``v``), or the development version without a release."""
    try:
        text = version_file.read_text(encoding="utf-8").strip()
    except OSError:
        return DEVELOPMENT_VERSION
    match = _TAG.fullmatch(text)
    return match.group(1) if match else DEVELOPMENT_VERSION


__version__ = read_version()
