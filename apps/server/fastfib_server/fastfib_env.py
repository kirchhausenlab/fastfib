"""The FastFIB source tree the server runs from, and the environment of the FastFIB processes it starts.

The server lives at ``<repo>/apps/server/fastfib_server``; the processing package at ``<repo>/fastfib``.
Job stages run in the root environment's Python (``<repo>/.venv``) unless ``FASTFIB_PYTHON`` names another.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Any

PYTHON_ENV = "FASTFIB_PYTHON"


def repo_root() -> Path:
    """The repository (or release) root holding ``fastfib/`` and ``apps/``."""
    root = Path(__file__).resolve().parents[3]
    if not (root / "fastfib" / "src").is_dir():
        raise RuntimeError(
            f"The FastFIB server at {Path(__file__).resolve().parent} is not inside a FastFIB source tree."
        )
    return root


def fastfib_root() -> Path:
    return repo_root() / "fastfib"


def python_executable() -> str:
    """The Python that runs FastFIB stages: ``FASTFIB_PYTHON``, else the root ``.venv``."""
    override = (os.environ.get(PYTHON_ENV) or "").strip()
    if override:
        return override
    candidate = repo_root() / ".venv" / "bin" / "python"
    if not candidate.is_file():
        raise RuntimeError(
            f"No FastFIB Python found: {candidate} does not exist. Run `uv sync` in {repo_root()} or set {PYTHON_ENV}."
        )
    return str(candidate)


def subprocess_env(**overrides: str) -> dict[str, str]:
    """The server's environment with ``fastfib/src`` first on ``PYTHONPATH``, unbuffered output, and ``overrides``."""
    env = os.environ.copy()
    src = str(fastfib_root() / "src")
    env["PYTHONPATH"] = os.pathsep.join([src, env["PYTHONPATH"]]) if env.get("PYTHONPATH") else src
    env["PYTHONUNBUFFERED"] = "1"
    env.update(overrides)
    return env


def source_version() -> dict[str, Any]:
    """What code ran: the git commit of a checkout and the ``VERSION`` of a release (each None when absent)."""
    root = repo_root()
    commit = None
    if (root / ".git").exists():
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True, timeout=30
        ).stdout.strip()
    version_file = root / "VERSION"
    version = version_file.read_text(encoding="utf-8").strip() if version_file.is_file() else None
    return {"git_commit": commit, "release_version": version}
