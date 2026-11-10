"""Method constants of the alignment (``fastfib.alignment.settings``), read in the FastFIB environment.

The server does not import the processing package; it asks the configured FastFIB Python for the
constants (names, kinds, validated defaults, descriptions) and for the check of overridden values,
so both come from the same code the alignment runs.
"""

from __future__ import annotations

import functools
import json
import subprocess
from collections.abc import Callable
from typing import Any

from fastfib_server import fastfib_env

_SPEC = """
import json
from fastfib.alignment import settings
defaults = settings.defaults()
print(json.dumps([
    dict(name=name, kind=kind, default=defaults[name], description=description)
    for name, (_module, _attribute, kind, description) in settings.CONSTANTS.items()
]))
"""

_CHECK = """
import json, sys
from fastfib.alignment import settings
try:
    settings.checked(json.loads(sys.stdin.read()))
except ValueError as error:
    print(str(error))
    sys.exit(2)
"""


def _run(code: str, stdin: str = "") -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [fastfib_env.python_executable(), "-c", code],
        input=stdin,
        cwd=str(fastfib_env.fastfib_root()),
        env=fastfib_env.subprocess_env(),
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )


def settings_spec() -> tuple[dict[str, Any], ...]:
    """Every overridable constant: name, kind ("int", "float", "ints"), validated default, description."""
    return _settings_spec(fastfib_env.python_executable())


@functools.lru_cache(maxsize=4)
def _settings_spec(_python: str) -> tuple[dict[str, Any], ...]:
    # Cached per interpreter: the constants are those of the code that Python runs.
    result = _run(_SPEC)
    if result.returncode != 0:
        detail = (result.stderr or result.stdout).strip().splitlines()
        raise RuntimeError("Cannot read the alignment settings: " + (detail[-1] if detail else "no output"))
    return tuple(json.loads(result.stdout))


def check_settings(values: dict[str, Any], reject: Callable[[str], Exception]) -> dict[str, Any]:
    """Return the overrides that differ from the defaults, after the alignment's own check."""
    spec = {item["name"]: item for item in settings_spec()}
    unknown = sorted(set(values) - set(spec))
    if unknown:
        raise reject(f"Unknown alignment setting: {', '.join(unknown)}.")
    changed = {name: value for name, value in values.items() if value != spec[name]["default"]}
    if changed:
        result = _run(_CHECK, json.dumps(changed))
        if result.returncode == 2:
            raise reject(f"Invalid alignment setting: {result.stdout.strip()}.")
        if result.returncode != 0:
            detail = (result.stderr or result.stdout).strip().splitlines()
            raise RuntimeError("Cannot check the alignment settings: " + (detail[-1] if detail else "no output"))
    return changed


def setting_argument(name: str, value: Any) -> str:
    """``--setting`` value of the alignment command."""
    text = ",".join(str(int(v)) for v in value) if isinstance(value, list) else repr(value)
    return f"{name}={text}"
