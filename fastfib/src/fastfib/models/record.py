"""The record every checkpoint carries: what the model is, so that nothing else has to say it.

A record holds the model's kind (``base`` or ``deblur``), its dimension (``model_ndim``), its network
(the fields of the training config's ``model`` section) and, for a deblur model, ``sigma_max``. It is
made of plain values, so ``torch.load(weights_only=True)`` reads it. Only ``train`` (the network) and
``train-deblur`` (sigma_max) decide these values; every other stage takes them from the checkpoint it
starts from.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

RECORD_KEY = "fastfib_record"
RECORD_FORMAT = 1
NETWORK_FIELDS = ("chs_in", "chs_out", "chs_hidden", "depth", "kernel_size", "condition_on_input_stats")


def network_from_config(model_section) -> dict[str, Any]:
    """The network of a ``model`` config section, as plain values."""
    if model_section is None:
        raise ValueError("The model section is required to create a new network.")
    network = {}
    for field in NETWORK_FIELDS:
        value = model_section.get(field) if hasattr(model_section, "get") else None
        if field == "condition_on_input_stats":
            if value is not None and not isinstance(value, bool):
                raise ValueError("model.condition_on_input_stats must be a boolean.")
            network[field] = True if value is None else value
            continue
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"model.{field} must be a positive integer.")
        network[field] = value
    return network


def make_record(kind: str, model_ndim: int, network: dict, sigma_max=None) -> dict[str, Any]:
    record = {
        "format": RECORD_FORMAT,
        "kind": kind,
        "model_ndim": int(model_ndim),
        "network": {field: network[field] for field in NETWORK_FIELDS},
    }
    if kind == "deblur":
        record["sigma_max"] = [float(v) for v in sigma_max]
    return check_record(record)


def check_record(record, where: str = "checkpoint record") -> dict[str, Any]:
    """``record`` when it is complete and consistent; ValueError otherwise."""
    if not isinstance(record, dict) or record.get("format") != RECORD_FORMAT:
        raise ValueError(f"The {where} is not a FastFIB model record (format {RECORD_FORMAT}).")
    kind = record.get("kind")
    if kind not in ("base", "deblur"):
        raise ValueError(f"The {where} has kind {kind!r}; expected 'base' or 'deblur'.")
    ndim = record.get("model_ndim")
    if ndim not in (2, 3):
        raise ValueError(f"The {where} has model_ndim {ndim!r}; expected 2 or 3.")
    network = record.get("network")
    if not isinstance(network, dict) or set(network) != set(NETWORK_FIELDS):
        raise ValueError(f"The {where} must list exactly the network fields {', '.join(NETWORK_FIELDS)}.")
    if kind == "deblur":
        sigma_max = record.get("sigma_max")
        if (
            not isinstance(sigma_max, list)
            or len(sigma_max) != ndim
            or any(isinstance(v, bool) or not isinstance(v, (int, float)) or v < 0 for v in sigma_max)
        ):
            raise ValueError(f"The {where} needs sigma_max: {ndim} values >= 0 (one per axis).")
    elif "sigma_max" in record:
        raise ValueError(f"The {where} is a base model and cannot have sigma_max.")
    return record


def record_of(checkpoint: dict, path) -> dict[str, Any]:
    """The record of a loaded checkpoint; refused when it has none."""
    if RECORD_KEY not in checkpoint:
        raise ValueError(f"{path} has no FastFIB model record.")
    return check_record(checkpoint[RECORD_KEY], where=f"record of {path}")


def read_record(path) -> dict[str, Any]:
    """The record of the checkpoint at ``path`` (read with the safe loader)."""
    import torch

    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict):
        raise ValueError(f"{path} is not a FastFIB checkpoint.")
    return record_of(checkpoint, path)


def same_model(first: dict, second: dict) -> bool:
    """Whether two records describe the same network (and the same sigma_max for two deblur models)."""
    keys = ("model_ndim", "network") + (("sigma_max",) if first["kind"] == second["kind"] == "deblur" else ())
    return all(first.get(key) == second.get(key) for key in keys)


def require_ndim(record: dict, model_ndim: int, path) -> None:
    """The data's dimension (``model_ndim`` of the run) must be the model's."""
    if record["model_ndim"] != int(model_ndim):
        raise ValueError(
            f"{path} is a {record['model_ndim']}D model, but this run's data is {int(model_ndim)}D (model_ndim)."
        )
