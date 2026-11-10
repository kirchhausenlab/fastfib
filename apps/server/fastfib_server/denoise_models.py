"""Denoise models: the bundled checkpoints, the run settings per 2D/3D, and checkpoint inspection.

A model is described by its checkpoint's record (``fastfib/src/fastfib/models/record.py``): kind,
2D/3D, network and sigma_max. Bundled models are named files; their names ("1 nm", "SE → BSE") are
labels only. How a job runs (patches, batch sizes, steps, optimizer) comes from the template of the
model's 2D/3D.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

DenoiseDimension = Literal["2d", "3d"]
DenoiseVariant = Literal["base", "deblur"]


@dataclass(frozen=True)
class DenoiseRunSpec:
    """How a Denoise job runs for one dimensionality: its config template."""

    dimension: DenoiseDimension
    template_filename: str

    @property
    def model_ndim(self) -> int:
        return 2 if self.dimension == "2d" else 3

    @property
    def channels_last_3d(self) -> bool:
        return self.dimension == "3d"

    def template_path(self, fastfib_root: Path) -> Path:
        return fastfib_root / "config" / self.template_filename


_RUN_SPECS: dict[DenoiseDimension, DenoiseRunSpec] = {
    "2d": DenoiseRunSpec(dimension="2d", template_filename="config_finetune_2d.yaml"),
    "3d": DenoiseRunSpec(dimension="3d", template_filename="config_finetune_3d.yaml"),
}


def get_denoise_run_spec(dimension: str) -> DenoiseRunSpec:
    try:
        return _RUN_SPECS[dimension]  # type: ignore[index]
    except KeyError as exc:
        raise ValueError(f"Unsupported Denoise dimension: {dimension!r}.") from exc


@dataclass(frozen=True)
class BundledModel:
    """A bundled model: a base and a deblur checkpoint under ``fastfib/models/<folder>/``."""

    id: str
    dimension: DenoiseDimension
    name: str  # e.g. "1 nm"; a label, nothing reads meaning into it
    direction: Literal["se-bse", "bse-se"]
    folder: str

    @property
    def label(self) -> str:
        arrow = "SE → BSE" if self.direction == "se-bse" else "BSE → SE"
        return f"{self.dimension.upper()} {self.name} {arrow}"

    def checkpoint_path(self, fastfib_root: Path, variant: DenoiseVariant) -> Path:
        return fastfib_root / "models" / self.folder / variant / "last.pt"


# Every 2D/3D, name and direction, each under ``fastfib/models/<2d|3d>/<name>-<direction>/``.
BUNDLED_MODELS: tuple[BundledModel, ...] = tuple(
    BundledModel(
        id=f"{dim}-{res}-{direction}",
        dimension=dim,
        name=res.replace("nm", " nm"),
        direction=direction,
        folder=f"{dim}/{res}-{direction}",
    )
    for dim in ("3d", "2d")
    for res in ("1nm", "5nm")
    for direction in ("se-bse", "bse-se")
)


def get_bundled_model(model_id: str) -> BundledModel:
    for model in BUNDLED_MODELS:
        if model.id == model_id:
            return model
    raise ValueError(f"Unknown bundled Denoise model: {model_id!r}.")


def inspect_denoise_checkpoint(checkpoint_path: Path) -> dict[str, Any]:
    """The record of a checkpoint (kind, 2D/3D, sigma_max), checked against its weights.

    Runs in the fastfib environment (see ``_main``); a checkpoint without a record is refused.
    """
    import torch
    from fastfib.models.record import record_of

    try:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise ValueError(f"Unable to read checkpoint {checkpoint_path}: {exc}") from exc
    if not isinstance(checkpoint, dict):
        raise ValueError("Checkpoint must contain a dictionary payload.")
    record = record_of(checkpoint, checkpoint_path)

    deblur_file = checkpoint.get("checkpoint_type") == "fastfib_deblur_v1"
    if deblur_file != (record["kind"] == "deblur"):
        raise ValueError(f"{checkpoint_path} records a {record['kind']} model, but its weights are not one.")
    state = checkpoint.get("base_model" if deblur_file else "model")
    if not isinstance(state, dict):
        raise ValueError(f"{checkpoint_path} is missing its base model weights.")
    weight_ndims = {
        int(value.ndim) - 2
        for key, value in state.items()
        if str(key).endswith("weight") and hasattr(value, "ndim") and int(value.ndim) in {4, 5}
    }
    if weight_ndims != {record["model_ndim"]}:
        raise ValueError(f"{checkpoint_path} records a {record['model_ndim']}D model, but its weights are not.")

    return {
        "path": str(checkpoint_path),
        "kind": record["kind"],
        "dimension": f"{record['model_ndim']}d",
        "sigma_max": record.get("sigma_max"),
        "network": record["network"],
    }


def _main() -> int:
    parser = argparse.ArgumentParser(description="Inspect a FastFIB Denoise checkpoint safely.")
    parser.add_argument("--inspect", type=Path, required=True)
    args = parser.parse_args()
    try:
        result = inspect_denoise_checkpoint(args.inspect.resolve())
    except Exception as exc:
        print(str(exc), file=sys.stderr)
        return 2
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
