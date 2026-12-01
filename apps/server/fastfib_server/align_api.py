from __future__ import annotations

from pathlib import Path
from typing import Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from fastfib_server import fs_roots, alignment_settings
from fastfib_server.validate_datasets import validate_datasets

router = APIRouter(prefix="/align")


class AlignDatasetPairRequest(BaseModel):
    primary_dir: str = Field(..., min_length=1)
    secondary_dir: str | None = None


class ValidateAlignDatasetsRequest(BaseModel):
    pairs: list[AlignDatasetPairRequest] = Field(..., min_length=1)
    # The Denoise page validates here too; it reads uint8 only.
    consumer: Literal["align", "denoise"] = "align"


def secondary_mismatch_reason(has_secondary: list[bool]) -> str | None:
    """The message for a run where some sets have a secondary detector and others do not."""
    if all(has_secondary) or not any(has_secondary):
        return None
    without = [index + 1 for index, present in enumerate(has_secondary) if not present]
    with_ = [index + 1 for index, present in enumerate(has_secondary) if present]

    def sets(numbers: list[int]) -> str:
        label = "set" if len(numbers) == 1 else "sets"
        listed = ", ".join(str(n) for n in numbers[:-1]) + (" and " if len(numbers) > 1 else "") + str(numbers[-1])
        return f"{label} {listed}"

    verb = "has" if len(without) == 1 else "have"
    their = "do" if len(with_) > 1 else "does"
    return (
        f"{sets(without).capitalize()} {verb} no secondary detector, but {sets(with_)} {their}. Within one run, "
        f"either every set has a secondary detector or none does: run {sets(without)} on {'its' if len(without) == 1 else 'their'} own."
    )


@router.post("/validate-datasets")
def validate_align_datasets_endpoint(payload: ValidateAlignDatasetsRequest) -> dict:
    configured = fs_roots.configured_fs_roots()
    roots = configured.roots

    pair_results: list[dict] = []
    top_reasons: list[str] = []

    for idx, pair in enumerate(payload.pairs):
        primary = pair.primary_dir.strip()
        secondary = (pair.secondary_dir or "").strip()
        pair_reasons: list[str] = []

        if not primary:
            pair_reasons.append("Alignment-source directory is required.")
            result = {
                "valid": False,
                "reasons": pair_reasons,
                "tifCountExpected": None,
                "xyzShapeExpected": None,
                "datasets": [],
            }
        else:
            result = validate_datasets(
                [primary, *([secondary] if secondary else [])],
                allowed_roots=roots,
                round_down_shapes=False,
                consumer=payload.consumer,
            )
            pair_reasons.extend(str(reason) for reason in result.get("reasons", []) if reason)
            if secondary:
                datasets_meta = list(result.get("datasets") or [])
                resolved_primary = datasets_meta[0].get("resolvedPath") if len(datasets_meta) > 0 else None
                resolved_secondary = datasets_meta[1].get("resolvedPath") if len(datasets_meta) > 1 else None
                same_dir = (
                    resolved_primary == resolved_secondary
                    if resolved_primary and resolved_secondary
                    else Path(primary).resolve() == Path(secondary).resolve()
                )
                if same_dir:
                    pair_reasons.append("The two detector directories must be different.")

        pair_valid = bool(result.get("valid")) and not pair_reasons
        datasets = list(result.get("datasets") or [])
        if not pair_valid:
            detail = "; ".join(pair_reasons) or "Dataset validation failed."
            top_reasons.append(f"Pair {idx + 1}: {detail}")

        pair_results.append(
            {
                "index": idx,
                "valid": pair_valid,
                "reasons": pair_reasons,
                "tifCountExpected": result.get("tifCountExpected"),
                "xyzShapeExpected": result.get("xyzShapeExpected"),
                "primary": datasets[0] if len(datasets) > 0 else None,
                "secondary": datasets[1] if len(datasets) > 1 else None,
                "datasets": datasets,
            }
        )

    # Sets run independently, so their types may differ; but every setting is shared by all
    # sets, so either every set has a secondary detector or none does.
    secondary_reason = secondary_mismatch_reason([bool((pair.secondary_dir or "").strip()) for pair in payload.pairs])
    if secondary_reason:
        top_reasons.append(secondary_reason)

    result = {
        "valid": all(pair["valid"] for pair in pair_results) and secondary_reason is None,
        "reasons": top_reasons,
        "pairs": pair_results,
    }

    result["fsRoots"] = [str(r) for r in roots]
    if configured.invalid:
        result["fsRootsInvalid"] = configured.invalid
    return result


@router.get("/settings")
def alignment_settings_endpoint() -> dict:
    """Method constants of the alignment that a run may override, with their validated defaults."""
    try:
        spec = alignment_settings.settings_spec()
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return {"settings": list(spec)}
