"""Checkpoints as they are published: the weights and the record, nothing of the training run.

A checkpoint saved during training also holds the optimizer and scaler state, which only a resumed
training of that same run reads. Denoise and fine-tuning start from the weights alone, so the bundled
models are published without that state (a base model file is half the size).

    python -m fastfib.models.publish SOURCE_DIR OUT_DIR

copies every ``last.pt`` under SOURCE_DIR to the same relative path under OUT_DIR, stripped, checks
that each copy holds exactly the source's weights and record, and writes ``SHA256SUMS`` (the format
of ``packaging/linux/models.sha256``) in OUT_DIR.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path
from typing import Any

import torch

from fastfib.models.record import RECORD_KEY, record_of
from fastfib.models.utils import DEBLUR_CHECKPOINT_TYPE

# What a published checkpoint holds, by kind of file.
_BASE_KEYS = ("model", "step", RECORD_KEY)
_DEBLUR_KEYS = ("checkpoint_type", "base_model", "deblur_model", "step", RECORD_KEY)


def strip_for_publication(checkpoint: dict[str, Any], path: str | Path = "checkpoint") -> dict[str, Any]:
    """The weights, step and record of a training checkpoint (a new dict; the tensors are shared)."""
    record_of(checkpoint, path)
    deblur = checkpoint.get("checkpoint_type") == DEBLUR_CHECKPOINT_TYPE
    keys = _DEBLUR_KEYS if deblur else _BASE_KEYS
    missing = [key for key in keys if key not in checkpoint]
    if missing:
        raise ValueError(f"{path} is missing {', '.join(missing)}.")
    return {key: checkpoint[key] for key in keys}


def _same_weights(first: dict, second: dict) -> bool:
    return first.keys() == second.keys() and all(torch.equal(first[key], second[key]) for key in first)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def publish_models(source_dir: Path, out_dir: Path) -> list[tuple[str, str]]:
    """Write the stripped copy of every ``last.pt`` under ``source_dir``; (checksum, relative path) of each."""
    sources = sorted(source_dir.rglob("last.pt"))
    if not sources:
        raise FileNotFoundError(f"No last.pt under {source_dir}.")
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"{out_dir} is not empty; choose a new folder.")
    sums: list[tuple[str, str]] = []
    for source in sources:
        relative = source.relative_to(source_dir)
        original = torch.load(source, map_location="cpu", weights_only=True)
        stripped = strip_for_publication(original, source)
        target = out_dir / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        torch.save(stripped, target)

        # The copy is what will be used: read it back and compare it with the source.
        written = torch.load(target, map_location="cpu", weights_only=True)
        if written[RECORD_KEY] != original[RECORD_KEY] or written["step"] != original["step"]:
            raise RuntimeError(f"{target} does not carry the record and step of {source}.")
        for key in ("model", "base_model", "deblur_model"):
            if (key in original) != (key in written) or (
                key in original and not _same_weights(original[key], written[key])
            ):
                raise RuntimeError(f"{target} does not carry the {key} weights of {source}.")
        sums.append((_sha256(target), relative.as_posix()))
        print(f"{relative}: {source.stat().st_size / 1e6:.1f} MB -> {target.stat().st_size / 1e6:.1f} MB")
    (out_dir / "SHA256SUMS").write_text(
        "".join(f"{digest}  {relative}\n" for digest, relative in sums), encoding="utf-8"
    )
    return sums


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Write the bundled models as they are published: weights and record only."
    )
    parser.add_argument(
        "source_dir", type=Path, help="Folder of training checkpoints (<2d|3d>/<name>/<base|deblur>/last.pt)."
    )
    parser.add_argument("out_dir", type=Path, help="New folder for the published files and their SHA256SUMS.")
    args = parser.parse_args(argv)
    sums = publish_models(args.source_dir, args.out_dir)
    print(f"Wrote {len(sums)} files and SHA256SUMS to {args.out_dir}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
