"""Published model files hold the weights and the record only, and load wherever a model is used."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from torch import nn

from fastfib.models.publish import publish_models, strip_for_publication
from fastfib.models.record import RECORD_KEY, make_record, read_record
from fastfib.models.utils import (
    load_base_weights_only_ckpt,
    load_deblur_ckpt,
    load_deblur_weights_only_ckpt,
    save_ckpt,
    save_deblur_ckpt,
)

_NETWORK = {"chs_in": 1, "chs_out": 1, "chs_hidden": 4, "depth": 1, "kernel_size": 3, "condition_on_input_stats": True}
_BASE_RECORD = make_record("base", 2, _NETWORK)
_DEBLUR_RECORD = make_record("deblur", 2, _NETWORK, [2.0, 2.0])


def _model(seed: int) -> nn.Module:
    torch.manual_seed(seed)
    return nn.Sequential(nn.Conv2d(1, 4, 3), nn.Conv2d(4, 1, 3))


def _trained(model: nn.Module) -> torch.optim.Optimizer:
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    model(torch.ones(1, 1, 8, 8)).sum().backward()
    optimizer.step()
    return optimizer


def _write_training_checkpoints(root: Path) -> tuple[nn.Module, nn.Module]:
    base, deblur = _model(1), _model(2)
    (root / "2d" / "toy" / "base").mkdir(parents=True)
    (root / "2d" / "toy" / "deblur").mkdir(parents=True)
    save_ckpt(root / "2d" / "toy" / "base" / "last.pt", base, 41, _trained(base), record=_BASE_RECORD)
    save_deblur_ckpt(
        root / "2d" / "toy" / "deblur" / "last.pt",
        base_model=base,
        deblur_model=deblur,
        step=41,
        optimizer=_trained(deblur),
        record=_DEBLUR_RECORD,
    )
    return base, deblur


def _equal(first: nn.Module, second: nn.Module) -> bool:
    return all(
        torch.equal(a, b) for a, b in zip(first.state_dict().values(), second.state_dict().values(), strict=True)
    )


def test_published_files_keep_weights_and_record_and_drop_the_training_state(tmp_path: Path) -> None:
    base, deblur = _write_training_checkpoints(tmp_path / "trained")
    sums = publish_models(tmp_path / "trained", tmp_path / "published")

    assert [relative for _, relative in sums] == ["2d/toy/base/last.pt", "2d/toy/deblur/last.pt"]
    listed = (tmp_path / "published" / "SHA256SUMS").read_text().splitlines()
    assert listed == [f"{digest}  {relative}" for digest, relative in sums]

    base_file = tmp_path / "published" / "2d" / "toy" / "base" / "last.pt"
    deblur_file = tmp_path / "published" / "2d" / "toy" / "deblur" / "last.pt"
    assert set(torch.load(base_file, weights_only=True)) == {"model", "step", RECORD_KEY}
    assert set(torch.load(deblur_file, weights_only=True)) == {
        "checkpoint_type",
        "base_model",
        "deblur_model",
        "step",
        RECORD_KEY,
    }
    assert "optimizer" in torch.load(tmp_path / "trained" / "2d" / "toy" / "base" / "last.pt", weights_only=True)
    assert base_file.stat().st_size < (tmp_path / "trained" / "2d" / "toy" / "base" / "last.pt").stat().st_size

    # Everything Denoise and fine-tuning do with a bundled model works on the published file.
    assert read_record(base_file) == _BASE_RECORD
    assert read_record(deblur_file) == _DEBLUR_RECORD
    for file in (base_file, deblur_file):  # a deblur file carries its base
        loaded = _model(99)
        assert load_base_weights_only_ckpt(file, loaded) == 42
        assert _equal(loaded, base)
    loaded = _model(99)
    load_deblur_weights_only_ckpt(deblur_file, loaded)
    assert _equal(loaded, deblur)
    loaded_base, loaded_deblur = _model(98), _model(99)
    assert load_deblur_ckpt(deblur_file, base_model=loaded_base, deblur_model=loaded_deblur) == 42
    assert _equal(loaded_base, base) and _equal(loaded_deblur, deblur)


def test_only_checkpoints_with_a_record_are_published(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="has no FastFIB model record"):
        strip_for_publication({"model": {}, "step": 0})
    with pytest.raises(ValueError, match="is missing step"):
        strip_for_publication({"model": {}, RECORD_KEY: _BASE_RECORD})
    _write_training_checkpoints(tmp_path / "trained")
    (tmp_path / "published").mkdir()
    (tmp_path / "published" / "old.txt").write_text("x")
    with pytest.raises(FileExistsError):
        publish_models(tmp_path / "trained", tmp_path / "published")
