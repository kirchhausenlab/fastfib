from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch
from omegaconf import OmegaConf

from fastfib.commands.finetune import FinetuneBase, FinetuneDeblur
from fastfib.commands.inference import Inference
from fastfib.models.models import BaseDenoiser, DeblurModel
from fastfib.models.record import (
    RECORD_KEY,
    check_record,
    make_record,
    network_from_config,
    read_record,
    same_model,
)
from fastfib.models.utils import save_ckpt, save_deblur_ckpt

NETWORK = {
    "chs_in": 1,
    "chs_out": 1,
    "chs_hidden": 4,
    "depth": 1,
    "kernel_size": 3,
    "condition_on_input_stats": True,
}


def save_base(path: Path, network=NETWORK, ndim: int = 2) -> None:
    save_ckpt(path, BaseDenoiser(ndim, network), step=0, record=make_record("base", ndim, network))


def save_deblur(path: Path, network=NETWORK, ndim: int = 2, sigma_max=(2.0, 2.0)) -> None:
    save_deblur_ckpt(
        path,
        base_model=BaseDenoiser(ndim, network),
        deblur_model=DeblurModel(ndim, network, sigma_max),
        step=0,
        record=make_record("deblur", ndim, network, sigma_max),
    )


class RecordTests(unittest.TestCase):
    def test_valid_records(self) -> None:
        base = make_record("base", 3, NETWORK)
        self.assertEqual(base["kind"], "base")
        self.assertNotIn("sigma_max", base)
        deblur = make_record("deblur", 2, NETWORK, [6, 0])
        self.assertEqual(deblur["sigma_max"], [6.0, 0.0])
        self.assertTrue(same_model(base | {"model_ndim": 2}, deblur))
        self.assertFalse(same_model(deblur, make_record("deblur", 2, NETWORK, [2, 2])))

    def test_invalid_records_are_refused(self) -> None:
        good = make_record("deblur", 2, NETWORK, [2, 2])
        cases = [
            ({**good, "format": 0}, "not a FastFIB model record"),
            ({**good, "kind": "other"}, "kind"),
            ({**good, "model_ndim": 4}, "model_ndim"),
            ({**good, "network": {k: v for k, v in NETWORK.items() if k != "depth"}}, "network fields"),
            ({**good, "sigma_max": [2, 2, 2]}, "sigma_max"),
            ({**good, "sigma_max": [-1, 2]}, "sigma_max"),
            ({**make_record("base", 2, NETWORK), "sigma_max": [2, 2]}, "base model"),
        ]
        for record, message in cases:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                check_record(record)

    def test_network_from_config_refuses_invalid_values(self) -> None:
        for field, value in (("kernel_size", 0), ("depth", 1.5), ("chs_hidden", True)):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, f"model.{field}"):
                network_from_config(OmegaConf.create({**NETWORK, field: value}))
        with self.assertRaisesRegex(ValueError, "boolean"):
            network_from_config(OmegaConf.create({**NETWORK, "condition_on_input_stats": "yes"}))

    def test_read_record_uses_the_safe_loader_and_refuses_files_without_one(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "deblur.pt"
            save_deblur(path)
            self.assertEqual(read_record(path), make_record("deblur", 2, NETWORK, [2, 2]))
            self.assertEqual(torch.load(path, weights_only=True)[RECORD_KEY]["kind"], "deblur")
            old = Path(tmp) / "old.pt"
            torch.save({"model": BaseDenoiser(2, NETWORK).state_dict(), "step": 0}, old)
            with self.assertRaisesRegex(ValueError, r"old\.pt has no FastFIB model record\.$"):
                read_record(old)


def _stage(cls, section: dict, *, model_ndim: int = 2):
    """A fine-tune stage with only what reading its model needs."""
    task = cls.__new__(cls)
    task.cfg = OmegaConf.create({"model_ndim": model_ndim})
    task.train_cfg = OmegaConf.create(section)
    task.model_ndim = model_ndim
    task.resolve_load_ckpt_path = lambda: ""
    return task


class FinetuneFromRecordTests(unittest.TestCase):
    def test_base_fine_tuning_takes_the_network_of_a_deblur_file(self) -> None:
        network = {**NETWORK, "kernel_size": 5}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "deblur.pt"
            save_deblur(path, network=network)
            self.assertEqual(_stage(FinetuneBase, {"init_ckpt": str(path)}).model_network(), network)
            with self.assertRaisesRegex(ValueError, "2D model, but this run's data is 3D"):
                _stage(FinetuneBase, {"init_ckpt": str(path)}, model_ndim=3).model_network()

    def test_deblur_fine_tuning_takes_network_and_sigma_max_from_the_deblur_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            deblur, base = Path(tmp) / "deblur.pt", Path(tmp) / "base.pt"
            save_deblur(deblur, sigma_max=(6.0, 6.0))
            save_base(base)
            stage = _stage(FinetuneDeblur, {"init_deblur_ckpt": str(deblur), "base_ckpt": str(base)})
            self.assertEqual(stage.model_spec(), (NETWORK, [6.0, 6.0]))
            # One file is enough: the deblur file's own base.
            stage = _stage(FinetuneDeblur, {"init_deblur_ckpt": str(deblur), "base_ckpt": str(deblur)})
            self.assertEqual(stage.model_spec(), (NETWORK, [6.0, 6.0]))

    def test_deblur_fine_tuning_refuses_a_base_start_or_a_different_base(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            deblur, base, other = Path(tmp) / "deblur.pt", Path(tmp) / "base.pt", Path(tmp) / "other.pt"
            save_deblur(deblur)
            save_base(base)
            save_base(other, network={**NETWORK, "kernel_size": 5})
            with self.assertRaisesRegex(ValueError, "is a base model"):
                _stage(FinetuneDeblur, {"init_deblur_ckpt": str(base), "base_ckpt": str(base)}).model_spec()
            with self.assertRaisesRegex(ValueError, "is not the network of"):
                _stage(FinetuneDeblur, {"init_deblur_ckpt": str(deblur), "base_ckpt": str(other)}).model_spec()


class InferenceStrengthTests(unittest.TestCase):
    def _inference(self, path: Path, sigma, *, model_ndim: int = 2):
        cfg = OmegaConf.create({"model_ndim": model_ndim, "inference": {"sigma": list(sigma), "load_ckpt": str(path)}})
        return Inference(cfg)

    def test_strength_above_the_recorded_sigma_max_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            deblur, base = Path(tmp) / "deblur.pt", Path(tmp) / "base.pt"
            save_deblur(deblur, sigma_max=(2.0, 2.0))
            save_base(base)
            with self.assertRaisesRegex(ValueError, "exceeds the model's sigma_max"):
                self._inference(deblur, [2.0, 2.5])
            with self.assertRaisesRegex(ValueError, "is a base model"):
                self._inference(base, [1.0, 1.0])
            with self.assertRaisesRegex(ValueError, "2D model, but this run's data is 3D"):
                self._inference(deblur, [0.0, 0.0, 0.0], model_ndim=3)


if __name__ == "__main__":
    unittest.main()
