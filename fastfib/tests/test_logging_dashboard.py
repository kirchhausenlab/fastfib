from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from omegaconf import OmegaConf

from fastfib.logging.logging import init_dashboard


class _FakeWandb:
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def init(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(id=f"run-{len(self.calls)}")


class WandbDashboardTests(unittest.TestCase):
    def _build_cfg(self, tmp_path: Path):
        return OmegaConf.create(
            {
                "project": "fastfib-test",
                "exp_dir": str(tmp_path / "exp"),
                "dashboard": "wandb",
                "train": {
                    "train_dir": str(tmp_path / "exp" / "train"),
                },
                "train_deblur": {
                    "train_dir": str(tmp_path / "exp" / "train_deblur"),
                },
            }
        )

    def test_wandb_run_id_is_scoped_to_training_section(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            cfg = self._build_cfg(tmp_path)
            Path(cfg.train.train_dir).mkdir(parents=True)
            Path(cfg.train_deblur.train_dir).mkdir(parents=True)
            fake_wandb = _FakeWandb()

            with patch.dict(sys.modules, {"wandb": fake_wandb}):
                init_dashboard(cfg, section_name="train")
                init_dashboard(cfg, section_name="train_deblur")

            self.assertEqual((Path(cfg.train.train_dir) / "wandb_run_id.txt").read_text(), "run-1")
            self.assertEqual(
                (Path(cfg.train_deblur.train_dir) / "wandb_run_id.txt").read_text(),
                "run-2",
            )
            self.assertIsNone(fake_wandb.calls[0]["id"])
            self.assertIsNone(fake_wandb.calls[1]["id"])
            self.assertEqual(fake_wandb.calls[0]["name"], f"{cfg.exp_dir}::base")
            self.assertEqual(fake_wandb.calls[1]["name"], f"{cfg.exp_dir}::deblur")
            self.assertEqual(fake_wandb.calls[0]["group"], cfg.exp_dir)
            self.assertEqual(fake_wandb.calls[1]["group"], cfg.exp_dir)

    def test_deblur_resume_uses_deblur_run_id_not_base_run_id(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            cfg = self._build_cfg(tmp_path)
            Path(cfg.train.train_dir).mkdir(parents=True)
            Path(cfg.train_deblur.train_dir).mkdir(parents=True)
            (Path(cfg.train.train_dir) / "wandb_run_id.txt").write_text("base-id")
            (Path(cfg.train_deblur.train_dir) / "wandb_run_id.txt").write_text("deblur-id")
            fake_wandb = _FakeWandb()

            with patch.dict(sys.modules, {"wandb": fake_wandb}):
                init_dashboard(cfg, section_name="train_deblur")

            self.assertEqual(fake_wandb.calls[0]["id"], "deblur-id")
            self.assertEqual(fake_wandb.calls[0]["resume"], "allow")


if __name__ == "__main__":
    unittest.main()
