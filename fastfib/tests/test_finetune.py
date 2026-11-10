from __future__ import annotations

import unittest
from unittest import mock

from omegaconf import OmegaConf

from fastfib.commands.finetune import Finetune, FinetuneBase, FinetuneDeblur


def _cfg(
    *,
    base_enabled: bool = True,
    deblur_enabled: bool = True,
    deblur_base_ckpt: str = "",
):
    return OmegaConf.create(
        {
            "finetune": {
                "train_dir": "/tmp/finetune",
                "baseline_base_ckpt": "/tmp/baseline/base.pt",
                "baseline_deblur_ckpt": "/tmp/baseline/deblur.pt",
                "base": {
                    "enabled": base_enabled,
                    "train_dir": "/tmp/finetune/base",
                },
                "deblur": {
                    "enabled": deblur_enabled,
                    "base_ckpt": deblur_base_ckpt,
                    "train_dir": "/tmp/finetune/deblur",
                },
            }
        }
    )


class FinetuneOrchestratorTests(unittest.TestCase):
    def test_deblur_uses_finetuned_base_by_default_when_base_stage_runs(self) -> None:
        cfg = _cfg(base_enabled=True)
        task = Finetune(cfg)

        task._resolve_deblur_base_ckpt()

        self.assertEqual(cfg.finetune.deblur.base_ckpt, "/tmp/finetune/base/last.pt")

    def test_deblur_uses_baseline_base_when_base_stage_is_disabled(self) -> None:
        cfg = _cfg(base_enabled=False)
        task = Finetune(cfg)

        task._resolve_deblur_base_ckpt()

        self.assertEqual(cfg.finetune.deblur.base_ckpt, "/tmp/baseline/base.pt")

    def test_explicit_deblur_base_checkpoint_is_preserved(self) -> None:
        cfg = _cfg(base_enabled=True, deblur_base_ckpt="/tmp/manual/base.pt")
        task = Finetune(cfg)

        task._resolve_deblur_base_ckpt()

        self.assertEqual(cfg.finetune.deblur.base_ckpt, "/tmp/manual/base.pt")

    def test_run_training_reuses_one_process_group_for_both_stages(self) -> None:
        cfg = _cfg(base_enabled=True)
        calls = []
        ddp_state = (8, 0, 0)

        class _FakeStage:
            def __init__(self, cfg, *, ddp_state=None, manage_process_group=True):
                self.cfg = cfg
                self.ddp_state = ddp_state
                self.manage_process_group = manage_process_group
                self.rank = 0
                calls.append((type(self).__name__, ddp_state, manage_process_group))

            def run_training(self):
                calls.append((type(self).__name__, "run"))

            def log(self, message):
                calls.append((type(self).__name__, "log", message))

            def release_resources(self):
                calls.append((type(self).__name__, "release"))

        class _FakeBase(_FakeStage):
            pass

        class _FakeDeblur(_FakeStage):
            pass

        with (
            mock.patch("fastfib.commands.finetune.set_DDP", return_value=ddp_state) as set_ddp,
            mock.patch("fastfib.commands.finetune.cleanup") as cleanup,
            mock.patch("fastfib.commands.finetune.FinetuneBase", _FakeBase),
            mock.patch("fastfib.commands.finetune.FinetuneDeblur", _FakeDeblur),
            mock.patch("fastfib.commands.finetune._write_provenance") as write_provenance,
        ):
            Finetune(cfg).run_training()

        set_ddp.assert_called_once_with()
        cleanup.assert_called_once_with(8)
        write_provenance.assert_called_once()
        self.assertIn(("_FakeBase", ddp_state, False), calls)
        self.assertIn(("_FakeDeblur", ddp_state, False), calls)
        self.assertLess(
            calls.index(("_FakeBase", "release")),
            calls.index(("_FakeDeblur", ddp_state, False)),
        )
        self.assertIn(("_FakeDeblur", "release"), calls)
        self.assertNotIn("persistent_workers", cfg.finetune.base)
        self.assertFalse(FinetuneBase.persistent_workers)
        self.assertFalse(FinetuneDeblur.persistent_workers)

    def test_stage_resources_are_released_when_training_fails(self) -> None:
        cfg = _cfg(base_enabled=True, deblur_enabled=False)
        calls = []
        ddp_state = (2, 0, 0)

        class _FailingBase:
            def __init__(self, cfg, *, ddp_state=None, manage_process_group=True):
                _ = cfg, ddp_state, manage_process_group
                calls.append("init")

            def run_training(self):
                calls.append("run")
                raise RuntimeError("training failed")

            def log(self, message):  # pragma: no cover - failure path
                _ = message

            def release_resources(self):
                calls.append("release")

        with (
            mock.patch("fastfib.commands.finetune.set_DDP", return_value=ddp_state),
            mock.patch("fastfib.commands.finetune.cleanup") as cleanup,
            mock.patch("fastfib.commands.finetune.FinetuneBase", _FailingBase),
            mock.patch("fastfib.commands.finetune._write_provenance") as write_provenance,
        ):
            with self.assertRaisesRegex(RuntimeError, "training failed"):
                Finetune(cfg).run_training()

        self.assertEqual(calls, ["init", "run", "release"])
        cleanup.assert_called_once_with(2)
        write_provenance.assert_not_called()


if __name__ == "__main__":
    unittest.main()
