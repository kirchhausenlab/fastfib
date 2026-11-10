from __future__ import annotations

import tempfile
import unittest
from collections import OrderedDict
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn as nn
from omegaconf import OmegaConf

from fastfib.commands.train import Train
from fastfib.models.record import RECORD_KEY, make_record
from fastfib.models.utils import (
    load_base_weights_only_ckpt,
    load_ckpt,
    load_deblur_ckpt,
    load_deblur_weights_only_ckpt,
    save_ckpt,
    save_deblur_ckpt,
)
from fastfib.models.utils import sync_object_from_rank
from fastfib.optim.checkpoint import (
    OPTIMIZER_STATE_FORMAT,
    OPTIMIZER_STATE_FORMAT_KEY,
)
from fastfib.optim.muon import Muon
from fastfib.utils.utils import setup_run


_NETWORK = {
    "chs_in": 1,
    "chs_out": 1,
    "chs_hidden": 4,
    "depth": 1,
    "kernel_size": 3,
    "condition_on_input_stats": True,
}
# The weights below are toy modules; the records only say what a real checkpoint would be.
_BASE_RECORD = make_record("base", 2, _NETWORK)
_DEBLUR_RECORD = make_record("deblur", 2, _NETWORK, [2.0, 2.0])


class _DDPWrapper(nn.Module):
    def __init__(self, module: nn.Module) -> None:
        super().__init__()
        self.module = module

    def forward(self, *args, **kwargs):  # pragma: no cover
        return self.module(*args, **kwargs)


class _CompileWrapper(nn.Module):
    def __init__(self, module: nn.Module) -> None:
        super().__init__()
        self._orig_mod = module

    def forward(self, *args, **kwargs):  # pragma: no cover
        return self._orig_mod(*args, **kwargs)


def _build_model(seed: int) -> nn.Module:
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(4, 3), nn.ReLU(), nn.Linear(3, 2))


def _canonical_model(module: nn.Module) -> nn.Module:
    base = module
    maybe_ddp = getattr(base, "module", None)
    if isinstance(maybe_ddp, nn.Module):
        base = maybe_ddp
    maybe_compiled = getattr(base, "_orig_mod", None)
    if isinstance(maybe_compiled, nn.Module):
        base = maybe_compiled
    return base


def _clone_state_dict(module: nn.Module) -> dict[str, torch.Tensor]:
    return {name: tensor.detach().clone() for name, tensor in _canonical_model(module).state_dict().items()}


def _build_variant(kind: str, seed: int) -> nn.Module:
    base = _build_model(seed)
    if kind == "plain":
        return base
    if kind == "ddp":
        return _DDPWrapper(base)
    if kind == "compile":
        return _CompileWrapper(base)
    if kind == "ddp_compile":
        return _DDPWrapper(_CompileWrapper(base))
    raise ValueError(f"Unknown variant {kind!r}")


class CheckpointStateDictTests(unittest.TestCase):
    variants = ("plain", "ddp", "compile", "ddp_compile")

    def assert_state_dict_equal(self, left: dict[str, torch.Tensor], right: dict[str, torch.Tensor]) -> None:
        self.assertEqual(set(left.keys()), set(right.keys()))
        for key in left.keys():
            torch.testing.assert_close(left[key], right[key], msg=f"Mismatch at {key}")

    def test_save_and_load_work_for_all_wrapper_combinations(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            for source_variant in self.variants:
                source = _build_variant(source_variant, seed=11)
                expected = _clone_state_dict(source)
                checkpoint_path = tmp_path / f"{source_variant}.pt"
                save_ckpt(checkpoint_path, source, step=7, record=_BASE_RECORD)

                for target_variant in self.variants:
                    target = _build_variant(target_variant, seed=1234)
                    step = load_ckpt(checkpoint_path, target)
                    self.assertEqual(step, 8)
                    self.assert_state_dict_equal(_clone_state_dict(target), expected)

    def test_load_ckpt_refuses_wrapper_prefixed_keys(self) -> None:
        # Checkpoints hold the plain model's keys (saving unwraps DDP and torch.compile); nothing else loads.
        base = _build_model(seed=99)
        with tempfile.TemporaryDirectory() as tmpdir:
            for prefix in ("module.", "_orig_mod.", "module._orig_mod."):
                path = Path(tmpdir) / f"prefixed_{prefix.replace('.', '_')}.pt"
                state = OrderedDict((prefix + key, value) for key, value in base.state_dict().items())
                torch.save({"model": state, "step": 3}, path)
                with self.subTest(prefix=prefix), self.assertRaises(RuntimeError):
                    load_ckpt(path, _build_model(seed=1))

    def test_load_ckpt_needs_an_existing_checkpoint(self) -> None:
        model = _build_model(seed=7)
        with self.assertRaisesRegex(ValueError, "Checkpoint path is required"):
            load_ckpt("", model)
        with tempfile.TemporaryDirectory() as tmpdir:
            with self.assertRaises(FileNotFoundError):
                load_ckpt(Path(tmpdir) / "missing.pt", model)
            with self.assertRaises(FileNotFoundError):
                load_base_weights_only_ckpt(Path(tmpdir) / "missing.pt", model)

    def test_load_base_weights_only_reads_base_or_deblur_checkpoint(self) -> None:
        source = _build_model(seed=7)
        expected = _clone_state_dict(source)
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            base_path = tmp_path / "base.pt"
            deblur_path = tmp_path / "deblur.pt"
            save_ckpt(base_path, source, step=4, record=_BASE_RECORD)
            save_deblur_ckpt(
                deblur_path,
                base_model=source,
                deblur_model=_build_model(seed=11),
                step=9,
                record=_DEBLUR_RECORD,
            )

            target = _build_model(seed=123)
            step = load_base_weights_only_ckpt(base_path, target)
            self.assertEqual(step, 5)
            self.assert_state_dict_equal(_clone_state_dict(target), expected)

            # A self-contained deblur checkpoint carries its base: fine-tuning can start from it.
            target = _build_model(seed=456)
            step = load_base_weights_only_ckpt(deblur_path, target)
            self.assertEqual(step, 10)
            self.assert_state_dict_equal(_clone_state_dict(target), expected)

    def test_saved_checkpoints_carry_their_record(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base_path = Path(tmpdir) / "base.pt"
            deblur_path = Path(tmpdir) / "deblur.pt"
            save_ckpt(base_path, _build_model(seed=1), step=0, record=_BASE_RECORD)
            save_deblur_ckpt(
                deblur_path,
                base_model=_build_model(seed=1),
                deblur_model=_build_model(seed=2),
                step=0,
                record=_DEBLUR_RECORD,
            )
            self.assertEqual(torch.load(base_path, weights_only=True)[RECORD_KEY], _BASE_RECORD)
            self.assertEqual(torch.load(deblur_path, weights_only=True)[RECORD_KEY], _DEBLUR_RECORD)
            # A record of the other kind is refused.
            with self.assertRaisesRegex(ValueError, "base record"):
                save_ckpt(base_path, _build_model(seed=1), step=0, record=_DEBLUR_RECORD)
            with self.assertRaisesRegex(ValueError, "deblur record"):
                save_deblur_ckpt(
                    deblur_path,
                    base_model=_build_model(seed=1),
                    deblur_model=_build_model(seed=2),
                    step=0,
                    record=_BASE_RECORD,
                )

    def test_load_deblur_weights_only_requires_deblur_checkpoint(self) -> None:
        source = _build_model(seed=11)
        expected = _clone_state_dict(source)
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            base_path = tmp_path / "base.pt"
            deblur_path = tmp_path / "deblur.pt"
            save_ckpt(base_path, _build_model(seed=7), step=4, record=_BASE_RECORD)
            save_deblur_ckpt(
                deblur_path,
                base_model=_build_model(seed=7),
                deblur_model=source,
                step=9,
                record=_DEBLUR_RECORD,
            )

            target = _build_model(seed=123)
            step = load_deblur_weights_only_ckpt(deblur_path, target)
            self.assertEqual(step, 10)
            self.assert_state_dict_equal(_clone_state_dict(target), expected)

            with self.assertRaisesRegex(ValueError, "requires a fastfib_deblur_v1"):
                load_deblur_weights_only_ckpt(base_path, target)

    def test_deblur_checkpoint_round_trips_complete_muon_optimizer_state(self) -> None:
        base_source = _build_model(seed=7)
        deblur_source = _build_model(seed=11)
        optimizer = Muon(
            deblur_source,
            lr_muon=1e-2,
            lr_adamw=1e-3,
            wd_muon=0.0,
            wd_adamw=0.0,
        )
        for parameter in deblur_source.parameters():
            parameter.grad = torch.ones_like(parameter)
        optimizer.step()

        with tempfile.TemporaryDirectory() as tmpdir:
            checkpoint_path = Path(tmpdir) / "deblur_muon.pt"
            save_deblur_ckpt(
                checkpoint_path,
                base_model=base_source,
                deblur_model=deblur_source,
                step=5,
                optimizer=optimizer,
                record=_DEBLUR_RECORD,
            )
            checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
            self.assertEqual(
                checkpoint[OPTIMIZER_STATE_FORMAT_KEY],
                OPTIMIZER_STATE_FORMAT,
            )

            base_target = _build_model(seed=100)
            deblur_target = _build_model(seed=101)
            target_optimizer = Muon(
                deblur_target,
                lr_muon=1e-2,
                lr_adamw=1e-3,
                wd_muon=0.0,
                wd_adamw=0.0,
            )
            step = load_deblur_ckpt(
                checkpoint_path,
                base_model=base_target,
                deblur_model=deblur_target,
                optimizer=target_optimizer,
                map_location="cpu",
            )

            self.assertEqual(step, 6)
            self.assert_state_dict_equal(
                _clone_state_dict(base_target),
                _clone_state_dict(base_source),
            )
            self.assert_state_dict_equal(
                _clone_state_dict(deblur_target),
                _clone_state_dict(deblur_source),
            )
            muon_group = next(group for group in target_optimizer.param_groups if group["use_muon"])
            self.assertTrue(all(parameter in target_optimizer.state for parameter in muon_group["params"]))


class SetupRunResumeTests(unittest.TestCase):
    def test_resume_existing_session_sets_default_last_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            train_dir = Path(tmpdir) / "train"
            train_dir.mkdir()
            cfg = OmegaConf.create({"train": {"load_ckpt": ""}})

            with patch("fastfib.utils.utils.prompt", side_effect=[False, True]):
                new_run = setup_run(
                    train_dir,
                    cfg=cfg,
                    resumable=True,
                    non_interactive=False,
                )

            self.assertFalse(new_run)
            self.assertEqual(cfg.train.load_ckpt, str(train_dir / "last.pt"))

    def test_resume_existing_session_preserves_explicit_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            train_dir = Path(tmpdir) / "train"
            train_dir.mkdir()
            explicit_ckpt = str(train_dir / "manual.pt")
            cfg = OmegaConf.create({"train": {"load_ckpt": explicit_ckpt}})

            with patch("fastfib.utils.utils.prompt", side_effect=[False, True]):
                new_run = setup_run(
                    train_dir,
                    cfg=cfg,
                    resumable=True,
                    non_interactive=False,
                )

            self.assertFalse(new_run)
            self.assertEqual(cfg.train.load_ckpt, explicit_ckpt)


class SyncObjectFromRankTests(unittest.TestCase):
    @patch("fastfib.models.utils.dist.is_available", return_value=True)
    @patch("fastfib.models.utils.dist.is_initialized", return_value=False)
    def test_sync_object_from_rank_is_noop_without_process_group(self, *_mocks) -> None:
        self.assertEqual(sync_object_from_rank("local.pt"), "local.pt")

    @patch("fastfib.models.utils.dist.is_available", return_value=True)
    @patch("fastfib.models.utils.dist.is_initialized", return_value=True)
    @patch("fastfib.models.utils.dist.broadcast_object_list")
    def test_sync_object_from_rank_broadcasts_value(self, mock_broadcast, *_mocks) -> None:
        def _populate(objects, src):
            self.assertEqual(src, 0)
            self.assertEqual(objects[0], "")
            objects[0] = "synced.pt"

        mock_broadcast.side_effect = _populate

        self.assertEqual(sync_object_from_rank("", src=0), "synced.pt")


class TrainInitSessionResumeTests(unittest.TestCase):
    def _build_task(self, *, rank: int):
        task = Train.__new__(Train)
        task.cfg = OmegaConf.create(
            {
                "seed": 7,
                "dashboard": "disabled",
                "non_interactive": False,
                "train": {
                    "train_dir": "/tmp/train",
                    "load_ckpt": "",
                },
            }
        )
        task.ddp_state = (2, rank, "cpu")
        task.manage_process_group = True
        return task

    @patch("fastfib.commands.training_loop.logger_info")
    @patch("fastfib.commands.training_loop.sync_nodes")
    @patch("fastfib.commands.training_loop.init_dashboard")
    @patch("fastfib.commands.training_loop.set_logger")
    @patch("fastfib.commands.training_loop.set_global_seed")
    @patch("fastfib.commands.training_loop.set_torch_backends")
    @patch("fastfib.commands.training_loop.dist.is_initialized", return_value=True)
    @patch("fastfib.commands.training_loop.dist.is_available", return_value=True)
    @patch("fastfib.commands.training_loop.setup_run")
    @patch("fastfib.commands.training_loop.sync_object_from_rank")
    def test_init_session_syncs_rank_zero_resume_checkpoint_before_broadcast(
        self,
        mock_sync_object,
        mock_setup_run,
        *_mocks,
    ) -> None:
        task = self._build_task(rank=0)

        def _resume_existing_session(*args, **kwargs):
            task.cfg.train.load_ckpt = "/tmp/train/last.pt"
            return False

        mock_setup_run.side_effect = _resume_existing_session
        mock_sync_object.side_effect = lambda value, src=0: value

        Train.init_session(task)

        mock_sync_object.assert_called_once_with("/tmp/train/last.pt", src=0)
        self.assertEqual(task.cfg.train.load_ckpt, "/tmp/train/last.pt")

    @patch("fastfib.commands.training_loop.logger_info")
    @patch("fastfib.commands.training_loop.sync_nodes")
    @patch("fastfib.commands.training_loop.init_dashboard")
    @patch("fastfib.commands.training_loop.set_logger")
    @patch("fastfib.commands.training_loop.set_global_seed")
    @patch("fastfib.commands.training_loop.set_torch_backends")
    @patch("fastfib.commands.training_loop.dist.is_initialized", return_value=True)
    @patch("fastfib.commands.training_loop.dist.is_available", return_value=True)
    @patch("fastfib.commands.training_loop.setup_run")
    @patch("fastfib.commands.training_loop.sync_object_from_rank", return_value="/tmp/train/last.pt")
    def test_init_session_applies_synced_resume_checkpoint_on_nonzero_rank(
        self,
        mock_sync_object,
        mock_setup_run,
        *_mocks,
    ) -> None:
        task = self._build_task(rank=1)

        Train.init_session(task)

        mock_setup_run.assert_not_called()
        mock_sync_object.assert_called_once_with("", src=0)
        self.assertEqual(task.cfg.train.load_ckpt, "/tmp/train/last.pt")


if __name__ == "__main__":
    unittest.main()
