from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch
from omegaconf import OmegaConf

from fastfib.commands.train import Train
from fastfib.commands.train_utils import NonFiniteTrainingError
from fastfib.models.record import make_record, read_record
from fastfib.optim.optim import get_eff_lr


_NETWORK = {
    "chs_in": 1,
    "chs_out": 1,
    "chs_hidden": 4,
    "depth": 1,
    "kernel_size": 3,
    "condition_on_input_stats": True,
}


class _ToyBaseModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(1.0, dtype=torch.float32))

    def forward(self, x, input_stats=None):
        _ = input_stats
        return x * self.weight


class _ToyLoss:
    def __call__(self, pred, target):
        return torch.mean((pred - target) ** 2)

    def forward_masked(self, pred, target, mask):
        weights = mask.to(device=pred.device, dtype=pred.dtype)
        denom = weights.sum().clamp_min(1.0)
        return ((pred - target).pow(2) * weights).sum() / denom


class _RecordingScaler:
    def __init__(self) -> None:
        self.step_lrs: list[float] = []

    def __call__(
        self,
        loss,
        optimizer,
        clip_grad=None,
        parameters=None,
        create_graph=False,
    ):
        _ = clip_grad, parameters, create_graph
        self.step_lrs.append(float(optimizer.param_groups[0]["lr"]))
        loss.backward()
        optimizer.step()
        return torch.tensor(1.0, dtype=torch.float32)

    def state_dict(self):
        return {}

    def load_state_dict(self, state_dict):  # pragma: no cover - unused
        _ = state_dict


class _Dashboard:
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []
        self.finish_calls = 0

    def log(self, payload, *, step):
        self.calls.append({"payload": payload, "step": int(step)})

    def finish(self):
        self.finish_calls += 1


class TrainLoopControlTests(unittest.TestCase):
    def _build_batch(self, batch_size: int = 2) -> dict[str, torch.Tensor]:
        x = torch.ones((batch_size, 1, 2, 2), dtype=torch.float32)
        return {
            "collated_input": x.clone(),
            "collated_target": torch.zeros_like(x),
            "collated_input_stats": torch.zeros((batch_size, 2), dtype=torch.float32),
            "collated_mask": torch.ones_like(x),
        }

    def _build_cfg(
        self,
        train_dir: Path,
        *,
        halt_steps: int,
        total_steps: int = 10,
        warmup_steps: int = 2,
        print_freq: int = 10,
        save_freq: int = 10,
        enable_validation: bool = False,
        val_freq: int = 10,
    ):
        return OmegaConf.create(
            {
                "seed": 7,
                "non_interactive": False,
                "train": {
                    "load_ckpt": "",
                    "train_dir": str(train_dir),
                    "batch_size": 2,
                    "mixed_precision": False,
                    "print_freq": print_freq,
                    "save_freq": save_freq,
                    "enable_validation": enable_validation,
                    "val_freq": val_freq,
                    "halt_steps": halt_steps,
                    "clip_grad": 1.0,
                    "optim": {
                        "base_lr": 1e-3,
                        "min_lr": 0.0,
                        "warmup_steps": warmup_steps,
                        "total_steps": total_steps,
                    },
                },
            }
        )

    def _build_task(
        self,
        train_dir: Path,
        *,
        halt_steps: int,
        total_steps: int = 10,
        warmup_steps: int = 2,
        print_freq: int = 10,
        save_freq: int = 10,
        enable_validation: bool = False,
        val_freq: int = 10,
        num_batches: int = 8,
    ):
        cfg = self._build_cfg(
            train_dir,
            halt_steps=halt_steps,
            total_steps=total_steps,
            warmup_steps=warmup_steps,
            print_freq=print_freq,
            save_freq=save_freq,
            enable_validation=enable_validation,
            val_freq=val_freq,
        )

        task = Train.__new__(Train)
        task.cfg = cfg
        task.train_cfg = cfg.train
        task.ddp_state = None
        task.manage_process_group = True
        task.world_size = 1
        task.rank = 0
        task.device = torch.device("cpu")
        task.model_ndim = 2
        task.network = dict(_NETWORK)
        task.input_memory_format = None
        task.compute_dtype = torch.float32
        task.last_val_loss = None
        task.enable_validation = enable_validation
        task.val_freq = val_freq
        task.print_freq = print_freq
        task.clip_grad = 1.0
        task.model = _ToyBaseModel()
        task.optimizer = torch.optim.SGD(
            task.model.parameters(),
            lr=get_eff_lr(cfg.train),
        )
        task.scaler = _RecordingScaler()
        task.loss_fn = _ToyLoss()
        task.dashboard = _Dashboard()
        task.log = lambda *_args, **_kwargs: None
        task.maybe_load_megacache = lambda _input_tensor: None
        task.save_megacache = lambda: None
        task.train_loader = [self._build_batch() for _ in range(num_batches)]
        task.val_loader = None
        return task

    def test_saved_checkpoints_record_the_network_trained(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            train_dir = Path(tmpdir) / "train"
            train_dir.mkdir()
            task = self._build_task(train_dir, halt_steps=1, total_steps=5)
            task.step = 3
            task.save_model()
            expected = make_record("base", 2, _NETWORK)
            self.assertEqual(read_record(train_dir / "3.pt"), expected)
            self.assertEqual(read_record(train_dir / "last.pt"), expected)

    def test_run_training_applies_lr_schedule_before_first_optimizer_step(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            train_dir = Path(tmpdir) / "train"
            train_dir.mkdir()
            task = self._build_task(
                train_dir,
                halt_steps=1,
                total_steps=5,
                warmup_steps=2,
            )

            task.run_training()

            self.assertEqual(task.scaler.step_lrs, [0.0])
            self.assertEqual(task.step, 1)

    def test_resume_with_a_missing_checkpoint_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            train_dir = Path(tmpdir) / "train"
            train_dir.mkdir()
            task = self._build_task(train_dir, halt_steps=3, total_steps=8)
            task.save_model(step=3)
            (train_dir / "last.pt").unlink()  # a numbered save is no stand-in for the requested one
            task.train_cfg.load_ckpt = str(train_dir / "last.pt")
            with self.assertRaisesRegex(FileNotFoundError, "Checkpoint to resume from not found"):
                task.load_or_initialize_training_state()
            task.cfg.model = dict(_NETWORK)
            with self.assertRaisesRegex(FileNotFoundError, "Checkpoint to resume from not found"):
                task.model_network()

    def test_a_non_finite_loss_stops_training_with_an_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            train_dir = Path(tmpdir) / "train"
            train_dir.mkdir()
            task = self._build_task(train_dir, halt_steps=4, total_steps=8, print_freq=2, save_freq=10)
            task.loss_fn.forward_masked = lambda pred, target, mask: (pred * float("nan")).mean()
            with self.assertRaisesRegex(NonFiniteTrainingError, "Non-finite training metric"):
                task.run_training()
            self.assertEqual(task.step, 2)
            self.assertFalse((train_dir / "last.pt").exists())

    def test_run_training_honors_halt_steps_exactly(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            train_dir = Path(tmpdir) / "train"
            train_dir.mkdir()
            task = self._build_task(
                train_dir,
                halt_steps=3,
                total_steps=8,
                warmup_steps=0,
                print_freq=10,
                save_freq=10,
                num_batches=10,
            )

            task.run_training()

            self.assertEqual(len(task.scaler.step_lrs), 3)
            self.assertEqual(task.step, 3)

    def test_run_training_flushes_final_metrics_and_saves_last_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            train_dir = Path(tmpdir) / "train"
            train_dir.mkdir()
            task = self._build_task(
                train_dir,
                halt_steps=3,
                total_steps=10,
                warmup_steps=0,
                print_freq=10,
                save_freq=10,
                num_batches=3,
            )

            task.run_training()

            self.assertEqual(task.step, 3)
            self.assertEqual(task.dashboard.finish_calls, 1)
            self.assertEqual(len(task.dashboard.calls), 1)
            self.assertEqual(task.dashboard.calls[0]["step"], 3)
            self.assertEqual(set(task.dashboard.calls[0]["payload"]["train_loss"]), {"base"})

            checkpoint = torch.load(train_dir / "last.pt", weights_only=False)
            self.assertEqual(checkpoint["step"], 2)

    def test_run_training_triggers_validation_on_completed_step_boundary(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            train_dir = Path(tmpdir) / "train"
            train_dir.mkdir()
            task = self._build_task(
                train_dir,
                halt_steps=3,
                total_steps=8,
                warmup_steps=0,
                print_freq=10,
                save_freq=10,
                enable_validation=True,
                val_freq=3,
                num_batches=5,
            )
            validation_steps: list[int] = []
            task.run_validation_step = lambda step: validation_steps.append(int(step))

            task.run_training()

            self.assertEqual(validation_steps, [3])

    def test_release_resources_is_idempotent_and_clears_task_owned_state(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            train_dir = Path(tmpdir) / "train"
            train_dir.mkdir()
            task = self._build_task(
                train_dir,
                halt_steps=1,
                total_steps=2,
                num_batches=1,
            )
            dashboard = task.dashboard
            task.base_model = _ToyBaseModel()
            task.deblur_model = _ToyBaseModel()
            task.sigma_max = torch.ones(2)

            task.release_resources()
            task.release_resources()

            self.assertEqual(dashboard.finish_calls, 1)
            for attribute in (
                "train_loader",
                "val_loader",
                "dashboard",
                "optimizer",
                "scaler",
                "loss_fn",
                "model",
                "base_model",
                "deblur_model",
                "sigma_max",
            ):
                self.assertIsNone(getattr(task, attribute))

    def test_non_finite_loss_stops_before_saving_when_save_freq_not_multiple_of_print_freq(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            train_dir = Path(tmpdir) / "train"
            train_dir.mkdir()
            task = self._build_task(
                train_dir,
                halt_steps=4,
                total_steps=10,
                warmup_steps=0,
                print_freq=10,
                save_freq=2,
                num_batches=4,
            )
            # Batch 2 produces NaN loss; save_freq=2 runs before print_freq=10.
            task.train_loader[1]["collated_input"].fill_(float("nan"))

            with self.assertRaises(NonFiniteTrainingError):
                task.run_training()

            self.assertFalse((train_dir / "last.pt").exists())

    def test_cpu_ddp_prepare_model_omits_cuda_device_ids(self) -> None:
        from unittest.mock import patch
        from fastfib.models.models import _prepare_model

        class _TinyModel(torch.nn.Module):
            model_ndim = 2

            def __init__(self) -> None:
                super().__init__()
                self.weight = torch.nn.Parameter(torch.ones(2, 2))

        captured_kwargs = {}

        def fake_ddp(model, **kwargs):
            captured_kwargs.update(kwargs)
            return model

        with patch("fastfib.models.models.DDP", side_effect=fake_ddp):
            _prepare_model(
                _TinyModel(),
                device=torch.device("cpu"),
                world_size=2,
                compile=False,
                channels_last_3d=False,
            )

        self.assertNotIn("device_ids", captured_kwargs)
        self.assertNotIn("output_device", captured_kwargs)


if __name__ == "__main__":
    unittest.main()
