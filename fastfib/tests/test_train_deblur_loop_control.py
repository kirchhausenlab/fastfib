from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch
from omegaconf import OmegaConf

from fastfib.commands.train_deblur import TrainDeblur
from fastfib.models.record import make_record, read_record
from fastfib.models.utils import DEBLUR_CHECKPOINT_TYPE, save_ckpt
from fastfib.optim.optim import get_eff_lr

_NETWORK = {
    "chs_in": 1,
    "chs_out": 1,
    "chs_hidden": 4,
    "depth": 1,
    "kernel_size": 3,
    "condition_on_input_stats": True,
}
_BASE_RECORD = make_record("base", 2, _NETWORK)


class _ToyBaseModel(torch.nn.Module):
    def __init__(self, weight: float = 1.0) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(float(weight), dtype=torch.float32))

    def forward(self, x, input_stats=None, return_features: bool = False):
        _ = input_stats
        y0 = x * self.weight
        if return_features:
            return y0, [y0]
        return y0


class _ToyDeblurModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(0.5, dtype=torch.float32))
        self.sigma_history: list[torch.Tensor] = []

    def forward(self, guides, sigma, input_stats=None):
        _ = input_stats
        if sigma is None:
            raise ValueError("sigma is required")
        self.sigma_history.append(sigma.detach().cpu().clone())
        return guides[-1] * self.weight

    def apply_blur_kernel(self, rec, sigma):
        _ = sigma
        return rec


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

    def log(self, payload, *, step):
        self.calls.append({"payload": payload, "step": int(step)})


class TrainDeblurLoopControlTests(unittest.TestCase):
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
        base_ckpt: Path,
        halt_steps: int,
        total_steps: int = 10,
        warmup_steps: int = 2,
        print_freq: int = 10,
        save_freq: int = 10,
        enable_validation: bool = False,
        val_freq: int = 10,
        lambda_zero_consistency: float = 0.0,
    ):
        return OmegaConf.create(
            {
                "seed": 7,
                "non_interactive": False,
                "model_ndim": 2,
                "train_deblur": {
                    "load_ckpt": "",
                    "base_ckpt": str(base_ckpt),
                    "train_dir": str(train_dir),
                    "batch_size": 2,
                    "mixed_precision": False,
                    "print_freq": print_freq,
                    "save_freq": save_freq,
                    "enable_validation": enable_validation,
                    "val_freq": val_freq,
                    "halt_steps": halt_steps,
                    "clip_grad": 1.0,
                    "sigma_max": [2.0, 2.0],
                    "sigma_ramp_steps": 4,
                    "lambda_zero_consistency": lambda_zero_consistency,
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
        base_ckpt: Path,
        halt_steps: int,
        total_steps: int = 10,
        warmup_steps: int = 2,
        print_freq: int = 10,
        save_freq: int = 10,
        enable_validation: bool = False,
        val_freq: int = 10,
        lambda_zero_consistency: float = 0.0,
        num_batches: int = 8,
    ) -> TrainDeblur:
        cfg = self._build_cfg(
            train_dir,
            base_ckpt=base_ckpt,
            halt_steps=halt_steps,
            total_steps=total_steps,
            warmup_steps=warmup_steps,
            print_freq=print_freq,
            save_freq=save_freq,
            enable_validation=enable_validation,
            val_freq=val_freq,
            lambda_zero_consistency=lambda_zero_consistency,
        )

        task = TrainDeblur.__new__(TrainDeblur)
        task.cfg = cfg
        task.train_cfg = cfg.train_deblur
        task.ddp_state = None
        task.manage_process_group = False
        task.world_size = 1
        task.rank = 0
        task.device = torch.device("cpu")
        task.model_ndim = 2
        task.input_memory_format = None
        task.compute_dtype = torch.float32
        task.step = 0
        task.last_val_loss = None
        task.enable_validation = enable_validation
        task.val_freq = val_freq
        task.print_freq = print_freq
        task.clip_grad = 1.0
        task.network = dict(_NETWORK)
        task.sigma_max_values = [2.0, 2.0]
        task.sigma_max = torch.tensor([2.0, 2.0], dtype=torch.float32)
        task.lambda_anchor = 1.0
        task.lambda_zero_consistency = lambda_zero_consistency
        task.sigma_ramp_steps = 4
        task.base_model = _ToyBaseModel(weight=-1.0)
        task.deblur_model = _ToyDeblurModel()
        task.optimizer = torch.optim.SGD(
            task.deblur_model.parameters(),
            lr=get_eff_lr(cfg.train_deblur),
        )
        task.scaler = _RecordingScaler()
        task.loss_fn = _ToyLoss()
        task.dashboard = _Dashboard()
        task.log = lambda *_args, **_kwargs: None
        task.maybe_load_megacache = lambda _input_tensor: None
        task.save_megacache = lambda: None
        task.train_loader = [self._build_batch() for _ in range(num_batches)]
        task.val_loader = [self._build_batch()] if enable_validation else None
        return task

    def test_fresh_run_loads_finished_base_checkpoint_and_starts_deblur_at_zero(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            train_dir = tmp_path / "train_deblur"
            train_dir.mkdir()
            base_ckpt = tmp_path / "base_last.pt"
            save_ckpt(base_ckpt, _ToyBaseModel(weight=2.0), step=17, record=_BASE_RECORD)
            task = self._build_task(
                train_dir,
                base_ckpt=base_ckpt,
                halt_steps=1,
                total_steps=5,
            )

            task.run_training()

            self.assertEqual(task.step, 1)
            self.assertEqual(float(task.base_model.weight.item()), 2.0)
            self.assertFalse(task.base_model.weight.requires_grad)
            checkpoint = torch.load(train_dir / "last.pt", weights_only=True)
            self.assertEqual(checkpoint["checkpoint_type"], DEBLUR_CHECKPOINT_TYPE)
            self.assertEqual(checkpoint["step"], 0)
            # The checkpoint is self-contained: it does not record where its base model came from.
            self.assertNotIn("base_ckpt", checkpoint)
            self.assertFalse(list(train_dir.glob("*.part")))
            self.assertIn("base_model", checkpoint)
            self.assertIn("deblur_model", checkpoint)
            self.assertNotIn("model", checkpoint)
            # The new deblur model records its network (the base's) and its sigma_max.
            self.assertEqual(read_record(train_dir / "last.pt"), make_record("deblur", 2, _NETWORK, [2.0, 2.0]))

    def test_zero_consistency_runs_from_first_deblur_step(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            train_dir = tmp_path / "train_deblur"
            train_dir.mkdir()
            base_ckpt = tmp_path / "base_last.pt"
            save_ckpt(base_ckpt, _ToyBaseModel(weight=1.0), step=3, record=_BASE_RECORD)
            task = self._build_task(
                train_dir,
                base_ckpt=base_ckpt,
                halt_steps=1,
                total_steps=5,
                lambda_zero_consistency=1.0,
            )

            task.run_training()

            self.assertGreaterEqual(len(task.deblur_model.sigma_history), 2)
            self.assertTrue(
                any(torch.equal(sigma, torch.zeros_like(sigma)) for sigma in task.deblur_model.sigma_history)
            )

    def test_validation_uses_current_step_for_sigma_sampling(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            train_dir = tmp_path / "train_deblur"
            train_dir.mkdir()
            base_ckpt = tmp_path / "base_last.pt"
            save_ckpt(base_ckpt, _ToyBaseModel(weight=1.0), step=3, record=_BASE_RECORD)
            task = self._build_task(
                train_dir,
                base_ckpt=base_ckpt,
                halt_steps=1,
                enable_validation=True,
            )
            recorded_steps: list[int | None] = []

            def _record_sigma(batch_size: int, *, step: int | None = None):
                recorded_steps.append(step)
                return torch.zeros((batch_size, 2), dtype=torch.float32)

            task._sample_train_sigma = _record_sigma

            val_loss = task.run_validation_step(3)

            self.assertEqual(recorded_steps, [3])
            self.assertIsNotNone(val_loss)
            self.assertIn("n2n", val_loss)
            self.assertIn("total", val_loss)

    def test_validation_preinitializes_all_loss_keys_when_rank_has_zero_batches(self) -> None:
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            train_dir = tmp_path / "train_deblur"
            train_dir.mkdir()
            base_ckpt = tmp_path / "base_last.pt"
            save_ckpt(base_ckpt, _ToyBaseModel(weight=1.0), step=3, record=_BASE_RECORD)
            task = self._build_task(
                train_dir,
                base_ckpt=base_ckpt,
                halt_steps=1,
                enable_validation=True,
                lambda_zero_consistency=0.25,
            )
            task.lambda_anchor = 0.5
            task.world_size = 2
            task.rank = 0
            task.val_loader = []  # Rank 0 received 0 batches; another rank supplied samples.

            reduce_calls = []

            def fake_all_reduce(tensor, op=None):
                _ = op
                reduce_calls.append(tensor)
                if len(reduce_calls) == 1:
                    tensor.fill_(2.0)  # global sample_count from other rank
                else:
                    tensor.fill_(4.0)

            with (
                patch("fastfib.commands.train_deblur.dist.is_available", return_value=True),
                patch("fastfib.commands.train_deblur.dist.is_initialized", return_value=True),
                patch("fastfib.commands.train_deblur.dist.all_reduce", side_effect=fake_all_reduce),
                patch("fastfib.commands.train_deblur.sync_nodes"),
            ):
                val_loss = task.run_validation_step(5)

            # 1 for sample_count + 4 pre-initialized keys (n2n, anchor, zero, total).
            self.assertEqual(len(reduce_calls), 5)
            self.assertEqual(set(val_loss.keys()), {"n2n", "anchor", "zero", "total"})
            self.assertEqual(val_loss["total"], 2.0)


if __name__ == "__main__":
    unittest.main()
