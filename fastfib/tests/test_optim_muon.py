from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn

from fastfib.models.record import make_record
from fastfib.models.utils import load_ckpt, save_ckpt
from fastfib.optim._muon_impl import muon_update, zeropower_via_newtonschulz5
from fastfib.optim.checkpoint import (
    OPTIMIZER_STATE_FORMAT,
    OPTIMIZER_STATE_FORMAT_KEY,
    OPTIMIZER_STATE_WORLD_SIZE_KEY,
)
from fastfib.optim.muon import Muon
from fastfib.optim.optim import adjust_learning_rate, get_optimizer

_RECORD = make_record(
    "base",
    2,
    {"chs_in": 1, "chs_out": 1, "chs_hidden": 4, "depth": 1, "kernel_size": 3, "condition_on_input_stats": True},
)


def _manual_muon_update(
    grad: torch.Tensor,
    momentum: torch.Tensor,
    beta: float = 0.95,
    ns_steps: int = 5,
) -> torch.Tensor:
    momentum = momentum.clone()
    momentum.lerp_(grad, 1 - beta)
    update = grad.clone().lerp_(momentum, beta)
    if update.ndim > 2:
        update = update.reshape(update.shape[0], -1)
    update = zeropower_via_newtonschulz5(update, steps=ns_steps)
    update *= max(1, update.size(-2) / update.size(-1)) ** 0.5
    return update.reshape_as(grad) if grad.ndim > 2 else update


class _TinyMuon3dModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv_in = nn.Conv3d(1, 4, kernel_size=3)
        self.conv_mid = nn.Conv3d(4, 4, kernel_size=3)
        self.norm = nn.BatchNorm3d(4)
        self.conv_out = nn.Conv3d(4, 1, kernel_size=3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv_in(x)
        x = self.conv_mid(x)
        x = self.norm(x)
        return self.conv_out(x)


class _TwoOutputConvModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv_in = nn.Conv3d(1, 4, kernel_size=3)
        self.conv_mid = nn.Conv3d(4, 4, kernel_size=3)
        self.base = nn.Module()
        self.base.out_conv = nn.Conv3d(4, 1, kernel_size=1)
        self.deblur_decoder = nn.Module()
        self.deblur_decoder.out_conv = nn.Conv3d(4, 1, kernel_size=1)


class _CheckpointMuonModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(4, 4) for _ in range(4)])


def _checkpoint_optimizer(model: nn.Module) -> torch.optim.Optimizer:
    return Muon(
        model,
        lr_muon=1e-2,
        lr_adamw=1e-3,
        wd_muon=0.0,
        wd_adamw=0.0,
        betas=(0.8, 0.9),
    )


def _set_explicit_grads(model: nn.Module, scale: float) -> None:
    for index, parameter in enumerate(model.parameters()):
        parameter.grad = torch.full_like(parameter, scale * (index + 1))


def _assert_models_equal(left: nn.Module, right_state: dict[str, torch.Tensor]) -> None:
    for name, parameter in left.state_dict().items():
        torch.testing.assert_close(parameter, right_state[name], rtol=0, atol=0)


def _distributed_muon_checkpoint_worker(
    rank: int,
    world_size: int,
    init_file: str,
    checkpoint_path: str,
    expected_path: str,
) -> None:
    dist.init_process_group(
        "gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world_size,
    )
    try:
        torch.manual_seed(13)
        model = _CheckpointMuonModel()
        optimizer = _checkpoint_optimizer(model)
        _set_explicit_grads(model, 0.1)
        optimizer.step()

        wrote_checkpoint = save_ckpt(
            checkpoint_path,
            model,
            step=0,
            optimizer=optimizer,
            record=_RECORD,
        )
        assert wrote_checkpoint is (rank == 0)
        dist.barrier()

        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        muon_group = next(group for group in checkpoint["optimizer"]["param_groups"] if group["use_muon"])
        assert set(muon_group["params"]) <= set(checkpoint["optimizer"]["state"])
        assert checkpoint[OPTIMIZER_STATE_FORMAT_KEY] == OPTIMIZER_STATE_FORMAT
        assert checkpoint[OPTIMIZER_STATE_WORLD_SIZE_KEY] == world_size

        _set_explicit_grads(model, 0.2)
        optimizer.step()
        expected_state = {name: tensor.detach().clone() for name, tensor in model.state_dict().items()}
        if rank == 0:
            torch.save(expected_state, expected_path)

        torch.manual_seed(99)
        resumed_model = _CheckpointMuonModel()
        resumed_optimizer = _checkpoint_optimizer(resumed_model)
        resumed_step = load_ckpt(
            checkpoint_path,
            resumed_model,
            resumed_optimizer,
            map_location="cpu",
        )
        assert resumed_step == 1

        resumed_muon_group = next(group for group in resumed_optimizer.param_groups if group["use_muon"])
        for index, parameter in enumerate(resumed_muon_group["params"]):
            assert (parameter in resumed_optimizer.state) is (index % world_size == rank)

        _set_explicit_grads(resumed_model, 0.2)
        resumed_optimizer.step()
        _assert_models_equal(resumed_model, expected_state)
    finally:
        dist.destroy_process_group()


class _Cfg:
    batch_size = 256

    class optim:
        optim = "muon"
        base_lr = 1e-4
        min_lr = 0.0
        weight_decay = 1e-6
        epsilon = 1e-8
        betas = (0.8, 0.91)
        total_steps = 10
        warmup_steps = 2
        muon_lr_ratio = 2.0
        muon_weight_decay_ratio = 30.0
        muon_momentum = 0.85


class MuonOptimizerTests(unittest.TestCase):
    def test_muon_update_matches_skewed_conv3d_matrix_rule(self) -> None:
        torch.manual_seed(0)
        grad = torch.randn(8, 4, 1, 1, 1)
        momentum = torch.zeros_like(grad)

        expected = _manual_muon_update(grad, momentum)
        actual = muon_update(grad.clone(), momentum.clone())

        self.assertTrue(torch.allclose(actual, expected))

    def test_single_process_optimizer_steps_conv3d_weights(self) -> None:
        torch.manual_seed(0)
        model = _TinyMuon3dModel()
        optimizer = Muon(
            model,
            lr_muon=1e-2,
            lr_adamw=1e-4,
            wd_muon=0.0,
            wd_adamw=0.0,
        )

        self.assertEqual(optimizer.__class__.__name__, "SingleDeviceMuonWithAuxAdam")

        before = model.conv_mid.weight.detach().clone()
        x = torch.randn(2, 1, 10, 10, 10)
        loss = model(x).sum()
        loss.backward()
        optimizer.step()

        self.assertFalse(torch.allclose(model.conv_mid.weight, before))

    def test_optimizer_step_skips_none_grad_parameters(self) -> None:
        torch.manual_seed(0)
        model = _TinyMuon3dModel()
        optimizer = Muon(
            model,
            lr_muon=1e-2,
            lr_adamw=1e-2,
            wd_muon=0.1,
            wd_adamw=0.1,
        )
        before = {name: param.detach().clone() for name, param in model.named_parameters()}

        optimizer.step()

        for name, param in model.named_parameters():
            self.assertTrue(torch.equal(param, before[name]), name)
        self.assertEqual(len(optimizer.state), 0)

    def test_all_output_conv_weights_use_adamw(self) -> None:
        model = _TwoOutputConvModel()
        optimizer = Muon(model)

        muon_group = next(group for group in optimizer.param_groups if group.get("use_muon"))

        self.assertTrue(any(param is model.conv_mid.weight for param in muon_group["params"]))
        self.assertFalse(any(param is model.conv_in.weight for param in muon_group["params"]))
        self.assertFalse(any(param is model.base.out_conv.weight for param in muon_group["params"]))
        self.assertFalse(any(param is model.deblur_decoder.out_conv.weight for param in muon_group["params"]))

    def test_get_optimizer_forwards_muon_hyperparameters(self) -> None:
        model = _TinyMuon3dModel()
        optimizer = get_optimizer(model, _Cfg)

        muon_group = next(group for group in optimizer.param_groups if group.get("use_muon"))
        adam_groups = [group for group in optimizer.param_groups if not group.get("use_muon")]

        self.assertTrue(any(param is model.conv_mid.weight for param in muon_group["params"]))
        self.assertFalse(any(param is model.conv_in.weight for param in muon_group["params"]))
        self.assertFalse(any(param is model.conv_out.weight for param in muon_group["params"]))
        self.assertTrue(math.isclose(muon_group["lr"], 2e-4, rel_tol=1e-6))
        self.assertTrue(math.isclose(muon_group["weight_decay"], 3e-5, rel_tol=1e-6))
        self.assertTrue(math.isclose(muon_group["momentum"], 0.85, rel_tol=1e-6))
        self.assertTrue(math.isclose(muon_group["lr_scale"], 2.0, rel_tol=1e-6))

        self.assertTrue(adam_groups)
        for group in adam_groups:
            self.assertTrue(math.isclose(group["lr"], 1e-4, rel_tol=1e-6))
            self.assertEqual(group["betas"], (0.8, 0.91))
            self.assertTrue(math.isclose(group["eps"], 1e-8, rel_tol=1e-6))
            self.assertTrue(math.isclose(group["lr_scale"], 1.0, rel_tol=1e-6))

        decay_group = next(group for group in adam_groups if group["weight_decay"] > 0)
        no_decay_group = next(group for group in adam_groups if group["weight_decay"] == 0)
        self.assertTrue(math.isclose(decay_group["weight_decay"], 1e-6, rel_tol=1e-6))
        self.assertEqual(no_decay_group["weight_decay"], 0.0)

    def test_muon_group_learning_rates_stay_scaled(self) -> None:
        optimizer = get_optimizer(_TinyMuon3dModel(), _Cfg)

        base_lr = adjust_learning_rate(optimizer, step=1, train_section=_Cfg)
        for group in optimizer.param_groups:
            self.assertTrue(math.isclose(group["lr"], base_lr * group["lr_scale"], rel_tol=1e-6))

    def test_distributed_checkpoint_restores_full_muon_state_and_changes_world_size(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            init_file = tmp_path / "distributed_init"
            checkpoint_path = tmp_path / "checkpoint.pt"
            expected_path = tmp_path / "expected.pt"
            world_size = 2

            mp.spawn(
                _distributed_muon_checkpoint_worker,
                args=(
                    world_size,
                    str(init_file),
                    str(checkpoint_path),
                    str(expected_path),
                ),
                nprocs=world_size,
                join=True,
            )

            torch.manual_seed(101)
            model = _CheckpointMuonModel()
            optimizer = _checkpoint_optimizer(model)
            step = load_ckpt(
                checkpoint_path,
                model,
                optimizer,
                map_location="cpu",
            )
            self.assertEqual(step, 1)

            muon_group = next(group for group in optimizer.param_groups if group["use_muon"])
            self.assertTrue(all(parameter in optimizer.state for parameter in muon_group["params"]))

            _set_explicit_grads(model, 0.2)
            optimizer.step()
            expected_state = torch.load(expected_path, map_location="cpu", weights_only=True)
            _assert_models_equal(model, expected_state)

    def test_optimizer_state_without_the_current_format_is_refused(self) -> None:
        torch.manual_seed(17)
        source = _CheckpointMuonModel()
        source_optimizer = _checkpoint_optimizer(source)
        _set_explicit_grads(source, 0.1)
        source_optimizer.step()

        with tempfile.TemporaryDirectory() as tmpdir:
            checkpoint_path = Path(tmpdir) / "unversioned.pt"
            torch.save(
                {"model": source.state_dict(), "optimizer": source_optimizer.state_dict(), "step": 3},
                checkpoint_path,
            )
            target = _CheckpointMuonModel()
            with self.assertRaisesRegex(ValueError, "Unsupported optimizer state format None"):
                load_ckpt(checkpoint_path, target, _checkpoint_optimizer(target), map_location="cpu")

    def test_versioned_checkpoint_allows_not_yet_initialized_muon_state(self) -> None:
        source = _CheckpointMuonModel()
        source_optimizer = _checkpoint_optimizer(source)

        with tempfile.TemporaryDirectory() as tmpdir:
            checkpoint_path = Path(tmpdir) / "uninitialized.pt"
            save_ckpt(
                checkpoint_path,
                source,
                step=0,
                optimizer=source_optimizer,
                record=_RECORD,
            )

            target = _CheckpointMuonModel()
            target_optimizer = _checkpoint_optimizer(target)
            step = load_ckpt(
                checkpoint_path,
                target,
                target_optimizer,
                map_location="cpu",
            )

            self.assertEqual(step, 1)
            self.assertEqual(len(target_optimizer.state), 0)

    def test_heterogeneous_muon_parameter_order_matches_between_single_and_distributed(self) -> None:
        from fastfib.optim._muon_impl import MuonWithAuxAdam, SingleDeviceMuonWithAuxAdam

        class _HeteroModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.a = nn.Linear(4, 8, bias=False)
                self.b = nn.Conv2d(1, 6, kernel_size=3, bias=False)
                self.c = nn.Linear(16, 4, bias=False)

        model_a = _HeteroModel()
        model_b = _HeteroModel()
        model_b.load_state_dict(model_a.state_dict())

        dist_opt = MuonWithAuxAdam([{"params": list(model_a.parameters()), "use_muon": True}])
        single_opt = SingleDeviceMuonWithAuxAdam([{"params": list(model_b.parameters()), "use_muon": True}])
        dist_shapes = [tuple(p.shape) for p in dist_opt.param_groups[0]["params"]]
        single_shapes = [tuple(p.shape) for p in single_opt.param_groups[0]["params"]]
        self.assertEqual(dist_shapes, single_shapes)

        # Saving from SingleDeviceMuonWithAuxAdam and loading into MuonWithAuxAdam (and vice versa)
        # preserves exact momentum_buffer tensor shapes per parameter index.
        for p in model_b.parameters():
            p.grad = torch.ones_like(p)
        single_opt.step()
        state = single_opt.state_dict()
        dist_opt.load_state_dict(state)
        for p in dist_opt.param_groups[0]["params"]:
            self.assertEqual(dist_opt.state[p]["momentum_buffer"].shape, p.shape)


if __name__ == "__main__":
    unittest.main()
