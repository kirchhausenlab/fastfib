from __future__ import annotations

import unittest

import torch

from fastfib.commands.train_utils import (
    build_dashboard_payload,
    new_train_window,
    reduce_train_window,
    update_train_window,
)
from fastfib.loss import (
    sample_train_sigma as _sample_train_sigma,
    sigma_curriculum_scale as _sigma_curriculum_scale,
)


class TrainSigmaScheduleTests(unittest.TestCase):
    def test_sigma_curriculum_scale_starts_positive(self) -> None:
        scale = _sigma_curriculum_scale(
            step=0,
            ramp_steps=50,
        )
        self.assertEqual(scale, 1.0 / 50.0)

    def test_sigma_curriculum_scale_reaches_one_after_ramp(self) -> None:
        scale = _sigma_curriculum_scale(
            step=49,
            ramp_steps=50,
        )
        self.assertEqual(scale, 1.0)

    def test_sigma_curriculum_scale_is_one_without_ramp(self) -> None:
        scale = _sigma_curriculum_scale(
            step=0,
            ramp_steps=0,
        )
        self.assertEqual(scale, 1.0)

    def test_sample_train_sigma_respects_curriculum_bound(self) -> None:
        sigma = _sample_train_sigma(
            batch_size=64,
            model_ndim=2,
            sigma_max=torch.tensor([2.0, 4.0]),
            step=1,
            ramp_steps=4,
            device="cpu",
        )
        self.assertLessEqual(float(sigma[:, 0].max()), 1.0)
        self.assertLessEqual(float(sigma[:, 1].max()), 2.0)


class TrainDashboardPayloadTests(unittest.TestCase):
    def test_build_dashboard_payload_includes_grad_norm(self) -> None:
        model = torch.nn.Linear(4, 2)
        optimizer = torch.optim.SGD(model.parameters(), lr=1e-3)

        payload = build_dashboard_payload(optimizer, {"base": 0.5}, grad_norm=1.25)

        self.assertEqual(payload["train_loss"], {"base": 0.5})
        self.assertEqual(payload["grad_norm"], 1.25)
        self.assertEqual(payload["lr"], 1e-3)


class TrainMetricWindowTests(unittest.TestCase):
    def test_reduce_train_window_returns_weighted_losses_and_grad_norm(self) -> None:
        window = new_train_window()
        update_train_window(
            window,
            loss_dict={
                "aux": torch.tensor(1.0),
                "n2n": torch.tensor(2.0),
            },
            batch_size=2,
            grad_norm=torch.tensor(4.0),
            bad_event=False,
        )
        update_train_window(
            window,
            loss_dict={
                "aux": torch.tensor(3.0),
                "n2n": torch.tensor(5.0),
            },
            batch_size=1,
            grad_norm=torch.tensor(1.0),
            bad_event=True,
        )

        reduced = reduce_train_window(window, device=torch.device("cpu"), world_size=1)

        self.assertAlmostEqual(reduced["loss_dict"]["n2n"], 3.0)
        self.assertAlmostEqual(reduced["loss_dict"]["aux"], 5.0 / 3.0)
        self.assertAlmostEqual(reduced["grad_norm"], 2.5)
        self.assertTrue(reduced["bad_event"])


if __name__ == "__main__":
    unittest.main()
