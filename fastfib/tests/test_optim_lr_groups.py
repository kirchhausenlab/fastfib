from __future__ import annotations

import unittest

import torch

from fastfib.optim.optim import adjust_learning_rate, get_lr


class _Cfg:
    batch_size = 8

    class optim:
        base_lr = 1e-3
        min_lr = 0.0
        warmup_steps = 2
        total_steps = 10


class OptimLrGroupTests(unittest.TestCase):
    def test_get_lr_generates_unique_group_labels(self) -> None:
        p0 = torch.nn.Parameter(torch.tensor(1.0))
        p1 = torch.nn.Parameter(torch.tensor(2.0))
        optimizer = torch.optim.SGD(
            [
                {"params": [p0], "name": "group"},
                {"params": [p1], "name": "group"},
            ],
            lr=1e-3,
        )

        lr_dict = get_lr(optimizer)
        self.assertIn("group", lr_dict)
        self.assertIn("group_2", lr_dict)

    def test_adjust_learning_rate_respects_lr_scale_and_base_lr(self) -> None:
        p0 = torch.nn.Parameter(torch.tensor(1.0))
        p1 = torch.nn.Parameter(torch.tensor(2.0))
        optimizer = torch.optim.SGD(
            [
                {"params": [p0], "name": "scaled", "lr_scale": 2.0},
                {"params": [p1], "name": "fixed", "base_lr": 0.123},
            ],
            lr=1e-3,
        )

        base_lr = adjust_learning_rate(optimizer, step=1, train_section=_Cfg)
        self.assertAlmostEqual(optimizer.param_groups[0]["lr"], base_lr * 2.0)
        self.assertAlmostEqual(optimizer.param_groups[1]["lr"], 0.123)


if __name__ == "__main__":
    unittest.main()
