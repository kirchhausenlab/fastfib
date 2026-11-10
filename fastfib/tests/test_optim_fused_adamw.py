from __future__ import annotations

import unittest
from types import SimpleNamespace

import torch

from fastfib.optim.optim import get_optimizer


def _build_cfg(*, optim_name: str, fused_adamw: bool, capturable: bool):
    return SimpleNamespace(
        batch_size=8,
        optim=SimpleNamespace(
            optim=optim_name,
            base_lr=1e-3,
            weight_decay=1e-4,
            betas=[0.9, 0.999],
            epsilon=1e-8,
            fused_adamw=fused_adamw,
            capturable=capturable,
        ),
    )


class FusedAdamWTests(unittest.TestCase):
    def test_non_fused_adamw_still_works_on_cpu(self) -> None:
        model = torch.nn.Linear(4, 2)
        cfg = _build_cfg(optim_name="adamw", fused_adamw=False, capturable=False)
        optimizer = get_optimizer(model, cfg)
        self.assertIsInstance(optimizer, torch.optim.AdamW)
        self.assertFalse(bool(optimizer.defaults.get("fused", False)))


if __name__ == "__main__":
    unittest.main()
