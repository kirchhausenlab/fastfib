from __future__ import annotations

import unittest

import torch

from fastfib.loss import PhotometricLoss


class PhotometricLossTests(unittest.TestCase):
    def test_masked_loss_normalizes_by_valid_voxels_only(self) -> None:
        loss = PhotometricLoss()
        pred = torch.tensor([[[[2.0, 100.0], [100.0, 100.0]]]])
        target = torch.zeros_like(pred)
        mask = torch.tensor([[[[1.0, 0.0], [0.0, 0.0]]]])

        value = loss.forward_masked(pred, target, mask)
        expected = torch.sqrt(torch.tensor(2.0**2 + loss.char_loss.eps))

        self.assertTrue(torch.allclose(value, expected))

    def test_masked_loss_returns_zero_when_mask_is_empty(self) -> None:
        loss = PhotometricLoss()
        pred = torch.ones((1, 1, 2, 2), dtype=torch.float32)
        target = torch.zeros_like(pred)
        mask = torch.zeros_like(pred)

        value = loss.forward_masked(pred, target, mask)

        self.assertEqual(float(value.item()), 0.0)


if __name__ == "__main__":
    unittest.main()
