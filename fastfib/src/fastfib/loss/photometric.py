from __future__ import annotations

import torch
import torch.nn as nn


class CharbonnierLoss(nn.Module):
    name = "charbonnier"

    def __init__(self, eps: float = 1e-6):
        super().__init__()
        self.eps = eps

    def forward(self, delta: torch.Tensor) -> torch.Tensor:
        return torch.mean(torch.sqrt(delta.pow(2) + self.eps))

    def masked_mean(self, delta: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        weights = mask.to(device=delta.device, dtype=delta.dtype)
        per_voxel = torch.sqrt(delta.pow(2) + self.eps)
        denom = weights.sum().clamp_min(1.0)
        return (per_voxel * weights).sum() / denom


class PhotometricLoss(nn.Module):
    name = "photometric"

    def __init__(self):
        super().__init__()
        self.char_loss = CharbonnierLoss()

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return self.char_loss(x - y)

    def forward_masked(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        return self.char_loss.masked_mean(x - y, mask)
