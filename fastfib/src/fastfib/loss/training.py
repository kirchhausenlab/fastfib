from __future__ import annotations

import torch


def sigma_curriculum_scale(
    step: int,
    *,
    ramp_steps: int,
) -> float:
    step = int(step)
    ramp_steps = int(ramp_steps)
    if ramp_steps <= 0:
        return 1.0
    return min((step + 1) / float(ramp_steps), 1.0)


def sample_train_sigma(
    *,
    batch_size: int,
    model_ndim: int,
    sigma_max: torch.Tensor,
    step: int,
    ramp_steps: int,
    device,
) -> torch.Tensor:
    scale = sigma_curriculum_scale(
        step,
        ramp_steps=ramp_steps,
    )
    sigma = torch.rand(
        (int(batch_size), int(model_ndim)),
        device=device,
        dtype=torch.float32,
    ) * (float(scale) * sigma_max.to(device=device, dtype=torch.float32))
    return sigma
