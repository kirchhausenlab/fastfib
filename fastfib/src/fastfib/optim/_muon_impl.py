"""The Muon optimizer with an auxiliary Adam for the parameters Muon does not take.

Adapted from Muon by Keller Jordan (https://github.com/KellerJordan/Muon, ``muon.py``), MIT License,
Copyright (c) 2024 Keller Jordan; the licence text is in ``THIRD_PARTY_NOTICES.md`` at the repository
root. Changed here: convolution kernels are reshaped to matrices, the step code shared by the two
optimizers is in helpers, and the functions are annotated.
"""

from __future__ import annotations

import torch
import torch.distributed as dist


def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int) -> torch.Tensor:
    """Approximate the nearest orthogonal matrix using the Muon NS iteration."""

    assert G.ndim >= 2
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.bfloat16()
    if G.size(-2) > G.size(-1):
        X = X.mT

    X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for _ in range(steps):
        A = X @ X.mT
        B = b * A + c * A @ A
        X = a * X + B @ X

    if G.size(-2) > G.size(-1):
        X = X.mT
    return X


def _reshape_for_muon(update: torch.Tensor) -> tuple[torch.Tensor, torch.Size | None]:
    """View convolution kernels as matrices, preserving 2D matrix weights."""

    if update.ndim <= 2:
        return update, None
    return update.reshape(update.shape[0], -1), update.shape


def muon_update(
    grad: torch.Tensor,
    momentum: torch.Tensor,
    beta: float = 0.95,
    ns_steps: int = 5,
    nesterov: bool = True,
) -> torch.Tensor:
    momentum.lerp_(grad, 1 - beta)
    update = grad.lerp_(momentum, beta) if nesterov else momentum
    update_matrix, original_shape = _reshape_for_muon(update)
    update_matrix = zeropower_via_newtonschulz5(update_matrix, steps=ns_steps)
    update_matrix *= max(1, update_matrix.size(-2) / update_matrix.size(-1)) ** 0.5
    if original_shape is not None:
        return update_matrix.reshape(original_shape)
    return update_matrix


def adam_update(
    grad: torch.Tensor,
    buf1: torch.Tensor,
    buf2: torch.Tensor,
    step: int,
    betas: tuple[float, float],
    eps: float,
) -> torch.Tensor:
    buf1.lerp_(grad, 1 - betas[0])
    buf2.lerp_(grad.square(), 1 - betas[1])
    buf1c = buf1 / (1 - betas[0] ** step)
    buf2c = buf2 / (1 - betas[1] ** step)
    return buf1c / (buf2c.sqrt() + eps)


def _muon_init_group(group: dict) -> None:
    group["lr"] = group.get("lr", 0.02)
    group["momentum"] = group.get("momentum", 0.95)
    group["weight_decay"] = group.get("weight_decay", 0)
    assert set(group.keys()) == {"params", "lr", "momentum", "weight_decay", "use_muon"}


def _adam_init_group(group: dict) -> None:
    group["lr"] = group.get("lr", 3e-4)
    group["betas"] = group.get("betas", (0.9, 0.95))
    group["eps"] = group.get("eps", 1e-10)
    group["weight_decay"] = group.get("weight_decay", 0)
    assert set(group.keys()) == {"params", "lr", "betas", "eps", "weight_decay", "use_muon"}


def _pad_count(num_params: int, world_size: int) -> int:
    return (-num_params) % world_size


def _distributed_muon_step(
    optimizer: torch.optim.Optimizer,
    group: dict,
) -> None:
    params = group["params"]
    world_size = dist.get_world_size()
    rank = dist.get_rank()
    pad_count = _pad_count(len(params), world_size)
    params_pad = params + [torch.empty_like(params[-1]) for _ in range(pad_count)]

    for base_i in range(0, len(params), world_size):
        if base_i + rank < len(params):
            p = params[base_i + rank]
            if p.grad is not None:
                state = optimizer.state[p]
                if len(state) == 0:
                    state["momentum_buffer"] = torch.zeros_like(p)
                update = muon_update(p.grad, state["momentum_buffer"], beta=group["momentum"])
                p.mul_(1 - group["lr"] * group["weight_decay"])
                p.add_(update, alpha=-group["lr"])
        dist.all_gather(
            params_pad[base_i : base_i + world_size],
            params_pad[base_i + rank],
        )


def _single_device_muon_step(
    optimizer: torch.optim.Optimizer,
    group: dict,
) -> None:
    for p in group["params"]:
        if p.grad is None:
            continue
        state = optimizer.state[p]
        if len(state) == 0:
            state["momentum_buffer"] = torch.zeros_like(p)
        update = muon_update(p.grad, state["momentum_buffer"], beta=group["momentum"])
        p.mul_(1 - group["lr"] * group["weight_decay"])
        p.add_(update, alpha=-group["lr"])


def _adam_step(
    optimizer: torch.optim.Optimizer,
    group: dict,
) -> None:
    for p in group["params"]:
        if p.grad is None:
            continue
        state = optimizer.state[p]
        if len(state) == 0:
            state["exp_avg"] = torch.zeros_like(p)
            state["exp_avg_sq"] = torch.zeros_like(p)
            state["step"] = 0
        state["step"] += 1
        update = adam_update(
            p.grad,
            state["exp_avg"],
            state["exp_avg_sq"],
            state["step"],
            group["betas"],
            group["eps"],
        )
        p.mul_(1 - group["lr"] * group["weight_decay"])
        p.add_(update, alpha=-group["lr"])


class MuonWithAuxAdam(torch.optim.Optimizer):
    def __init__(self, param_groups: list[dict]) -> None:
        for group in param_groups:
            assert "use_muon" in group
            if group["use_muon"]:
                group["params"] = sorted(group["params"], key=lambda x: x.size(), reverse=True)
                _muon_init_group(group)
            else:
                _adam_init_group(group)
        super().__init__(param_groups, dict())

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            if group["use_muon"]:
                _distributed_muon_step(self, group)
            else:
                _adam_step(self, group)

        return loss


class SingleDeviceMuonWithAuxAdam(torch.optim.Optimizer):
    def __init__(self, param_groups: list[dict]) -> None:
        for group in param_groups:
            assert "use_muon" in group
            if group["use_muon"]:
                group["params"] = sorted(group["params"], key=lambda x: x.size(), reverse=True)
                _muon_init_group(group)
            else:
                _adam_init_group(group)
        super().__init__(param_groups, dict())

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            if group["use_muon"]:
                _single_device_muon_step(self, group)
            else:
                _adam_step(self, group)

        return loss
