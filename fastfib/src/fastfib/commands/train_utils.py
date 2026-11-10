from __future__ import annotations

from pathlib import Path

import torch
import torch.distributed as dist

from fastfib.optim.optim import get_lr


class NonFiniteTrainingError(RuntimeError):
    """A training loss or gradient became non-finite; the run stops."""


def resolve_load_ckpt_path(load_ckpt_path) -> str:
    """The checkpoint a run resumes from ("" when it does not resume); a set path must exist."""
    if not load_ckpt_path:
        return ""
    ckpt_path = Path(load_ckpt_path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint to resume from not found: {ckpt_path}")
    return str(ckpt_path)


def build_dashboard_payload(optimizer, train_loss, *, grad_norm=None):
    payload = {"train_loss": train_loss}
    if grad_norm is not None:
        payload["grad_norm"] = float(grad_norm)
    lr_values = get_lr(optimizer)
    for idx, (label, lr) in enumerate(lr_values.items()):
        if idx == 0:
            payload["lr"] = float(lr)
        payload[f"lr/{label}"] = float(lr)
    return payload


def new_train_window():
    return {
        "loss_sums": {},
        "loss_weight": 0.0,
        "grad_norm_sum": 0.0,
        "grad_norm_count": 0,
        "bad_event": False,
    }


def update_train_window(train_window, *, loss_dict, batch_size, grad_norm, bad_event):
    weight = float(batch_size)
    for key, value in loss_dict.items():
        train_window["loss_sums"][key] = train_window["loss_sums"].get(key, 0.0) + float(value.detach()) * weight
    train_window["loss_weight"] += weight
    if grad_norm is not None:
        train_window["grad_norm_sum"] += float(grad_norm.detach())
        train_window["grad_norm_count"] += 1
    train_window["bad_event"] = bool(train_window["bad_event"] or bad_event)


def reduce_train_window(train_window, *, device, world_size):
    loss_keys = sorted(train_window["loss_sums"].keys())
    packed = [train_window["loss_sums"].get(key, 0.0) for key in loss_keys]
    packed.extend(
        [
            train_window["loss_weight"],
            train_window["grad_norm_sum"],
            float(train_window["grad_norm_count"]),
            float(int(train_window["bad_event"])),
        ]
    )
    reduced = torch.tensor(
        packed,
        device=device,
        dtype=torch.float64,
    )
    if world_size > 1 and dist.is_available() and dist.is_initialized():
        dist.all_reduce(reduced, op=dist.ReduceOp.SUM)

    loss_weight = float(reduced[-4].item())
    if loss_weight <= 0.0:
        raise ValueError("Training metric reduction produced zero samples.")

    grad_norm_count = int(round(float(reduced[-2].item())))
    grad_norm = None
    if grad_norm_count > 0:
        grad_norm = float(reduced[-3].item()) / float(grad_norm_count)

    loss_dict = {key: float(reduced[idx].item()) / loss_weight for idx, key in enumerate(loss_keys)}
    bad_event = bool(int(round(float(reduced[-1].item()))) > 0)
    return {
        "loss_dict": loss_dict,
        "grad_norm": grad_norm,
        "bad_event": bad_event,
    }


def deferred_bad_event_message(*, print_freq: int) -> str:
    return (
        "Non-finite training metric detected on at least one rank "
        f"during the last {print_freq}-step sync window; stopping. "
        "Any work since the previous checkpoint/logging boundary should be treated as invalid."
    )
