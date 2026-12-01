import torch
import math

from fastfib.ddp.utils import get_world_size
from fastfib.optim.muon import Muon


def get_eff_lr(train_section):
    return train_section.optim.base_lr * get_world_size() * train_section.batch_size / 256


def _model_is_cuda(model) -> bool:
    first_param = next(iter(model.parameters()), None)
    return bool(first_param is not None and first_param.is_cuda)


def get_optimizer(model, train_section):
    """The optimizer of a validated training section (``optim.optim`` is "adamw" or "muon")."""
    lr = get_eff_lr(train_section)
    optim_cfg = train_section.optim
    optim_name = optim_cfg.optim

    if optim_name == "adamw":
        fused_adamw = optim_cfg.fused_adamw
        capturable = optim_cfg.capturable
        if fused_adamw:
            if not _model_is_cuda(model):
                raise RuntimeError("optim.fused_adamw=true requires model parameters on CUDA.")
            try:
                return torch.optim.AdamW(
                    model.parameters(),
                    lr,
                    betas=optim_cfg.betas,
                    eps=optim_cfg.epsilon,
                    weight_decay=optim_cfg.weight_decay,
                    fused=True,
                    capturable=capturable,
                )
            except Exception as exc:
                raise RuntimeError(
                    "Failed to initialize fused AdamW with optim.fused_adamw=true. "
                    "Your PyTorch/CUDA build may not support fused AdamW on this device."
                ) from exc
        return torch.optim.AdamW(
            model.parameters(),
            lr,
            betas=optim_cfg.betas,
            eps=optim_cfg.epsilon,
            weight_decay=optim_cfg.weight_decay,
            capturable=capturable,
        )
    elif optim_name == "muon":
        muon_lr_ratio = float(optim_cfg.muon_lr_ratio)
        muon_wd_ratio = float(optim_cfg.muon_weight_decay_ratio)
        return Muon(
            model,
            lr_muon=lr * muon_lr_ratio,
            lr_adamw=lr,
            wd_muon=optim_cfg.weight_decay * muon_wd_ratio,
            wd_adamw=optim_cfg.weight_decay,
            betas=tuple(optim_cfg.betas),
            adam_eps=optim_cfg.epsilon,
            muon_momentum=float(optim_cfg.muon_momentum),
            scheduler_base_lr=lr,
        )
    else:
        raise NotImplementedError(f"Optimizer {optim_cfg.optim} not supported.")


def get_lr(optimizer):
    if not optimizer.param_groups:
        raise ValueError("Optimizer does not have any parameter groups")

    lrs = {}
    for idx, param_group in enumerate(optimizer.param_groups):
        if "lr" not in param_group:
            continue

        label = param_group.get("name")
        if not label:
            label = f"group_{idx}"

        key = label
        suffix = 1
        while key in lrs:
            suffix += 1
            key = f"{label}_{suffix}"

        lrs[key] = param_group["lr"]

    return lrs


def adjust_learning_rate(optimizer, step, train_section):
    warmup_steps = train_section.optim.warmup_steps
    total_steps = train_section.optim.total_steps
    if warmup_steps >= total_steps:
        raise ValueError(f"optim.warmup_steps ({warmup_steps}) must be smaller than optim.total_steps ({total_steps}).")
    lr = get_eff_lr(train_section)
    min_lr = float(train_section.optim.min_lr)

    """Decay the learning rate with half-cycle cosine after warmup"""
    if step < warmup_steps:
        lr = lr * step / warmup_steps
    else:
        progress = min(max((step - warmup_steps) / (total_steps - warmup_steps), 0.0), 1.0)
        lr = min_lr + (lr - min_lr) * 0.5 * (1.0 + math.cos(math.pi * progress))
    for param_group in optimizer.param_groups:
        if "lr_scale" in param_group:
            param_group["lr"] = lr * param_group["lr_scale"]
        elif "base_lr" in param_group:
            param_group["lr"] = param_group["base_lr"]
        else:
            param_group["lr"] = lr
    return lr
