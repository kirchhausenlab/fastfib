from __future__ import annotations

import torch
import torch.distributed as dist
import torch.nn as nn

from fastfib.models.utils import unwrap_model

from ._muon_impl import MuonWithAuxAdam, SingleDeviceMuonWithAuxAdam

NormTypes = (
    nn.BatchNorm1d,
    nn.BatchNorm2d,
    nn.BatchNorm3d,
    nn.GroupNorm,
    nn.LayerNorm,
    nn.InstanceNorm1d,
    nn.InstanceNorm2d,
    nn.InstanceNorm3d,
)
ConvTypes = (nn.Conv1d, nn.Conv2d, nn.Conv3d)
EmbedTypes = (nn.Embedding,)


def _first_conv_name(mod_map: dict[str, nn.Module]) -> str:
    for name, module in mod_map.items():
        if isinstance(module, ConvTypes):
            return name
    return ""


def _out_conv_names(mod_map: dict[str, nn.Module]) -> set[str]:
    candidates = {
        name for name, module in mod_map.items() if name.endswith("out_conv") and isinstance(module, ConvTypes)
    }
    if candidates:
        return candidates

    last = ""
    for name, module in mod_map.items():
        if isinstance(module, ConvTypes):
            last = name
    return {last} if last else set()


def _collect_special_param_names(mod_map: dict[str, nn.Module]) -> dict[str, set[str]]:
    norm_param_names: set[str] = set()
    embed_param_names: set[str] = set()

    for module_name, module in mod_map.items():
        if isinstance(module, NormTypes):
            for param_name, _ in module.named_parameters(recurse=False):
                norm_param_names.add(f"{module_name}.{param_name}" if module_name else param_name)
        if isinstance(module, EmbedTypes):
            for param_name, _ in module.named_parameters(recurse=False):
                embed_param_names.add(f"{module_name}.{param_name}" if module_name else param_name)

    first_conv = _first_conv_name(mod_map)
    out_convs = _out_conv_names(mod_map)
    first_conv_w = f"{first_conv}.weight" if first_conv else ""
    out_conv_weights = {f"{name}.weight" for name in out_convs}

    return {
        "norms": norm_param_names,
        "embeds": embed_param_names,
        "first_conv_w": {first_conv_w} if first_conv_w else set(),
        "out_conv_w": out_conv_weights,
    }


def _strip_wrapper_prefixes(name: str) -> str:
    prefixes = ("module.", "_orig_mod.")
    stripped = name
    changed = True
    while changed:
        changed = False
        for prefix in prefixes:
            if stripped.startswith(prefix):
                stripped = stripped[len(prefix) :]
                changed = True
    return stripped


def _use_distributed_muon() -> bool:
    return dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1


def Muon(
    maybe_wrapped_model: nn.Module,
    *,
    lr_muon: float = 2e-2,
    lr_adamw: float = 3e-4,
    wd_muon: float = 1e-2,
    wd_adamw: float = 1e-2,
    betas=(0.9, 0.95),
    adam_eps: float = 1e-10,
    muon_momentum: float = 0.95,
    scheduler_base_lr: float | None = None,
) -> torch.optim.Optimizer:
    maybe_ddp = getattr(maybe_wrapped_model, "module", None)
    model_for_params = maybe_ddp if isinstance(maybe_ddp, nn.Module) else maybe_wrapped_model
    mod_map = dict(unwrap_model(model_for_params).named_modules())
    special = _collect_special_param_names(mod_map)
    norm_names = special["norms"]
    embed_names = special["embeds"]
    io_exclusions = special["first_conv_w"] | special["out_conv_w"]

    muon_params: list[torch.nn.Parameter] = []
    adamw_decay: list[torch.nn.Parameter] = []
    adamw_no_decay: list[torch.nn.Parameter] = []

    for fq_name, param in model_for_params.named_parameters():
        short = _strip_wrapper_prefixes(fq_name)
        if not param.requires_grad:
            continue

        if short.endswith(".bias") or short in norm_names:
            adamw_no_decay.append(param)
        elif short in embed_names:
            adamw_decay.append(param)
        elif param.ndim >= 2 and short not in io_exclusions:
            muon_params.append(param)
        else:
            adamw_decay.append(param)

    total = sum(param.numel() for param in model_for_params.parameters() if param.requires_grad)
    assigned = sum(param.numel() for group in (muon_params, adamw_decay, adamw_no_decay) for param in group)
    if total != assigned:
        raise RuntimeError(f"[Muon] Param grouping mismatch: total={total}, assigned={assigned}")

    param_groups = []
    group_metadata = []

    if muon_params:
        param_groups.append(
            dict(
                params=muon_params,
                use_muon=True,
                lr=lr_muon,
                momentum=muon_momentum,
                weight_decay=wd_muon,
            )
        )
        group_metadata.append(("muon", lr_muon))

    if adamw_decay:
        param_groups.append(
            dict(
                params=adamw_decay,
                use_muon=False,
                lr=lr_adamw,
                betas=betas,
                eps=adam_eps,
                weight_decay=wd_adamw,
            )
        )
        group_metadata.append(("adamw_decay", lr_adamw))

    if adamw_no_decay:
        param_groups.append(
            dict(
                params=adamw_no_decay,
                use_muon=False,
                lr=lr_adamw,
                betas=betas,
                eps=adam_eps,
                weight_decay=0.0,
            )
        )
        group_metadata.append(("adamw_no_decay", lr_adamw))

    optimizer_cls = MuonWithAuxAdam if _use_distributed_muon() else SingleDeviceMuonWithAuxAdam
    optimizer = optimizer_cls(param_groups)

    scheduler_reference_lr = float(scheduler_base_lr) if scheduler_base_lr is not None else float(lr_adamw)
    for group, (name, base_lr) in zip(optimizer.param_groups, group_metadata):
        group["name"] = name
        group["base_lr"] = base_lr
        if scheduler_reference_lr > 0:
            group["lr_scale"] = base_lr / scheduler_reference_lr

    return optimizer
