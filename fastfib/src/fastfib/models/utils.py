import os
import shutil
from pathlib import Path

import torch
import torch.distributed as dist

from fastfib.models.record import RECORD_KEY, check_record
from fastfib.optim.checkpoint import (
    OPTIMIZER_STATE_FORMAT_KEY,
    load_optimizer_state,
    prepare_optimizer_state_for_save,
)

DEBLUR_CHECKPOINT_TYPE = "fastfib_deblur_v1"


def count_model_params(model):
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return "{:,.0f}".format(total_params), "{:,.0f}".format(trainable_params)


def unwrap_model(module):
    base = module
    maybe_ddp = getattr(base, "module", None)
    if isinstance(maybe_ddp, torch.nn.Module):
        base = maybe_ddp
    maybe_compiled = getattr(base, "_orig_mod", None)
    if isinstance(maybe_compiled, torch.nn.Module):
        base = maybe_compiled
    return base


def is_cuda_device(device) -> bool:
    if isinstance(device, int):
        return True
    if isinstance(device, torch.device):
        return device.type == "cuda"
    if isinstance(device, str):
        return device.startswith("cuda")
    return False


def to_device_tensor(tensor, *, device, dtype=None, memory_format=None, model_ndim: int | None = None):
    tensor = tensor.to(device=device, dtype=dtype, non_blocking=True)
    if memory_format is not None and model_ndim is not None and tensor.ndim == (model_ndim + 2):
        tensor = tensor.contiguous(memory_format=memory_format)
    return tensor


def map_location_for_device(device):
    if device is None or isinstance(device, torch.device):
        return device
    if isinstance(device, int):
        return torch.device(f"cuda:{device}") if torch.cuda.is_available() else torch.device("cpu")
    if isinstance(device, str):
        return torch.device(device)
    return device


def _part_path(path) -> Path:
    path = Path(path)
    return path.with_name(path.name + ".part")


def _save_checkpoint_file(ckpt, path) -> None:
    part = _part_path(path)
    torch.save(ckpt, part)
    os.replace(part, path)


def copy_checkpoint(source, target) -> None:
    part = _part_path(target)
    shutil.copy2(source, part)
    os.replace(part, target)


def _save_checkpoint(
    path,
    payload: dict,
    *,
    step,
    optimizer,
    scaler,
    record,
    expected_kind: str,
    metadata: dict,
) -> bool:
    if check_record(record)["kind"] != expected_kind:
        raise ValueError(f"A {expected_kind} checkpoint needs a {expected_kind} record.")
    optimizer_state, optimizer_metadata, is_writer = prepare_optimizer_state_for_save(optimizer)
    if not is_writer:
        return False

    ckpt = dict(payload)
    ckpt["step"] = step
    ckpt[RECORD_KEY] = record
    if optimizer is not None:
        ckpt["optimizer"] = optimizer_state
    if scaler is not None:
        ckpt["scaler"] = scaler.state_dict()
    ckpt.update(metadata)
    ckpt.update(optimizer_metadata)
    _save_checkpoint_file(ckpt, path)
    return True


def _load_training_state(ckpt: dict, *, optimizer=None, scaler=None) -> None:
    if optimizer is not None and "optimizer" in ckpt:
        load_optimizer_state(
            optimizer,
            ckpt["optimizer"],
            state_format=ckpt.get(OPTIMIZER_STATE_FORMAT_KEY),
        )
    if scaler is not None and "scaler" in ckpt:
        scaler.load_state_dict(ckpt["scaler"])


def _load_checkpoint_dict(path, *, map_location=None):
    if path is None or str(path).strip() == "":
        raise ValueError("Checkpoint path is required.")
    ckpt_path = Path(path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    load_kwargs = {"weights_only": True}
    if map_location is not None:
        load_kwargs["map_location"] = map_location
    return torch.load(ckpt_path, **load_kwargs)


def save_ckpt(path, model, step, optimizer=None, scaler=None, *, record, **metadata):
    return _save_checkpoint(
        path,
        {"model": unwrap_model(model).state_dict()},
        step=step,
        optimizer=optimizer,
        scaler=scaler,
        record=record,
        expected_kind="base",
        metadata=metadata,
    )


def load_ckpt(path, model, optimizer=None, scaler=None, *, map_location=None):
    ckpt = _load_checkpoint_dict(path, map_location=map_location)
    unwrap_model(model).load_state_dict(ckpt["model"], strict=True)
    _load_training_state(ckpt, optimizer=optimizer, scaler=scaler)
    return ckpt["step"] + 1


def load_base_weights_only_ckpt(path, base_model, *, map_location=None):
    ckpt = _load_checkpoint_dict(path, map_location=map_location)
    if ckpt.get("checkpoint_type") == DEBLUR_CHECKPOINT_TYPE:
        if "base_model" not in ckpt:
            raise KeyError("Deblur checkpoint is missing required key 'base_model'.")
        state_dict = ckpt["base_model"]
    elif "model" in ckpt:
        state_dict = ckpt["model"]
    else:
        raise KeyError(
            "Expected a base checkpoint with key 'model' or a deblur checkpoint "
            f"with checkpoint_type={DEBLUR_CHECKPOINT_TYPE!r} and key 'base_model'."
        )
    unwrap_model(base_model).load_state_dict(state_dict, strict=True)
    return int(ckpt.get("step", -1)) + 1


def load_deblur_weights_only_ckpt(path, deblur_model, *, map_location=None):
    ckpt = _load_checkpoint_dict(path, map_location=map_location)
    checkpoint_type = ckpt.get("checkpoint_type")
    if checkpoint_type != DEBLUR_CHECKPOINT_TYPE:
        raise ValueError(
            f"Deblur fine-tune initialization requires a {DEBLUR_CHECKPOINT_TYPE} checkpoint, got {checkpoint_type!r}."
        )
    if "deblur_model" not in ckpt:
        raise KeyError("Deblur checkpoint is missing required key 'deblur_model'.")
    unwrap_model(deblur_model).load_state_dict(ckpt["deblur_model"], strict=True)
    return int(ckpt.get("step", -1)) + 1


def save_deblur_ckpt(
    path,
    *,
    base_model,
    deblur_model,
    step,
    optimizer=None,
    scaler=None,
    record,
    **metadata,
):
    return _save_checkpoint(
        path,
        {
            "checkpoint_type": DEBLUR_CHECKPOINT_TYPE,
            "base_model": unwrap_model(base_model).state_dict(),
            "deblur_model": unwrap_model(deblur_model).state_dict(),
        },
        step=step,
        optimizer=optimizer,
        scaler=scaler,
        record=record,
        expected_kind="deblur",
        metadata=metadata,
    )


def load_deblur_ckpt(
    path,
    *,
    base_model,
    deblur_model,
    optimizer=None,
    scaler=None,
    map_location=None,
):
    ckpt = _load_checkpoint_dict(path, map_location=map_location)
    checkpoint_type = ckpt.get("checkpoint_type")
    if checkpoint_type != DEBLUR_CHECKPOINT_TYPE:
        raise ValueError(f"Expected {DEBLUR_CHECKPOINT_TYPE} checkpoint, got {checkpoint_type!r}.")
    for key in ("base_model", "deblur_model", "step"):
        if key not in ckpt:
            raise KeyError(f"Deblur checkpoint is missing required key {key!r}.")

    unwrap_model(base_model).load_state_dict(ckpt["base_model"], strict=True)
    unwrap_model(deblur_model).load_state_dict(ckpt["deblur_model"], strict=True)
    _load_training_state(ckpt, optimizer=optimizer, scaler=scaler)
    return int(ckpt["step"]) + 1


def sync_model_across_ranks(model, src=0):
    if not dist.is_available() or not dist.is_initialized():
        return

    module = unwrap_model(model)
    with torch.no_grad():
        for parameter in module.parameters():
            dist.broadcast(parameter.data, src=src)
        for buffer in module.buffers():
            dist.broadcast(buffer.data, src=src)


def sync_step_from_rank(step, device, src=0):
    if not dist.is_available() or not dist.is_initialized():
        return int(step)

    step_device = map_location_for_device(device)
    if step_device is None:
        step_device = torch.device("cpu")

    step_tensor = torch.tensor([int(step)], device=step_device, dtype=torch.long)
    dist.broadcast(step_tensor, src=src)
    return int(step_tensor.item())


def sync_object_from_rank(value, src=0):
    if not dist.is_available() or not dist.is_initialized():
        return value

    objects = [value]
    dist.broadcast_object_list(objects, src=src)
    return objects[0]
