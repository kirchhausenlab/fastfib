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

# Checkpoint utils


def count_model_params(model):
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return "{:,.0f}".format(total_params), "{:,.0f}".format(trainable_params)


def _canonical_model(module):
    """The plain model inside DDP and torch.compile wrappers: checkpoints hold its unprefixed keys."""
    base = module
    maybe_ddp = getattr(base, "module", None)
    if isinstance(maybe_ddp, torch.nn.Module):
        base = maybe_ddp
    maybe_compiled = getattr(base, "_orig_mod", None)
    if isinstance(maybe_compiled, torch.nn.Module):
        base = maybe_compiled
    return base


def map_location_for_device(device):
    if device is None:
        return None
    if isinstance(device, torch.device):
        return device
    if isinstance(device, int):
        if torch.cuda.is_available():
            return torch.device(f"cuda:{device}")
        return torch.device("cpu")
    if isinstance(device, str):
        return torch.device(device)
    return device


def _part_path(path) -> Path:
    path = Path(path)
    return path.with_name(path.name + ".part")


def _save_checkpoint_file(ckpt, path) -> None:
    """Write a checkpoint under a temporary name and rename it: a stopped save leaves no half-written
    file under the checkpoint's name."""
    part = _part_path(path)
    torch.save(ckpt, part)
    os.replace(part, path)


def copy_checkpoint(source, target) -> None:
    """Copy a finished checkpoint to ``target`` (``last.pt``), which is the old or the new file, never a part."""
    part = _part_path(target)
    shutil.copy2(source, part)
    os.replace(part, target)


def save_ckpt(path, model, step, optimizer=None, scaler=None, *, record, **metadata):
    """A base checkpoint; ``record`` (``models/record.py``) says what the model is."""
    if check_record(record)["kind"] != "base":
        raise ValueError("A base checkpoint needs a base record.")
    optimizer_state, optimizer_metadata, is_writer = prepare_optimizer_state_for_save(optimizer)
    if not is_writer:
        return False

    ckpt = {}
    ckpt["model"] = _canonical_model(model).state_dict()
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


def _load_checkpoint_dict(path, *, map_location=None):
    """The checkpoint at ``path``; an empty or missing path is an error.

    Checkpoints hold tensors and plain values only, so they load with ``weights_only=True``: a file
    that needs to run code to load is refused."""
    if path is None or str(path).strip() == "":
        raise ValueError("Checkpoint path is required.")
    ckpt_path = Path(path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    load_kwargs = {"weights_only": True}
    if map_location is not None:
        load_kwargs["map_location"] = map_location
    return torch.load(ckpt_path, **load_kwargs)


def load_ckpt(path, model, optimizer=None, scaler=None, *, map_location=None):
    """Load a base checkpoint (and its optimizer and scaler state when given); the next step."""
    ckpt = _load_checkpoint_dict(path, map_location=map_location)
    _canonical_model(model).load_state_dict(ckpt["model"], strict=True)
    if (optimizer is not None) and ("optimizer" in ckpt):
        load_optimizer_state(
            optimizer,
            ckpt["optimizer"],
            state_format=ckpt.get(OPTIMIZER_STATE_FORMAT_KEY),
        )
    if (scaler is not None) and ("scaler" in ckpt):
        scaler.load_state_dict(ckpt["scaler"])
    step = ckpt["step"] + 1
    return step


DEBLUR_CHECKPOINT_TYPE = "fastfib_deblur_v1"


def load_base_weights_only_ckpt(path, base_model, *, map_location=None):
    """Load the base model weights of a base checkpoint, or of the base inside a self-contained deblur
    checkpoint (one file is enough to start from)."""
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
    _canonical_model(base_model).load_state_dict(state_dict, strict=True)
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
    _canonical_model(deblur_model).load_state_dict(ckpt["deblur_model"], strict=True)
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
    """A self-contained deblur checkpoint (base and deblur models); ``record`` says what it is."""
    if check_record(record)["kind"] != "deblur":
        raise ValueError("A deblur checkpoint needs a deblur record.")
    optimizer_state, optimizer_metadata, is_writer = prepare_optimizer_state_for_save(optimizer)
    if not is_writer:
        return False

    ckpt = {
        "checkpoint_type": DEBLUR_CHECKPOINT_TYPE,
        "base_model": _canonical_model(base_model).state_dict(),
        "deblur_model": _canonical_model(deblur_model).state_dict(),
        "step": step,
        RECORD_KEY: record,
    }
    if optimizer is not None:
        ckpt["optimizer"] = optimizer_state
    if scaler is not None:
        ckpt["scaler"] = scaler.state_dict()
    ckpt.update(metadata)
    ckpt.update(optimizer_metadata)
    _save_checkpoint_file(ckpt, path)
    return True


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

    _canonical_model(base_model).load_state_dict(ckpt["base_model"], strict=True)
    _canonical_model(deblur_model).load_state_dict(ckpt["deblur_model"], strict=True)
    if (optimizer is not None) and ("optimizer" in ckpt):
        load_optimizer_state(
            optimizer,
            ckpt["optimizer"],
            state_format=ckpt.get(OPTIMIZER_STATE_FORMAT_KEY),
        )
    if (scaler is not None) and ("scaler" in ckpt):
        scaler.load_state_dict(ckpt["scaler"])
    return int(ckpt["step"]) + 1


def sync_model_across_ranks(model, src=0):
    if not dist.is_available() or not dist.is_initialized():
        return

    module = _canonical_model(model)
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
