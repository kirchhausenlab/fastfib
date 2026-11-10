from __future__ import annotations

from copy import deepcopy
from typing import Any

import torch
import torch.distributed as dist


OPTIMIZER_STATE_FORMAT = "fastfib_full_optimizer_v1"
OPTIMIZER_STATE_FORMAT_KEY = "optimizer_state_format"
OPTIMIZER_STATE_WORLD_SIZE_KEY = "optimizer_state_world_size"


def _rank_and_world_size() -> tuple[int, int]:
    if dist.is_available() and dist.is_initialized():
        return dist.get_rank(), dist.get_world_size()
    return 0, 1


def _copy_to_cpu(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: _copy_to_cpu(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_copy_to_cpu(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_copy_to_cpu(item) for item in value)
    return deepcopy(value)


def _optimizer_uses_muon(optimizer: torch.optim.Optimizer) -> bool:
    return any(bool(group.get("use_muon", False)) for group in optimizer.param_groups)


def _muon_param_ids(optimizer_state: dict) -> list[int]:
    return [
        int(param_id)
        for group in optimizer_state["param_groups"]
        if bool(group.get("use_muon", False))
        for param_id in group["params"]
    ]


def _owned_muon_param_ids(
    optimizer_state: dict,
    *,
    rank: int,
    world_size: int,
) -> set[int]:
    return {
        int(param_id)
        for group in optimizer_state["param_groups"]
        if bool(group.get("use_muon", False))
        for index, param_id in enumerate(group["params"])
        if index % world_size == rank
    }


def prepare_optimizer_state_for_save(
    optimizer: torch.optim.Optimizer | None,
) -> tuple[dict | None, dict[str, Any], bool]:
    """
    Return a complete CPU optimizer state, checkpoint metadata, and writer flag.

    Distributed Muon state is sharded by parameter ownership at runtime, so all
    ranks must call this function. Rank zero receives and validates every owner
    shard; other ranks return after participating in the collectives.
    """

    rank, world_size = _rank_and_world_size()
    is_writer = rank == 0
    if optimizer is None:
        return None, {}, is_writer

    metadata = {
        OPTIMIZER_STATE_FORMAT_KEY: OPTIMIZER_STATE_FORMAT,
        OPTIMIZER_STATE_WORLD_SIZE_KEY: world_size,
    }
    local_state = optimizer.state_dict()

    if not _optimizer_uses_muon(optimizer) or world_size == 1:
        state = _copy_to_cpu(local_state) if is_writer else None
        return state, metadata, is_writer

    expected_muon_ids = set(_muon_param_ids(local_state))
    owned_muon_ids = _owned_muon_param_ids(
        local_state,
        rank=rank,
        world_size=world_size,
    )
    local_muon_state = {
        param_id: _copy_to_cpu(local_state["state"][param_id])
        for param_id in owned_muon_ids
        if param_id in local_state["state"]
    }

    gathered_shards = [None] * world_size if is_writer else None
    dist.gather_object(local_muon_state, gathered_shards, dst=0)

    complete_state = None
    validation_error = None
    if is_writer:
        complete_state = _copy_to_cpu(local_state)
        for param_id in expected_muon_ids:
            complete_state["state"].pop(param_id, None)

        for shard_rank, shard in enumerate(gathered_shards or []):
            expected_shard_ids = _owned_muon_param_ids(
                local_state,
                rank=shard_rank,
                world_size=world_size,
            )
            shard_ids = set(shard)
            unexpected_ids = shard_ids - expected_shard_ids
            if unexpected_ids:
                validation_error = (
                    "Distributed Muon checkpoint shard contains state for "
                    f"parameters not owned by rank {shard_rank}: "
                    f"{sorted(unexpected_ids)}."
                )
                break
            duplicate_ids = shard_ids & set(complete_state["state"])
            if duplicate_ids:
                validation_error = (
                    f"Distributed Muon checkpoint contains duplicate state for parameter IDs {sorted(duplicate_ids)}."
                )
                break
            complete_state["state"].update(shard)

    error_message = [validation_error]
    dist.broadcast_object_list(error_message, src=0)
    if error_message[0] is not None:
        raise RuntimeError(error_message[0])

    return complete_state, metadata, is_writer


def load_optimizer_state(
    optimizer: torch.optim.Optimizer,
    optimizer_state: dict,
    *,
    state_format: str | None,
) -> None:
    """Validate and load a complete optimizer state for the current rank."""

    if state_format != OPTIMIZER_STATE_FORMAT:
        raise ValueError(f"Unsupported optimizer state format {state_format!r}; expected {OPTIMIZER_STATE_FORMAT!r}.")

    muon_param_ids = set(_muon_param_ids(optimizer_state))
    rank, world_size = _rank_and_world_size()
    state_to_load = optimizer_state
    if muon_param_ids and world_size > 1:
        owned_muon_ids = _owned_muon_param_ids(
            optimizer_state,
            rank=rank,
            world_size=world_size,
        )
        retained_state_ids = (set(optimizer_state["state"]) - muon_param_ids) | owned_muon_ids
        state_to_load = {
            "state": {
                param_id: state
                for param_id, state in optimizer_state["state"].items()
                if param_id in retained_state_ids
            },
            "param_groups": optimizer_state["param_groups"],
        }

    optimizer.load_state_dict(state_to_load)
