import os
import torch
import torch.distributed as dist
import numpy as np
import random
import datetime


def sync_nodes(world_size, device):
    if world_size > 1 and dist.is_available() and dist.is_initialized():
        if isinstance(device, int):
            dist.barrier(device_ids=[device])
        else:
            dist.barrier()
    else:
        pass


def cleanup(world_size):
    if world_size > 1 and dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()
    else:
        pass


def get_world_size():
    world_size = os.environ.get("WORLD_SIZE", default=1)
    return int(world_size)


def set_global_seed(seed, rank):
    if seed != -1:
        rank_seed = seed + rank
        torch.manual_seed(rank_seed)
        torch.cuda.manual_seed_all(rank_seed)
        np.random.seed(rank_seed)
        random.seed(rank_seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def set_torch_backends():
    torch.backends.cudnn.enabled = True
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True


def set_DDP():
    backend = "cpu:gloo,cuda:nccl"
    timeout = datetime.timedelta(minutes=30)

    world_size = get_world_size()
    has_cuda = torch.cuda.is_available() and torch.cuda.device_count() > 0
    if not has_cuda and os.environ.get("CUDA_VISIBLE_DEVICES", "").strip() not in ("", "-1"):
        raise RuntimeError(
            f"CUDA_VISIBLE_DEVICES={os.environ['CUDA_VISIBLE_DEVICES']} requests GPUs, but no CUDA device is available."
        )

    if world_size > 1:
        if not (dist.is_available() and dist.is_initialized()):
            dist.init_process_group(
                backend=backend,
                timeout=timeout,
            )
        rank = dist.get_rank()
        device = rank % torch.cuda.device_count() if has_cuda else "cpu"
    else:
        rank, device = 0, 0 if has_cuda else "cpu"

    if has_cuda:
        torch.cuda.set_device(device)

    return world_size, rank, device


def dict_gather(input_dict, world_size):
    gathered_dict = {}
    if world_size > 1:
        for k, v in input_dict.items():
            gather_list = [torch.empty_like(v) for _ in range(world_size)]
            dist.all_gather(gather_list, v)
            gathered_dict[k] = torch.tensor([tensor.item() for tensor in gather_list])
    else:
        gathered_dict = {
            k: torch.tensor([v.item()]) for k, v in input_dict.items()
        }  # Single process returns a list with one element.
    return gathered_dict
