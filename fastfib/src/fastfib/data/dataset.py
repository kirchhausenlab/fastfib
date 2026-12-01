import glob
import io
from functools import partial
from pathlib import Path

import numpy as np
import torch
import webdataset as wds

from fastfib.data.prepared import SAMPLE_METADATA_KEY, decode_sample_metadata, read_global_stats
from fastfib.utils.utils import get_model_ndim


def normalize_z_score(array, mean, std):
    if std == 0:
        return array - mean
    return (array - mean) / std


def random_crop_nd(tensor, crop_size):
    ndim = len(crop_size)
    spatial_shape = tensor.shape[-ndim:]
    if any(crop > size for crop, size in zip(crop_size, spatial_shape)):
        raise ValueError("Crop size must be less than or equal to tensor spatial dimensions.")
    slices = tuple(
        slice(start, start + crop)
        for size, crop in zip(spatial_shape, crop_size)
        for start in (torch.randint(0, size - crop + 1, (1,)).item(),)
    )
    return tensor[(..., *slices)]


def random_flip(tensor, dim, p=0.5):
    if torch.rand(1).item() < p:
        tensor = torch.flip(tensor, dims=[dim])
    return tensor


def random_rot90_xy(tensor):
    k = int(torch.randint(0, 4, (1,)).item())
    if k == 0:
        return tensor
    return torch.rot90(tensor, k=k, dims=(-2, -1))


def random_transpose_2d(tensor, p=0.5):
    if torch.rand(1).item() < p:
        tensor = tensor.transpose(-1, -2)
    return tensor


def custom_decoder(key, value):
    if key.endswith(SAMPLE_METADATA_KEY):
        return decode_sample_metadata(value)
    if key.endswith(".npy"):
        return np.load(io.BytesIO(value))
    raise NotImplementedError(f"Unsupported file type: {key}")


class DataTransform:
    def __init__(
        self,
        global_stats,
        patch_shape,
        model_ndim,
        split,
        mixed_precision,
        detector_order,
    ):
        self.global_stats = global_stats
        self.patch_shape = patch_shape
        self.model_ndim = model_ndim
        self.detector_order = [int(v) for v in detector_order]
        self.input_detector_index = self.detector_order[0]
        self.target_detector_index = self.detector_order[1]
        self.tensor_dtype = torch.float16 if mixed_precision else torch.float32
        if self.model_ndim not in {2, 3}:
            raise ValueError(f"Unsupported model_ndim={self.model_ndim!r}.")
        self.split = split
        self.cached_input_stats = tuple(
            torch.tensor(
                [
                    float(stats["mean"][self.input_detector_index]),
                    float(stats["std"][self.input_detector_index]),
                ],
                dtype=torch.float32,
            )
            for stats in self.global_stats
        )

    def __call__(self, data):
        volume = data["volume"]
        metadata = data["metadata"]

        volume = torch.from_numpy(volume).to(dtype=self.tensor_dtype)

        if self.split == "train":
            crop_size = self.patch_shape if self.model_ndim == 3 else self.patch_shape[1:]
            volume = random_crop_nd(volume, crop_size)
            is_square_xy = self.patch_shape[-1] == self.patch_shape[-2]
            if is_square_xy:
                volume = random_rot90_xy(volume)
            volume = random_flip(volume, dim=-1, p=0.5)
            volume = random_flip(volume, dim=-2, p=0.5)
            if self.model_ndim == 3:
                volume = random_flip(volume, dim=-3, p=0.5)
            elif is_square_xy:
                volume = random_transpose_2d(volume, p=0.5)

        if self.model_ndim == 2:
            volume = volume.squeeze(-3)

        detector_volumes = volume.split(1, dim=0)
        volume_input = detector_volumes[self.input_detector_index]
        volume_target = detector_volumes[self.target_detector_index]
        if self.split == "test":
            mask = volume_input < 255
        else:
            mask = (volume_input < 255) & (volume_target < 255)

        stats = self.global_stats[metadata["experiment_index"]]
        input_stats = self.cached_input_stats[metadata["experiment_index"]]

        volume_input = normalize_z_score(
            volume_input,
            stats["mean"][self.input_detector_index],
            stats["std"][self.input_detector_index],
        )
        volume_target = normalize_z_score(
            volume_target,
            stats["mean"][self.target_detector_index],
            stats["std"][self.target_detector_index],
        )

        return {
            "input": volume_input,
            "input_stats": input_stats,
            "target": volume_target,
            "mask": mask,
            "metadata": metadata,
        }


def load_and_transform_webdataset(sample, transform=None):
    data = {"volume": sample["data.npy"], "metadata": sample[SAMPLE_METADATA_KEY]}
    return transform(data) if transform else data


def collate_fn(samples_list):
    return {
        "collated_input": torch.stack([sample["input"] for sample in samples_list], dim=0),
        "collated_input_stats": torch.stack([sample["input_stats"] for sample in samples_list], dim=0),
        "collated_target": torch.stack([sample["target"] for sample in samples_list], dim=0),
        "collated_mask": torch.stack([sample["mask"] for sample in samples_list], dim=0),
        "collated_metadata": [sample["metadata"] for sample in samples_list],
    }


def make_webdataset(
    urls,
    transform,
    shardshuffle,
    seed,
    resampled=False,
    nodesplitter=None,
    workersplitter=None,
):
    if nodesplitter is None:
        nodesplitter = wds.single_node_only
    if workersplitter is None:
        workersplitter = wds.split_by_worker

    dataset = wds.WebDataset(
        urls=urls,
        nodesplitter=nodesplitter,
        workersplitter=workersplitter,
        shardshuffle=shardshuffle,
        resampled=resampled,
        empty_check=False,
        seed=seed,
    )
    if resampled and seed is not None:
        dataset.pipeline[0] = wds.shardlists.ResampledShardList(
            urls,
            seed=int(seed),
            deterministic=True,
            empty_check=False,
        )

    return dataset.decode(custom_decoder).map(partial(load_and_transform_webdataset, transform=transform))


def get_urls(data_dir, i_exp):
    pattern = f"{str(data_dir)}/*.tar" if i_exp is None else f"{str(data_dir)}/dataset_{i_exp}_*.tar"
    return sorted(glob.glob(pattern))


def _resolve_train_seed(cfg, train_section):
    if not train_section.deterministic_data_order or cfg.seed == -1:
        return None
    return cfg.seed


def _resolve_split_dataset_dir(cfg, split, train_section):
    if split == "train":
        return Path(train_section.dataset_dir) / "train"
    if split == "val":
        return Path(train_section.dataset_dir) / "validation"
    if split == "test":
        return Path(cfg.inference.dataset_dir)
    raise ValueError(f"Unsupported split={split!r}.")


def get_dataloader(cfg, split, *, train_section, persistent_workers=True):
    dataset_dir = _resolve_split_dataset_dir(cfg, split, train_section)
    data_dir = dataset_dir / "data"
    metadata_dir = dataset_dir / "metadata"

    if not dataset_dir.exists():
        raise FileNotFoundError(f"Dataset split directory does not exist for split='{split}': {dataset_dir}")
    if not data_dir.exists() or not metadata_dir.exists():
        raise FileNotFoundError(
            f"Dataset split is missing required folders for split='{split}': expected {data_dir} and {metadata_dir}"
        )

    i_exp = None if split in {"train", "val"} else str(cfg.inference.experiment_index).zfill(3)

    urls = get_urls(data_dir, i_exp)
    if len(urls) == 0:
        raise ValueError(f"No shard files found for split='{split}' in {data_dir}")

    global_stats_files = sorted(file.resolve() for file in metadata_dir.glob("global_stats_*.json"))
    if len(global_stats_files) == 0:
        raise ValueError(f"No global_stats files found for split='{split}' in {metadata_dir}")
    global_stats = [read_global_stats(file) for file in global_stats_files]

    batch_size = cfg.inference.batch_size if split == "test" else train_section.batch_size
    num_workers = cfg.inference.num_workers if split == "test" else train_section.num_workers
    detector_order = cfg.inference.detector_order if split == "test" else train_section.detector_order

    data_transform = DataTransform(
        global_stats=global_stats,
        patch_shape=cfg.data.patch_shape,
        model_ndim=get_model_ndim(cfg),
        split=split,
        mixed_precision=train_section.mixed_precision,
        detector_order=detector_order,
    )

    is_train = split == "train"
    shuffle_seed = _resolve_train_seed(cfg, train_section) if is_train else None
    dataset = make_webdataset(
        urls=urls,
        transform=data_transform,
        shardshuffle=False,
        seed=shuffle_seed,
        resampled=is_train,
        nodesplitter=wds.split_by_node,
        workersplitter=wds.split_by_worker,
    )
    if is_train and train_section.sample_shuffle_buffer > 0:
        dataset = dataset.shuffle(
            train_section.sample_shuffle_buffer,
            initial=train_section.sample_shuffle_initial,
            seed=shuffle_seed,
        )
    dataset = dataset.batched(
        batch_size,
        collation_fn=collate_fn,
        partial=(split != "val"),
    )

    return wds.WebLoader(
        dataset=dataset,
        batch_size=None,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=bool(is_train and persistent_workers and num_workers > 0),
        sampler=None,
        drop_last=False,
        shuffle=False,
        collate_fn=None,
    )
