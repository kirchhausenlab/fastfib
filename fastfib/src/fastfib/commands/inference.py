import os
import sys
import json
import math
import fcntl
import hashlib
import torch
import numpy as np

from pathlib import Path
from time import perf_counter
from omegaconf import OmegaConf

from fastfib.models.models import get_base_model, get_deblur_model, get_input_memory_format
from fastfib.models.record import read_record, require_ndim
from fastfib.models.utils import (
    count_model_params,
    load_base_weights_only_ckpt,
    load_deblur_ckpt,
    map_location_for_device,
)
from fastfib.ddp.utils import set_DDP, sync_nodes, cleanup, set_global_seed, set_torch_backends, dict_gather
from fastfib.data.dataset import get_dataloader
from fastfib.data.prepared import read_volume_metadata, volume_metadata_name
from fastfib.data.utils import save_data, get_valid_coords
from fastfib.logging.logging import logger_info, set_logger
from fastfib.outputs import OutputNotReplaceable, replace_problem
from fastfib.progress import ProgressReporter
from fastfib.utils.utils import (
    get_args,
    get_effective_inference_sigma,
    get_effective_inference_quantiles,
    get_model_ndim,
    parse_config,
    remove_file,
    setup_run,
)
from fastfib.run.megacache import (
    initialize_task_megacache,
    maybe_load_task_megacache,
    save_task_megacache,
)


def create_memmap(filename, shape, dtype):
    nbytes = np.prod(shape) * np.dtype(dtype).itemsize
    with open(filename, "wb") as f:
        f.truncate(nbytes)
        f.flush()
        os.fsync(f.fileno())


class Inference:
    def __init__(self, cfg):
        self.cfg = cfg
        self.model_ndim = get_model_ndim(cfg)
        self.inference_sigma_values = get_effective_inference_sigma(self.cfg)
        self.inference_uses_base = all(float(value) == 0.0 for value in self.inference_sigma_values)
        # The model is what its checkpoint records; the deblur strength must stay within its sigma_max.
        self.record = read_record(self.cfg.inference.load_ckpt)
        require_ndim(self.record, self.model_ndim, self.cfg.inference.load_ckpt)
        if not self.inference_uses_base:
            if self.record["kind"] != "deblur":
                raise ValueError(
                    f"{self.cfg.inference.load_ckpt} is a base model; deblur inference (inference.sigma > 0) "
                    "needs a deblur model."
                )
            if any(s > s_max for s, s_max in zip(self.inference_sigma_values, self.record["sigma_max"])):
                raise ValueError(
                    f"inference.sigma {self.inference_sigma_values} exceeds the model's sigma_max "
                    f"{self.record['sigma_max']}."
                )
        self.base_section = self._select_base_section()
        self.deblur_section = self._select_deblur_section()
        self.model_section = self.base_section if self.inference_uses_base else self.deblur_section
        self.input_memory_format = get_input_memory_format(
            self.model_ndim,
            channels_last_3d=self.model_section.channels_last_3d,
        )
        self.compute_dtype = torch.float16 if self.model_section.mixed_precision else torch.float32
        self.output_dtype = np.float16 if self.model_section.mixed_precision else np.float32

        self.init_session()

        self.init_model()
        self.init_megacache(mode="inference")

        self.init_dataloader()

        self.overlap = torch.tensor(self.cfg.data.patch_overlap, device=self.device)
        self.patch_shape = torch.tensor(self.metadata["patch_shape"], device=self.device)
        self.extra_pad = self.cfg.data.patch_extra_pad

    def log(self, message):
        return logger_info(message, self.rank)

    def _select_base_section(self):
        if hasattr(self.cfg, "train"):
            return self.cfg.train
        finetune_base = OmegaConf.select(self.cfg, "finetune.base", default=None)
        if finetune_base is not None:
            return finetune_base
        raise ValueError("Inference requires either train or finetune.base section.")

    def _select_deblur_section(self):
        if hasattr(self.cfg, "train_deblur"):
            return self.cfg.train_deblur
        finetune_deblur = OmegaConf.select(self.cfg, "finetune.deblur", default=None)
        if finetune_deblur is not None:
            return finetune_deblur
        raise ValueError("Deblur inference requires either train_deblur or finetune.deblur section.")

    def _to_device_tensor(self, tensor, *, dtype=None):
        tensor = tensor.to(
            device=self.device,
            dtype=dtype,
            non_blocking=True,
        )
        if self.input_memory_format is not None and tensor.ndim == (self.model_ndim + 2):
            tensor = tensor.contiguous(memory_format=self.input_memory_format)
        return tensor

    def _inference_sigma_batch(self, batch_size: int) -> torch.Tensor:
        return self.inference_sigma.unsqueeze(0).expand(int(batch_size), -1)

    def trim_spatial(self, tensor):
        if self.model_ndim == 3:
            return tensor[
                ...,
                self.extra_pad[0] : -self.extra_pad[0] or None,
                self.extra_pad[1] : -self.extra_pad[1] or None,
                self.extra_pad[2] : -self.extra_pad[2] or None,
            ]
        return tensor[
            ...,
            self.extra_pad[1] : -self.extra_pad[1] or None,
            self.extra_pad[2] : -self.extra_pad[2] or None,
        ]

    def init_session(self):

        set_torch_backends()

        self.world_size, self.rank, self.device = set_DDP()
        self.inference_sigma = torch.tensor(
            self.inference_sigma_values,
            device=self.device,
            dtype=torch.float32,
        )

        set_global_seed(self.cfg.seed, self.rank)

        if self.rank == 0:
            setup_run(
                self.cfg.inference.inference_dir,
                self.cfg,
                resumable=False,
                non_interactive=self.cfg.non_interactive,
                inputs=[self.cfg.inference.dataset_dir, self.cfg.inference.load_ckpt],
            )
            # The planes may go to a folder of their own: refuse it now, not after the whole volume ran.
            if self.cfg.inference.output_dir:
                problem = replace_problem(self.cfg.inference.output_dir, "denoise")
                if problem:
                    raise OutputNotReplaceable(problem)

            set_logger(self.cfg.inference.inference_dir)

        self.log(f"# of processes = {self.world_size}")

        sync_nodes(self.world_size, self.device)

    def init_model(self):

        network = self.record["network"]
        self.base_model = get_base_model(
            self.model_ndim,
            network,
            self.device,
            world_size=1,
            compile=self.cfg.inference.compile,
            channels_last_3d=self.model_section.channels_last_3d,
        )
        if self.inference_uses_base:
            self.deblur_model = None
            load_base_weights_only_ckpt(
                self.cfg.inference.load_ckpt,
                self.base_model,
                map_location=map_location_for_device(self.device),
            )
        else:
            self.deblur_model = get_deblur_model(
                self.model_ndim,
                network,
                self.record["sigma_max"],
                self.device,
                world_size=1,
                compile=self.cfg.inference.compile,
                channels_last_3d=self.deblur_section.channels_last_3d,
            )
            load_deblur_ckpt(
                self.cfg.inference.load_ckpt,
                base_model=self.base_model,
                deblur_model=self.deblur_model,
                map_location=map_location_for_device(self.device),
            )
        self.base_model.eval()
        if self.deblur_model is not None:
            self.deblur_model.eval()

        self.log(f"# of base model parameters = {count_model_params(self.base_model)[0]}")
        if self.deblur_model is not None:
            self.log(f"# of deblur model parameters = {count_model_params(self.deblur_model)[0]}")
        self.log(f"Using trained weights from {self.cfg.inference.load_ckpt}")
        self.log(f"Using inference sigma {self.inference_sigma.tolist()}")

    def init_megacache(self, mode: str):
        initialize_task_megacache(
            self,
            cfg=self.cfg,
            section=self.cfg.inference,
            run_dir=self.cfg.inference.inference_dir,
            mode=mode,
            model={"network": self.record["network"]}
            if self.inference_uses_base
            else {"network": self.record["network"], "sigma_max": list(self.record["sigma_max"])},
        )

    def maybe_load_megacache(self, input_tensor):
        maybe_load_task_megacache(
            self,
            input_tensor,
            mixed_precision=self.model_section.mixed_precision,
        )

    def save_megacache(self):
        save_task_megacache(self)

    def open_output_memmaps(self, mode="r+"):
        self.output_array = np.memmap(
            self.temp_file,
            dtype=self.output_dtype,
            mode=mode,
            shape=self.metadata["shape"],
        )
        self.output_mask = np.memmap(
            self.temp_mask,
            dtype="bool",
            mode=mode,
            shape=self.metadata["shape"],
        )

    def close_output_memmaps(self, flush=False):
        for attr_name in ("output_array", "output_mask"):
            memmap = getattr(self, attr_name, None)
            if memmap is None:
                continue
            if flush:
                memmap.flush()
            raw_mmap = getattr(memmap, "_mmap", None)
            if raw_mmap is not None:
                raw_mmap.close()
            setattr(self, attr_name, None)

    def expected_batches(self):
        """Batches rank 0 runs, from the sample count preprocessing records."""
        i_exp = str(self.cfg.inference.experiment_index).zfill(3)
        path = Path(self.cfg.inference.dataset_dir) / "metadata" / f"sample_count_{i_exp}.json"
        if not path.is_file():
            raise FileNotFoundError(f"{path} is missing: preprocess the data again.")
        samples = int(json.loads(path.read_text())["samples"])
        return max(1, math.ceil(samples / self.world_size / self.cfg.inference.batch_size))

    def init_dataloader(self):
        i_exp = str(self.cfg.inference.experiment_index).zfill(3)
        input_detector_index = self.cfg.inference.detector_order[0]
        self.batches = self.expected_batches()

        self.metadata = read_volume_metadata(
            Path(self.cfg.inference.dataset_dir) / "metadata" / volume_metadata_name(i_exp, input_detector_index)
        )

        self.inference_loader = get_dataloader(
            self.cfg,
            split="test",
            train_section=self.model_section,
        )

        self.temp_file = Path(self.cfg.inference.inference_dir) / "temp.dat"
        self.temp_mask = Path(self.cfg.inference.inference_dir) / "temp_mask.dat"

        if not self.temp_file.exists():
            if self.rank == 0:
                create_memmap(self.temp_file, self.metadata["shape"], self.output_dtype)
                create_memmap(self.temp_mask, self.metadata["shape"], "bool")

        sync_nodes(self.world_size, self.device)

        self.open_output_memmaps(mode="r+")

    def open_overlap_locks(self):
        """Locks that keep two ranks from adding into the same output voxels at once.

        Every rank adds its patches into one shared memmap with ``+=``, a read-modify-write: when ranks add
        overlapping patches at the same moment, one addition can be lost. Patches overlap only with their grid
        neighbours, in bands of ``overlap`` voxels, so each band of the patch grid gets one byte-range lock in a
        lock file; a patch holds the locks of the bands it touches while it adds, and only neighbours wait.
        """
        patch_shape = [int(v) for v in self.patch_shape.tolist()]
        overlap = [int(v) for v in self.overlap.tolist()]
        self.lock_step = [s - o for s, o in zip(patch_shape, overlap)]
        self.lock_overlap = overlap
        self.lock_grid = [len(axis) + 1 for axis in self.metadata["axes"]]
        # Ranks of a single-node run share local memory, so their lock file can live there; otherwise it sits
        # next to the shared memmap.
        if int(os.environ.get("LOCAL_WORLD_SIZE", self.world_size)) == self.world_size:
            digest = hashlib.sha1(str(self.temp_file.resolve()).encode()).hexdigest()[:16]
            self.lock_file = Path("/dev/shm") / f"fastfib-inference-{digest}.lock"
        else:
            self.lock_file = Path(self.cfg.inference.inference_dir) / "temp.lock"
        self.lock_fd = os.open(self.lock_file, os.O_RDWR | os.O_CREAT, 0o600)

    def overlap_lock_keys(self, starts):
        """Lock-file offsets of the grid bands a patch with these core starts (z, y, x) touches, sorted."""
        per_axis = []
        for start, step, overlap in zip(starts, self.lock_step, self.lock_overlap):
            band = (int(start) + overlap) // step
            per_axis.append([band, band + 1] if overlap > 0 else [band])
        keys = []
        for kz in per_axis[0]:
            for ky in per_axis[1]:
                for kx in per_axis[2]:
                    keys.append((kz * self.lock_grid[1] + ky) * self.lock_grid[2] + kx)
        return sorted(keys)

    def add_to_output(self, starts, region, crop, mask_crop):
        keys = self.overlap_lock_keys(starts)
        for key in keys:  # Always in ascending order, so two patches cannot wait on each other.
            fcntl.lockf(self.lock_fd, fcntl.LOCK_EX, 1, key, os.SEEK_SET)
        try:
            self.output_array[region] += crop
            self.output_mask[region] = mask_crop
        finally:
            for key in reversed(keys):
                fcntl.lockf(self.lock_fd, fcntl.LOCK_UN, 1, key, os.SEEK_SET)

    def close_overlap_locks(self):
        os.close(self.lock_fd)

    def make_window_mask(self):
        sigma = 0.1

        patch_shape = [int(v) for v in self.patch_shape.tolist()]
        overlap = [int(v) for v in self.overlap.tolist()]

        if self.model_ndim == 3:
            z = torch.linspace(-0.5, 0.5, patch_shape[-3]).view(-1, 1, 1)
            y = torch.linspace(-0.5, 0.5, patch_shape[-2]).view(1, -1, 1)
            x = torch.linspace(-0.5, 0.5, patch_shape[-1]).view(1, 1, -1)
            window_mask = torch.exp(-(x**2 + y**2 + z**2) / (2 * sigma**2))
            window_mask = window_mask / window_mask.max()

            full_shape = [3 * s - 2 * o for s, o in zip(patch_shape, overlap)]
            step = [s - o for s, o in zip(patch_shape, overlap)]
            weight = torch.zeros(full_shape)
            for i in range(3):
                for j in range(3):
                    for k in range(3):
                        weight[
                            i * step[0] : i * step[0] + patch_shape[0],
                            j * step[1] : j * step[1] + patch_shape[1],
                            k * step[2] : k * step[2] + patch_shape[2],
                        ] += window_mask
            weight = weight[step[0] : -step[0], step[1] : -step[1], step[2] : -step[2]]
            window_mask = window_mask / weight

            self.make_edge_correction(window_mask, sigma, patch_shape, step)
            window_mask = window_mask.to(device=self.device, dtype=self.compute_dtype)
            window_mask = window_mask.unsqueeze(0).unsqueeze(0).repeat_interleave(self.cfg.inference.batch_size, 0)
            return window_mask

        y = torch.linspace(-0.5, 0.5, patch_shape[-2]).view(-1, 1)
        x = torch.linspace(-0.5, 0.5, patch_shape[-1]).view(1, -1)
        window_mask = torch.exp(-(x**2 + y**2) / (2 * sigma**2))
        window_mask = window_mask / window_mask.max()

        patch_hw = patch_shape[-2:]
        overlap_hw = overlap[-2:]
        full_shape = [3 * s - 2 * o for s, o in zip(patch_hw, overlap_hw)]
        step = [s - o for s, o in zip(patch_hw, overlap_hw)]
        weight = torch.zeros(full_shape)
        for i in range(3):
            for j in range(3):
                weight[
                    i * step[0] : i * step[0] + patch_hw[0],
                    j * step[1] : j * step[1] + patch_hw[1],
                ] += window_mask
        weight = weight[step[0] : -step[0], step[1] : -step[1]]
        window_mask = window_mask / weight

        self.make_edge_correction(window_mask, sigma, patch_hw, step)
        window_mask = window_mask.to(device=self.device, dtype=self.compute_dtype)
        window_mask = window_mask.unsqueeze(0).unsqueeze(0).repeat_interleave(self.cfg.inference.batch_size, 0)
        return window_mask

    def make_edge_correction(self, window_mask, sigma, patch_shape, step):
        """Per-axis factors that give full weight to the trailing overlap of the last patch along an axis.

        The window leaves a patch's trailing overlap to the next patch; the last patch along an axis has none,
        so without this a volume ending inside that overlap fades out there. The window is separable, so the
        factor along an axis is 1 / (that axis's window factor) over the trailing overlap and 1 elsewhere.
        Kept in float32 with an unbatched float32 window: the corrected values can be far below float16 range.
        """
        self.edge_window = window_mask.to(device=self.device, dtype=torch.float32)
        self.edge_factors = []
        for size, st in zip(patch_shape, step):
            t = torch.linspace(-0.5, 0.5, size, dtype=torch.float64)
            g = torch.exp(-(t**2) / (2 * sigma**2))
            g = g / g.max()
            tiled = torch.zeros(3 * size - 2 * (size - st), dtype=torch.float64)
            for i in range(3):
                tiled[i * st : i * st + size] += g
            factor = torch.ones(size, dtype=torch.float64)
            factor[st:] = tiled[st:-st][st:] / g[st:]
            self.edge_factors.append(factor.to(device=self.device, dtype=torch.float32))
        # Patch start (extra pad included) of the last patch along each spatial axis of the volume.
        spatial_axes = self.metadata["axes"][-len(patch_shape) :]
        self.last_patch_starts = [int(axis[-1][0]) for axis in spatial_axes]

    def batch_window_mask(self, metadata, batch_size):
        keys = ["z_coords", "y_coords", "x_coords"][-len(self.edge_factors) :]
        last = [[int(m[key][0]) == start for key, start in zip(keys, self.last_patch_starts)] for m in metadata]
        if not any(any(flags) for flags in last):
            return self.window_mask[:batch_size]
        window = self.edge_window.expand(batch_size, *self.edge_window.shape).clone()
        ndim = len(self.edge_factors)
        for j, flags in enumerate(last):
            for a, is_last in enumerate(flags):
                if is_last:
                    shape = [1] * ndim
                    shape[a] = -1
                    window[j] *= self.edge_factors[a].view(shape)
        return window.unsqueeze(1).to(self.compute_dtype)

    def run_inference(self):

        self.window_mask = self.make_window_mask()
        self.open_overlap_locks()

        self.quantiles = tuple(get_effective_inference_quantiles(self.cfg))

        sync_nodes(self.world_size, self.device)

        global_stats = {"min": [], "max": []}

        iter_time = perf_counter()
        # Rank 0 reports its own batches against an even share of all of them (shards are dealt out by rank).
        progress = ProgressReporter(weights={"infer": 4, "save": 1}) if self.rank == 0 else None
        batches = self.batches

        for i, data in enumerate(self.inference_loader):
            x = self._to_device_tensor(
                data["collated_input"],
                dtype=self.compute_dtype,
            )
            input_stats = self._to_device_tensor(
                data["collated_input_stats"],
                dtype=torch.float32,
            )
            mask = self._to_device_tensor(data["collated_mask"])
            metadata = data["collated_metadata"]

            mask = self.trim_spatial(mask)
            window_mask = mask * self.batch_window_mask(metadata, x.shape[0])
            sigma = self._inference_sigma_batch(x.shape[0])

            self.maybe_load_megacache(x)
            with torch.inference_mode(), torch.autocast("cuda", enabled=self.model_section.mixed_precision):
                if self.inference_uses_base:
                    x = self.base_model(x, input_stats=input_stats)
                else:
                    _y0, guides = self.base_model(
                        x,
                        input_stats=input_stats,
                        return_features=True,
                    )
                    guides = [guide.detach() for guide in guides]
                    x = self.deblur_model(
                        guides,
                        sigma=sigma,
                        input_stats=input_stats,
                    )

            self.save_megacache()

            x = self.trim_spatial(x)

            x = (x * window_mask).squeeze(1).cpu().numpy()
            mask = mask.squeeze_(1).cpu().numpy()

            z_coords = [m["z_coords"][self.extra_pad[0] : -self.extra_pad[0] or None] for m in metadata]
            y_coords = [m["y_coords"][self.extra_pad[1] : -self.extra_pad[1] or None] for m in metadata]
            x_coords = [m["x_coords"][self.extra_pad[2] : -self.extra_pad[2] or None] for m in metadata]

            info_coords = [
                [get_valid_coords(z_coords[j], self.metadata["shape"][0]) for j in range(x.shape[0])],
                [get_valid_coords(y_coords[j], self.metadata["shape"][1]) for j in range(x.shape[0])],
                [get_valid_coords(x_coords[j], self.metadata["shape"][2]) for j in range(x.shape[0])],
            ]

            batch_quantile_values = []
            for j in range(x.shape[0]):
                z_valid, z_pad = info_coords[0][j]
                y_valid, y_pad = info_coords[1][j]
                x_valid, x_pad = info_coords[2][j]

                pad = [z_pad, y_pad, x_pad]

                x0 = [
                    z_valid[0],
                    y_valid[0],
                    x_valid[0],
                ]
                x1 = [
                    z_valid[-1] + 1,
                    y_valid[-1] + 1,
                    x_valid[-1] + 1,
                ]

                if self.model_ndim == 3:
                    crop = x[
                        j,
                        ...,
                        pad[0][0] : -pad[0][1] or None,
                        pad[1][0] : -pad[1][1] or None,
                        pad[2][0] : -pad[2][1] or None,
                    ]
                    mask_crop = mask[
                        j,
                        ...,
                        pad[0][0] : -pad[0][1] or None,
                        pad[1][0] : -pad[1][1] or None,
                        pad[2][0] : -pad[2][1] or None,
                    ]
                else:
                    crop = x[j, ..., pad[1][0] : -pad[1][1] or None, pad[2][0] : -pad[2][1] or None]
                    mask_crop = mask[j, ..., pad[1][0] : -pad[1][1] or None, pad[2][0] : -pad[2][1] or None]

                valid_crop = crop[mask_crop]
                if valid_crop.size:
                    valid_crop = valid_crop.astype(np.float32, copy=False)
                    batch_quantile_values.append(valid_crop)

                region = (slice(x0[0], x1[0]), slice(x0[1], x1[1]), slice(x0[2], x1[2]))
                starts = (z_coords[j][0], y_coords[j][0], x_coords[j][0])
                self.add_to_output(starts, region, crop, mask_crop)

            if batch_quantile_values:
                batch_values = np.concatenate(batch_quantile_values, axis=0)
                x_min, x_max = np.quantile(batch_values, self.quantiles)
                global_stats["min"].append(float(x_min))
                global_stats["max"].append(float(x_max))

            if progress is not None:
                progress("infer", min(i + 1, batches), batches)

            if self.rank == 0:
                if i % self.cfg.inference.print_freq == 0:
                    self.log(f"Iter {i}, Elapsed time = {(perf_counter() - iter_time):.3f}")
                    iter_time = perf_counter()

        sync_nodes(self.world_size, self.device)

        local_min = global_stats["min"]
        local_max = global_stats["max"]
        if local_min and local_max:
            global_stats["min"] = torch.tensor(min(local_min), device=self.device)
            global_stats["max"] = torch.tensor(max(local_max), device=self.device)
        else:
            global_stats["min"] = torch.tensor(float("inf"), device=self.device)
            global_stats["max"] = torch.tensor(float("-inf"), device=self.device)

        global_stats = dict_gather(global_stats, self.world_size)
        global_stats["min"] = global_stats["min"].min().item()
        global_stats["max"] = global_stats["max"].max().item()

        if np.isnan(global_stats["min"]) or np.isnan(global_stats["max"]):
            raise RuntimeError("Inference produced NaN intensities; the output would be invalid.")
        if np.isinf(global_stats["min"]) or np.isinf(global_stats["max"]):
            # Without a window the denoised values cannot be put on the output scale.
            raise RuntimeError("Inference found no valid pixels to set the output intensity window.")
        elif global_stats["max"] <= global_stats["min"]:
            raise RuntimeError(
                f"The output intensity window is empty (every valid value is {global_stats['min']}); "
                "choose quantiles further apart."
            )
        else:
            self.log(f"Global stats = {global_stats['min']}, {global_stats['max']}")

        self.close_output_memmaps(flush=True)
        self.close_overlap_locks()
        sync_nodes(self.world_size, self.device)

        cleanup(self.world_size)
        if self.rank != 0:
            sys.exit(0)
        remove_file(self.lock_file)

        self.open_output_memmaps(mode="r")
        self.log("Saving volume")
        save_data(
            self.cfg.inference,
            name="output",
            data=self.output_array,
            metadata=self.metadata,
            global_stats=global_stats,
            mask=self.output_mask,
            progress=progress,
        )
        self.close_output_memmaps()
        remove_file(self.temp_file)
        remove_file(self.temp_mask)


def main():
    args = get_args()
    cfg = parse_config(args.config, overrides=args.overrides, command="inference")

    task = Inference(cfg)
    task.run_inference()

    task.log("Inference completed successfully.")


if __name__ == "__main__":
    main()
