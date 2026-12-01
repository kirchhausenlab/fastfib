import fcntl
import hashlib
import itertools
import json
import math
import os
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from omegaconf import OmegaConf

from fastfib.data.dataset import get_dataloader
from fastfib.data.prepared import read_volume_metadata, volume_metadata_name
from fastfib.data.utils import get_valid_coords, save_data
from fastfib.ddp.utils import cleanup, dict_gather, set_DDP, set_global_seed, set_torch_backends, sync_nodes
from fastfib.logging.logging import logger_info, set_logger
from fastfib.models.models import get_base_model, get_deblur_model, get_input_memory_format
from fastfib.models.record import read_record, require_ndim
from fastfib.models.utils import (
    count_model_params,
    load_base_weights_only_ckpt,
    load_deblur_ckpt,
    map_location_for_device,
    to_device_tensor,
)
from fastfib.outputs import OutputNotReplaceable, replace_problem
from fastfib.progress import ProgressReporter
from fastfib.run.megacache import TaskMegaCache
from fastfib.utils.utils import (
    get_args,
    get_effective_inference_quantiles,
    get_effective_inference_sigma,
    get_model_ndim,
    parse_config,
    remove_file,
    setup_run,
)


def create_memmap(filename, shape, dtype):
    nbytes = np.prod(shape) * np.dtype(dtype).itemsize
    with open(filename, "wb") as f:
        f.truncate(nbytes)
        f.flush()
        os.fsync(f.fileno())


def _as_int_list(values) -> list[int]:
    if isinstance(values, torch.Tensor):
        values = values.tolist()
    return [int(v) for v in values]


class Inference:
    def __init__(self, cfg):
        self.cfg = cfg
        self.model_ndim = get_model_ndim(cfg)
        self.inference_sigma_values = get_effective_inference_sigma(self.cfg)
        self.inference_uses_base = all(float(value) == 0.0 for value in self.inference_sigma_values)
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
        self.deblur_section = None if self.inference_uses_base else self._select_deblur_section()
        self.model_section = self.base_section if self.inference_uses_base else self.deblur_section
        self.lock_fd = None
        self.lock_file = None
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

        self.overlap = [int(v) for v in self.cfg.data.patch_overlap]
        self.patch_shape = [int(v) for v in self.metadata["patch_shape"]]
        self.extra_pad = [int(v) for v in self.cfg.data.patch_extra_pad]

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
        return to_device_tensor(
            tensor,
            device=self.device,
            dtype=dtype,
            memory_format=self.input_memory_format,
            model_ndim=self.model_ndim,
        )

    def _inference_sigma_batch(self, batch_size: int) -> torch.Tensor:
        return self.inference_sigma.unsqueeze(0).expand(int(batch_size), -1)

    def trim_spatial(self, tensor):
        slices = tuple(slice(pad, -pad or None) for pad in self.extra_pad[-self.model_ndim :])
        return tensor[(..., *slices)]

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
        model_meta = (
            {"network": self.record["network"]}
            if self.inference_uses_base
            else {"network": self.record["network"], "sigma_max": list(self.record["sigma_max"])}
        )
        self.megacache = TaskMegaCache(
            cfg=self.cfg,
            section=self.cfg.inference,
            run_dir=self.cfg.inference.inference_dir,
            mode=mode,
            model=model_meta,
            device=self.device,
            rank=self.rank,
            world_size=self.world_size,
            log=self.log,
        )

    def maybe_load_megacache(self, input_tensor):
        self.megacache.maybe_load(input_tensor, mixed_precision=self.model_section.mixed_precision)

    def save_megacache(self):
        self.megacache.save()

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
        patch_shape = _as_int_list(self.patch_shape)
        overlap = _as_int_list(self.overlap)
        self.lock_step = [s - o for s, o in zip(patch_shape, overlap)]
        self.lock_overlap = overlap
        self.lock_span = [(s - 1) // st for s, st in zip(patch_shape, self.lock_step)]
        self.lock_grid = [len(axis) + span for axis, span in zip(self.metadata["axes"], self.lock_span)]
        if int(os.environ.get("LOCAL_WORLD_SIZE", self.world_size)) == self.world_size:
            digest = hashlib.sha1(str(self.temp_file.resolve()).encode()).hexdigest()[:16]
            self.lock_file = Path("/dev/shm") / f"fastfib-inference-{digest}.lock"
        else:
            self.lock_file = Path(self.cfg.inference.inference_dir) / "temp.lock"
        self.lock_fd = os.open(self.lock_file, os.O_RDWR | os.O_CREAT, 0o600)

    def overlap_lock_keys(self, starts):
        per_axis = [
            [(int(start) + overlap) // step + offset for offset in range(span + 1)]
            for start, step, overlap, span in zip(starts, self.lock_step, self.lock_overlap, self.lock_span)
        ]
        return sorted(
            (kz * self.lock_grid[1] + ky) * self.lock_grid[2] + kx
            for kz, ky, kx in itertools.product(per_axis[0], per_axis[1], per_axis[2])
        )

    def add_to_output(self, starts, region, crop, mask_crop):
        keys = self.overlap_lock_keys(starts)
        for key in keys:
            fcntl.lockf(self.lock_fd, fcntl.LOCK_EX, 1, key, os.SEEK_SET)
        try:
            self.output_array[region] += crop
            self.output_mask[region] = mask_crop
        finally:
            for key in reversed(keys):
                fcntl.lockf(self.lock_fd, fcntl.LOCK_UN, 1, key, os.SEEK_SET)

    def close_overlap_locks(self):
        lock_fd = getattr(self, "lock_fd", None)
        if lock_fd is not None:
            os.close(lock_fd)
            self.lock_fd = None

    def make_window_mask(self):
        sigma = 0.1
        ndim = self.model_ndim
        spatial_shape = _as_int_list(self.patch_shape)[-ndim:]
        spatial_overlap = _as_int_list(self.overlap)[-ndim:]

        coords = [
            torch.linspace(-0.5, 0.5, size).view([size if a == axis else 1 for a in range(ndim)])
            for axis, size in enumerate(spatial_shape)
        ]
        sq_dist = sum(c**2 for c in reversed(coords))
        window_mask = torch.exp(-sq_dist / (2 * sigma**2))
        window_mask = window_mask / window_mask.max()

        step = [s - o for s, o in zip(spatial_shape, spatial_overlap)]
        spans = [(s - 1) // st for s, st in zip(spatial_shape, step)]
        full_shape = [s + 2 * sp * st for s, sp, st in zip(spatial_shape, spans, step)]
        weight = torch.zeros(full_shape)
        for indices in itertools.product(*(range(2 * sp + 1) for sp in spans)):
            slices = tuple(slice(idx * st, idx * st + s) for idx, st, s in zip(indices, step, spatial_shape))
            weight[slices] += window_mask
        center = tuple(slice(sp * st, sp * st + s) for sp, st, s in zip(spans, step, spatial_shape))
        window_mask = window_mask / weight[center]

        self.make_edge_correction(window_mask, sigma, spatial_shape, step, spans)
        window_mask = window_mask.to(device=self.device, dtype=self.compute_dtype)
        return window_mask.unsqueeze(0).unsqueeze(0).repeat_interleave(self.cfg.inference.batch_size, 0)

    def make_edge_correction(self, window_mask, sigma, patch_shape, step, spans):
        self.edge_window = window_mask.to(device=self.device, dtype=torch.float32)
        spatial_axes = self.metadata["axes"][-len(patch_shape) :]
        self.edge_factors = []
        for size, st, sp, axis in zip(patch_shape, step, spans, spatial_axes):
            axis_factors: dict[int, torch.Tensor] = {}
            if sp > 0 and len(axis) > 0:
                t = torch.linspace(-0.5, 0.5, size, dtype=torch.float64)
                g = torch.exp(-(t**2) / (2 * sigma**2))
                g = g / g.max()
                full = torch.zeros(size + 2 * sp * st, dtype=torch.float64)
                for i in range(2 * sp + 1):
                    full[i * st : i * st + size] += g
                center_full = full[sp * st : sp * st + size]
                for remaining in range(min(sp, len(axis))):
                    present = torch.zeros(size + 2 * sp * st, dtype=torch.float64)
                    for i in range(sp + remaining + 1):
                        present[i * st : i * st + size] += g
                    center_present = present[sp * st : sp * st + size]
                    factor = center_full / center_present
                    patch_start = int(axis[-(remaining + 1)][0])
                    axis_factors[patch_start] = factor.to(device=self.device, dtype=torch.float32)
            self.edge_factors.append(axis_factors)

    def batch_window_mask(self, metadata, batch_size):
        keys = ["z_coords", "y_coords", "x_coords"][-len(self.edge_factors) :]
        factors = [
            [axis_factors.get(int(m[key][0])) for key, axis_factors in zip(keys, self.edge_factors)] for m in metadata
        ]
        if not any(any(factor is not None for factor in row) for row in factors):
            return self.window_mask[:batch_size]
        window = self.edge_window.expand(batch_size, *self.edge_window.shape).clone()
        ndim = len(self.edge_factors)
        for j, row in enumerate(factors):
            for a, factor in enumerate(row):
                if factor is not None:
                    shape = [1] * ndim
                    shape[a] = -1
                    window[j] *= factor.view(shape)
        return window.unsqueeze(1).to(self.compute_dtype)

    def _predict_batch(self, x, input_stats, sigma):
        with torch.inference_mode(), torch.autocast("cuda", enabled=self.model_section.mixed_precision):
            if self.inference_uses_base:
                return self.base_model(x, input_stats=input_stats)
            _y0, guides = self.base_model(x, input_stats=input_stats, return_features=True)
            guides = [guide.detach() for guide in guides]
            return self.deblur_model(guides, sigma=sigma, input_stats=input_stats)

    def _write_batch_to_output(self, x, mask, metadata, global_stats):
        axis_coords = [
            [m[key][pad : -pad or None] for m in metadata]
            for key, pad in zip(("z_coords", "y_coords", "x_coords"), self.extra_pad)
        ]
        info_coords = [
            [get_valid_coords(axis_coords[axis][j], self.metadata["shape"][axis]) for j in range(x.shape[0])]
            for axis in range(3)
        ]

        batch_quantile_values = []
        for j in range(x.shape[0]):
            valid_and_pad = [info_coords[axis][j] for axis in range(3)]
            pad = [vp[1] for vp in valid_and_pad]
            crop_slices = tuple(slice(p[0], -p[1] or None) for p in pad[-self.model_ndim :])
            crop = x[(j, ..., *crop_slices)]
            mask_crop = mask[(j, ..., *crop_slices)]

            valid_crop = crop[mask_crop]
            if valid_crop.size:
                batch_quantile_values.append(valid_crop.astype(np.float32, copy=False))

            region = tuple(slice(vp[0][0], vp[0][-1] + 1) for vp in valid_and_pad)
            starts = tuple(axis_coords[axis][j][0] for axis in range(3))
            self.add_to_output(starts, region, crop, mask_crop)

        if batch_quantile_values:
            batch_values = np.concatenate(batch_quantile_values, axis=0)
            x_min, x_max = np.quantile(batch_values, self.quantiles)
            global_stats["min"].append(float(x_min))
            global_stats["max"].append(float(x_max))

    def _reduce_global_stats(self, global_stats):
        local_min = global_stats["min"]
        local_max = global_stats["max"]
        if local_min and local_max:
            min_value = float("nan") if any(math.isnan(v) for v in local_min) else min(local_min)
            max_value = float("nan") if any(math.isnan(v) for v in local_max) else max(local_max)
            stats_tensors = {
                "min": torch.tensor(min_value, device=self.device),
                "max": torch.tensor(max_value, device=self.device),
            }
        else:
            stats_tensors = {
                "min": torch.tensor(float("inf"), device=self.device),
                "max": torch.tensor(float("-inf"), device=self.device),
            }

        gathered = dict_gather(stats_tensors, self.world_size)
        reduced = {
            "min": gathered["min"].min().item(),
            "max": gathered["max"].max().item(),
        }
        if np.isnan(reduced["min"]) or np.isnan(reduced["max"]):
            raise RuntimeError("Inference produced NaN intensities; the output would be invalid.")
        if np.isinf(reduced["min"]) or np.isinf(reduced["max"]):
            raise RuntimeError("Inference found no valid pixels to set the output intensity window.")
        if reduced["max"] <= reduced["min"]:
            raise RuntimeError(
                f"The output intensity window is empty (every valid value is {reduced['min']}); "
                "choose quantiles further apart."
            )
        self.log(f"Global stats = {reduced['min']}, {reduced['max']}")
        return reduced

    def run_inference(self):
        self.window_mask = self.make_window_mask()
        self.open_overlap_locks()
        ddp_cleaned_up = False
        try:
            self.quantiles = tuple(get_effective_inference_quantiles(self.cfg))
            sync_nodes(self.world_size, self.device)

            global_stats = {"min": [], "max": []}
            iter_time = perf_counter()
            progress = ProgressReporter(weights={"infer": 4, "save": 1}) if self.rank == 0 else None
            batches = self.batches

            for i, data in enumerate(self.inference_loader):
                x = self._to_device_tensor(data["collated_input"], dtype=self.compute_dtype)
                input_stats = self._to_device_tensor(data["collated_input_stats"], dtype=torch.float32)
                mask = self.trim_spatial(self._to_device_tensor(data["collated_mask"]))
                metadata = data["collated_metadata"]

                window_mask = mask * self.batch_window_mask(metadata, x.shape[0])
                sigma = self._inference_sigma_batch(x.shape[0])

                self.maybe_load_megacache(x)
                x = self._predict_batch(x, input_stats, sigma)
                self.save_megacache()

                x = (self.trim_spatial(x) * window_mask).squeeze(1).cpu().numpy()
                mask = mask.squeeze_(1).cpu().numpy()
                self._write_batch_to_output(x, mask, metadata, global_stats)

                if progress is not None:
                    progress("infer", min(i + 1, batches), batches)

                if self.rank == 0 and i % self.cfg.inference.print_freq == 0:
                    self.log(f"Iter {i}, Elapsed time = {(perf_counter() - iter_time):.3f}")
                    iter_time = perf_counter()

            sync_nodes(self.world_size, self.device)
            global_stats = self._reduce_global_stats(global_stats)

            self.close_output_memmaps(flush=True)
            self.close_overlap_locks()
            sync_nodes(self.world_size, self.device)

            cleanup(self.world_size)
            ddp_cleaned_up = True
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
        finally:
            self.close_overlap_locks()
            self.close_output_memmaps(flush=False)
            if self.rank == 0 and self.lock_file is not None:
                remove_file(self.lock_file)
            if not ddp_cleaned_up:
                cleanup(self.world_size)


def main():
    args = get_args()
    cfg = parse_config(args.config, overrides=args.overrides, command="inference")

    task = Inference(cfg)
    task.run_inference()

    task.log("Inference completed successfully.")


if __name__ == "__main__":
    main()
