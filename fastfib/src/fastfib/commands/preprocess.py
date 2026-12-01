import json
import threading

import numpy as np
import webdataset as wds

from pathlib import Path
from functools import partial
from concurrent.futures import FIRST_EXCEPTION, ThreadPoolExecutor, wait

from fastfib.utils.utils import get_args, parse_config, setup_run
from fastfib.data.prepared import (
    SAMPLE_METADATA_KEY,
    global_stats_name,
    sample_metadata,
    volume_metadata_name,
    write_global_stats,
    write_volume_metadata,
)
from fastfib.data.utils import get_metadata, load_tif_file, get_volume_pad, get_valid_coords
from fastfib.logging.logging import logger_info, set_logger
from fastfib.progress import ProgressReporter


def compute_stats(array, cval=255):
    vals = array[array != cval]
    if vals.size == 0:
        # A fully masked slice has no statistics; it carries no weight in compute_mean_std.
        return 0.0, 0.0, 0
    return np.mean(vals), np.std(vals), len(vals)


def compute_mean_std(stats_list):
    _mean, _std, _count = zip(*stats_list)
    count = sum(_count)
    if count == 0:
        raise ValueError("Every slice is fully masked; there are no pixels to normalise with.")
    mean = sum(m * c for m, c in zip(_mean, _count)) / count
    variance = max(0.0, sum(c * (s**2 + (m - mean) ** 2) for m, c, s in zip(_mean, _count, _std)) / count)
    std = float(np.sqrt(variance))
    return float(mean), std


def require_uint8(data, path):
    """Training data are 8-bit: 255 marks masked pixels and the shards store uint8."""
    if data.dtype != np.uint8:
        raise ValueError(f"{path} is {data.dtype}; preprocessing takes 8-bit (uint8) planes only.")
    return data


def read_data(file_pair):
    data_0 = require_uint8(load_tif_file(file_pair[0]), file_pair[0])
    if Path(file_pair[1]) == Path(file_pair[0]):
        # One detector given as both (inference without a secondary detector): read it once.
        stats_0 = compute_stats(data_0)
        return np.stack((data_0, data_0), axis=0), [stats_0, stats_0]
    data_1 = require_uint8(load_tif_file(file_pair[1]), file_pair[1])
    stats = [compute_stats(data_0), compute_stats(data_1)]
    return np.stack((data_0, data_1), axis=0), stats


def process_block(args, shard_group):
    batch = []

    (volume, z_info, y_info, x_info, i_exp, volume_shape) = args

    i_z, z_chunk = z_info
    i_y, y_chunk = y_info
    i_x, x_chunk = x_info

    z_valid, z_pad = get_valid_coords(z_chunk, volume_shape[0])
    y_valid, y_pad = get_valid_coords(y_chunk, volume_shape[1])
    x_valid, x_pad = get_valid_coords(x_chunk, volume_shape[2])

    block = volume[..., y_valid[0] : y_valid[-1] + 1, x_valid[0] : x_valid[-1] + 1]

    if block.min() != 255:
        metadata = sample_metadata(i_exp, z_chunk, y_chunk, x_chunk)

        pad = [[0, 0], z_pad, y_pad, x_pad]
        block = np.pad(block, pad, mode="reflect")
        wds_dict = {
            "__key__": f"volume_{i_exp}_{i_z}_{i_y}_{i_x}",
            "data.npy": block,
            SAMPLE_METADATA_KEY: metadata,
        }
        batch.append((shard_group, wds_dict))
    return batch


class Preprocess:
    def __init__(self, cfg):

        self.cfg = cfg
        self.dataset_dir = Path(self.cfg.data.dataset_dir)

        # Every source is checked before the output folder is touched.
        split_sources = {
            "train": self._validate_split_paths("data.train_load_dir_list", self.cfg.data.train_load_dir_list),
            "validation": self._validate_split_paths(
                "data.validation_load_dir_list", self.cfg.data.validation_load_dir_list
            ),
            "test": self._validate_split_paths("data.test_load_dir_list", self.cfg.data.test_load_dir_list),
        }

        setup_run(
            self.dataset_dir,
            self.cfg,
            resumable=False,
            non_interactive=self.cfg.non_interactive,
            inputs=[path for sources in split_sources.values() for pair in sources for path in pair],
        )
        set_logger(self.dataset_dir)
        self.log(f"Saving preprocessed data in {self.dataset_dir}")

        for split_name, sources in split_sources.items():
            self.log(f"Split '{split_name}': {len(sources)} experiment{'' if len(sources) == 1 else 's'} configured.")

        self.progress = ProgressReporter()
        self.progress_lock = threading.Lock()
        self.experiments_total = sum(len(sources) for sources in split_sources.values())
        self.experiments_done = 0

        with ThreadPoolExecutor(max_workers=self.cfg.data.max_workers) as executor:
            for split_name, sources in split_sources.items():
                if not sources:
                    continue
                self._process_split(split_name, sources, executor)

    def _validate_split_paths(
        self,
        field_name: str,
        load_dir_list,
    ) -> list[list[Path]]:
        resolved_pairs: list[list[Path]] = []
        for idx, path_pair in enumerate(load_dir_list):
            raw_path_0 = str(path_pair[0]).strip()
            raw_path_1 = str(path_pair[1]).strip()
            if raw_path_0 == "":
                raise ValueError(f"{field_name}[{idx}][0] cannot be empty.")
            if raw_path_1 == "":
                raise ValueError(f"{field_name}[{idx}][1] cannot be empty.")

            path_0, path_1 = Path(raw_path_0), Path(raw_path_1)
            if not path_0.exists():
                raise FileNotFoundError(f"{field_name}[{idx}][0] path does not exist: {path_0}")
            if not path_1.exists():
                raise FileNotFoundError(f"{field_name}[{idx}][1] path does not exist: {path_1}")
            shapes = []
            for path in (path_0, path_1):
                metadata = get_metadata(path)
                if metadata["dtype"] != np.uint8:
                    raise ValueError(
                        f"{field_name}[{idx}]: {path} holds {metadata['dtype']} planes; "
                        "preprocessing takes 8-bit (uint8) planes only."
                    )
                shapes.append(tuple(metadata["shape"]))
            # The detectors are paired plane by plane, in slice order: both need the same planes.
            if shapes[0][0] != shapes[1][0]:
                raise ValueError(
                    f"{field_name}[{idx}]: the two detectors have different numbers of planes "
                    f"({shapes[0][0]} in {path_0}, {shapes[1][0]} in {path_1})."
                )
            if shapes[0][1:] != shapes[1][1:]:
                raise ValueError(
                    f"{field_name}[{idx}]: the two detectors have different plane shapes "
                    f"({shapes[0][1:]} in {path_0}, {shapes[1][1:]} in {path_1})."
                )
            resolved_pairs.append([path_0, path_1])
        return resolved_pairs

    def _process_split(self, split_name: str, load_dir_list: list[list[Path]], executor: ThreadPoolExecutor) -> None:
        split_dir = self.dataset_dir / split_name
        data_dir = split_dir / "data"
        metadata_dir = split_dir / "metadata"
        data_dir.mkdir(parents=True, exist_ok=True)
        metadata_dir.mkdir(parents=True, exist_ok=True)

        self.log(f"Processing split '{split_name}' into {split_dir}")

        samples_per_shard = self.cfg.data.samples_per_shard

        for i_exp, (load_dir_0, load_dir_1) in enumerate(load_dir_list):
            self.log(f"[{split_name}] *** Experiment #{i_exp} ***")

            num_shard_writers = self.cfg.data.num_shard_writers
            shard_writers = []
            for group in range(num_shard_writers):
                shard_writers.append(
                    wds.ShardWriter(
                        str(data_dir.joinpath(f"dataset_{i_exp:03d}_g{group:02d}_%06d.tar")),
                        maxcount=samples_per_shard,
                        maxsize=int(1e12),
                        start_shard=0,
                        verbose=0,
                    )
                )

            metadata_0 = get_metadata(load_dir_0)
            metadata_0 = get_volume_pad(self.cfg.data, metadata_0)

            metadata_1 = get_metadata(load_dir_1)
            metadata_1 = get_volume_pad(self.cfg.data, metadata_1)

            self.log(f"[{split_name}] Loading data from:")
            self.log(f"[{split_name}] 0: {load_dir_0}, shape = {metadata_0['shape']}")
            self.log(f"[{split_name}] 1: {load_dir_1}, shape = {metadata_1['shape']}")

            axes = metadata_0["axes"]
            volume_shape = metadata_0["shape"]

            stats_by_z_0: dict[int, tuple] = {}
            stats_by_z_1: dict[int, tuple] = {}
            z_infos = list(enumerate(axes[0]))
            stage = f"preprocess {split_name} {i_exp + 1}/{len(load_dir_list)}"
            counts = {"z": 0, "samples": 0}
            z_infos_by_group = [[] for _ in range(num_shard_writers)]
            for z_info in z_infos:
                i_z, _ = z_info
                z_infos_by_group[i_z % num_shard_writers].append(z_info)

            failed = threading.Event()

            def process_z_group(group):
                local_stats_0: dict[int, tuple] = {}
                local_stats_1: dict[int, tuple] = {}

                for z_info in z_infos_by_group[group]:
                    if failed.is_set():
                        break
                    i_z, z_chunk = z_info

                    z_valid, _z_pad = get_valid_coords(z_chunk, volume_shape[0])

                    chosen_files_0 = [metadata_0["file_list"][z] for z in z_valid]
                    chosen_files_1 = [metadata_1["file_list"][z] for z in z_valid]
                    chosen_files = list(zip(chosen_files_0, chosen_files_1))

                    results = list(executor.map(read_data, chosen_files))

                    volume, stats = zip(*results)
                    volume = np.stack(volume, axis=1)

                    stats_0, stats_1 = zip(*list(stats))
                    for z_index, stat_0, stat_1 in zip(z_valid, stats_0, stats_1):
                        z_key = int(z_index)
                        local_stats_0[z_key] = stat_0
                        local_stats_1[z_key] = stat_1

                    tasks = []
                    for y_info in enumerate(axes[1]):
                        for x_info in enumerate(axes[2]):
                            tasks.append(
                                (
                                    volume,
                                    z_info,
                                    y_info,
                                    x_info,
                                    i_exp,
                                    volume_shape,
                                )
                            )

                    results_iter = executor.map(
                        partial(process_block, shard_group=group),
                        tasks,
                    )
                    written = 0
                    for batch in results_iter:
                        for _group, item in batch:
                            shard_writers[_group].write(item)
                            written += 1

                    with self.progress_lock:
                        counts["z"] += 1
                        counts["samples"] += written
                        self.progress(
                            stage,
                            counts["z"],
                            len(z_infos),
                            fraction=(self.experiments_done + counts["z"] / len(z_infos)) / self.experiments_total,
                        )

                return local_stats_0, local_stats_1

            try:
                with ThreadPoolExecutor(max_workers=num_shard_writers) as z_executor:
                    group_futures = [z_executor.submit(process_z_group, group) for group in range(num_shard_writers)]
                    # Stop the other groups at their next z chunk as soon as one fails.
                    wait(group_futures, return_when=FIRST_EXCEPTION)
                    if any(future.exception() for future in group_futures if future.done()):
                        failed.set()
                    for future in group_futures:
                        local_stats_0, local_stats_1 = future.result()
                        stats_by_z_0.update(local_stats_0)
                        stats_by_z_1.update(local_stats_1)
            finally:
                for writer in shard_writers:
                    writer.close()

            stats_list_0 = [stats_by_z_0[z] for z in sorted(stats_by_z_0)]
            stats_list_1 = [stats_by_z_1[z] for z in sorted(stats_by_z_1)]
            mean_0, std_0 = compute_mean_std(stats_list_0)
            mean_1, std_1 = compute_mean_std(stats_list_1)
            global_stats = {
                "mean": [mean_0, mean_1],
                "std": [std_0, std_1],
            }

            i_exp_str = str(i_exp).zfill(3)
            write_volume_metadata(metadata_dir / volume_metadata_name(i_exp_str, 0), metadata_0)
            write_volume_metadata(metadata_dir / volume_metadata_name(i_exp_str, 1), metadata_1)
            write_global_stats(metadata_dir / global_stats_name(i_exp_str), global_stats)
            # Read by inference to report its progress.
            (metadata_dir / f"sample_count_{i_exp_str}.json").write_text(json.dumps({"samples": counts["samples"]}))
            self.experiments_done += 1

    def log(self, message):
        return logger_info(message, rank=0)


def main():
    args = get_args()
    cfg = parse_config(args.config, overrides=args.overrides, command="preprocess")

    task = Preprocess(cfg)

    task.log("Preprocessing completed successfully.")


if __name__ == "__main__":
    main()
