from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import webdataset as wds
from omegaconf import OmegaConf

from fastfib.data.dataset import get_dataloader
from fastfib.data.prepared import write_global_stats
from fastfib.utils.utils import parse_config


def _filled(cfg):
    """A packaged default with the values it leaves to the user: run folder, training sets, sigma_max."""
    cfg.exp_dir = "/tmp/fastfib-test"
    cfg.data.train_load_dir_list = [["/tmp/a", "/tmp/b"]]
    cfg.train_deblur.sigma_max = [6.0] * int(cfg.model_ndim)
    return cfg


def _parse_filled(path):
    """parse_config of a filled packaged default."""
    import tempfile as _tempfile

    with _tempfile.TemporaryDirectory() as tmpdir:
        target = Path(tmpdir) / "config.yaml"
        OmegaConf.save(config=_filled(OmegaConf.load(path)), f=str(target))
        return parse_config(str(target))


class WebDatasetDataloaderTests(unittest.TestCase):
    def _config_path(self, name: str) -> Path:
        root = Path(__file__).resolve().parents[1]
        top_level = root / "config" / name
        if top_level.exists():
            return top_level
        return root / "src" / "fastfib" / "config" / name

    def _build_dataset(self, split_dir: Path, num_samples: int = 48, samples_per_shard: int = 8) -> None:
        data_dir = split_dir / "data"
        metadata_dir = split_dir / "metadata"
        data_dir.mkdir(parents=True, exist_ok=True)
        metadata_dir.mkdir(parents=True, exist_ok=True)

        shard_idx = 0
        for start in range(0, num_samples, samples_per_shard):
            shard_path = data_dir / f"dataset_000_g00_{shard_idx:06d}.tar"
            with wds.TarWriter(str(shard_path)) as sink:
                for sample_index in range(start, min(start + samples_per_shard, num_samples)):
                    volume = np.full((2, 2, 2, 2), fill_value=sample_index, dtype=np.float16)
                    sink.write(
                        {
                            "__key__": f"sample_{sample_index:06d}",
                            "data.npy": volume,
                            "metadata.json": {
                                "experiment_index": 0,
                                "sample_index": sample_index,
                            },
                        }
                    )
            shard_idx += 1

        write_global_stats(metadata_dir / "global_stats_000.json", {"mean": [0.0, 0.0], "std": [1.0, 1.0]})

    def _base_cfg(self, dataset_root: Path):
        cfg = _parse_filled(self._config_path("config_default.yaml"))
        cfg.seed = 123
        cfg.train.dataset_dir = str(dataset_root)
        cfg.inference.dataset_dir = str(dataset_root / "test")
        cfg.inference.experiment_index = 0
        cfg.train.batch_size = 2
        cfg.inference.batch_size = 3
        cfg.train.num_workers = 0
        cfg.inference.num_workers = 0
        cfg.train.sample_shuffle_buffer = 16
        cfg.train.sample_shuffle_initial = 8
        cfg.train.deterministic_data_order = True
        cfg.data.samples_per_shard = 8
        cfg.data.patch_shape = [2, 2, 2]
        cfg.data.patch_overlap = [0, 0, 0]
        cfg.data.patch_extra_pad = [0, 0, 0]
        return cfg

    def _collect_sample_indices(self, loader, max_batches: int | None = None) -> list[int]:
        output = []
        for i, batch in enumerate(loader):
            output.extend(int(meta["sample_index"]) for meta in batch["collated_metadata"])
            if max_batches is not None and (i + 1) >= max_batches:
                break
        return output

    def test_train_loader_stream_produces_valid_samples(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            dataset_root = Path(tmpdir) / "dataset"
            self._build_dataset(dataset_root / "train")
            self._build_dataset(dataset_root / "validation")
            self._build_dataset(dataset_root / "test")
            cfg = self._base_cfg(dataset_root)

            loader_a = get_dataloader(cfg, split="train", train_section=cfg.train)
            loader_b = get_dataloader(cfg, split="train", train_section=cfg.train)
            order_a = self._collect_sample_indices(loader_a, max_batches=40)
            order_b = self._collect_sample_indices(loader_b, max_batches=40)

            self.assertEqual(len(order_a), 80)
            self.assertEqual(len(order_b), 80)
            self.assertTrue(all(0 <= idx < 48 for idx in order_a))
            self.assertTrue(all(0 <= idx < 48 for idx in order_b))

    def test_train_loader_changes_with_different_seed(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            dataset_root = Path(tmpdir) / "dataset"
            self._build_dataset(dataset_root / "train")
            self._build_dataset(dataset_root / "validation")
            self._build_dataset(dataset_root / "test")
            cfg_a = self._base_cfg(dataset_root)
            cfg_b = self._base_cfg(dataset_root)
            cfg_b.seed = 999

            loader_a = get_dataloader(cfg_a, split="train", train_section=cfg_a.train)
            loader_b = get_dataloader(cfg_b, split="train", train_section=cfg_b.train)
            order_a = self._collect_sample_indices(loader_a, max_batches=40)
            order_b = self._collect_sample_indices(loader_b, max_batches=40)

            self.assertNotEqual(order_a, order_b)

    def test_inference_loader_order_is_stable(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            dataset_root = Path(tmpdir) / "dataset"
            self._build_dataset(dataset_root / "train")
            self._build_dataset(dataset_root / "validation")
            self._build_dataset(dataset_root / "test")
            cfg = self._base_cfg(dataset_root)

            loader_a = get_dataloader(cfg, split="test", train_section=cfg.train)
            loader_b = get_dataloader(cfg, split="test", train_section=cfg.train)
            order_a = self._collect_sample_indices(loader_a)
            order_b = self._collect_sample_indices(loader_b)

            self.assertEqual(order_a, order_b)
            self.assertEqual(order_a, list(range(48)))

    def test_validation_loader_order_is_stable(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            dataset_root = Path(tmpdir) / "dataset"
            self._build_dataset(dataset_root / "train")
            self._build_dataset(dataset_root / "validation")
            self._build_dataset(dataset_root / "test")
            cfg = self._base_cfg(dataset_root)

            loader_a = get_dataloader(cfg, split="val", train_section=cfg.train)
            loader_b = get_dataloader(cfg, split="val", train_section=cfg.train)
            order_a = self._collect_sample_indices(loader_a)
            order_b = self._collect_sample_indices(loader_b)

            self.assertEqual(order_a, order_b)
            self.assertEqual(order_a, list(range(48)))

    def test_validation_split_missing_fails_fast(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            dataset_root = Path(tmpdir) / "dataset"
            self._build_dataset(dataset_root / "train")
            self._build_dataset(dataset_root / "test")
            cfg = self._base_cfg(dataset_root)

            with self.assertRaises(FileNotFoundError):
                get_dataloader(cfg, split="val", train_section=cfg.train)

    def test_train_loader_is_infinite_stream(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            dataset_root = Path(tmpdir) / "dataset"
            self._build_dataset(dataset_root / "train", num_samples=50, samples_per_shard=7)
            self._build_dataset(dataset_root / "validation")
            self._build_dataset(dataset_root / "test")
            cfg = self._base_cfg(dataset_root)
            cfg.train.batch_size = 6

            loader = get_dataloader(cfg, split="train", train_section=cfg.train)
            order = self._collect_sample_indices(loader, max_batches=40)

            self.assertEqual(len(order), 240)
            self.assertTrue(all(0 <= idx < 50 for idx in order))

    def test_deterministic_resampled_shard_list_is_reproducible(self) -> None:
        from fastfib.data.dataset import make_webdataset

        urls = [f"shard_{i:02d}.tar" for i in range(8)]
        ds_a = make_webdataset(urls=urls, transform=None, shardshuffle=False, seed=123, resampled=True)
        ds_b = make_webdataset(urls=urls, transform=None, shardshuffle=False, seed=123, resampled=True)
        shard_list_a = ds_a.pipeline[0]
        shard_list_b = ds_b.pipeline[0]
        self.assertTrue(shard_list_a.deterministic)
        self.assertEqual(shard_list_a.seed, 123)
        seq_a = [item["url"] for _, item in zip(range(20), shard_list_a)]
        seq_b = [item["url"] for _, item in zip(range(20), shard_list_b)]
        self.assertEqual(seq_a, seq_b)

    def test_set_global_seed_varies_by_rank(self) -> None:
        import random
        import torch
        from fastfib.ddp.utils import set_global_seed

        set_global_seed(42, rank=0)
        r0 = (torch.rand(4).tolist(), np.random.rand(4).tolist(), [random.random() for _ in range(4)])
        set_global_seed(42, rank=1)
        r1 = (torch.rand(4).tolist(), np.random.rand(4).tolist(), [random.random() for _ in range(4)])
        self.assertNotEqual(r0[0], r1[0])
        self.assertNotEqual(r0[1], r1[1])
        self.assertNotEqual(r0[2], r1[2])


if __name__ == "__main__":
    unittest.main()
