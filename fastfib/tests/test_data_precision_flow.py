from __future__ import annotations

import unittest
from unittest.mock import patch

import numpy as np
import torch

from fastfib.commands.preprocess import process_block
from fastfib.data.dataset import DataTransform


class PreprocessDtypeTests(unittest.TestCase):
    def test_process_block_saves_uint8_volume(self) -> None:
        volume = np.zeros((2, 1, 4, 4), dtype=np.uint8)
        args = (
            volume,
            (0, np.array([0])),
            (0, np.array([0, 1, 2, 3])),
            (0, np.array([0, 1, 2, 3])),
            0,
            (1, 4, 4),
        )

        batch = process_block(args, shard_group=0)
        self.assertEqual(len(batch), 1)

        _, sample = batch[0]
        self.assertEqual(sample["data.npy"].dtype, np.uint8)

    def test_planes_that_are_not_uint8_are_refused(self) -> None:
        from fastfib.commands import preprocess

        for dtype in (np.uint16, np.int8, np.float32):
            with self.subTest(dtype=dtype.__name__):
                plane = np.zeros((4, 4), dtype=dtype)
                with patch.object(preprocess, "load_tif_file", return_value=plane):
                    with self.assertRaisesRegex(ValueError, "uint8"):
                        preprocess.read_data(["/data/a.tif", "/data/b.tif"])

    def test_preprocess_checks_every_source_before_writing(self) -> None:
        import tempfile
        from pathlib import Path

        import tifffile
        from omegaconf import OmegaConf

        from fastfib.commands.preprocess import Preprocess
        from fastfib.utils.utils import _default_config_path, parse_config

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, dtype in (("inlens", np.uint8), ("esb", np.uint16)):
                (root / name).mkdir()
                tifffile.imwrite(root / name / "slice_0000.tif", np.zeros((8, 8), dtype=dtype))
            cfg = OmegaConf.load(_default_config_path())
            cfg.exp_dir = str(root / "run")
            cfg.data.train_load_dir_list = [[str(root / "inlens"), str(root / "esb")]]
            config_path = root / "config.yaml"
            OmegaConf.save(cfg, config_path)
            parsed = parse_config(str(config_path), command="preprocess")
            with self.assertRaisesRegex(ValueError, r"esb holds uint16 planes; preprocessing takes 8-bit \(uint8\)"):
                Preprocess(parsed)
            self.assertFalse((root / "run").exists())

    def test_detectors_that_do_not_pair_plane_by_plane_are_refused(self) -> None:
        import tempfile
        from pathlib import Path

        import tifffile
        from omegaconf import OmegaConf

        from fastfib.commands.preprocess import Preprocess
        from fastfib.utils.utils import _default_config_path, parse_config

        cases = (
            (
                "an extra plane",
                {"inlens": [(8, 8)] * 2, "esb": [(8, 8)] * 3},
                "different numbers of planes \\(2 in .*inlens, 3 in .*esb\\)",
            ),
            ("another plane shape", {"inlens": [(8, 8)] * 2, "esb": [(8, 6)] * 2}, "different plane shapes"),
        )
        for label, planes, message in cases:
            with self.subTest(label), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                for name, shapes in planes.items():
                    (root / name).mkdir()
                    for index, shape in enumerate(shapes):
                        tifffile.imwrite(root / name / f"slice_{index:04d}.tif", np.zeros(shape, dtype=np.uint8))
                cfg = OmegaConf.load(_default_config_path())
                cfg.exp_dir = str(root / "run")
                cfg.data.train_load_dir_list = [[str(root / "inlens"), str(root / "esb")]]
                config_path = root / "config.yaml"
                OmegaConf.save(cfg, config_path)
                parsed = parse_config(str(config_path), command="preprocess")
                with self.assertRaisesRegex(ValueError, message):
                    Preprocess(parsed)
                self.assertFalse((root / "run").exists())


class DataTransformDtypeTests(unittest.TestCase):
    def _build_transform(
        self,
        mixed_precision: bool,
    ) -> DataTransform:
        return DataTransform(
            global_stats=[{"mean": [0.0, 0.0], "std": [1.0, 1.0]}],
            patch_shape=[1, 4, 4],
            model_ndim=3,
            split="test",
            mixed_precision=mixed_precision,
            detector_order=[0, 1],
        )

    def test_mixed_precision_true_keeps_float16(self) -> None:
        transform = self._build_transform(mixed_precision=True)
        sample = {
            "volume": np.zeros((2, 1, 4, 4), dtype=np.float16),
            "metadata": {"experiment_index": 0},
        }

        output = transform(sample)
        self.assertEqual(output["input"].dtype, torch.float16)
        self.assertEqual(output["target"].dtype, torch.float16)
        self.assertEqual(output["input_stats"].dtype, torch.float32)

    def test_mixed_precision_false_converts_to_float32(self) -> None:
        transform = self._build_transform(mixed_precision=False)
        sample = {
            "volume": np.zeros((2, 1, 4, 4), dtype=np.float16),
            "metadata": {"experiment_index": 0},
        }

        output = transform(sample)
        self.assertEqual(output["input"].dtype, torch.float32)
        self.assertEqual(output["target"].dtype, torch.float32)
        self.assertEqual(output["input_stats"].dtype, torch.float32)

    def test_input_stats_contains_input_mean_and_std(self) -> None:
        transform = self._build_transform(
            mixed_precision=False,
        )
        sample = {
            "volume": np.zeros((2, 1, 4, 4), dtype=np.float16),
            "metadata": {"experiment_index": 0},
        }

        output = transform(sample)
        self.assertTrue(torch.allclose(output["input_stats"], torch.tensor([0.0, 1.0], dtype=torch.float32)))

    def test_detector_order_swaps_input_target_stats_and_mask(self) -> None:
        transform = DataTransform(
            global_stats=[{"mean": [10.0, 100.0], "std": [2.0, 4.0]}],
            patch_shape=[1, 2, 2],
            model_ndim=3,
            split="test",
            mixed_precision=False,
            detector_order=[1, 0],
        )
        volume = np.zeros((2, 1, 2, 2), dtype=np.float32)
        volume[0, ...] = 12.0
        volume[1, ...] = 108.0
        volume[1, 0, 0, 0] = 255.0
        sample = {
            "volume": volume,
            "metadata": {"experiment_index": 0},
        }

        output = transform(sample)

        self.assertTrue(torch.allclose(output["input_stats"], torch.tensor([100.0, 4.0], dtype=torch.float32)))
        self.assertTrue(torch.allclose(output["input"][0, 0, 0, 1:], torch.ones((1,), dtype=torch.float32) * 2.0))
        self.assertTrue(torch.allclose(output["target"], torch.ones((1, 1, 2, 2), dtype=torch.float32)))
        self.assertFalse(bool(output["mask"][0, 0, 0, 0]))
        self.assertTrue(bool(output["mask"][0, 0, 0, 1]))

    def test_input_stats_tensor_is_reused_per_experiment(self) -> None:
        transform = self._build_transform(
            mixed_precision=False,
        )
        sample = {
            "volume": np.zeros((2, 1, 4, 4), dtype=np.float16),
            "metadata": {"experiment_index": 0},
        }

        output_a = transform(sample)
        output_b = transform(sample)
        self.assertEqual(output_a["input_stats"].data_ptr(), output_b["input_stats"].data_ptr())

    def test_train_3d_applies_exact_xy_quarter_turn_rotation(self) -> None:
        transform = DataTransform(
            global_stats=[{"mean": [0.0, 0.0], "std": [1.0, 1.0]}],
            patch_shape=[2, 3, 3],
            model_ndim=3,
            split="train",
            mixed_precision=False,
            detector_order=[0, 1],
        )
        volume = np.arange(2 * 2 * 3 * 3, dtype=np.float32).reshape(2, 2, 3, 3)
        sample = {
            "volume": volume,
            "metadata": {"experiment_index": 0},
        }

        with (
            patch(
                "fastfib.data.dataset.random_rot90_xy",
                side_effect=lambda tensor: torch.rot90(tensor, k=1, dims=(-2, -1)),
            ),
            patch(
                "fastfib.data.dataset.random_flip",
                side_effect=lambda tensor, dim, p=0.5: tensor,
            ),
        ):
            output = transform(sample)

        expected = torch.rot90(torch.from_numpy(volume), k=1, dims=(-2, -1))
        self.assertTrue(torch.equal(output["input"], expected[0:1]))
        self.assertTrue(torch.equal(output["target"], expected[1:2]))


class OutputEncodingTests(unittest.TestCase):
    def test_output_rounds_into_the_valid_range_and_masks_at_the_type_maximum(self) -> None:
        from fastfib.data.utils import encode_output

        values = np.array([[0.0, 0.5, 1.0], [0.502, 2.0, -1.0]], dtype=np.float32)
        mask = np.array([[True, True, True], [True, True, False]])
        stats = {"min": 0.0, "max": 1.0}
        eight = encode_output(values, stats, mask, 8)
        np.testing.assert_array_equal(eight, [[0, 127, 254], [128, 254, 255]])
        sixteen = encode_output(values, stats, mask, 16)
        self.assertEqual(sixteen.dtype, np.uint16)
        np.testing.assert_array_equal(sixteen, [[0, 32767, 65534], [32898, 65534, 65535]])
        with self.assertRaisesRegex(ValueError, "No output intensity window"):
            encode_output(values, None, mask, 8)

    def test_one_folder_given_as_both_detectors_is_read_once(self) -> None:
        from fastfib.commands import preprocess

        plane = np.arange(16, dtype=np.uint8).reshape(4, 4)
        with patch.object(preprocess, "load_tif_file", return_value=plane) as load:
            volume, stats = preprocess.read_data(["/data/a.tif", "/data/a.tif"])
        self.assertEqual(load.call_count, 1)
        self.assertEqual(volume.shape, (2, 4, 4))
        self.assertEqual(stats[0], stats[1])

    def test_train_and_val_mask_exclude_masked_target_pixels(self) -> None:
        for split, expect_target_masked in (("train", False), ("val", False), ("test", True)):
            with self.subTest(split=split):
                transform = DataTransform(
                    global_stats=[{"mean": [0.0, 0.0], "std": [1.0, 1.0]}],
                    patch_shape=[1, 2, 2],
                    model_ndim=2,
                    split=split,
                    mixed_precision=False,
                    detector_order=[0, 1],
                )
                volume = np.array(
                    [
                        [[[10, 20], [30, 40]]],
                        [[[255, 20], [30, 40]]],
                    ],
                    dtype=np.uint8,
                )
                sample = {"volume": volume, "metadata": {"experiment_index": 0}}
                with (
                    patch("fastfib.data.dataset.random_rot90_xy", side_effect=lambda t: t),
                    patch("fastfib.data.dataset.random_flip", side_effect=lambda t, dim, p=0.5: t),
                    patch("fastfib.data.dataset.random_transpose_2d", side_effect=lambda t, p=0.5: t),
                ):
                    output = transform(sample)
                self.assertEqual(bool(output["mask"][0, 0, 0]), expect_target_masked)
                self.assertTrue(bool(output["mask"][0, 0, 1]))

    def test_compute_mean_std_constant_volume_and_zero_std_normalization(self) -> None:
        import tempfile
        import warnings
        from pathlib import Path
        from fastfib.commands.preprocess import compute_mean_std
        from fastfib.data.dataset import normalize_z_score
        from fastfib.data.prepared import write_global_stats

        stats = [(111.0, 0.0, 16) for _ in range(11)]
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            mean, std = compute_mean_std(stats)
        self.assertEqual(caught, [])
        self.assertEqual(mean, 111.0)
        self.assertEqual(std, 0.0)

        normalized = normalize_z_score(torch.full((2, 2), 111.0), mean, std)
        self.assertTrue(torch.isfinite(normalized).all())
        self.assertTrue(torch.allclose(normalized, torch.zeros((2, 2))))

        with tempfile.TemporaryDirectory() as tmpdir:
            with self.assertRaises(ValueError):
                write_global_stats(Path(tmpdir) / "bad.json", {"mean": [1.0], "std": [float("nan")]})

    def test_preprocess_deduplicates_overlapping_z_slices_in_global_stats(self) -> None:
        import tempfile
        from pathlib import Path
        import tifffile
        from omegaconf import OmegaConf
        from fastfib.commands.preprocess import Preprocess
        from fastfib.data.prepared import global_stats_name, read_global_stats

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            d0 = root / "d0"
            d1 = root / "d1"
            d0.mkdir()
            d1.mkdir()
            # 12 slices: first 4 are 10, middle 4 (overlapped by chunks) are 200, last 4 are 10.
            # Without Z deduplication, the overlapped slices get counted twice, biasing mean upward.
            values = [10] * 4 + [200] * 4 + [10] * 4
            for z, val in enumerate(values):
                plane = np.full((8, 8), val, dtype=np.uint8)
                tifffile.imwrite(d0 / f"s_{z:03d}.tif", plane)
                tifffile.imwrite(d1 / f"s_{z:03d}.tif", plane)

            out_dir = root / "prepared"
            cfg = OmegaConf.create(
                {
                    "model_ndim": 3,
                    "non_interactive": True,
                    "data": {
                        "dataset_dir": str(out_dir),
                        "train_load_dir_list": [[str(d0), str(d1)]],
                        "validation_load_dir_list": [],
                        "test_load_dir_list": [],
                        "patch_shape": [8, 8, 8],
                        "patch_overlap": [4, 0, 0],
                        "patch_extra_pad": [2, 0, 0],
                        "samples_per_shard": 64,
                        "num_shard_writers": 2,
                        "max_workers": 2,
                    },
                }
            )
            Preprocess(cfg)
            stats = read_global_stats(out_dir / "train" / "metadata" / global_stats_name("000"))
            expected_mean = float(np.mean(values))
            expected_std = float(np.std(values))
            self.assertAlmostEqual(stats["mean"][0], expected_mean, places=6)
            self.assertAlmostEqual(stats["std"][0], expected_std, places=6)


if __name__ == "__main__":
    unittest.main()
