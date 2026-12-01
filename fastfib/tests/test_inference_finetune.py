from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch
from omegaconf import OmegaConf

from fastfib.commands.inference import Inference


class InferenceFinetuneTests(unittest.TestCase):
    def test_finetune_inference_uses_selected_model_section_for_dataloader(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            metadata_dir = root / "dataset" / "metadata"
            metadata_dir.mkdir(parents=True)
            (metadata_dir / "sample_count_000.json").write_text('{"samples": 5}')
            inference_dir = root / "inference"
            inference_dir.mkdir()

            cfg = OmegaConf.create(
                {
                    "inference": {
                        "dataset_dir": str(root / "dataset"),
                        "experiment_index": 0,
                        "inference_dir": str(inference_dir),
                        "detector_order": [1, 0],
                        "compress": False,
                        "batch_size": 2,
                    },
                    "finetune": {
                        "base": {"mixed_precision": False},
                        "deblur": {"mixed_precision": True},
                    },
                }
            )
            task = Inference.__new__(Inference)
            task.cfg = cfg
            task.world_size = 1
            task.rank = 0
            task.device = torch.device("cpu")
            task.model_section = cfg.finetune.deblur
            task.output_dtype = "float16"

            with (
                mock.patch(
                    "fastfib.commands.inference.read_volume_metadata",
                    return_value={"shape": (2, 2, 2), "patch_shape": [1, 1, 1]},
                ) as read_metadata,
                mock.patch("fastfib.commands.inference.get_dataloader") as get_dataloader,
                mock.patch("fastfib.commands.inference.create_memmap"),
                mock.patch("fastfib.commands.inference.sync_nodes"),
                mock.patch.object(Inference, "open_output_memmaps"),
            ):
                task.init_dataloader()

            self.assertEqual(
                Path(read_metadata.call_args.args[0]),
                metadata_dir / "metadata_000_1.json",
            )
            get_dataloader.assert_called_once_with(
                cfg,
                split="test",
                train_section=cfg.finetune.deblur,
            )
            self.assertEqual(task.batches, 3)

    def test_inference_needs_the_recorded_sample_count(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            task = Inference.__new__(Inference)
            task.cfg = OmegaConf.create({"inference": {"dataset_dir": tmpdir, "experiment_index": 0, "batch_size": 2}})
            task.world_size = 1
            with self.assertRaisesRegex(FileNotFoundError, "sample_count_000.json is missing"):
                task.expected_batches()

    def test_inference_detects_nan_after_finite_first_batch_and_cleans_up_resources(self) -> None:
        import numpy as np
        from fastfib.data.utils import get_volume_pad
        from types import SimpleNamespace

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            inf_dir = root / "inference"
            inf_dir.mkdir()
            shape = (4, 4, 4)
            args = SimpleNamespace(patch_shape=[1, 4, 4], patch_overlap=[0, 0, 0], patch_extra_pad=[0, 0, 0])
            metadata = get_volume_pad(args, {"shape": shape})

            task = Inference.__new__(Inference)
            task.cfg = OmegaConf.create(
                {
                    "inference": {
                        "inference_dir": str(inf_dir),
                        "batch_size": 1,
                        "print_freq": 100,
                        "quantiles": [0.01, 0.98],
                    }
                }
            )
            task.model_ndim = 2
            task.inference_uses_base = True
            task.inference_sigma = torch.zeros(2, dtype=torch.float32)
            task.model_section = SimpleNamespace(mixed_precision=False)
            task.input_memory_format = None
            task.compute_dtype = torch.float32
            task.output_dtype = np.float32
            task.world_size = 1
            task.rank = 0
            task.device = torch.device("cpu")
            task.metadata = metadata
            task.patch_shape = torch.tensor(metadata["patch_shape"])
            task.overlap = torch.tensor([0, 0, 0])
            task.extra_pad = [0, 0, 0]
            task.batches = 2
            task.temp_file = inf_dir / "temp.dat"
            task.temp_mask = inf_dir / "temp_mask.dat"
            task.lock_fd = None
            task.lock_file = None
            np.memmap(task.temp_file, dtype=np.float32, mode="w+", shape=shape).flush()
            np.memmap(task.temp_mask, dtype="bool", mode="w+", shape=shape).flush()
            task.open_output_memmaps(mode="r+")
            task.log = lambda *_args, **_kwargs: None
            task.maybe_load_megacache = lambda _x: None
            task.save_megacache = lambda: None

            # Batch 0 returns finite predictions; batch 1 returns NaN.
            class _BatchModel(torch.nn.Module):
                def __init__(self) -> None:
                    super().__init__()
                    self.calls = 0

                def forward(self, x, input_stats=None):
                    _ = input_stats
                    self.calls += 1
                    if self.calls == 1:
                        return torch.linspace(0.0, 1.0, x.numel(), dtype=x.dtype).reshape_as(x)
                    return torch.full_like(x, float("nan"))

            task.base_model = _BatchModel()
            task.deblur_model = None

            def sample_meta(z: int) -> dict:
                return {
                    "z_coords": np.array([z], dtype=np.int64),
                    "y_coords": np.arange(4, dtype=np.int64),
                    "x_coords": np.arange(4, dtype=np.int64),
                }

            def batch(z: int) -> dict:
                return {
                    "collated_input": torch.ones((1, 1, 4, 4), dtype=torch.float32),
                    "collated_input_stats": torch.zeros((1, 2), dtype=torch.float32),
                    "collated_mask": torch.ones((1, 1, 4, 4), dtype=torch.bool),
                    "collated_metadata": [sample_meta(z)],
                }

            task.inference_loader = [batch(0), batch(1)]

            with mock.patch("fastfib.commands.inference.cleanup") as mock_cleanup:
                with self.assertRaisesRegex(RuntimeError, "NaN intensities"):
                    task.run_inference()
                mock_cleanup.assert_called_once_with(1)

            # Resources cleaned up despite error (M7).
            self.assertIsNone(task.lock_fd)
            self.assertIsNone(task.output_array)
            self.assertIsNone(task.output_mask)
            self.assertFalse(task.lock_file.exists())


if __name__ == "__main__":
    unittest.main()
