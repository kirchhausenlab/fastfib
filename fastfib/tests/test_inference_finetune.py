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


if __name__ == "__main__":
    unittest.main()
