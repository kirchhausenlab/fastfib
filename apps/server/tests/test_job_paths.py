"""Every job start refuses paths outside the filesystem roots, and outputs that are or hold an input."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import tifffile
from fastapi import HTTPException

from fastfib_server import jobs_api
from fastfib_server.fs_roots import FsRoots
from fastfib_server.neuroglancer.api import ConversionRequestModel, start_conversion_endpoint

CLIENT = "client-1234"
VALID = {"valid": True, "reasons": [], "datasets": []}


class JobPathTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.outside_tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name).resolve()
        self.outside = Path(self.outside_tmp.name).resolve()
        for name in ("save", "a", "b"):
            (self.root / name).mkdir()
        for name in ("a", "b"):
            tifffile.imwrite(self.root / name / "000.tif", np.zeros((4, 4), dtype=np.uint8))
            (self.outside / name).mkdir()
        self.base_ckpt = self.root / "base.pt"
        self.deblur_ckpt = self.root / "deblur.pt"
        self.base_ckpt.write_bytes(b"base")
        self.deblur_ckpt.write_bytes(b"deblur")
        self.launched: list = []

    def tearDown(self) -> None:
        with jobs_api._jobs_lock:
            jobs_api._jobs.clear()
        self.tmp.cleanup()
        self.outside_tmp.cleanup()

    def call(self, start, *args, **kwargs):
        """Run a start endpoint with the roots set to the test folder and nothing really launched."""

        def inspect(path: Path) -> dict:
            deblur = "deblur" in Path(path).name
            return {
                "kind": "deblur" if deblur else "base",
                "dimension": "3d",
                "sigma_max": [2.0] * 3 if deblur else None,
            }

        with (
            patch("fastfib_server.fs_roots.configured_fs_roots", return_value=FsRoots(roots=[self.root], invalid=[])),
            patch("fastfib_server.jobs_api.validate_datasets", return_value=VALID),
            patch("fastfib_server.jobs_api._require_available_gpus"),
            patch("fastfib_server.alignment_settings.check_settings", side_effect=lambda values, _reject: dict(values)),
            patch(
                "fastfib_server.jobs_api._bundled_checkpoint_path",
                side_effect=lambda _m, variant: self.base_ckpt if variant == "base" else self.deblur_ckpt,
            ),
            patch("fastfib_server.jobs_api._inspect_denoise_checkpoint", side_effect=inspect),
            patch(
                "fastfib_server.jobs_api.launch_or_queue_job", side_effect=lambda job, **_: self.launched.append(job)
            ),
        ):
            try:
                return start(*args, x_fastfib_clientid=CLIENT, **kwargs)
            except HTTPException as exc:
                return exc

    # Each start, given its folders: save folder, the two inputs.
    def roi(self, save: Path, a: Path, _b: Path, save_to: str = "out", **changes):
        payload = {
            "save_dir": str(save),
            "datasets": [{"source_dir": str(a), "save_to": save_to}],
            "x0": 0,
            "x1": 4,
            "y0": 0,
            "y1": 4,
            "z0": 0,
            "z1": 1,
            **changes,
        }
        return self.call(jobs_api.start_roi_save_job, jobs_api.StartRoiSaveJobRequest(**payload))

    def align(self, save: Path, a: Path, b: Path, output: str = "out", **changes):
        payload = {
            "save_dir": str(save),
            "pairs": [{"primary_dir": str(a), "secondary_dir": str(b), "primary_output_name": output}],
            **changes,
        }
        return self.call(jobs_api.start_align_job, jobs_api.StartAlignJobRequest(**payload))

    def denoise(self, save: Path, a: Path, b: Path, output: str = "out", **changes):
        payload = {
            "save_dir": str(save),
            "pairs": [{"primary_dir": str(a), "secondary_dir": str(b), "output_name": output}],
            "bundled_model": "3d-5nm-se-bse",
            "gpu_indices": [0],
            "inference_quantiles": [0.01, 0.98],
            **changes,
        }
        return self.call(jobs_api.start_denoise_job, jobs_api.StartDenoiseJobRequest(**payload))

    def pretrain(self, save: Path, a: Path, b: Path, output: str = "model", **changes):
        payload = {
            "save_dir": str(save),
            "model_name": output,
            "training_sets": [{"primary_dir": str(a), "secondary_dir": str(b)}],
            "dimension": "3d",
            "sigma_max": [2, 2, 2],
            "gpu_indices": [0],
            **changes,
        }
        return self.call(jobs_api.start_pretrain_job, jobs_api.StartPretrainJobRequest(**payload))

    def neuroglancer(self, save: Path, a: Path, _b: Path, output: str = "dataset", **changes):
        payload = ConversionRequestModel(
            dataset_name="Dataset",
            output_slug=output,
            voxel_size_nm_xyz={"x": 1, "y": 1, "z": 1},
            layers=[{"name": "raw", "kind": "image", "source_dir": str(a)}],
            library_root=str(save),
            **changes,
        )
        return self.call(start_conversion_endpoint, payload)

    def starts(self):
        return {
            "roi-save": self.roi,
            "align": self.align,
            "denoise": self.denoise,
            "pretrain": self.pretrain,
            "neuroglancer": self.neuroglancer,
        }

    def test_every_start_runs_with_folders_inside_the_roots(self) -> None:
        for name, start in self.starts().items():
            with self.subTest(job=name):
                response = start(self.root / "save", self.root / "a", self.root / "b")
                self.assertNotIsInstance(response, HTTPException, getattr(response, "detail", None))
                self.assertEqual(response.status_code, 200)
        self.assertEqual(len(self.launched), 5)

    def test_every_start_refuses_folders_outside_the_roots(self) -> None:
        inside = (self.root / "save", self.root / "a", self.root / "b")
        for name, start in self.starts().items():
            # Preprocess and Neuroglancer take one input here.
            for position in range(2 if name in ("roi-save", "neuroglancer") else 3):
                folders = list(inside)
                folders[position] = self.outside / ("a" if position != 2 else "b")
                with self.subTest(job=name, folder=position):
                    response = start(*folders)
                    if name == "neuroglancer" and position == 1:
                        # Neuroglancer reports its source checks as validation reasons.
                        self.assertEqual(response.status_code, 400)
                        self.assertIn("outside configured filesystem roots", response.detail)
                        continue
                    self.assertIsInstance(response, HTTPException)
                    self.assertEqual(response.status_code, 403, response.detail)
        self.assertEqual(self.launched, [])

    def test_outputs_must_not_be_or_hold_an_input(self) -> None:
        # An output named like the input in the input's own parent is the input itself; an output in
        # a save folder inside the input lies inside it.
        for name, start in self.starts().items():
            for save, output in ((self.root, "a"), (self.root / "a", "out")):
                with self.subTest(job=name, save=save, output=output):
                    if name == "roi-save":
                        response = start(save, self.root / "a", self.root / "b", save_to=output, overwrite=True)
                    else:
                        response = start(save, self.root / "a", self.root / "b", output, overwrite=True)
                    self.assertIsInstance(response, HTTPException)
                    self.assertEqual(response.status_code, 400)
                    self.assertIn("must not contain or lie inside an input folder", response.detail)
        self.assertEqual(self.launched, [])
        self.assertTrue((self.root / "a" / "000.tif").is_file())

    def test_a_link_under_the_save_folder_cannot_send_outputs_elsewhere(self) -> None:
        save = self.root / "save"
        (save / "escape").symlink_to(self.outside, target_is_directory=True)
        cases = {
            "roi-save": lambda: self.roi(save, self.root / "a", self.root / "b", save_to="escape", overwrite=True),
            "align output": lambda: self.align(save, self.root / "a", self.root / "b", "escape", overwrite=True),
            "denoise output": lambda: self.denoise(save, self.root / "a", self.root / "b", "escape", overwrite=True),
            "pretrain": lambda: self.pretrain(save, self.root / "a", self.root / "b", "escape", overwrite=True),
        }
        for name, start in cases.items():
            with self.subTest(job=name):
                response = start()
                self.assertIsInstance(response, HTTPException)
                self.assertEqual(response.status_code, 400, response.detail)
                self.assertIn("nvalid", response.detail)
        self.assertEqual(self.launched, [])
        self.assertEqual(sorted(p.name for p in self.outside.iterdir()), ["a", "b"])

    def test_a_linked_records_folder_cannot_send_records_elsewhere(self) -> None:
        save = self.root / "save"
        (save / "fastfib").symlink_to(self.outside, target_is_directory=True)
        for name in ("roi-save", "align", "denoise"):
            with self.subTest(job=name):
                response = self.starts()[name](save, self.root / "a", self.root / "b")
                self.assertIsInstance(response, HTTPException)
                self.assertEqual(response.status_code, 400, response.detail)
                self.assertIn("symbolic link", response.detail)
        self.assertEqual(self.launched, [])


if __name__ == "__main__":
    unittest.main()
