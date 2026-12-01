from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi import HTTPException
from omegaconf import OmegaConf

from fastfib_server import jobs_api
from fastfib_server.fs_roots import FsRoots


class PretrainJobTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name).resolve()
        for name in ("save", "a_in", "a_esb", "v_in", "v_esb"):
            (self.root / name).mkdir()
        self.launched: list = []

    def tearDown(self) -> None:
        with jobs_api._jobs_lock:
            jobs_api._jobs.clear()
        self.tmp.cleanup()

    def payload(self, **changes) -> dict:
        return {
            "save_dir": str(self.root / "save"),
            "model_name": "my_model",
            "training_sets": [{"primary_dir": str(self.root / "a_in"), "secondary_dir": str(self.root / "a_esb")}],
            "dimension": "3d",
            "sigma_max": [6, 6, 6],
            "gpu_indices": [0],
            **changes,
        }

    def start(self, inspection: dict | None = None, **changes):
        with (
            patch("fastfib_server.fs_roots.configured_fs_roots", return_value=FsRoots(roots=[self.root], invalid=[])),
            patch("fastfib_server.jobs_api._require_available_gpus"),
            patch(
                "fastfib_server.jobs_api.validate_datasets", return_value={"valid": True, "reasons": [], "datasets": []}
            ),
            patch("fastfib_server.jobs_api._inspect_denoise_checkpoint", return_value=inspection or {}),
            patch(
                "fastfib_server.jobs_api.launch_or_queue_job",
                side_effect=lambda job, **_: self.launched.append(job),
            ),
        ):
            try:
                return jobs_api.start_pretrain_job(
                    jobs_api.StartPretrainJobRequest(**self.payload(**changes)), x_fastfib_clientid="client-1234"
                )
            except HTTPException as exc:
                return exc

    def test_defaults_are_the_packaged_recipe_of_the_dimension(self) -> None:
        response = self.start(
            validation_sets=[{"primary_dir": str(self.root / "v_in"), "secondary_dir": str(self.root / "v_esb")}]
        )
        self.assertEqual(response.status_code, 200)
        job = self.launched[-1]
        self.assertEqual(job.run_dir, str(self.root / "save" / "my_model"))
        self.assertEqual((job.settings["base_steps"], job.settings["deblur_steps"]), (100000, 100000))
        self.assertEqual(job.settings["learning_rate"], 1e-4)
        self.assertEqual((job.settings["base_batch_size"], job.settings["deblur_batch_size"]), (8, 4))
        self.assertEqual(job.settings["kernel_size"], 3)
        self.assertEqual((job.settings["lambda_anchor"], job.settings["lambda_zero_consistency"]), (0.0, 0.5))
        self.assertEqual(job.sigma_max, [6.0, 6.0, 6.0])
        # Per axis, so an anisotropic model can be trained.
        self.start(sigma_max=[2, 6, 6])
        self.assertEqual(self.launched[-1].sigma_max, [2.0, 6.0, 6.0])
        job = self.launched[0]
        self.assertEqual(job.final_checkpoint_path, str(self.root / "save" / "my_model" / "train_deblur" / "last.pt"))
        self.assertEqual(len(job.validation_sets), 1)

        self.start(dimension="2d", sigma_max=[2, 2])
        job = self.launched[-1]
        self.assertEqual((job.settings["base_steps"], job.settings["deblur_steps"]), (20000, 20000))
        self.assertEqual(job.settings["patch_shape"], [1, 256, 256])
        self.assertEqual((job.settings["base_batch_size"], job.settings["kernel_size"]), (128, 5))
        self.assertEqual(job.sigma_max, [2.0, 2.0])

    def test_defaults_endpoint_gives_the_recipe(self) -> None:
        three = jobs_api.pretrain_defaults("3d")
        two = jobs_api.pretrain_defaults("2d")
        self.assertEqual((three["base_steps"], three["deblur_batch_size"], three["kernel_size"]), (100000, 4, 3))
        self.assertEqual((two["base_steps"], two["patch_shape"], two["kernel_size"]), (20000, [1, 256, 256], 5))

    def test_requests_that_cannot_run_are_refused(self) -> None:
        base_file = self.root / "base.pt"
        base_file.write_bytes(b"x")
        cases = [
            ({"base": False, "deblur": False}, None, "Choose Base, Deblur or both"),
            ({"sigma_max": None}, None, "Set sigma_max"),
            ({"deblur": False}, None, "sigma_max applies only to deblur"),
            ({"base": False}, None, "Choose the base model"),
            (
                {"base": False, "base_checkpoint": str(base_file)},
                {"kind": "deblur", "dimension": "3d", "sigma_max": [6, 6, 6]},
                "is a deblur model; choose a base model",
            ),
            (
                {"base": False, "base_checkpoint": str(base_file)},
                {"kind": "base", "dimension": "2d", "sigma_max": None},
                "is a 2D model, but this is a 3D training",
            ),
            ({"base_checkpoint": str(base_file)}, None, "only when Deblur is trained without Base"),
            ({"dimension": "2d", "patch_shape": [8, 256, 256]}, None, "single planes"),
            # The network halves its input `depth` times: sizes that do not divide are refused before
            # any data are prepared.
            ({"patch_shape": [100, 256, 250]}, None, "must be a multiple of 8; these are not: Z 100, X 250"),
            ({"dimension": "2d", "sigma_max": [2, 2], "patch_shape": [1, 250, 256]}, None, "these are not: Y 250"),
            ({"depth": 6, "patch_shape": [64, 256, 256]}, None, "Use a smaller depth"),
            (
                {"base": False, "base_checkpoint": str(base_file), "patch_shape": [48, 256, 256]},
                {"kind": "base", "dimension": "3d", "sigma_max": None, "network": {"depth": 5}},
                "With network depth 5, each patch size must be a multiple of 32; these are not: Z 48",
            ),
            ({"deblur_steps": 4000}, None, "sigma ramp must be shorter"),
            ({"model_name": "../x"}, None, "Invalid model folder name"),
            ({"sigma_max": [6, 6]}, None, "needs 3 values (Z, Y, X)"),
            ({"sigma_max": [0, 0, 0]}, None, "above 0 on at least one axis"),
        ]
        for changes, inspection, message in cases:
            with self.subTest(changes=changes):
                refused = self.start(inspection=inspection, **changes)
                self.assertIsInstance(refused, HTTPException)
                self.assertIn(message, refused.detail)

    def test_deblur_on_an_existing_base_model(self) -> None:
        base_file = self.root / "base.pt"
        base_file.write_bytes(b"x")
        self.start(
            inspection={"kind": "base", "dimension": "3d", "sigma_max": None, "network": {"depth": 3}},
            base=False,
            base_checkpoint=str(base_file),
        )
        job = self.launched[-1]
        self.assertEqual(job.base_checkpoint, str(base_file))
        jobs_api._build_pretrain_config(job)
        cfg = OmegaConf.load(job.config_path)
        self.assertEqual(cfg.train_deblur.base_ckpt, str(base_file))

    def test_an_existing_folder_needs_consent_and_must_be_a_pretrain_run(self) -> None:
        folder = self.root / "save" / "my_model"
        folder.mkdir()
        # Empty folder is replaceable: asks 409 without overwrite, succeeds with overwrite.
        self.assertEqual(self.start().status_code, 409)
        self.assertEqual(self.start(overwrite=True).status_code, 200)
        # Non-empty foreign folder is refused before any 409 overwrite prompt.
        (folder / "notes.txt").write_text("unrelated")
        refused_no_overwrite = self.start()
        self.assertEqual(refused_no_overwrite.status_code, 400)
        self.assertIn("not a Pretrain run folder", refused_no_overwrite.detail)
        refused_overwrite = self.start(overwrite=True)
        self.assertEqual(refused_overwrite.status_code, 400)
        self.assertIn("not a Pretrain run folder", refused_overwrite.detail)
        # Once it carries pretrain_config.yaml, it asks 409 then succeeds on overwrite.
        (folder / "pretrain_config.yaml").write_text("x: 1\n")
        self.assertEqual(self.start().status_code, 409)
        self.assertEqual(self.start(overwrite=True).status_code, 200)

    def test_config_carries_the_job(self) -> None:
        self.start(
            validation_sets=[{"primary_dir": str(self.root / "v_in"), "secondary_dir": str(self.root / "v_esb")}],
            base_steps=5000,
            deblur_steps=6000,
            learning_rate=2e-4,
            save_interval=500,
            kernel_size=5,
        )
        job = self.launched[-1]
        jobs_api._build_pretrain_config(job)
        cfg = OmegaConf.load(job.config_path)
        run = Path(job.run_dir)
        self.assertEqual(cfg.exp_dir, str(run))
        self.assertTrue(cfg.non_interactive)
        self.assertEqual(cfg.data.train_load_dir_list, [[str(self.root / "a_in"), str(self.root / "a_esb")]])
        self.assertEqual(cfg.data.validation_load_dir_list, [[str(self.root / "v_in"), str(self.root / "v_esb")]])
        self.assertTrue(cfg.train.enable_validation)
        self.assertEqual((cfg.train.optim.total_steps, cfg.train_deblur.optim.total_steps), (5000, 6000))
        self.assertEqual((cfg.train.optim.base_lr, cfg.train_deblur.optim.base_lr), (2e-4, 2e-4))
        self.assertEqual((cfg.train.save_freq, cfg.train.val_freq), (500, 500))
        self.assertEqual(cfg.model.kernel_size, 5)
        self.assertEqual(cfg.train_deblur.base_ckpt, str(run / "train" / "last.pt"))
        self.assertEqual(list(cfg.train_deblur.sigma_max), [6.0, 6.0, 6.0])
        self.assertEqual((cfg.train.load_ckpt, cfg.train_deblur.load_ckpt), ("", ""))
        # Without validation sets, validation is off.
        job.validation_sets = []
        job.resume = True
        jobs_api._build_pretrain_config(job)
        cfg = OmegaConf.load(job.config_path)
        self.assertFalse(cfg.train.enable_validation)
        # Resumed: only the step that started and did not finish continues from its last save.
        self.assertEqual((cfg.train.load_ckpt, cfg.train_deblur.load_ckpt), ("", ""))
        (run / "pretrain_progress.json").write_text(json.dumps({"preprocess": "done", "base": "started"}))
        (run / "train").mkdir()
        (run / "train" / "last.pt").write_bytes(b"saved")
        jobs_api._build_pretrain_config(job)
        cfg = OmegaConf.load(job.config_path)
        self.assertEqual((cfg.train.load_ckpt, cfg.train_deblur.load_ckpt), (str(run / "train" / "last.pt"), ""))

    def run_job(self, job, fail_at: str | None = None, saves: tuple[str, ...] = ()) -> list[str]:
        """Run the job with fake stages; the steps in ``saves`` write their last.pt, also when they fail."""
        ran: list[str] = []
        folders = {"train.py": "train", "train_deblur.py": "train_deblur"}

        def stage(_job, label, script, **_):
            if script in saves:
                (Path(job.run_dir) / folders[script]).mkdir(exist_ok=True)
                (Path(job.run_dir) / folders[script] / "last.pt").write_bytes(script.encode())
            if script == fail_at:
                raise RuntimeError(f"{label} failed")
            ran.append(script)

        with patch("fastfib_server.jobs_api._run_fastfib_script", side_effect=stage):
            jobs_api._run_pretrain_job(job)
        return ran

    def resume(self, job):
        with jobs_api._jobs_lock:
            jobs_api._jobs[job.job_id] = job
        with patch("fastfib_server.jobs_api.launch_or_queue_job") as launch:
            try:
                jobs_api.resume_pretrain_job(
                    jobs_api.ResumePretrainJobRequest(job_id=job.job_id), x_fastfib_clientid="client-1234"
                )
            except HTTPException as exc:
                launch.assert_not_called()
                return exc
        launch.assert_called_once()
        return None

    def test_runs_its_stages_and_resumes_after_the_last_finished_one(self) -> None:
        self.start()
        job = self.launched[-1]
        run = Path(job.run_dir)
        ran = self.run_job(job, fail_at="train_deblur.py", saves=("train.py", "train_deblur.py"))
        self.assertEqual(ran, ["preprocess.py", "train.py"])
        self.assertEqual(job.status, "failed")
        progress = json.loads((run / "pretrain_progress.json").read_text())
        self.assertEqual(progress, {"preprocess": "done", "base": "done", "deblur": "started"})

        self.assertIsNone(self.resume(job))
        self.assertTrue(job.resume)
        self.assertIsNone(job.error)
        # The resumed run keeps the folder and its checkpoints and runs only what is left, from its save.
        self.assertEqual(self.run_job(job), ["train_deblur.py"])
        self.assertEqual(job.status, "completed")
        self.assertEqual((run / "train" / "last.pt").read_bytes(), b"train.py")
        cfg = OmegaConf.load(job.config_path)
        self.assertEqual((cfg.train.load_ckpt, cfg.train_deblur.load_ckpt), ("", str(run / "train_deblur" / "last.pt")))

    def test_a_step_stopped_before_its_first_save_cannot_be_resumed(self) -> None:
        self.start()
        job = self.launched[-1]
        self.run_job(job, fail_at="train.py")
        refused = self.resume(job)
        self.assertEqual(refused.status_code, 400)
        self.assertIn("Base training stopped before its first save", refused.detail)
        self.assertFalse(job.resume)
        self.assertEqual(job.status, "failed")

    def test_the_deblur_step_needs_the_finished_base_model(self) -> None:
        self.start()
        job = self.launched[-1]
        self.run_job(job, fail_at="train_deblur.py", saves=("train_deblur.py",))
        refused = self.resume(job)
        self.assertEqual(refused.status_code, 400)
        self.assertIn("trained base model", refused.detail)

    def test_a_job_that_failed_before_training_resumes_without_a_checkpoint(self) -> None:
        self.start()
        job = self.launched[-1]
        self.run_job(job, fail_at="preprocess.py")
        self.assertIsNone(self.resume(job))
        self.assertEqual(self.run_job(job, saves=("train.py",)), ["preprocess.py", "train.py", "train_deblur.py"])
        cfg = OmegaConf.load(job.config_path)
        self.assertEqual((cfg.train.load_ckpt, cfg.train_deblur.load_ckpt), ("", ""))

    def test_only_a_stopped_or_failed_job_resumes_and_only_for_its_owner(self) -> None:
        self.start()
        job = self.launched[-1]
        with jobs_api._jobs_lock:
            jobs_api._jobs[job.job_id] = job
        with self.assertRaises(HTTPException) as running:
            jobs_api.resume_pretrain_job(
                jobs_api.ResumePretrainJobRequest(job_id=job.job_id), x_fastfib_clientid="client-1234"
            )
        self.assertEqual(running.exception.status_code, 409)
        job.status = "halted"
        with self.assertRaises(HTTPException) as other:
            jobs_api.resume_pretrain_job(
                jobs_api.ResumePretrainJobRequest(job_id=job.job_id), x_fastfib_clientid="client-9999"
            )
        self.assertEqual(other.exception.status_code, 404)

    def test_a_job_resumes_once_however_many_requests_arrive(self) -> None:
        self.start()
        job = self.launched[-1]
        with jobs_api._jobs_lock:
            jobs_api._jobs[job.job_id] = job
        job.status = "failed"
        request = jobs_api.ResumePretrainJobRequest(job_id=job.job_id)
        launches: list = []

        # The second request arrives while the first is still being launched.
        def launch(resumed, **_):
            launches.append(resumed)
            with self.assertRaises(HTTPException) as second:
                jobs_api.resume_pretrain_job(request, x_fastfib_clientid="client-1234")
            self.assertEqual(second.exception.status_code, 409)

        with (
            patch("fastfib_server.jobs_api._resume_checkpoints", return_value={}),
            patch("fastfib_server.jobs_api.launch_or_queue_job", side_effect=launch),
        ):
            jobs_api.resume_pretrain_job(request, x_fastfib_clientid="client-1234")
        self.assertEqual(launches, [job])

    def test_listing_shows_the_pretrain_job(self) -> None:
        self.start()
        job = self.launched[-1]
        with jobs_api._jobs_lock:
            jobs_api._jobs[job.job_id] = job
        listed = jobs_api.list_jobs(x_fastfib_clientid="client-1234")
        entry = next(item for item in listed["jobs"] if item["jobId"] == job.job_id)
        self.assertEqual(entry["type"], "pretrain")
        self.assertEqual(entry["modelName"], "my_model")
        self.assertEqual((entry["base"], entry["deblur"]), (True, True))
        self.assertEqual(entry["settings"]["base_steps"], 100000)


if __name__ == "__main__":
    unittest.main()
