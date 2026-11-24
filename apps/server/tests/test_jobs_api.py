from __future__ import annotations

import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi import HTTPException
from omegaconf import OmegaConf
from pydantic import ValidationError

from fastfib.outputs import claim_output, marked_kind
from fastfib_server import fastfib_env, jobs_api
from fastfib_server.roi_save import RoiSaveResult
from fastfib_server.fs_roots import FsRoots


def _base_payload(save_dir: Path, dataset_dir: Path) -> dict:
    return {
        "save_dir": str(save_dir),
        "datasets": [{"source_dir": str(dataset_dir), "save_to": "outA"}],
        "x0": 0,
        "x1": 4,
        "y0": 0,
        "y1": 4,
        "z0": 0,
        "z1": 1,
        "mask_cval": 0,
        "added_padding": 0,
        "output_bits": 8,
        "invert_lut": True,
        "copy_metadata_risky": False,
        "overwrite": False,
        "round_down_shapes": False,
    }


def _denoise_payload(
    save_dir: Path,
    primary_dir: Path,
    secondary_dir: Path,
    *,
    second_pair: tuple[Path, Path] | None = None,
    dimension: str = "3d",
    model_source: str = "bundled",
    checkpoint_path: Path | None = None,
    finetune: bool = True,
    deblur: bool = True,
) -> dict:
    pairs = [
        {
            "primary_dir": str(primary_dir),
            "secondary_dir": str(secondary_dir),
            "output_name": f"primary_denoised_{dimension}",
        }
    ]
    if second_pair is not None:
        pairs.append(
            {
                "primary_dir": str(second_pair[0]),
                "secondary_dir": str(second_pair[1]),
                "output_name": f"primary_2_denoised_{dimension}",
            }
        )
    return {
        "save_dir": str(save_dir),
        "pairs": pairs,
        "model_source": model_source,
        "bundled_model": f"{dimension}-5nm-se-bse" if model_source == "bundled" else None,
        "checkpoint_path": str(checkpoint_path) if checkpoint_path is not None else None,
        "finetune": finetune,
        "deblur": deblur,
        "gpu_indices": [0, 1],
        "use_compile": True,
        "base_finetune_batch_size": 8,
        "base_finetune_iterations": 5000,
        "deblur_finetune_batch_size": 4,
        "deblur_finetune_iterations": 5000,
        "inference_batch_size": 8,
        "inference_quantiles": [0.01, 0.98],
        "overwrite": False,
    }


def _records(dimension: str = "3d", sigma_max: float = 2.0):
    """Stands in for checkpoint inspection: a base or deblur record by file name."""
    ndim = int(dimension[0])

    def inspect(path: Path) -> dict:
        deblur = "deblur" in Path(path).name
        return {
            "path": str(path),
            "kind": "deblur" if deblur else "base",
            "dimension": dimension,
            "sigma_max": [sigma_max] * ndim if deblur else None,
        }

    return inspect


def _job(job_id: str, owner: str, status: str, created_at_ms: int) -> jobs_api.RoiSaveJobState:
    return jobs_api.RoiSaveJobState(
        job_id=job_id,
        owner_client_id=owner,
        status=status,
        created_at_ms=created_at_ms,
        finished_at_ms=None if status in {"running", "queued"} else created_at_ms + 10,
        processed=1,
        total=2,
        error=None,
        save_dir="/tmp/save",
        datasets=[{"source_dir": "/tmp/src", "save_to": "out"}],
        roi={"x0": 0, "x1": 1, "y0": 0, "y1": 1, "z0": 0, "z1": 1},
        mask_cval=0.0,
        added_padding=0,
        output_bits=8,
        window_quantiles=(0.0001, 0.9999),
        interpolate_x=1.0,
        interpolate_y=1.0,
        invert_lut=True,
        copy_metadata_risky=False,
        round_down_shapes=False,
        overwrite=False,
        current=None,
    )


def _denoise_job(
    job_id: str,
    owner: str,
    status: str,
    created_at_ms: int,
    output_dir: Path,
    *,
    dimension: str = "3d",
) -> jobs_api.DenoiseJobState:
    save_dir = output_dir.parent
    record_dir = save_dir / "fastfib" / output_dir.name
    work_dir = record_dir / "denoise"
    return jobs_api.DenoiseJobState(
        job_id=job_id,
        owner_client_id=owner,
        status=status,
        created_at_ms=created_at_ms,
        finished_at_ms=None if status == "running" else created_at_ms + 10,
        processed=0,
        total=3,
        error=None,
        current=None,
        save_dir=str(save_dir),
        work_dir=str(work_dir),
        config_path=str(work_dir / "denoise_config.yaml"),
        manifest_path=str(work_dir / "manifest.yaml"),
        pairs=[
            {
                "primary_dir": "/tmp/primary",
                "secondary_dir": "/tmp/secondary",
                "output_name": output_dir.name,
                "output_dir": str(output_dir),
                "record_dir": str(record_dir),
                "run_dir": str(record_dir / "inference"),
                "config_path": str(record_dir / "inference_config.yaml"),
            }
        ],
        dimension=dimension,
        model_name=f"{dimension.upper()} 5 nm SE → BSE",
        model_source="bundled",
        checkpoint_path="",
        checkpoint_metadata={},
        start_base_checkpoint="/tmp/base.pt",
        start_deblur_checkpoint="/tmp/deblur.pt",
        final_checkpoint_path=str(work_dir / "finetune" / "deblur" / "last.pt"),
        finetune=True,
        deblur=True,
        gpu_indices=[0, 1],
        use_compile=True,
        base_finetune_batch_size=8,
        base_finetune_iterations=5000,
        deblur_finetune_batch_size=4,
        deblur_finetune_iterations=5000,
        inference_batch_size=8,
        inference_quantiles=[0.01, 0.98],
        overwrite=False,
    )


def _write_denoise_template(path: Path, *, model_ndim: int = 3, sigma: str | None = None) -> None:
    if sigma is None:
        sigma = "[1, 1]" if model_ndim == 2 else "[1, 1, 1]"
    channels_last = "false" if model_ndim == 2 else "true"
    path.write_text(
        "\n".join(
            [
                'project: "fib_denoising"',
                f"model_ndim: {model_ndim}",
                'exp_dir: ""',
                'dashboard: "wandb"',
                "non_interactive: false",
                "data:",
                '  dataset_dir: ""',
                "  train_load_dir_list: []",
                "  validation_load_dir_list: []",
                "  test_load_dir_list: []",
                "finetune:",
                '  train_dir: ""',
                '  baseline_base_ckpt: ""',
                '  baseline_deblur_ckpt: ""',
                "  base:",
                "    detector_order: [0, 1]",
                "    enabled: true",
                '    dataset_dir: ""',
                '    train_dir: ""',
                '    init_ckpt: ""',
                '    load_ckpt: ""',
                "    batch_size: 8",
                "    compile: true",
                f"    channels_last_3d: {channels_last}",
                '    megacache_dir: ""',
                "    optim:",
                "      total_steps: 5000",
                "      warmup_steps: 250",
                "  deblur:",
                "    detector_order: [0, 1]",
                "    enabled: true",
                '    dataset_dir: ""',
                '    train_dir: ""',
                '    base_ckpt: ""',
                '    init_deblur_ckpt: ""',
                '    load_ckpt: ""',
                "    batch_size: 4",
                "    compile: true",
                f"    channels_last_3d: {channels_last}",
                '    megacache_dir: ""',
                "    optim:",
                "      total_steps: 5000",
                "      warmup_steps: 250",
                "inference:",
                "  detector_order: [0, 1]",
                "  experiment_index: 0",
                '  dataset_dir: ""',
                '  inference_dir: ""',
                '  load_ckpt: ""',
                f"  sigma: {sigma}",
                "  quantiles: [0.0, 1.0]",
                "  batch_size: 8",
                "  compile: true",
                '  megacache_dir: ""',
            ]
        ),
        encoding="utf-8",
    )


_GPU_PATCH = patch(
    "fastfib_server.jobs_api.get_nvidia_gpu_memory",
    return_value={"nvidiaSmiAvailable": True, "gpus": [{"index": index} for index in range(8)]},
)


def setUpModule() -> None:
    _GPU_PATCH.start()


def tearDownModule() -> None:
    _GPU_PATCH.stop()


class JobsApiTests(unittest.TestCase):
    def setUp(self) -> None:
        with jobs_api._jobs_lock:
            jobs_api._jobs.clear()

    def test_require_client_id(self) -> None:
        self.assertEqual(jobs_api.require_client_id("abcdefgh"), "abcdefgh")
        with self.assertRaises(Exception):
            jobs_api.require_client_id("short")

    def test_queued_jobs_are_fifo_per_client_but_independent_between_clients(self) -> None:
        now = int(time.time() * 1000)
        blocker = _job("blocker", "client-a", "running", now)
        with jobs_api._jobs_lock:
            jobs_api._jobs[blocker.job_id] = blocker

        started: list[str] = []

        def fake_start(job: jobs_api.JobBase, _runner: object, _thread_name: str) -> None:
            started.append(job.job_id)

        with patch("fastfib_server.jobs_api._start_job_thread", side_effect=fake_start):
            newer = _job("newer", "client-a", "running", now + 300)
            older = _job("older", "client-a", "running", now + 200)
            other = _job("other", "client-b", "running", now + 100)
            jobs_api.launch_or_queue_job(newer, runner=lambda: None, thread_name="test", queue=True)
            jobs_api.launch_or_queue_job(older, runner=lambda: None, thread_name="test", queue=True)
            jobs_api.launch_or_queue_job(other, runner=lambda: None, thread_name="test", queue=True)

            self.assertEqual(started, ["other"])
            self.assertEqual(newer.status, "queued")
            self.assertEqual(older.status, "queued")
            self.assertEqual(other.status, "running")
            self.assertIsNotNone(other.started_at_ms)

            with blocker.lock:
                blocker.status = "completed"
                blocker.finished_at_ms = now + 400
            jobs_api._maybe_launch_next_queued_job("client-a")

        self.assertEqual(started, ["other", "older"])
        self.assertEqual(older.status, "running")
        self.assertIsNotNone(older.started_at_ms)
        self.assertEqual(newer.status, "queued")

    def test_finishing_job_thread_advances_its_client_queue(self) -> None:
        now = int(time.time() * 1000)
        blocker = _job("blocker", "client-a", "running", now)
        queued = _job("queued", "client-a", "running", now + 1)
        with jobs_api._jobs_lock:
            jobs_api._jobs[blocker.job_id] = blocker

        started: list[str] = []

        def finish_blocker() -> None:
            with blocker.lock:
                blocker.status = "completed"
                blocker.finished_at_ms = now + 2

        with patch(
            "fastfib_server.jobs_api._start_job_thread",
            side_effect=lambda job, _runner, _thread_name: started.append(job.job_id),
        ):
            jobs_api.launch_or_queue_job(queued, runner=lambda: None, thread_name="test", queue=True)
            self.assertEqual(started, [])
            jobs_api._run_job_thread(blocker, finish_blocker)

        self.assertEqual(started, ["queued"])
        self.assertEqual(queued.status, "running")

    def test_direct_run_bypasses_existing_queue(self) -> None:
        now = int(time.time() * 1000)
        blocker = _job("blocker", "client-a", "running", now)
        queued = _job("queued", "client-a", "running", now + 1)
        direct = _job("direct", "client-a", "running", now + 2)
        with jobs_api._jobs_lock:
            jobs_api._jobs[blocker.job_id] = blocker

        started: list[str] = []
        with patch(
            "fastfib_server.jobs_api._start_job_thread",
            side_effect=lambda job, _runner, _thread_name: started.append(job.job_id),
        ):
            jobs_api.launch_or_queue_job(queued, runner=lambda: None, thread_name="test", queue=True)
            jobs_api.launch_or_queue_job(direct, runner=lambda: None, thread_name="test", queue=False)

        self.assertEqual(started, ["direct"])
        self.assertEqual(direct.status, "running")
        self.assertEqual(queued.status, "queued")

    def test_start_roi_save_requires_client_header(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            save_dir = Path(tmp) / "save"
            dataset = Path(tmp) / "dataset"
            save_dir.mkdir()
            dataset.mkdir()
            payload = _base_payload(save_dir, dataset)

            with self.assertRaises(HTTPException) as cm:
                jobs_api.start_roi_save_job(
                    jobs_api.StartRoiSaveJobRequest(**payload),
                    x_fastfib_clientid=None,
                )

        self.assertEqual(cm.exception.status_code, 400)

    def test_start_roi_save_rejects_conflicting_output(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            save_dir = root / "save"
            dataset = root / "dataset"
            save_dir.mkdir()
            dataset.mkdir()
            (save_dir / "outA").mkdir()

            payload = _base_payload(save_dir, dataset)
            cfg = FsRoots(roots=[root], invalid=[])
            with patch("fastfib_server.fs_roots.configured_fs_roots", return_value=cfg):
                resp = jobs_api.start_roi_save_job(
                    jobs_api.StartRoiSaveJobRequest(**payload),
                    x_fastfib_clientid="client-1234",
                )

        self.assertEqual(resp.status_code, 409)
        body = json.loads(resp.body)
        self.assertEqual(body["detail"], "One or more output folders already exist.")
        self.assertEqual(len(body["conflicts"]), 1)

    def test_start_roi_save_never_offers_to_overwrite_a_folder_it_did_not_write(self) -> None:
        from fastfib.outputs import mark_output

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            save_dir = root / "save"
            dataset = root / "dataset"
            save_dir.mkdir()
            dataset.mkdir()
            existing = save_dir / "outA"
            existing.mkdir()
            (existing / "raw_0001.tif").write_bytes(b"raw")
            cfg = FsRoots(roots=[root], invalid=[])

            def start(overwrite: bool):
                payload = _base_payload(save_dir, dataset)
                payload["overwrite"] = overwrite
                with patch("fastfib_server.fs_roots.configured_fs_roots", return_value=cfg):
                    return jobs_api.start_roi_save_job(
                        jobs_api.StartRoiSaveJobRequest(**payload), x_fastfib_clientid="client-1234"
                    )

            # Someone else's folder: refused outright, with or without "overwrite".
            for overwrite in (False, True):
                with self.subTest(overwrite=overwrite), self.assertRaises(HTTPException) as raised:
                    start(overwrite)
                self.assertEqual(raised.exception.status_code, 400)
                self.assertIn("was not written by FastFIB", str(raised.exception.detail))
            # Another job type's output: also refused.
            mark_output(existing, "denoise")
            with self.assertRaises(HTTPException) as raised:
                start(True)
            self.assertIn("was written by Denoise, not by Save ROI", str(raised.exception.detail))
            # An earlier Save ROI output: the usual overwrite question.
            mark_output(existing, "roi")
            self.assertEqual(start(False).status_code, 409)
            self.assertEqual((existing / "raw_0001.tif").read_bytes(), b"raw")

    def test_start_roi_save_rejects_invalid_save_to(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            save_dir = root / "save"
            dataset = root / "dataset"
            save_dir.mkdir()
            dataset.mkdir()

            payload = _base_payload(save_dir, dataset)
            payload["datasets"] = [{"source_dir": str(dataset), "save_to": "../bad"}]

            cfg = FsRoots(roots=[root], invalid=[])
            with patch("fastfib_server.fs_roots.configured_fs_roots", return_value=cfg):
                with self.assertRaises(HTTPException) as cm:
                    jobs_api.start_roi_save_job(
                        jobs_api.StartRoiSaveJobRequest(**payload),
                        x_fastfib_clientid="client-1234",
                    )

        self.assertEqual(cm.exception.status_code, 400)
        self.assertIn("Invalid save-to name", str(cm.exception.detail))

    def test_start_roi_save_starts_background_job(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            save_dir = root / "save"
            dataset = root / "dataset"
            save_dir.mkdir()
            dataset.mkdir()
            payload = _base_payload(save_dir, dataset)

            started: list[str] = []

            class DummyThread:
                def __init__(self, target, name, daemon, args) -> None:
                    self.target = target
                    self.name = name
                    self.daemon = daemon
                    self.args = args

                def start(self) -> None:
                    started.append(self.name)

            cfg = FsRoots(roots=[root], invalid=[])
            with (
                patch("fastfib_server.fs_roots.configured_fs_roots", return_value=cfg),
                patch("fastfib_server.jobs_api.threading.Thread", DummyThread),
            ):
                resp = jobs_api.start_roi_save_job(
                    jobs_api.StartRoiSaveJobRequest(**payload),
                    x_fastfib_clientid="client-1234",
                )

        self.assertEqual(resp.status_code, 200)
        body = json.loads(resp.body)
        self.assertIn("jobId", body)
        self.assertEqual(len(started), 1)

    def test_start_roi_save_queues_behind_running_job_for_same_client(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            save_dir = root / "save"
            dataset = root / "dataset"
            save_dir.mkdir()
            dataset.mkdir()
            payload = _base_payload(save_dir, dataset)

            blocker = _job("blocker", "client-1234", "running", int(time.time() * 1000) - 1)
            with jobs_api._jobs_lock:
                jobs_api._jobs[blocker.job_id] = blocker

            configured = FsRoots(roots=[root], invalid=[])
            with (
                patch("fastfib_server.fs_roots.configured_fs_roots", return_value=configured),
                patch("fastfib_server.jobs_api._start_job_thread") as start_thread,
            ):
                response = jobs_api.start_roi_save_job(
                    jobs_api.StartRoiSaveJobRequest(**payload),
                    x_fastfib_clientid="client-1234",
                    queue=True,
                )

            body = json.loads(response.body)
            with jobs_api._jobs_lock:
                queued = jobs_api._jobs[body["jobId"]]

            self.assertEqual(response.status_code, 200)
            self.assertEqual(queued.status, "queued")
            self.assertIsNone(queued.started_at_ms)
            self.assertIsNotNone(queued.queued_runner)
            start_thread.assert_not_called()

            listed = jobs_api.list_jobs(x_fastfib_clientid="client-1234")["jobs"]
            queued_summary = next(item for item in listed if item["jobId"] == queued.job_id)
            self.assertEqual(queued_summary["status"], "queued")
            self.assertIsNone(queued_summary["startedAtMs"])

    def test_start_denoise_rejects_conflicting_output(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            save_dir = root / "save"
            primary = root / "primary"
            secondary = root / "secondary"
            save_dir.mkdir()
            primary.mkdir()
            secondary.mkdir()
            (save_dir / "primary_denoised_3d").mkdir()
            base_ckpt = root / "base.pt"
            deblur_ckpt = root / "deblur.pt"
            base_ckpt.write_bytes(b"base")
            deblur_ckpt.write_bytes(b"deblur")

            payload = _denoise_payload(save_dir, primary, secondary)
            cfg = FsRoots(roots=[root], invalid=[])
            with (
                patch("fastfib_server.fs_roots.configured_fs_roots", return_value=cfg),
                patch(
                    "fastfib_server.jobs_api.validate_datasets",
                    return_value={"valid": True, "reasons": [], "datasets": []},
                ),
                patch(
                    "fastfib_server.jobs_api._bundled_checkpoint_path",
                    side_effect=lambda _model, variant: base_ckpt if variant == "base" else deblur_ckpt,
                ),
                patch("fastfib_server.jobs_api._inspect_denoise_checkpoint", side_effect=_records("3d")),
            ):
                resp = jobs_api.start_denoise_job(
                    jobs_api.StartDenoiseJobRequest(**payload),
                    x_fastfib_clientid="client-1234",
                )

        self.assertEqual(resp.status_code, 409)
        body = json.loads(resp.body)
        self.assertEqual(body["detail"], "One or more output folders already exist.")
        self.assertEqual(body["conflicts"][0]["kind"], "denoised")

    def test_denoise_settings_left_out_take_the_template_of_the_model(self) -> None:
        from omegaconf import OmegaConf

        from fastfib_server import fastfib_env

        self.assertEqual(
            jobs_api.denoise_defaults("3d"),
            {
                "base_finetune_batch_size": 8,
                "base_finetune_iterations": 2000,
                "deblur_finetune_batch_size": 4,
                "deblur_finetune_iterations": 2000,
                "inference_batch_size": 8,
                "inference_quantiles": [0.01, 0.98],
            },
        )
        # The endpoint reads the template, whatever its values are.
        for dimension in ("2d", "3d"):
            template = OmegaConf.load(fastfib_env.fastfib_root() / "config" / f"config_finetune_{dimension}.yaml")
            defaults = jobs_api.denoise_defaults(dimension)
            self.assertEqual(defaults["base_finetune_batch_size"], template.finetune.base.batch_size)
            self.assertEqual(defaults["deblur_finetune_batch_size"], template.finetune.deblur.batch_size)
            self.assertEqual(defaults["inference_batch_size"], template.inference.batch_size)
            self.assertEqual(defaults["inference_quantiles"], list(template.inference.quantiles))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            save_dir, primary, secondary = root / "save", root / "primary", root / "secondary"
            for directory in (save_dir, primary, secondary):
                directory.mkdir()
            base_ckpt, deblur_ckpt = root / "base.pt", root / "deblur.pt"
            base_ckpt.write_bytes(b"base")
            deblur_ckpt.write_bytes(b"deblur")
            launched: list = []

            def start(dimension: str, **changes):
                payload = _denoise_payload(save_dir, primary, secondary, dimension=dimension)
                for name in jobs_api._DENOISE_SETTINGS:
                    payload.pop(name, None)
                payload.update(changes)
                with (
                    patch(
                        "fastfib_server.fs_roots.configured_fs_roots", return_value=FsRoots(roots=[root], invalid=[])
                    ),
                    patch(
                        "fastfib_server.jobs_api.validate_datasets",
                        return_value={"valid": True, "reasons": [], "datasets": []},
                    ),
                    patch("fastfib_server.jobs_api._require_available_gpus"),
                    patch(
                        "fastfib_server.jobs_api._bundled_checkpoint_path",
                        side_effect=lambda _m, variant: base_ckpt if variant == "base" else deblur_ckpt,
                    ),
                    patch("fastfib_server.jobs_api._inspect_denoise_checkpoint", side_effect=_records(dimension)),
                    patch(
                        "fastfib_server.jobs_api.launch_or_queue_job", side_effect=lambda job, **_: launched.append(job)
                    ),
                ):
                    jobs_api.start_denoise_job(
                        jobs_api.StartDenoiseJobRequest(**payload), x_fastfib_clientid="client-1234"
                    )
                return launched[-1]

            job = start("2d")
            two = jobs_api.denoise_defaults("2d")
            self.assertEqual(job.base_finetune_batch_size, two["base_finetune_batch_size"])
            self.assertEqual(job.inference_batch_size, two["inference_batch_size"])
            self.assertEqual(job.inference_quantiles, two["inference_quantiles"])
            # A value given in the request wins over the template.
            job = start("3d", inference_batch_size=3, inference_quantiles=[0.05, 0.9])
            self.assertEqual((job.inference_batch_size, job.inference_quantiles), (3, [0.05, 0.9]))
            self.assertEqual(job.base_finetune_batch_size, 8)

    def test_start_denoise_never_offers_to_overwrite_a_folder_it_did_not_write(self) -> None:
        from fastfib.outputs import mark_output

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            save_dir = root / "save"
            primary = root / "primary"
            secondary = root / "secondary"
            for directory in (save_dir, primary, secondary):
                directory.mkdir()
            existing = save_dir / "primary_denoised_3d"
            existing.mkdir()
            (existing / "raw_0001.tif").write_bytes(b"raw")
            base_ckpt = root / "base.pt"
            deblur_ckpt = root / "deblur.pt"
            base_ckpt.write_bytes(b"base")
            deblur_ckpt.write_bytes(b"deblur")
            cfg = FsRoots(roots=[root], invalid=[])

            def start(overwrite: bool):
                payload = _denoise_payload(save_dir, primary, secondary)
                payload["overwrite"] = overwrite
                with (
                    patch("fastfib_server.fs_roots.configured_fs_roots", return_value=cfg),
                    patch(
                        "fastfib_server.jobs_api.validate_datasets",
                        return_value={"valid": True, "reasons": [], "datasets": []},
                    ),
                    patch(
                        "fastfib_server.jobs_api._bundled_checkpoint_path",
                        side_effect=lambda _model, variant: base_ckpt if variant == "base" else deblur_ckpt,
                    ),
                    patch("fastfib_server.jobs_api._inspect_denoise_checkpoint", side_effect=_records("3d")),
                ):
                    return jobs_api.start_denoise_job(
                        jobs_api.StartDenoiseJobRequest(**payload), x_fastfib_clientid="client-1234"
                    )

            for overwrite in (False, True):
                with self.subTest(overwrite=overwrite), self.assertRaises(HTTPException) as raised:
                    start(overwrite)
                self.assertEqual(raised.exception.status_code, 400)
                self.assertIn("was not written by FastFIB", str(raised.exception.detail))
            mark_output(existing, "roi")
            with self.assertRaises(HTTPException) as raised:
                start(True)
            self.assertIn("was written by Save ROI, not by Denoise", str(raised.exception.detail))
            mark_output(existing, "denoise")
            self.assertEqual(start(False).status_code, 409)
            self.assertEqual((existing / "raw_0001.tif").read_bytes(), b"raw")

    def test_a_queued_denoise_checks_every_output_before_deleting_any(self) -> None:
        from types import SimpleNamespace

        from fastfib.outputs import OutputNotReplaceable, mark_output

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mine = root / "a_denoised"
            mine.mkdir()
            mark_output(mine, "denoise")
            (mine / "old_0001.tif").write_bytes(b"old")
            # Appeared while the job waited in the queue: not a Denoise output.
            foreign = root / "b_denoised"
            foreign.mkdir()
            (foreign / "raw_0001.tif").write_bytes(b"raw")
            old_record = claim_output(root / "fastfib" / "a_denoised", "record")
            (old_record / "kept.txt").write_text("earlier run")
            job = SimpleNamespace(
                save_dir=str(root),
                work_dir=str(old_record / "denoise"),
                overwrite=True,
                records_written=False,
                pairs=[
                    {"output_dir": str(mine), "output_name": mine.name},
                    {"output_dir": str(foreign), "output_name": foreign.name},
                ],
            )
            with self.assertRaises(OutputNotReplaceable):
                jobs_api._run_denoise_stages(job)
            self.assertTrue((mine / "old_0001.tif").is_file())
            self.assertTrue((foreign / "raw_0001.tif").is_file())
            # The records are replaced only once every output may be.
            self.assertTrue((old_record / "kept.txt").is_file())
            self.assertFalse(job.records_written)

            job.pairs = job.pairs[:1]
            with patch("fastfib_server.jobs_api._build_denoise_config", side_effect=RuntimeError("stop here")):
                with self.assertRaisesRegex(RuntimeError, "stop here"):
                    jobs_api._run_denoise_stages(job)
            self.assertFalse(mine.exists())
            self.assertFalse((old_record / "kept.txt").exists())
            self.assertTrue((old_record / "denoise").is_dir())
            self.assertTrue(job.records_written)

    def test_start_denoise_leaves_the_records_of_other_outputs_alone(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            save_dir = root / "save"
            primary = root / "primary"
            secondary = root / "secondary"
            save_dir.mkdir()
            primary.mkdir()
            secondary.mkdir()
            previous_run = claim_output(save_dir / "fastfib" / "other_denoised", "record")
            marker = previous_run / "manifest.yaml"
            marker.write_text("status: completed\n", encoding="utf-8")
            base_ckpt = root / "base.pt"
            deblur_ckpt = root / "deblur.pt"
            base_ckpt.write_bytes(b"base")
            deblur_ckpt.write_bytes(b"deblur")

            payload = _denoise_payload(save_dir, primary, secondary)
            cfg = FsRoots(roots=[root], invalid=[])

            class DummyThread:
                def __init__(self, target, name, daemon, args) -> None:
                    self.target = target

                def start(self) -> None:
                    pass

            with (
                patch("fastfib_server.fs_roots.configured_fs_roots", return_value=cfg),
                patch(
                    "fastfib_server.jobs_api.validate_datasets",
                    return_value={"valid": True, "reasons": [], "datasets": []},
                ),
                patch(
                    "fastfib_server.jobs_api._bundled_checkpoint_path",
                    side_effect=lambda _model, variant: base_ckpt if variant == "base" else deblur_ckpt,
                ),
                patch("fastfib_server.jobs_api._inspect_denoise_checkpoint", side_effect=_records("3d")),
                patch("fastfib_server.jobs_api.threading.Thread", DummyThread),
            ):
                resp = jobs_api.start_denoise_job(
                    jobs_api.StartDenoiseJobRequest(**payload),
                    x_fastfib_clientid="client-1234",
                )
            marker_preserved = marker.is_file()

        self.assertEqual(resp.status_code, 200)
        self.assertTrue(marker_preserved)
        with jobs_api._jobs_lock:
            job = next(job for job in jobs_api._jobs.values() if isinstance(job, jobs_api.DenoiseJobState))
        self.assertEqual(Path(job.work_dir), save_dir / "fastfib" / "primary_denoised_3d" / "denoise")

    def test_start_denoise_starts_background_job(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            save_dir = root / "save"
            primary = root / "primary"
            secondary = root / "secondary"
            primary_2 = root / "primary_2"
            secondary_2 = root / "secondary_2"
            save_dir.mkdir()
            primary.mkdir()
            secondary.mkdir()
            primary_2.mkdir()
            secondary_2.mkdir()
            base_ckpt = root / "base.pt"
            deblur_ckpt = root / "deblur.pt"
            base_ckpt.write_bytes(b"base")
            deblur_ckpt.write_bytes(b"deblur")
            payload = _denoise_payload(save_dir, primary, secondary, second_pair=(primary_2, secondary_2))

            started: list[str] = []

            class DummyThread:
                def __init__(self, target, name, daemon, args) -> None:
                    self.target = target
                    self.name = name
                    self.daemon = daemon
                    self.args = args

                def start(self) -> None:
                    started.append(self.name)

            cfg = FsRoots(roots=[root], invalid=[])
            with (
                patch("fastfib_server.fs_roots.configured_fs_roots", return_value=cfg),
                patch(
                    "fastfib_server.jobs_api.validate_datasets",
                    return_value={"valid": True, "reasons": [], "datasets": []},
                ),
                patch(
                    "fastfib_server.jobs_api._bundled_checkpoint_path",
                    side_effect=lambda _model, variant: base_ckpt if variant == "base" else deblur_ckpt,
                ),
                patch("fastfib_server.jobs_api._inspect_denoise_checkpoint", side_effect=_records("3d")),
                patch("fastfib_server.jobs_api.threading.Thread", DummyThread),
            ):
                resp = jobs_api.start_denoise_job(
                    jobs_api.StartDenoiseJobRequest(**payload),
                    x_fastfib_clientid="client-1234",
                )

        self.assertEqual(resp.status_code, 200)
        body = json.loads(resp.body)
        self.assertIn("jobId", body)
        self.assertEqual(len(started), 1)
        with jobs_api._jobs_lock:
            job = next(job for job in jobs_api._jobs.values() if isinstance(job, jobs_api.DenoiseJobState))
        self.assertEqual(job.total, 4)
        self.assertEqual(len(job.pairs), 2)
        self.assertTrue(job.deblur)
        # Shared files in the first output's record; each output's inference in its own.
        self.assertEqual(Path(job.work_dir), save_dir / "fastfib" / "primary_denoised_3d" / "denoise")
        for pair in job.pairs:
            record = save_dir / "fastfib" / pair["output_name"]
            self.assertEqual(Path(pair["record_dir"]), record)
            self.assertEqual(Path(pair["run_dir"]), record / "inference")
            self.assertEqual(Path(pair["config_path"]), record / "inference_config.yaml")
        self.assertTrue(job.delete_dataset)
        self.assertEqual(job.dimension, "3d")
        self.assertEqual(job.model_source, "bundled")
        self.assertEqual(job.inference_quantiles, [0.01, 0.98])

    def test_start_denoise_rules_for_one_detector_and_the_deblur_strength(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            save_dir, primary, secondary, other = (root / name for name in ("save", "primary", "secondary", "other"))
            for folder in (save_dir, primary, secondary, other):
                folder.mkdir()
            base_ckpt, deblur_ckpt = root / "base.pt", root / "deblur.pt"
            base_ckpt.write_bytes(b"base")
            deblur_ckpt.write_bytes(b"deblur")

            launched: list = []

            def start(**changes):
                payload = {**_denoise_payload(save_dir, primary, secondary), **changes}
                cfg = FsRoots(roots=[root], invalid=[])
                with (
                    patch("fastfib_server.fs_roots.configured_fs_roots", return_value=cfg),
                    patch(
                        "fastfib_server.jobs_api.validate_datasets",
                        return_value={"valid": True, "reasons": [], "datasets": []},
                    ) as validate,
                    patch(
                        "fastfib_server.jobs_api._bundled_checkpoint_path",
                        side_effect=lambda _m, variant: base_ckpt if variant == "base" else deblur_ckpt,
                    ),
                    patch("fastfib_server.jobs_api._inspect_denoise_checkpoint", side_effect=_records("3d")),
                    patch(
                        "fastfib_server.jobs_api.launch_or_queue_job",
                        side_effect=lambda job, **_: launched.append(job),
                    ),
                ):
                    try:
                        jobs_api.start_denoise_job(
                            jobs_api.StartDenoiseJobRequest(**payload), x_fastfib_clientid="client-1234"
                        )
                    except HTTPException as exc:
                        return exc, validate
                return None, validate

            alone = [{"primary_dir": str(primary), "output_name": "primary_denoised"}]
            refused, _ = start(pairs=alone)
            self.assertIn("Fine-tuning learns from the pair of detectors", refused.detail)
            mixed = [
                {"primary_dir": str(primary), "secondary_dir": str(secondary), "output_name": "a"},
                {"primary_dir": str(other), "output_name": "b"},
            ]
            refused, _ = start(pairs=mixed, finetune=False)
            self.assertIn("Set 2 has no secondary detector, but set 1 does.", refused.detail)
            refused, _ = start(deblur_strength=[2, 2, 5])
            self.assertIn("at most this model's sigma_max (2, 2, 2) on each axis", refused.detail)
            refused, _ = start(deblur_strength=[2, 2])
            self.assertIn("needs 3 values (Z, Y, X)", refused.detail)
            refused, _ = start(deblur_strength=[0, 0, 0])
            self.assertIn("above 0 on at least one axis", refused.detail)
            # Anisotropic: no deblur along Z, full strength in XY.
            self.assertIsNone(start(deblur_strength=[0, 2, 1.5])[0])
            self.assertEqual(launched[-1].deblur_strength, [0.0, 2.0, 1.5])

            error, validate = start(pairs=alone, finetune=False)
            self.assertIsNone(error)
            self.assertEqual(validate.call_args.kwargs["consumer"], "denoise")
            self.assertEqual(validate.call_args.args[0], [str(primary)])
            job = launched[-1]
            # The primary is given as both detectors; the deblur strength defaults to sigma_max.
            self.assertEqual(job.pairs[0]["secondary_dir"], str(primary))
            self.assertEqual(job.sigma_max, [2.0, 2.0, 2.0])
            self.assertEqual(job.deblur_strength, [2.0, 2.0, 2.0])

        with self.assertRaises(ValidationError):
            jobs_api.StartDenoiseJobRequest(
                **{**_denoise_payload(Path("/s"), Path("/p"), Path("/q")), "base_finetune_iterations": 999}
            )

    def test_denoise_rejects_gpus_the_machine_does_not_have(self) -> None:
        jobs_api._require_available_gpus([0, 7])
        with self.assertRaises(HTTPException) as raised:
            jobs_api._require_available_gpus([0, 9])
        self.assertIn("GPU 9 not found", raised.exception.detail)
        with (
            patch(
                "fastfib_server.jobs_api.get_nvidia_gpu_memory", return_value={"nvidiaSmiAvailable": False, "gpus": []}
            ),
            self.assertRaises(HTTPException) as raised,
        ):
            jobs_api._require_available_gpus([0])
        self.assertIn("Cannot confirm", raised.exception.detail)

    def test_start_denoise_request_requires_valid_inference_quantiles(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            payload = _denoise_payload(root / "save", root / "primary", root / "secondary")
        for quantiles in (
            [0.5, 0.5],
            [0.9, 0.1],
            [-0.01, 0.98],
            [0.01, 1.01],
            [0.01],
            [0.01, 0.5, 0.98],
            [0.01, float("nan")],
        ):
            with self.subTest(quantiles=quantiles), self.assertRaises(ValidationError):
                jobs_api.StartDenoiseJobRequest(**{**payload, "inference_quantiles": quantiles})
        # Left out: the Denoise template's quantiles are used (see the defaults test).
        missing = dict(payload)
        del missing["inference_quantiles"]
        self.assertIsNone(jobs_api.StartDenoiseJobRequest(**missing).inference_quantiles)
        request = jobs_api.StartDenoiseJobRequest(**{**payload, "inference_quantiles": [0.0, 1.0]})
        self.assertEqual(request.inference_quantiles, (0.0, 1.0))

    def test_start_2d_denoise_uses_2d_run_namespace_and_presets_contract(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            save_dir = root / "save"
            primary = root / "primary"
            secondary = root / "secondary"
            for directory in (save_dir, primary, secondary):
                directory.mkdir()
            # A saved 2D deblur checkpoint decides the dimension.
            deblur_ckpt = root / "deblur.pt"
            deblur_ckpt.write_bytes(b"deblur")
            payload = _denoise_payload(
                save_dir, primary, secondary, dimension="2d", model_source="saved", checkpoint_path=deblur_ckpt
            )
            payload.update(
                base_finetune_batch_size=128,
                base_finetune_iterations=2000,
                deblur_finetune_batch_size=128,
                deblur_finetune_iterations=2000,
                inference_batch_size=256,
            )

            class DummyThread:
                def __init__(self, target, name, daemon, args) -> None:
                    self.target = target

                def start(self) -> None:
                    pass

            configured = FsRoots(roots=[root], invalid=[])
            with (
                patch("fastfib_server.fs_roots.configured_fs_roots", return_value=configured),
                patch(
                    "fastfib_server.jobs_api.validate_datasets",
                    return_value={"valid": True, "reasons": [], "datasets": []},
                ),
                patch("fastfib_server.jobs_api._inspect_denoise_checkpoint", side_effect=_records("2d")),
                patch("fastfib_server.jobs_api.threading.Thread", DummyThread),
            ):
                response = jobs_api.start_denoise_job(
                    jobs_api.StartDenoiseJobRequest(**payload),
                    x_fastfib_clientid="client-1234",
                )
            unknown = _denoise_payload(save_dir, primary, secondary, dimension="2d")
            unknown["bundled_model"] = "2d-3nm-se-bse"
            with self.assertRaisesRegex(HTTPException, "Unknown bundled"):
                jobs_api.start_denoise_job(
                    jobs_api.StartDenoiseJobRequest(**unknown),
                    x_fastfib_clientid="client-1234",
                )

        self.assertEqual(response.status_code, 200)
        with jobs_api._jobs_lock:
            job = next(job for job in jobs_api._jobs.values() if isinstance(job, jobs_api.DenoiseJobState))
        self.assertEqual(job.dimension, "2d")
        self.assertTrue(job.deblur)
        self.assertEqual(job.base_finetune_batch_size, 128)
        self.assertEqual(job.inference_batch_size, 256)
        self.assertEqual(Path(job.work_dir), save_dir / "fastfib" / "primary_denoised_2d" / "denoise")
        self.assertEqual(job.pairs[0]["output_name"], "primary_denoised_2d")

    def test_start_denoise_uses_compatible_saved_checkpoint_for_inference(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            save_dir = root / "save"
            primary = root / "primary"
            secondary = root / "secondary"
            for directory in (save_dir, primary, secondary):
                directory.mkdir()
            checkpoint = root / "saved" / "last.pt"
            checkpoint.parent.mkdir()
            checkpoint.write_bytes(b"checkpoint")
            payload = _denoise_payload(
                save_dir,
                primary,
                secondary,
                dimension="2d",
                model_source="saved",
                checkpoint_path=checkpoint,
                finetune=False,
                deblur=True,
            )

            class DummyThread:
                def __init__(self, target, name, daemon, args) -> None:
                    self.target = target

                def start(self) -> None:
                    pass

            inspection = {
                "path": str(checkpoint),
                "kind": "deblur",
                "sigma_max": [2.0, 2.0],
                "dimension": "2d",
            }
            configured = FsRoots(roots=[root], invalid=[])
            with (
                patch("fastfib_server.fs_roots.configured_fs_roots", return_value=configured),
                patch(
                    "fastfib_server.jobs_api.validate_datasets",
                    return_value={"valid": True, "reasons": [], "datasets": []},
                ),
                patch("fastfib_server.jobs_api._inspect_denoise_checkpoint", return_value=inspection),
                patch("fastfib_server.jobs_api.threading.Thread", DummyThread),
            ):
                response = jobs_api.start_denoise_job(
                    jobs_api.StartDenoiseJobRequest(**payload),
                    x_fastfib_clientid="client-1234",
                )

        self.assertEqual(response.status_code, 200)
        with jobs_api._jobs_lock:
            job = next(job for job in jobs_api._jobs.values() if isinstance(job, jobs_api.DenoiseJobState))
        self.assertEqual(job.model_source, "saved")
        self.assertFalse(job.finetune)
        self.assertEqual(job.checkpoint_path, str(checkpoint))
        self.assertEqual(job.final_checkpoint_path, str(checkpoint))
        self.assertEqual(job.checkpoint_metadata["kind"], "deblur")

    def test_start_denoise_fine_tunes_a_saved_checkpoint_from_its_one_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            save_dir, primary, secondary = (root / name for name in ("save", "primary", "secondary"))
            for directory in (save_dir, primary, secondary):
                directory.mkdir()
            checkpoint = root / "last.pt"
            checkpoint.write_bytes(b"checkpoint")
            launched: list = []

            def start(kind: str, **changes):
                payload = {
                    **_denoise_payload(save_dir, primary, secondary, model_source="saved", checkpoint_path=checkpoint),
                    **changes,
                }
                inspection = {
                    "path": str(checkpoint),
                    "kind": kind,
                    "dimension": "2d",
                    "sigma_max": [6.0, 6.0] if kind == "deblur" else None,
                }
                with (
                    patch(
                        "fastfib_server.fs_roots.configured_fs_roots",
                        return_value=FsRoots(roots=[root], invalid=[]),
                    ),
                    patch(
                        "fastfib_server.jobs_api.validate_datasets",
                        return_value={"valid": True, "reasons": [], "datasets": []},
                    ),
                    patch("fastfib_server.jobs_api._inspect_denoise_checkpoint", return_value=inspection),
                    patch(
                        "fastfib_server.jobs_api.launch_or_queue_job", side_effect=lambda job, **_: launched.append(job)
                    ),
                ):
                    try:
                        jobs_api.start_denoise_job(
                            jobs_api.StartDenoiseJobRequest(**payload), x_fastfib_clientid="client-1234"
                        )
                    except HTTPException as exc:
                        return exc
                return None

            # A deblur file holds its base: fine-tuning starts both stages from it; 2D comes from its record.
            self.assertIsNone(start("deblur"))
            job = launched[-1]
            self.assertEqual(job.dimension, "2d")
            self.assertEqual((job.start_base_checkpoint, job.start_deblur_checkpoint), (str(checkpoint),) * 2)
            self.assertEqual(job.sigma_max, [6.0, 6.0])
            self.assertEqual(job.final_checkpoint_path, str(Path(job.work_dir) / "finetune" / "deblur" / "last.pt"))
            # A base file fine-tunes the base only; it cannot deblur.
            refused = start("base")
            self.assertIn("no deblur model", refused.detail)
            self.assertIsNone(start("base", deblur=False))
            self.assertEqual(
                (launched[-1].start_base_checkpoint, launched[-1].start_deblur_checkpoint), (str(checkpoint), "")
            )

    def test_start_denoise_refuses_a_checkpoint_without_a_record(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            save_dir, primary, secondary = (root / name for name in ("save", "primary", "secondary"))
            for directory in (save_dir, primary, secondary):
                directory.mkdir()
            checkpoint = root / "last.pt"
            checkpoint.write_bytes(b"checkpoint")
            payload = _denoise_payload(save_dir, primary, secondary, model_source="saved", checkpoint_path=checkpoint)
            with (
                patch(
                    "fastfib_server.fs_roots.configured_fs_roots",
                    return_value=FsRoots(roots=[root], invalid=[]),
                ),
                patch(
                    "fastfib_server.jobs_api._inspect_denoise_checkpoint",
                    side_effect=ValueError("/data/last.pt has no FastFIB model record."),
                ),
            ):
                with self.assertRaises(HTTPException) as raised:
                    jobs_api.start_denoise_job(
                        jobs_api.StartDenoiseJobRequest(**payload), x_fastfib_clientid="client-1234"
                    )

        self.assertEqual(raised.exception.status_code, 400)
        self.assertEqual(raised.exception.detail, "/data/last.pt has no FastFIB model record.")

    def test_start_denoise_never_overwrites_its_selected_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            save_dir = root / "save"
            primary = root / "primary"
            secondary = root / "secondary"
            for directory in (save_dir, primary, secondary):
                directory.mkdir()
            output_dir = save_dir / "primary_denoised_2d"
            output_dir.mkdir()
            record = claim_output(save_dir / "fastfib" / "primary_denoised_2d", "record")
            # A model fine-tuned by an earlier run of this output is in the record this run replaces.
            in_record = record / "denoise" / "finetune" / "deblur" / "last.pt"
            in_record.parent.mkdir(parents=True)
            in_output = output_dir / "last.pt"
            details = []
            for checkpoint, folder in ((in_output, output_dir), (in_record, record)):
                checkpoint.write_bytes(b"checkpoint")
                details.append((self._refused_checkpoint(root, save_dir, primary, secondary, checkpoint), folder))

        for detail, folder in details:
            self.assertIn(f"is inside {folder}, which this run replaces", detail)

    def _refused_checkpoint(self, root: Path, save_dir: Path, primary: Path, secondary: Path, checkpoint: Path) -> str:
        """Why a 2D Denoise of primary into primary_denoised_2d with ``checkpoint`` is refused."""
        payload = _denoise_payload(
            save_dir,
            primary,
            secondary,
            dimension="2d",
            model_source="saved",
            checkpoint_path=checkpoint,
            finetune=False,
        )
        payload["overwrite"] = True
        inspection = {"path": str(checkpoint), "kind": "deblur", "sigma_max": [2.0, 2.0], "dimension": "2d"}
        with (
            patch("fastfib_server.fs_roots.configured_fs_roots", return_value=FsRoots(roots=[root], invalid=[])),
            patch(
                "fastfib_server.jobs_api.validate_datasets",
                return_value={"valid": True, "reasons": [], "datasets": []},
            ),
            patch("fastfib_server.jobs_api._inspect_denoise_checkpoint", return_value=inspection),
            self.assertRaises(HTTPException) as raised,
        ):
            jobs_api.start_denoise_job(jobs_api.StartDenoiseJobRequest(**payload), x_fastfib_clientid="client-1234")
        self.assertEqual(raised.exception.status_code, 400)
        return str(raised.exception.detail)

    def test_list_jobs_filters_by_owner_and_sorts_desc(self) -> None:
        now = int(time.time() * 1000)
        with tempfile.TemporaryDirectory() as tmp:
            denoise_out = Path(tmp) / "primary_denoised_3d"
            running = _job("b", "client-1234", "running", now)
            running.started_at_ms = now - 1
            with jobs_api._jobs_lock:
                jobs_api._jobs["a"] = _job("a", "client-1234", "completed", now - 10)
                jobs_api._jobs["b"] = running
                jobs_api._jobs["e"] = _denoise_job("e", "client-1234", "completed", now - 2, denoise_out)
                jobs_api._jobs["c"] = _job("c", "other-client", "completed", now + 10)

            jobs = jobs_api.list_jobs(x_fastfib_clientid="client-1234")["jobs"]

        self.assertEqual([j["jobId"] for j in jobs], ["b", "e", "a"])
        self.assertEqual(jobs[0]["startedAtMs"], now - 1)
        self.assertEqual(jobs[0]["outputBits"], 8)
        self.assertEqual(jobs[0]["maskCval"], "0")
        self.assertEqual(jobs[0]["interpolateScaleX"], 1.0)
        self.assertEqual(jobs[0]["interpolateScaleY"], 1.0)
        self.assertEqual(jobs[1]["type"], "denoise")
        self.assertEqual(jobs[1]["workDir"], str(denoise_out.parent / "fastfib" / "primary_denoised_3d" / "denoise"))
        self.assertEqual(jobs[1]["warnings"], [])
        self.assertEqual(jobs[1]["dimension"], "3d")
        self.assertEqual(jobs[1]["modelSource"], "bundled")
        self.assertEqual(jobs[1]["inferenceQuantiles"], [0.01, 0.98])
        self.assertEqual(jobs[1]["pairs"][0]["output_dir"], str(denoise_out))

    def test_cancel_clear_and_remove_job(self) -> None:
        running = _job("run", "client-1234", "running", int(time.time() * 1000))
        queued = _job("queued", "client-1234", "queued", int(time.time() * 1000) + 1)
        completed = _job("done", "client-1234", "completed", int(time.time() * 1000) - 100)
        with jobs_api._jobs_lock:
            jobs_api._jobs[running.job_id] = running
            jobs_api._jobs[queued.job_id] = queued
            jobs_api._jobs[completed.job_id] = completed

        cancel_resp = jobs_api.cancel_job(
            jobs_api.CancelJobRequest(job_id="run"),
            x_fastfib_clientid="client-1234",
        )
        self.assertEqual(cancel_resp["status"], "stopping")
        self.assertTrue(running.stop_event.is_set())

        clear_resp = jobs_api.clear_jobs(x_fastfib_clientid="client-1234")
        self.assertEqual(clear_resp["removed"], 1)

        with jobs_api._jobs_lock:
            self.assertIn(running.job_id, jobs_api._jobs)
            self.assertIn(queued.job_id, jobs_api._jobs)

        remove_queued_resp = jobs_api.remove_job(
            jobs_api.RemoveJobRequest(job_id="queued"),
            x_fastfib_clientid="client-1234",
        )
        self.assertTrue(remove_queued_resp["ok"])

        with running.lock:
            running.status = "halted"
            running.finished_at_ms = int(time.time() * 1000)

        remove_resp = jobs_api.remove_job(
            jobs_api.RemoveJobRequest(job_id="run"),
            x_fastfib_clientid="client-1234",
        )
        self.assertTrue(remove_resp["ok"])

    def test_cancelling_a_queued_job_takes_it_out_of_the_queue(self) -> None:
        now = int(time.time() * 1000)
        blocker = _job("blocker", "client-1234", "running", now)
        with jobs_api._jobs_lock:
            jobs_api._jobs[blocker.job_id] = blocker
        started: list[str] = []
        with patch(
            "fastfib_server.jobs_api._start_job_thread",
            side_effect=lambda job, _runner, _thread_name: started.append(job.job_id),
        ):
            first = _job("first", "client-1234", "running", now + 1)
            second = _job("second", "client-1234", "running", now + 2)
            jobs_api.launch_or_queue_job(first, runner=lambda: None, thread_name="test", queue=True)
            jobs_api.launch_or_queue_job(second, runner=lambda: None, thread_name="test", queue=True)

            response = jobs_api.cancel_job(jobs_api.CancelJobRequest(job_id="first"), x_fastfib_clientid="client-1234")
            self.assertEqual(response, {"ok": True, "status": "halted"})
            self.assertEqual((first.status, first.current), ("halted", "Stopped"))
            self.assertIsNotNone(first.finished_at_ms)
            self.assertIsNone(first.queued_runner)

            with blocker.lock:
                blocker.status = "completed"
            jobs_api._maybe_launch_next_queued_job("client-1234")

        # The cancelled job never starts; the next one does.
        self.assertEqual(started, ["second"])
        self.assertEqual(first.status, "halted")

    def test_another_client_cannot_cancel_remove_or_clear_a_job(self) -> None:
        running = _job("run", "client-1234", "running", int(time.time() * 1000))
        finished = _job("done", "client-1234", "completed", int(time.time() * 1000) - 100)
        with jobs_api._jobs_lock:
            jobs_api._jobs[running.job_id] = running
            jobs_api._jobs[finished.job_id] = finished

        with self.assertRaises(HTTPException) as cancel:
            jobs_api.cancel_job(jobs_api.CancelJobRequest(job_id="run"), x_fastfib_clientid="client-9999")
        self.assertEqual(cancel.exception.status_code, 404)
        self.assertFalse(running.stop_event.is_set())
        with self.assertRaises(HTTPException) as remove:
            jobs_api.remove_job(jobs_api.RemoveJobRequest(job_id="done"), x_fastfib_clientid="client-9999")
        self.assertEqual(remove.exception.status_code, 404)
        self.assertEqual(jobs_api.clear_jobs(x_fastfib_clientid="client-9999")["removed"], 0)
        self.assertEqual(jobs_api.list_jobs(x_fastfib_clientid="client-9999")["jobs"], [])
        with jobs_api._jobs_lock:
            self.assertEqual(set(jobs_api._jobs), {"run", "done"})


class RunRoiSaveJobTests(unittest.TestCase):
    def test_run_roi_save_job_completed(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        save_dir = Path(tmp.name)
        job = _job("job-1", "owner", "running", int(time.time() * 1000))
        job.save_dir = str(save_dir)
        job.datasets = [{"source_dir": "/tmp/src", "save_to": "out"}]
        job.roi = {"x0": 0, "x1": 1, "y0": 0, "y1": 1, "z0": 0, "z1": 1}

        class FakePlan:
            def __init__(self) -> None:
                self.tiff_paths = [Path("a.tif"), Path("b.tif")]
                self.output_dir_created_at_ms = int(time.time() * 1000)
                self.output_dir = save_dir / "out"
                self.save_to = "out"

        fake_plan = FakePlan()

        with (
            patch("fastfib_server.jobs_api.build_save_plans", return_value=[fake_plan]),
            patch(
                "fastfib_server.jobs_api.save_roi_fast",
                return_value=RoiSaveResult(workers=1, conversions=[{"output_dtype": "uint8"}]),
            ) as save_mock,
            patch("fastfib_server.jobs_api.write_roi_metadata_txt", return_value=None) as metadata_mock,
        ):
            jobs_api._run_roi_save_job(job)

        self.assertEqual(job.status, "completed", job.error)
        # roi.txt goes to the output's record.
        self.assertEqual(metadata_mock.call_args.args[1], save_dir / "fastfib" / "out")
        self.assertEqual(marked_kind(save_dir / "fastfib" / "out"), "record")
        self.assertEqual(job.total, 2)
        self.assertIsNotNone(job.finished_at_ms)
        self.assertEqual(save_mock.call_args.kwargs["output_bits"], 8)
        self.assertEqual(metadata_mock.call_args.kwargs["conversion"], {"output_dtype": "uint8"})
        self.assertEqual(job.conversions, [{"output_dtype": "uint8"}])

    def test_run_roi_save_job_failed(self) -> None:
        job = _job("job-2", "owner", "running", int(time.time() * 1000))
        with patch("fastfib_server.jobs_api.build_save_plans", side_effect=RuntimeError("boom")):
            jobs_api._run_roi_save_job(job)

        self.assertEqual(job.status, "failed")
        self.assertEqual(job.error, "boom")

    def test_run_roi_save_job_treats_requested_stop_as_halted(self) -> None:
        job = _job("job-4", "owner", "running", int(time.time() * 1000))
        job.stop_event.set()

        with patch("fastfib_server.jobs_api.build_save_plans", side_effect=RuntimeError("cancelled")):
            jobs_api._run_roi_save_job(job)

        self.assertEqual(job.status, "halted")
        self.assertIsNone(job.error)


class ScriptStageTests(unittest.TestCase):
    def test_a_stage_script_runs_with_the_fastfib_python_and_pythonpath(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fastfib_root = root / "fastfib"
            (fastfib_root / "scripts").mkdir(parents=True)
            (fastfib_root / "src").mkdir()
            output_dir = root / "aligned_primary"
            output_dir.mkdir()
            job = _denoise_job("denoise-3", "owner", "running", int(time.time() * 1000), output_dir)

            popen_calls: list[dict] = []

            class FakeStdout:
                def readline(self) -> str:
                    return ""

            class FakeProcess:
                stdout = FakeStdout()
                pid = 12345

                def __init__(self, cmd, **kwargs) -> None:
                    popen_calls.append({"cmd": cmd, **kwargs})

                def poll(self) -> int:
                    return 0

                def wait(self, timeout=None) -> int:
                    return 0

            with (
                patch("fastfib_server.fastfib_env.fastfib_root", return_value=fastfib_root),
                patch("fastfib_server.fastfib_env.python_executable", return_value="/opt/fastfib/bin/python"),
                patch("fastfib_server.jobs_api.subprocess.Popen", FakeProcess),
            ):
                jobs_api._run_fastfib_script(job, "Preprocess", "preprocess.py", use_gpus=False)

        self.assertEqual(popen_calls[0]["cmd"][0], "/opt/fastfib/bin/python")
        self.assertEqual(popen_calls[0]["cwd"], str(fastfib_root))
        self.assertTrue(popen_calls[0]["env"]["PYTHONPATH"].startswith(str(fastfib_root / "src")))

    def test_fastfib_python_executable_prefers_env_override(self) -> None:
        with patch.dict(os.environ, {"FASTFIB_PYTHON": "/custom/python"}, clear=False):
            self.assertEqual(fastfib_env.python_executable(), "/custom/python")


class RunDenoiseJobTests(unittest.TestCase):
    def test_run_denoise_job_completed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            output_dir = Path(tmp) / "primary_denoised_3d"
            job = _denoise_job("denoise-1", "owner", "running", int(time.time() * 1000), output_dir)
            output_dir_2 = Path(tmp) / "primary_2_denoised_3d"
            record_2 = Path(tmp) / "fastfib" / output_dir_2.name
            job.pairs.append(
                {
                    "primary_dir": "/tmp/primary_2",
                    "secondary_dir": "/tmp/secondary_2",
                    "output_name": output_dir_2.name,
                    "output_dir": str(output_dir_2),
                    "record_dir": str(record_2),
                    "run_dir": str(record_2 / "inference"),
                    "config_path": str(record_2 / "inference_config.yaml"),
                }
            )
            seen_stages: list[tuple[str, str, bool, str | None]] = []
            dataset = Path(job.work_dir) / "dataset"

            # The signature of jobs_api._run_fastfib_script.
            def fake_stage(job_arg, stage_label: str, script_name: str, *, use_gpus: bool, config_path=None) -> None:
                self.assertIs(job_arg, job)
                seen_stages.append(
                    (stage_label, script_name, use_gpus, str(config_path) if config_path is not None else None)
                )
                if script_name == "preprocess.py":
                    (dataset / "train").mkdir(parents=True)

            with (
                patch("fastfib_server.jobs_api._build_denoise_config", return_value=None),
                patch("fastfib_server.jobs_api._run_fastfib_script", side_effect=fake_stage),
            ):
                jobs_api._run_denoise_job(job)

            # The second output's record links to the shared files in the first one's.
            link = record_2 / "denoise"
            self.assertEqual(os.readlink(link), "../primary_denoised_3d/denoise")
            self.assertTrue((link / "manifest.yaml").is_file())
            manifest = OmegaConf.load(Path(job.manifest_path))
            self.assertTrue(manifest.dataset_deleted)
            self.assertFalse(dataset.exists())

        self.assertEqual(job.status, "completed", job.error)
        self.assertTrue(job.dataset_deleted)
        self.assertEqual(job.warnings, [])
        self.assertEqual(job.processed, 4)
        self.assertEqual(
            seen_stages,
            [
                ("Preprocess", "preprocess.py", False, None),
                ("Fine-tune", "finetune.py", True, None),
                ("Inference 1/2", "inference.py", True, job.pairs[0]["config_path"]),
                ("Inference 2/2", "inference.py", True, job.pairs[1]["config_path"]),
            ],
        )

    def test_the_prepared_data_is_kept_on_request_and_a_failed_deletion_is_a_warning(self) -> None:
        for delete, rmtree_error in ((False, None), (True, OSError("busy"))):
            with self.subTest(delete=delete), tempfile.TemporaryDirectory() as tmp:
                job = _denoise_job("denoise-k", "owner", "running", 0, Path(tmp) / "primary_denoised_3d")
                job.delete_dataset = delete
                dataset = Path(job.work_dir) / "dataset"

                def fake_stage(_job, _label, script_name, *, use_gpus, config_path=None) -> None:
                    if script_name == "preprocess.py":
                        dataset.mkdir()

                with (
                    patch("fastfib_server.jobs_api._build_denoise_config", return_value=None),
                    patch("fastfib_server.jobs_api._run_fastfib_script", side_effect=fake_stage),
                    patch("fastfib_server.jobs_api.shutil.rmtree", side_effect=rmtree_error),
                ):
                    jobs_api._run_denoise_job(job)
                self.assertEqual(job.status, "completed", job.error)
                self.assertTrue(dataset.is_dir())
                self.assertFalse(job.dataset_deleted)
                self.assertFalse(OmegaConf.load(Path(job.manifest_path)).dataset_deleted)
                if rmtree_error is None:
                    self.assertEqual(job.warnings, [])
                else:
                    self.assertEqual(len(job.warnings), 1)
                    self.assertIn("could not be deleted: busy", job.warnings[0])

    def test_a_failed_denoise_does_not_write_into_an_earlier_record(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            output_dir = Path(tmp) / "primary_denoised_3d"
            job = _denoise_job("denoise-f", "owner", "running", 0, output_dir)
            old = claim_output(Path(job.pairs[0]["record_dir"]), "record")
            (old / "denoise").mkdir()
            # Not an earlier Denoise output: refused before the records are touched.
            output_dir.mkdir()
            (output_dir / "raw.tif").write_bytes(b"raw")
            jobs_api._run_denoise_job(job)
            self.assertEqual(job.status, "failed")
            self.assertEqual(list((old / "denoise").iterdir()), [])

    def test_run_denoise_job_skips_finetune_when_disabled(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            output_dir = Path(tmp) / "primary_denoised_3d"
            job = _denoise_job("denoise-2", "owner", "running", int(time.time() * 1000), output_dir)
            job.finetune = False
            seen_stages: list[str] = []

            def fake_stage(_job, stage_label: str, _script_name: str, *, use_gpus: bool, config_path=None) -> None:
                seen_stages.append(stage_label)

            with (
                patch("fastfib_server.jobs_api._build_denoise_config", return_value=None),
                patch("fastfib_server.jobs_api._run_fastfib_script", side_effect=fake_stage),
            ):
                jobs_api._run_denoise_job(job)

        self.assertEqual(job.status, "completed")
        self.assertEqual(job.processed, 2)
        self.assertEqual(seen_stages, ["Preprocess", "Inference 1/1"])

    def test_build_denoise_config_uses_base_checkpoint_without_deblur(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            template = root / "template_3d.yaml"
            _write_denoise_template(template, sigma="[1, 2, 3]")
            base_ckpt = root / "base.pt"
            deblur_ckpt = root / "deblur.pt"
            base_ckpt.write_bytes(b"base")
            deblur_ckpt.write_bytes(b"deblur")

            output_dir = root / "primary_denoised_3d"
            job = _denoise_job("denoise-3", "owner", "running", int(time.time() * 1000), output_dir)
            job.finetune = False
            job.deblur = False
            job.final_checkpoint_path = str(base_ckpt)
            job.use_compile = False
            job.base_finetune_batch_size = 3
            job.base_finetune_iterations = 10
            job.inference_batch_size = 5
            job.inference_quantiles = [0.002, 0.995]

            job.start_base_checkpoint = str(base_ckpt)
            job.start_deblur_checkpoint = str(deblur_ckpt) if job.deblur else ""
            with patch("fastfib_server.jobs_api._denoise_template_config_path", return_value=template):
                jobs_api._build_denoise_config(job)

            cfg = OmegaConf.load(job.config_path)
            inference_cfg = OmegaConf.load(job.pairs[0]["config_path"])
            manifest = OmegaConf.load(job.manifest_path)

        self.assertEqual(cfg.exp_dir, job.work_dir)
        self.assertEqual(cfg.data.train_load_dir_list, [[job.pairs[0]["primary_dir"], job.pairs[0]["secondary_dir"]]])
        self.assertEqual(cfg.data.dataset_dir, str(Path(job.work_dir) / "dataset"))
        self.assertEqual(cfg.finetune.baseline_base_ckpt, str(base_ckpt))
        # Without deblur, nothing starts from a deblur model.
        self.assertEqual(cfg.finetune.baseline_deblur_ckpt, "")
        self.assertTrue(cfg.finetune.base.enabled)
        self.assertFalse(cfg.finetune.deblur.enabled)
        self.assertEqual(cfg.finetune.base.batch_size, 3)
        self.assertEqual(cfg.finetune.base.optim.total_steps, 10)
        # Iterations are at least 1000 (checked at start), so the template's warm-up is never shortened.
        self.assertEqual(cfg.finetune.base.optim.warmup_steps, 250)
        self.assertEqual(cfg.inference.output_bits, 8)
        self.assertFalse(cfg.inference.compress)
        self.assertFalse(cfg.finetune.base.compile)
        self.assertEqual(cfg.inference.load_ckpt, str(base_ckpt))
        self.assertEqual(cfg.inference.sigma, [0, 0, 0])
        self.assertEqual(cfg.inference.batch_size, 5)
        self.assertEqual(cfg.inference.quantiles, [0.002, 0.995])
        self.assertEqual(inference_cfg.inference.quantiles, [0.002, 0.995])
        self.assertEqual(manifest.inference_quantiles, [0.002, 0.995])
        self.assertFalse(cfg.inference.compile)
        self.assertEqual(inference_cfg.inference.experiment_index, 0)
        self.assertEqual(inference_cfg.inference.inference_dir, job.pairs[0]["run_dir"])
        self.assertEqual(inference_cfg.inference.output_dir, job.pairs[0]["output_dir"])

    def test_build_denoise_config_uses_deblur_checkpoint_without_finetune(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            template = root / "template_3d.yaml"
            _write_denoise_template(template, sigma="[1, 2, 3]")
            base_ckpt = root / "base.pt"
            deblur_ckpt = root / "deblur.pt"
            base_ckpt.write_bytes(b"base")
            deblur_ckpt.write_bytes(b"deblur")

            output_dir = root / "primary_denoised_3d"
            job = _denoise_job("denoise-4", "owner", "running", int(time.time() * 1000), output_dir)
            job.finetune = False
            job.deblur = True
            job.final_checkpoint_path = str(deblur_ckpt)
            job.deblur_strength = [0.5, 1.5, 1.5]
            job.output_bits = 16

            job.start_base_checkpoint = str(base_ckpt)
            job.start_deblur_checkpoint = str(deblur_ckpt) if job.deblur else ""
            with patch("fastfib_server.jobs_api._denoise_template_config_path", return_value=template):
                jobs_api._build_denoise_config(job)

            cfg = OmegaConf.load(job.config_path)

        self.assertTrue(cfg.finetune.deblur.enabled)
        self.assertEqual(cfg.finetune.deblur.init_deblur_ckpt, str(deblur_ckpt))
        self.assertEqual(cfg.inference.load_ckpt, str(deblur_ckpt))
        # The deblur strength is the inference sigma, per axis (Z, Y, X).
        self.assertEqual(cfg.inference.sigma, [0.5, 1.5, 1.5])
        self.assertEqual(cfg.inference.output_bits, 16)

    def test_build_denoise_config_supports_2d_deblur(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            template = root / "template_2d.yaml"
            _write_denoise_template(template, model_ndim=2, sigma="[2, 2]")
            base_ckpt = root / "base.pt"
            deblur_ckpt = root / "deblur.pt"
            base_ckpt.write_bytes(b"base")
            deblur_ckpt.write_bytes(b"deblur")

            output_dir = root / "primary_denoised_2d"
            job = _denoise_job(
                "denoise-2d",
                "owner",
                "running",
                int(time.time() * 1000),
                output_dir,
                dimension="2d",
            )
            job.finetune = False
            job.deblur = True
            job.deblur_strength = [2.0, 2.0]
            job.final_checkpoint_path = str(deblur_ckpt)
            job.base_finetune_batch_size = 128
            job.deblur_finetune_batch_size = 128
            job.inference_batch_size = 256

            job.start_base_checkpoint = str(base_ckpt)
            job.start_deblur_checkpoint = str(deblur_ckpt) if job.deblur else ""
            with patch("fastfib_server.jobs_api._denoise_template_config_path", return_value=template):
                jobs_api._build_denoise_config(job)

            cfg = OmegaConf.load(job.config_path)
            manifest = OmegaConf.load(job.manifest_path)

        self.assertEqual(cfg.model_ndim, 2)
        self.assertFalse(cfg.finetune.base.channels_last_3d)
        self.assertFalse(cfg.finetune.deblur.channels_last_3d)
        self.assertEqual(cfg.finetune.base.batch_size, 128)
        self.assertEqual(cfg.finetune.deblur.batch_size, 128)
        self.assertEqual(cfg.inference.batch_size, 256)
        self.assertEqual(cfg.inference.sigma, [2, 2])
        self.assertEqual(cfg.inference.load_ckpt, str(deblur_ckpt))
        self.assertEqual(manifest.dimension, "2d")
        self.assertEqual(manifest.model_name, "2D 5 nm SE → BSE")
        self.assertEqual(manifest.final_checkpoint, str(deblur_ckpt))


if __name__ == "__main__":
    unittest.main()
