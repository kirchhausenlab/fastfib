from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import tifffile
from fastapi import HTTPException

from fastfib_server import preprocess_api
from fastfib_server.tiff_inspection import StackPreprocessCapabilities
from fastfib_server.fs_roots import FsRoots


CLIENT = "client-1234"
OTHER_CLIENT = "client-9999"


def _write_tiff(path: Path, array: np.ndarray) -> None:
    tifffile.imwrite(path, array)


class RenderPreviewTests(unittest.TestCase):
    def setUp(self) -> None:
        preprocess_api._render_tiff_preview_source_cached.cache_clear()

    def test_render_preview_all_masked_returns_white(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "plane.tif"
            _write_tiff(path, np.zeros((10, 12), dtype=np.uint8))
            stat = path.stat()
            payload, width, height, _, _ = preprocess_api._render_tiff_preview_source_cached(
                str(path), stat.st_mtime_ns, stat.st_size, "0", 32, None
            )

        self.assertEqual((width, height), (12, 10))
        pixels = np.frombuffer(payload, dtype=np.uint8)
        self.assertTrue(np.all(pixels == 255))

    def test_render_preview_scales_and_masks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "plane.tif"
            arr = np.arange(0, 64, dtype=np.uint8).reshape(8, 8)
            arr[0, 0] = 0
            _write_tiff(path, arr)
            stat = path.stat()
            payload, width, height, _, _ = preprocess_api._render_tiff_preview_source_cached(
                str(path), stat.st_mtime_ns, stat.st_size, "0", 4, None
            )

        self.assertEqual((width, height), (4, 4))
        pixels = np.frombuffer(payload, dtype=np.uint8).reshape(4, 4)
        self.assertEqual(int(pixels[0, 0]), 255)


class PreprocessEndpointsTests(unittest.TestCase):
    def setUp(self) -> None:
        preprocess_api._render_tiff_preview_source_cached.cache_clear()
        with preprocess_api._bbox_jobs_lock:
            preprocess_api._bbox_jobs.clear()

    def test_validate_datasets_endpoint_includes_fs_root_metadata(self) -> None:
        fake_cfg = FsRoots(roots=[Path("/tmp/root")], invalid=["bad-root"])
        fake_result = {
            "valid": True,
            "reasons": [],
            "tifCountExpected": 1,
            "xyzShapeExpected": [1, 1, 1],
            "datasets": [],
        }
        with (
            patch("fastfib_server.fs_roots.configured_fs_roots", return_value=fake_cfg),
            patch("fastfib_server.preprocess_api.validate_datasets", return_value=fake_result),
        ):
            body = preprocess_api.validate_datasets_endpoint(
                preprocess_api.ValidateDatasetsRequest(paths=["/tmp/root"])
            )

        self.assertEqual(body["fsRoots"], ["/tmp/root"])
        self.assertEqual(body["fsRootsInvalid"], ["bad-root"])

    def test_preview_primary_rejects_relative_path_with_fs_roots(self) -> None:
        cfg = FsRoots(roots=[Path("/tmp")], invalid=[])
        with patch("fastfib_server.fs_roots.configured_fs_roots", return_value=cfg):
            with self.assertRaises(HTTPException) as cm:
                preprocess_api.preview_primary_endpoint(dir="relative/path")
        self.assertEqual(cm.exception.status_code, 400)

    def test_preview_primary_success(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dataset = Path(tmp) / "dataset"
            dataset.mkdir()
            _write_tiff(dataset / "a.tif", np.arange(0, 100, dtype=np.uint8).reshape(10, 10))

            cfg = FsRoots(roots=[Path(tmp).resolve()], invalid=[])
            with patch("fastfib_server.fs_roots.configured_fs_roots", return_value=cfg):
                resp = preprocess_api.preview_primary_endpoint(dir=str(dataset), max_dim=8, cval=0)

        self.assertEqual(resp.status_code, 200)
        width = int(resp.headers["X-FastFIB-Width"])
        height = int(resp.headers["X-FastFIB-Height"])
        self.assertEqual(len(resp.body), width * height)

    def test_preview_uses_reduced_overview_and_full_resolution_region(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dataset = Path(tmp) / "dataset"
            dataset.mkdir()
            path = dataset / "a.tif"
            full = np.arange(0, 120 * 100, dtype=np.uint16).reshape(100, 120)
            reduced = np.arange(0, 12 * 10, dtype=np.uint16).reshape(10, 12)
            with tifffile.TiffWriter(path) as writer:
                writer.write(full)
                writer.write(reduced, subfiletype=1)

            cfg = FsRoots(roots=[Path(tmp).resolve()], invalid=[])
            with patch("fastfib_server.fs_roots.configured_fs_roots", return_value=cfg):
                overview = preprocess_api.preview_primary_endpoint(dir=str(dataset), max_dim=64, cval="none")
                region = preprocess_api.preview_primary_endpoint(
                    dir=str(dataset), max_dim=64, cval="none", z=0, x0=20, y0=30, x1=60, y1=70
                )

        self.assertEqual(overview.headers["X-FastFIB-Source"], "reduced")
        self.assertEqual(region.headers["X-FastFIB-Source"], "full-region")
        self.assertEqual(region.headers["X-FastFIB-Source-X0"], "20")
        self.assertEqual(region.headers["X-FastFIB-Source-Y1"], "70")

    def test_bbox_status_and_cancel_endpoints(self) -> None:
        job = preprocess_api.BboxJobState(job_id="j1", owner_client_id=CLIENT, dir_path="/tmp", cval=0, total=3)
        with preprocess_api._bbox_jobs_lock:
            preprocess_api._bbox_jobs[job.job_id] = job

        status_payload = preprocess_api.bbox_analysis_status_endpoint(job_id="j1", x_fastfib_clientid=CLIENT)
        self.assertEqual(status_payload["status"], "running")

        cancel_payload = preprocess_api.cancel_bbox_analysis_endpoint(
            preprocess_api.CancelBboxAnalysisRequest(job_id="j1"), x_fastfib_clientid=CLIENT
        )
        self.assertEqual(cancel_payload["status"], "canceling")

    def test_bbox_jobs_belong_to_the_client_that_started_them(self) -> None:
        job = preprocess_api.BboxJobState(job_id="j1", owner_client_id=CLIENT, dir_path="/tmp", cval=0, total=3)
        with preprocess_api._bbox_jobs_lock:
            preprocess_api._bbox_jobs[job.job_id] = job

        for call in (
            lambda client: preprocess_api.bbox_analysis_status_endpoint(job_id="j1", x_fastfib_clientid=client),
            lambda client: preprocess_api.cancel_bbox_analysis_endpoint(
                preprocess_api.CancelBboxAnalysisRequest(job_id="j1"), x_fastfib_clientid=client
            ),
        ):
            with self.assertRaises(HTTPException) as other:
                call(OTHER_CLIENT)
            self.assertEqual(other.exception.status_code, 404)
            with self.assertRaises(HTTPException) as missing:
                call(None)
            self.assertEqual(missing.exception.status_code, 400)
        self.assertFalse(job.cancel_requested)
        with self.assertRaises(HTTPException) as start:
            preprocess_api.start_bbox_analysis_endpoint(
                preprocess_api.StartBboxAnalysisRequest(dir="/tmp"), x_fastfib_clientid=None
            )
        self.assertEqual(start.exception.status_code, 400)

    def test_bbox_and_preview_refuse_paths_outside_the_roots(self) -> None:
        with tempfile.TemporaryDirectory() as allowed, tempfile.TemporaryDirectory() as outside:
            _write_tiff(Path(outside) / "a.tif", np.ones((4, 4), dtype=np.uint8))
            cfg = FsRoots(roots=[Path(allowed).resolve()], invalid=[])
            with patch("fastfib_server.fs_roots.configured_fs_roots", return_value=cfg):
                with self.assertRaises(HTTPException) as bbox:
                    preprocess_api.start_bbox_analysis_endpoint(
                        preprocess_api.StartBboxAnalysisRequest(dir=outside), x_fastfib_clientid=CLIENT
                    )
                with self.assertRaises(HTTPException) as preview:
                    preprocess_api.preview_primary_endpoint(dir=outside)
        self.assertEqual((bbox.exception.status_code, preview.exception.status_code), (403, 403))

    def test_preview_refuses_a_tiff_that_is_not_one_plane(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rgb.tif"
            _write_tiff(path, np.zeros((6, 8, 3), dtype=np.uint8))
            stat = path.stat()
            with self.assertRaisesRegex(ValueError, "Expected 2D TIFF"):
                preprocess_api._render_tiff_preview_source_cached(
                    str(path), stat.st_mtime_ns, stat.st_size, "none", 32, None
                )

    def test_start_bbox_analysis_spawns_job(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dataset = Path(tmp) / "dataset"
            dataset.mkdir()
            _write_tiff(dataset / "a.tif", np.ones((4, 4), dtype=np.uint8))

            cfg = FsRoots(roots=[Path(tmp).resolve()], invalid=[])

            started: list[str] = []

            class DummyThread:
                def __init__(self, target, name, daemon, args, kwargs) -> None:
                    self._target = target
                    self.name = name
                    self.daemon = daemon
                    self.args = args
                    self.kwargs = kwargs

                def start(self) -> None:
                    started.append(self.name)

            with (
                patch("fastfib_server.fs_roots.configured_fs_roots", return_value=cfg),
                patch("fastfib_server.preprocess_api.threading.Thread", DummyThread),
            ):
                body = preprocess_api.start_bbox_analysis_endpoint(
                    preprocess_api.StartBboxAnalysisRequest(
                        dir=str(dataset),
                        cval=0,
                        workers=1,
                        round_down_shapes=False,
                    ),
                    x_fastfib_clientid=CLIENT,
                )

        self.assertIn("jobId", body)
        self.assertEqual(body["total"], 1)
        self.assertEqual(len(started), 1)

    def test_bbox_job_refuses_inconsistent_reduced_pages(self) -> None:
        capabilities = StackPreprocessCapabilities(
            reduced_status="inconsistent",
            reduced_page_index=None,
            reduced_shape2d=None,
            fibics_available=False,
            fibics_cval=None,
            fibics_runs=None,
        )
        job = preprocess_api.BboxJobState(job_id="j", owner_client_id=CLIENT, dir_path="/tmp", cval=0, total=1)
        with patch(
            "fastfib_server.preprocess_api.inspect_stack_preprocess_capabilities",
            return_value=([], capabilities),
        ):
            preprocess_api._run_bbox_job(job, [Path("missing.tif")], workers=1)

        self.assertEqual(job.status, "failed")
        self.assertIn("avoid an accidental full-resolution scan", job.error or "")

    def test_bbox_job_automatically_uses_reduced_pages(self) -> None:
        class FakeAsyncResult:
            def __init__(self, value) -> None:
                self._value = value

            def ready(self) -> bool:
                return True

            def wait(self, timeout=None) -> None:
                _ = timeout

            def get(self):
                return self._value

        class FakePool:
            def __init__(self, *, initializer, initargs, **_: object) -> None:
                initializer(*initargs)

            def apply_async(self, fn, args=()):
                return FakeAsyncResult(fn(*args))

            def close(self) -> None:
                return None

            def join(self) -> None:
                return None

            def terminate(self) -> None:
                return None

        class FakeContext:
            def Pool(self, **kwargs):  # noqa: N802
                return FakePool(**kwargs)

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "plane.tif"
            full = np.zeros((100, 120), dtype=np.uint8)
            reduced = np.zeros((10, 12), dtype=np.uint8)
            reduced[3:7, 4:9] = 5
            with tifffile.TiffWriter(path) as writer:
                writer.write(full)
                writer.write(reduced, subfiletype=1)

            job = preprocess_api.BboxJobState(job_id="j", owner_client_id=CLIENT, dir_path=tmp, cval=0, total=1)
            with patch("multiprocessing.get_context", return_value=FakeContext()):
                preprocess_api._run_bbox_job(job, [path], workers=1)

        self.assertEqual(job.status, "completed")
        self.assertEqual(job.source, "reduced")
        self.assertTrue(job.approximate)
        self.assertEqual(job.safety_margin_reduced_px, 2)
        self.assertEqual(job.runs[0]["x0"], 20)  # type: ignore[index]


if __name__ == "__main__":
    unittest.main()
