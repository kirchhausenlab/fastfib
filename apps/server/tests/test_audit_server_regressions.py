from __future__ import annotations

import os
import threading
import time
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np
import tifffile
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from fastfib_server import (
    access,
    align_api,
    fs_api,
    jobs_api,
    preprocess_api,
    records,
    roi_save,
    tiff_inspection,
    validate_datasets,
)
from fastfib_server.fs_roots import FsRoots
from fastfib_server.neuroglancer import catalog, convert, covers, manifest, serve, validation


class ServerAuditRegressionsTests(unittest.TestCase):
    def test_h5_symlink_inside_save_dir_and_library_root_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            save = root / "save"
            save.mkdir()
            target = save / "real_target"
            target.mkdir()
            link = save / "link_out"
            link.symlink_to(target)

            with self.assertRaises(HTTPException) as ctx:
                jobs_api._resolve_output_dir(save, "link_out", label="output")
            self.assertEqual(ctx.exception.status_code, 400)
            self.assertIn("symbolic link", ctx.exception.detail)

            src = root / "src"
            src.mkdir()
            tifffile.imwrite(src / "000.tif", np.zeros((4, 4), dtype=np.uint8))
            lib = root / "lib"
            lib.mkdir()
            ds_real = lib / "ds_real"
            ds_real.mkdir()
            ds_link = lib / "ds_link"
            ds_link.symlink_to(ds_real)
            req = validation.ConversionInput(
                dataset_name="Link",
                output_slug="ds_link",
                voxel_size_nm_xyz=validation.VoxelSizeNm(5, 5, 5),
                layers=[validation.LayerInput(name="img", kind="image", source_dir=str(src))],
                overwrite=True,
            )
            res = validation.validate_conversion_input(req, library_root=lib, allowed_roots=[root])
            self.assertFalse(res.valid)
            self.assertTrue(any("symbolic link" in r for r in res.reasons))

    def test_h6_cancelling_running_bbox_analysis_halts_without_deadlock(self) -> None:
        class SlowAsyncResult:
            def __init__(self) -> None:
                self._event = threading.Event()

            def ready(self) -> bool:
                return self._event.is_set()

            def wait(self, timeout=None) -> None:
                self._event.wait(timeout=timeout)

            def get(self):
                return [(0, 0, 4, 4)]

        class SlowPool:
            def __init__(self, **_: object) -> None:
                self.terminated = False

            def apply_async(self, _fn, _args=()):
                return SlowAsyncResult()

            def terminate(self) -> None:
                self.terminated = True

            def close(self) -> None:
                return None

            def join(self) -> None:
                return None

        class SlowContext:
            def __init__(self) -> None:
                self.pool = SlowPool()

            def Pool(self, **_kwargs):  # noqa: N802
                return self.pool

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            path = root / "000.tif"
            tifffile.imwrite(path, np.zeros((8, 8), dtype=np.uint8))
            ctx = SlowContext()
            job = preprocess_api.BboxJobState(
                job_id="bbox_cancel_test",
                owner_client_id="client-bbox-1234",
                dir_path=str(root),
                cval=0,
                total=1,
            )
            with patch("multiprocessing.get_context", return_value=ctx):
                t = threading.Thread(target=preprocess_api._run_bbox_job, args=(job, [path]), kwargs={"workers": 1})
                t.start()
                deadline = time.monotonic() + 2.0
                while job.pool is None and time.monotonic() < deadline:
                    time.sleep(0.01)
                with job.lock:
                    job.cancel_requested = True
                    if job.pool is not None:
                        job.pool.terminate()
                t.join(timeout=2.0)

            self.assertFalse(t.is_alive(), "bbox worker thread deadlocked after cancel")
            self.assertEqual(job.status, "halted")
            self.assertTrue(ctx.pool.terminated)

    def test_h7_resume_pretrain_job_refuses_foreign_directory(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            foreign = root / "foreign_run"
            foreign.mkdir()
            (foreign / "important.txt").write_text("do not touch")
            job = jobs_api.PretrainJobState(
                job_id="pretrain_resume_guard",
                owner_client_id="client-12345678",
                save_dir=str(root),
                model_name="foreign_run",
                run_dir=str(foreign),
                config_path=str(foreign / "pretrain_config.yaml"),
                training_sets=[],
                validation_sets=[],
                dimension="3d",
                base=True,
                deblur=False,
                base_checkpoint="",
                sigma_max=None,
                settings={"base_steps": 1000, "deblur_steps": 1000},
                gpu_indices=[0],
                overwrite=False,
                final_checkpoint_path=str(foreign / "train" / "last.pt"),
                status="failed",
            )
            with jobs_api._jobs_lock:
                jobs_api._jobs[job.job_id] = job
            try:
                with self.assertRaises(HTTPException) as exc:
                    jobs_api.resume_pretrain_job(
                        jobs_api.ResumePretrainJobRequest(job_id=job.job_id),
                        x_fastfib_clientid="client-12345678",
                    )
                self.assertEqual(exc.exception.status_code, 400)
                self.assertIn("not a Pretrain run folder", exc.exception.detail)
                self.assertFalse((foreign / "pretrain_config.yaml").exists())
            finally:
                with jobs_api._jobs_lock:
                    jobs_api._jobs.pop(job.job_id, None)

    def test_m9_roi_save_does_not_verbatim_copy_multipage_or_strip_risky_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            src = root / "src"
            src.mkdir()
            with tifffile.TiffWriter(src / "000.tif") as w:
                w.write(np.arange(64, dtype=np.uint8).reshape(8, 8))
                w.write(np.zeros((4, 4), dtype=np.uint8), subfiletype=1)
            (root / "save").mkdir()
            roi = roi_save.RoiBounds(x0=0, x1=8, y0=0, y1=8, z0=0, z1=1)
            plans = roi_save.build_save_plans(
                [(src, "out")],
                save_dir=root / "save",
                roi=roi,
                invert_lut=False,
                overwrite=False,
                round_down_shapes=False,
                copy_metadata_risky=False,
                mask_cval=255,
            )
            roi_save.save_roi_fast(
                plans,
                roi=roi,
                invert_lut=False,
                mask_cval=255,
                added_padding=0,
                stop_event=threading.Event(),
                max_workers=1,
            )
            with tifffile.TiffFile(root / "save" / "out" / "000.tif") as tif:
                self.assertEqual(len(tif.pages), 1)

            # Single-page TIFF with extra risky tag must not copy verbatim when copy_metadata_risky=False.
            src2 = root / "src2"
            src2.mkdir()
            tifffile.imwrite(
                src2 / "000.tif",
                np.arange(64, dtype=np.uint8).reshape(8, 8),
                extratags=[(51023, "s", 0, "<Fibics/>", False)],
            )
            plans2 = roi_save.build_save_plans(
                [(src2, "out2")],
                save_dir=root / "save",
                roi=roi,
                invert_lut=False,
                overwrite=False,
                round_down_shapes=False,
                copy_metadata_risky=False,
                mask_cval=255,
            )
            roi_save.save_roi_fast(
                plans2,
                roi=roi,
                invert_lut=False,
                mask_cval=255,
                added_padding=0,
                stop_event=threading.Event(),
                max_workers=1,
            )
            with tifffile.TiffFile(root / "save" / "out2" / "000.tif") as tif:
                self.assertNotIn(51023, tif.pages[0].tags)

    def test_m10_start_align_job_refuses_foreign_output_before_409(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            save = root / "save"
            save.mkdir()
            src = root / "InLens"
            src.mkdir()
            foreign = save / "InLens_aligned"
            foreign.mkdir()
            (foreign / "other.txt").write_text("keep")

            payload = jobs_api.StartAlignJobRequest(
                save_dir=str(save),
                pairs=[{"primary_dir": str(src), "primary_output_name": "InLens_aligned"}],
                options={"xy_nm": 5},
                overwrite=False,
            )
            configured = FsRoots(roots=[root], invalid=[])
            with (
                patch("fastfib_server.fs_roots.configured_fs_roots", return_value=configured),
                patch(
                    "fastfib_server.jobs_api.validate_datasets",
                    return_value={"valid": True, "reasons": [], "datasets": []},
                ),
                patch("fastfib_server.alignment_settings.check_settings", side_effect=lambda v, *_: dict(v)),
                patch(
                    "fastfib_server.jobs_api.get_nvidia_gpu_memory",
                    return_value={"nvidiaSmiAvailable": True, "gpus": [{"index": 0}]},
                ),
            ):
                with self.assertRaises(HTTPException) as exc:
                    jobs_api.start_align_job(payload, x_fastfib_clientid="client-align-1234", queue=True)
            self.assertEqual(exc.exception.status_code, 400)
            self.assertIn("not written by an alignment run", exc.exception.detail)

    def test_m11_roi_save_does_not_wipe_records_if_window_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            src = root / "src"
            src.mkdir()
            tifffile.imwrite(src / "000.tif", np.full((8, 8), 65535, dtype=np.uint16))
            save = root / "save"
            save.mkdir()
            rec_dir = records.replace_records(save, ["out"], overwrite=True)[0]
            (rec_dir / "roi.txt").write_text("previous record")
            out_dir = save / "out"
            out_dir.mkdir()
            from fastfib.outputs import mark_output

            mark_output(out_dir, "roi")

            job = jobs_api.RoiSaveJobState(
                job_id="roi_m11_test",
                owner_client_id="client-12345678",
                save_dir=str(save),
                datasets=[{"source_dir": str(src), "save_to": "out"}],
                roi={"x0": 0, "x1": 8, "y0": 0, "y1": 8, "z0": 0, "z1": 1},
                invert_lut=False,
                overwrite=True,
                round_down_shapes=False,
                copy_metadata_risky=False,
                mask_cval=65535,
                added_padding=0,
                output_bits=8,
                window_quantiles=(0.01, 0.99),
                interpolate_x=1.0,
                interpolate_y=1.0,
            )
            with patch("fastfib_server.fs_roots.configured_fs_roots", return_value=FsRoots(roots=[root], invalid=[])):
                jobs_api._run_roi_save_job(job)

            self.assertEqual(job.status, "failed")
            self.assertEqual((rec_dir / "roi.txt").read_text(), "previous record")

    def test_m12_concurrent_manifest_updates_do_not_corrupt_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lib = Path(tmp).resolve()
            ds = lib / "ds1"
            m = manifest.make_base_manifest(
                dataset_id="ds1",
                slug="ds1",
                display_name="DS 1",
                voxel_size_nm_xyz={"x": 5.0, "y": 5.0, "z": 5.0},
                shape_zyx=(4, 4, 4),
                layers=[],
                conversion={},
                status="ready",
            )
            manifest.write_manifest(manifest.manifest_path(ds), m)

            def update_desc(i: int) -> None:
                catalog.update_dataset_description(lib, "ds1", f"desc {i}")

            def update_tags(i: int) -> None:
                catalog.update_dataset_hashtags(lib, "ds1", [f"#tag{i}"])

            with ThreadPoolExecutor(max_workers=8) as ex:
                futs = [ex.submit(update_desc if i % 2 == 0 else update_tags, i) for i in range(40)]
                for f in futs:
                    f.result()

            final = manifest.read_manifest(manifest.manifest_path(ds))
            self.assertEqual(final["slug"], "ds1")
            self.assertTrue(final["description"].startswith("desc "))

    def test_m13_serve_directory_zarr_json_symlink_escape_is_blocked_and_cover_cache_header(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            lib = root / "lib"
            ds = lib / "ds1"
            zdir = manifest.zarr_root(ds)
            zdir.mkdir(parents=True)
            m = manifest.make_base_manifest(
                dataset_id="ds1",
                slug="ds1",
                display_name="DS 1",
                voxel_size_nm_xyz={"x": 5.0, "y": 5.0, "z": 5.0},
                shape_zyx=(4, 4, 4),
                layers=[],
                conversion={},
                status="ready",
            )
            manifest.write_manifest(manifest.manifest_path(ds), m)
            secret = root / "secret.json"
            secret.write_text('{"secret": true}')
            sub = zdir / "layer0"
            sub.mkdir()
            (sub / "zarr.json").symlink_to(secret)

            with self.assertRaises(HTTPException) as exc:
                serve.resolve_served_file(lib, "ds1", "layer0")
            self.assertEqual(exc.exception.status_code, 404)

            cover = zdir / manifest.cover_relative_path("img")
            cover.parent.mkdir(parents=True, exist_ok=True)
            cover.write_bytes(b"\x89PNG\r\n\x1a\n")
            app = FastAPI()

            @app.get("/serve/{path:path}")
            def _serve(path: str, request):
                return serve.serve_dataset_file(lib, "ds1", path, request)

            # Normalized cover path with ./ prefix still gets Cache-Control: no-cache.
            from starlette.requests import Request

            req = Request({"type": "http", "method": "GET", "headers": [], "path": "/"})
            resp = serve.serve_dataset_file(lib, "ds1", f"./{manifest.cover_relative_path('img')}", req)
            self.assertEqual(resp.headers.get("cache-control"), "no-cache")

    def test_m14_tiff_listing_skips_symlinks_outside_fs_roots(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            allowed = root / "allowed"
            outside = root / "outside"
            allowed.mkdir()
            outside.mkdir()
            inside_tif = allowed / "000.tif"
            outside_tif = outside / "secret.tif"
            tifffile.imwrite(inside_tif, np.zeros((4, 4), dtype=np.uint8))
            tifffile.imwrite(outside_tif, np.zeros((4, 4), dtype=np.uint8))
            (allowed / "001.tif").symlink_to(outside_tif)

            listed = validate_datasets.list_top_level_tiffs(allowed, allowed_roots=[allowed])
            self.assertEqual([p.name for p in listed], ["000.tif"])

    def test_m15_recover_replaced_runs_before_overwrite_false_conversion(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            src = root / "src"
            src.mkdir()
            tifffile.imwrite(src / "000.tif", np.zeros((4, 4), dtype=np.uint8))
            lib = root / "lib"
            lib.mkdir()
            # Simulate a leftover .replaced backup from a crashed overwrite.
            replaced = lib / ".ds1.replaced.123.456"
            replaced.mkdir()
            m = manifest.make_base_manifest(
                dataset_id="ds1",
                slug="ds1",
                display_name="DS 1",
                voxel_size_nm_xyz={"x": 5.0, "y": 5.0, "z": 5.0},
                shape_zyx=(1, 4, 4),
                layers=[],
                conversion={},
                status="ready",
            )
            manifest.write_manifest(manifest.manifest_path(replaced, "ds1"), m)
            req = validation.ConversionInput(
                dataset_name="DS 1",
                output_slug="ds1",
                voxel_size_nm_xyz=validation.VoxelSizeNm(5, 5, 5),
                layers=[validation.LayerInput(name="img", kind="image", source_dir=str(src))],
                overwrite=False,
            )
            with self.assertRaises(FileExistsError):
                convert.convert_dataset(req, library_root=lib, allowed_roots=[root])
            self.assertTrue((lib / "ds1").is_dir())

    def test_m19_pretrain_settings_problem_ignores_base_steps_when_base_disabled(self) -> None:
        settings = {
            "patch_shape": [16, 16, 16],
            "patch_overlap": [4, 4, 4],
            "warmup_steps": 500,
            "base_steps": 500,
            "deblur_steps": 2000,
            "sigma_ramp_steps": 500,
        }
        self.assertIsNotNone(jobs_api._pretrain_settings_problem(settings, "3d", base=True, deblur=True))
        self.assertIsNone(jobs_api._pretrain_settings_problem(settings, "3d", base=False, deblur=True))

    def test_low_uint64_downsampling_does_not_overflow(self) -> None:
        max_u64 = np.iinfo(np.uint64).max
        block = np.full((2, 2, 2), max_u64, dtype=np.uint64)
        out = convert._downsample_image_block(block, np.dtype("uint64"))
        self.assertEqual(out.dtype, np.dtype("uint64"))
        self.assertEqual(int(out[0, 0, 0]), int(max_u64))

        # Round-half-to-even near uint64 max: 4 values of (max_u64 - 1) and 4 values of max_u64 -> avg = max_u64 - 0.5 -> even = max_u64 - 1.
        mixed = np.array(
            [[[max_u64, max_u64 - 1], [max_u64, max_u64 - 1]], [[max_u64, max_u64 - 1], [max_u64, max_u64 - 1]]],
            dtype=np.uint64,
        )
        out_mixed = convert._downsample_image_block(mixed, np.dtype("uint64"))
        self.assertEqual(int(out_mixed[0, 0, 0]), int(max_u64 - 1))

    def test_low_env_flag_validated_up_front_and_covers_resolves_default_root(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            src = root / "src"
            src.mkdir()
            tifffile.imwrite(src / "000.tif", np.zeros((4, 4), dtype=np.uint8))
            lib = root / "lib"
            req = validation.ConversionInput(
                dataset_name="DS",
                output_slug="ds",
                voxel_size_nm_xyz=validation.VoxelSizeNm(5, 5, 5),
                layers=[validation.LayerInput(name="img", kind="image", source_dir=str(src))],
            )
            with patch.dict(os.environ, {"FASTFIB_KEEP_FAILED_NEUROGLANCER_STAGING": "bogus"}):
                with self.assertRaisesRegex(ValueError, "FASTFIB_KEEP_FAILED_NEUROGLANCER_STAGING"):
                    convert.convert_dataset(req, library_root=lib, allowed_roots=[root])

            real_lib = root / "real_lib"
            real_lib.mkdir()
            sym_lib = root / "sym_lib"
            sym_lib.symlink_to(real_lib)
            with patch("fastfib_server.neuroglancer.manifest.default_library_root", return_value=sym_lib):
                with patch(
                    "fastfib_server.neuroglancer.covers.read_dataset_manifests", return_value=([], [])
                ) as read_m:
                    covers.main([])
                    self.assertEqual(read_m.call_args.args[0], real_lib)

    def test_low_align_api_detects_same_directory_via_trailing_slash_or_symlink(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            d = root / "det"
            d.mkdir()
            tifffile.imwrite(d / "000.tif", np.zeros((4, 4), dtype=np.uint8))
            link = root / "det_link"
            link.symlink_to(d)
            with patch("fastfib_server.fs_roots.configured_fs_roots", return_value=FsRoots(roots=[root], invalid=[])):
                body = align_api.validate_align_datasets_endpoint(
                    align_api.ValidateAlignDatasetsRequest(
                        pairs=[{"primary_dir": str(d) + "/", "secondary_dir": str(link)}],
                        consumer="align",
                    )
                )
            self.assertFalse(body["valid"])
            self.assertTrue(any("must be different" in r for r in body["pairs"][0]["reasons"]))

    def test_low_tiff_inspection_cache_invalidates_on_in_place_edit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            p = root / "000.tif"
            tifffile.imwrite(p, np.zeros((4, 4), dtype=np.uint8))
            key1 = tiff_inspection._stack_cache_key([p])
            # Rewrite in place with different shape/size without changing directory entries.
            tifffile.imwrite(p, np.zeros((8, 8), dtype=np.uint8))
            key2 = tiff_inspection._stack_cache_key([p])
            self.assertNotEqual(key1, key2)

    def test_low_fs_api_mtime_desc_keeps_none_last(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            items = [
                {"name": "old", "path": str(root / "old"), "isDir": True, "isSymlink": False, "mtimeMs": 100},
                {"name": "new", "path": str(root / "new"), "isDir": True, "isSymlink": False, "mtimeMs": 200},
                {"name": "missing", "path": str(root / "missing"), "isDir": True, "isSymlink": False, "mtimeMs": None},
            ]
            with (
                patch("fastfib_server.fs_api._require_allowed_dir", return_value=(root, root)),
                patch("fastfib_server.fs_api._get_children_cached", return_value=items),
            ):
                resp = fs_api.fs_list(path=str(root), sort="mtime", order="desc")
            self.assertEqual([i["name"] for i in resp["items"]], ["new", "old", "missing"])

    def test_low_access_token_allows_cors_preflight_options_on_neuroglancer_serve(self) -> None:
        app = FastAPI()
        access.install_access_token(app)

        @app.options("/api/neuroglancer/serve/{rest:path}")
        def _opt(rest: str):
            _ = rest
            from fastapi.responses import Response

            return Response(status_code=204, headers=serve.cors_headers())

        client = TestClient(app)
        with patch.dict(
            os.environ,
            {"FASTFIB_ACCESS_TOKEN": "secret-token", "FASTFIB_NEUROGLANCER_CORS_ORIGIN": "https://example.org"},
        ):
            r = client.options("/api/neuroglancer/serve/ds1/zarr.json")
            self.assertEqual(r.status_code, 204)
            self.assertEqual(r.headers.get("access-control-allow-origin"), "https://example.org")
            # Non-OPTIONS still requires token.
            r_get = client.get("/api/neuroglancer/serve/ds1/zarr.json")
            self.assertEqual(r_get.status_code, 403)

    def test_low_records_hand_over_cleans_leftover_part_symlink(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            save = Path(tmp).resolve()
            dirs = records.replace_records(save, ["a", "b", "c"], overwrite=True)
            shared = dirs[0] / "shared"
            shared.mkdir()
            (shared / "file.txt").write_text("hi")
            records.share(dirs[0], "shared", dirs)
            # Leave a stale .part symlink in record c (pointing outside record a) before handing over.
            stale = dirs[2] / "shared.part"
            stale.symlink_to(save / "nonexistent_target")
            records._hand_over(dirs[0], records.records_root(save), {"a"})
            self.assertTrue((dirs[1] / "shared" / "file.txt").is_file())
            self.assertTrue((dirs[2] / "shared").is_symlink())
            self.assertFalse(stale.is_symlink())
            self.assertFalse(stale.exists())


if __name__ == "__main__":
    unittest.main()
