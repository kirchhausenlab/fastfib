from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi import HTTPException

from fastfib.outputs import claim_output, marked_kind
from fastfib_server import alignment_settings, jobs_api
from fastfib_server.fs_roots import FsRoots


class DummyThread:
    def __init__(self, target, name, daemon, args) -> None:
        self.name = name

    def start(self) -> None:
        pass


def _flag(cmd: list[str], name: str) -> str:
    return cmd[cmd.index(name) + 1]


def _finished_run(warnings: dict[str, int] | None = None):
    """Stands in for the alignment subprocess: writes the status record a finished run leaves."""

    def run(_job, _label, cmd, _env, _cwd):
        status = {"status": "complete_with_warnings" if any((warnings or {}).values()) else "complete"}
        status["warnings"] = warnings or {}
        Path(_flag(cmd, "--output")).mkdir(parents=True, exist_ok=True)
        (Path(_flag(cmd, "--output")) / "status.json").write_text(json.dumps(status))

    return run


class AlignJobTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name).resolve()
        for name in ("save", "InLens", "ESB"):
            (self.root / name).mkdir()
        self.job_ids: list[str] = []

    def tearDown(self) -> None:
        for job_id in self.job_ids:
            jobs_api._jobs.pop(job_id, None)
        self.tmp.cleanup()

    def start(self, options: dict | None = None, pair: dict | None = None, **changes):
        payload = {
            "save_dir": str(self.root / "save"),
            "pairs": [
                {
                    "primary_dir": str(self.root / "InLens"),
                    "secondary_dir": str(self.root / "ESB"),
                    "primary_output_name": "InLens_aligned",
                    "secondary_output_name": "ESB_aligned",
                    **(pair or {}),
                }
            ],
            "options": {"xy_nm": 5, **(options or {})},
            "overwrite": False,
            **changes,
        }
        configured = FsRoots(roots=[self.root], invalid=[])
        with (
            patch("fastfib_server.fs_roots.configured_fs_roots", return_value=configured),
            patch(
                "fastfib_server.jobs_api.validate_datasets", return_value={"valid": True, "reasons": [], "datasets": []}
            ),
            patch("fastfib_server.jobs_api.threading.Thread", DummyThread),
            patch(
                "fastfib_server.alignment_settings.check_settings",
                side_effect=lambda values, *_args: dict(values),
            ),
            patch(
                "fastfib_server.jobs_api.get_nvidia_gpu_memory",
                return_value={"nvidiaSmiAvailable": True, "gpus": [{"index": i} for i in range(4)]},
            ),
        ):
            response = jobs_api.start_align_job(
                jobs_api.StartAlignJobRequest(**payload), x_fastfib_clientid="client-align-1234", queue=True
            )
        if response.status_code == 200:
            self.job_ids.extend(json.loads(response.body)["jobIds"])
        return response

    def job(self, response) -> jobs_api.AlignJobState:
        return jobs_api._jobs[json.loads(response.body)["jobId"]]

    def test_two_detectors_write_each_to_its_folder_with_a_run_record(self) -> None:
        job = self.job(self.start(options={"z_nm": 4.5}))
        pair = job.pairs[0]
        save = self.root / "save"
        self.assertEqual(pair["run_dir"], str(save / "fastfib" / "InLens_aligned" / "alignment"))
        self.assertEqual(
            pair["record_dirs"], [str(save / "fastfib" / name) for name in ("InLens_aligned", "ESB_aligned")]
        )
        cmd = jobs_api._align_command(job, pair)
        self.assertEqual(cmd[1:3], ["-m", "fastfib.commands.align"])
        self.assertEqual(_flag(cmd, "--primary"), str(self.root / "InLens"))
        self.assertEqual(_flag(cmd, "--secondary"), str(self.root / "ESB"))
        self.assertEqual(_flag(cmd, "--output"), pair["run_dir"])
        self.assertEqual(_flag(cmd, "--write"), "primary,secondary")
        self.assertEqual(_flag(cmd, "--output-primary"), str(save / "InLens_aligned"))
        self.assertEqual(_flag(cmd, "--output-secondary"), str(save / "ESB_aligned"))
        self.assertEqual((_flag(cmd, "--xy-nm"), _flag(cmd, "--z-nm")), ("5", "4.5"))
        self.assertIn("--allow-unresolved-rigid", cmd)
        for flag in (
            "--align-with",
            "--no-even",
            "--compression",
            "--rigid-only",
            "--no-multi-separation",
            "--no-band-correction",
            "--remove-lean",
            "--keep-clipped",
            "--setting",
            "--overwrite",
            "--resume",
            "--accelerator",
            "--workers",
            "--bits",
            "--window-quantiles",
        ):
            self.assertNotIn(flag, cmd)
        with patch(
            "fastfib_server.jobs_api._run_job_process",
            side_effect=_finished_run({"unresolved_rigid": 2, "deformations_withheld": 0}),
        ) as process:
            jobs_api._run_align_job(job)
        self.assertEqual(job.status, "completed", job.error)
        # Each output has a record; the run is in the first one, and the other links to it.
        self.assertEqual(marked_kind(save / "fastfib" / "InLens_aligned"), "record")
        self.assertEqual(marked_kind(save / "fastfib" / "ESB_aligned"), "record")
        link = save / "fastfib" / "ESB_aligned" / "alignment"
        self.assertEqual(os.readlink(link), "../InLens_aligned/alignment")
        self.assertTrue((link / "status.json").is_file())
        # Unmatched pairs do not fail the job; the run's warnings are listed with it.
        self.assertEqual(job.warnings, {"unresolved_rigid": 2})
        env = process.call_args.args[3]
        self.assertEqual(env["OMP_NUM_THREADS"], "1")
        # Without a GPU choice the job sees the GPUs the server sees.
        self.assertEqual(env.get("CUDA_VISIBLE_DEVICES"), os.environ.get("CUDA_VISIBLE_DEVICES"))

    def test_one_detector_and_every_option(self) -> None:
        job = self.job(
            self.start(
                options={
                    "even": False,
                    "compress": True,
                    "output_bits": 16,
                    "window_quantiles": [0.001, 0.999],
                    "deformations": False,
                    "multi_separation": False,
                    "band_correction": False,
                    "remove_lean": True,
                    "keep_clipped": True,
                    "gpu_indices": [1, 3],
                    "settings": {"separations": [2, 4], "acceptance_reduction": 0.2},
                },
                pair={
                    "secondary_dir": None,
                    "secondary_output_name": None,
                },
            )
        )
        cmd = jobs_api._align_command(job, job.pairs[0])
        self.assertNotIn("--secondary", cmd)
        self.assertEqual(_flag(cmd, "--write"), "primary")
        for flag in (
            "--no-even",
            "--compression",
            "--rigid-only",
            "--no-multi-separation",
            "--no-band-correction",
            "--remove-lean",
            "--keep-clipped",
            "--allow-unresolved-rigid",
        ):
            self.assertIn(flag, cmd)
        self.assertEqual(_flag(cmd, "--bits"), "16")
        quantiles = cmd[cmd.index("--window-quantiles") + 1 : cmd.index("--window-quantiles") + 3]
        self.assertEqual(quantiles, ["0.001", "0.999"])
        settings = [cmd[i + 1] for i, part in enumerate(cmd) if part == "--setting"]
        self.assertEqual(settings, ["separations=2,4", "acceptance_reduction=0.2"])
        with patch("fastfib_server.jobs_api._run_job_process", side_effect=_finished_run()) as process:
            jobs_api._run_align_job(job)
        self.assertEqual(job.status, "completed", job.error)
        self.assertEqual(job.warnings, {})
        self.assertEqual(process.call_args.args[3]["CUDA_VISIBLE_DEVICES"], "1,3")

    def test_aligning_on_one_detector_of_a_pair_and_writing_the_other(self) -> None:
        job = self.job(self.start(options={"align_with": "primary"}, pair={"primary_output_name": None}))
        cmd = jobs_api._align_command(job, job.pairs[0])
        self.assertEqual(_flag(cmd, "--align-with"), "primary")
        self.assertEqual(_flag(cmd, "--write"), "secondary")
        self.assertNotIn("--output-primary", cmd)
        self.assertEqual(job.pairs[0]["run_dir"], str(self.root / "save" / "fastfib" / "ESB_aligned" / "alignment"))

    def test_any_pixel_size_and_the_fine_fit_choice(self) -> None:
        job = self.job(self.start(options={"xy_nm": 2.5, "z_nm": 4, "fine_fit": True}))
        cmd = jobs_api._align_command(job, job.pairs[0])
        self.assertEqual((_flag(cmd, "--xy-nm"), _flag(cmd, "--z-nm")), ("2.5", "4"))
        self.assertIn("--fine-fit", cmd)
        job = self.job(self.start(options={"xy_nm": 0.123456789, "fine_fit": False}))
        cmd = jobs_api._align_command(job, job.pairs[0])
        self.assertEqual(_flag(cmd, "--xy-nm"), "0.123456789")
        self.assertIn("--no-fine-fit", cmd)
        job = self.job(self.start())
        self.assertNotIn("--fine-fit", jobs_api._align_command(job, job.pairs[0]))
        with self.assertRaises(Exception):
            self.start(options={"xy_nm": 0})

    def test_requests_that_cannot_run_are_refused(self) -> None:
        cases = [
            (
                {
                    "options": {"align_with": "secondary"},
                    "pair": {"secondary_dir": None, "secondary_output_name": None},
                },
                "secondary",
            ),
            ({"pair": {"primary_output_name": None, "secondary_output_name": ""}}, "at least one detector"),
            ({"options": {"gpu_indices": [7]}}, "GPU 7 not found"),
            ({"options": {"window_quantiles": [0.9, 0.1]}}, "Window quantiles"),
            (
                {
                    "pairs": [
                        {
                            "primary_dir": str(self.root / "InLens"),
                            "secondary_dir": str(self.root / "ESB"),
                            "primary_output_name": "a",
                            "secondary_output_name": "b",
                        },
                        {"primary_dir": str(self.root / "ESB"), "primary_output_name": "c"},
                    ]
                },
                "Set 2 has no secondary detector, but set 1 does.",
            ),
            ({"pair": {"secondary_output_name": "InLens_aligned"}}, "Duplicate"),
            ({"pair": {"primary_output_name": "fastfib"}}, "invalid output folder name"),
        ]
        for changes, message in cases:
            with self.subTest(message=message), self.assertRaises(HTTPException) as raised:
                self.start(
                    options=changes.get("options"),
                    pair=changes.get("pair"),
                    **{k: v for k, v in changes.items() if k not in ("options", "pair")},
                )
            self.assertIn(message, raised.exception.detail)

    def test_existing_outputs_need_consent(self) -> None:
        save = self.root / "save"
        (save / "ESB_aligned").mkdir()
        # A record whose output is gone is listed too: the new output replaces it.
        claim_output(save / "fastfib" / "InLens_aligned", "record")
        response = self.start()
        self.assertEqual(response.status_code, 409)
        conflicts = sorted((c["kind"], c["outputName"]) for c in json.loads(response.body)["conflicts"])
        self.assertEqual(conflicts, [("aligned", "ESB_aligned"), ("record", "fastfib/InLens_aligned")])
        replaced = self.job(self.start(overwrite=True))
        self.assertIn("--overwrite", jobs_api._align_command(replaced, replaced.pairs[0]))

    def test_a_folder_in_fastfib_that_is_not_a_record_is_refused(self) -> None:
        (self.root / "save" / "fastfib" / "ESB_aligned").mkdir(parents=True)
        (self.root / "save" / "fastfib" / "ESB_aligned" / "notes.txt").write_text("mine")
        with self.assertRaises(HTTPException) as raised:
            self.start(overwrite=True)
        self.assertIn("not written by FastFIB", raised.exception.detail)

    def test_an_output_the_alignment_did_not_write_leaves_the_records_alone(self) -> None:
        save = self.root / "save"
        job = self.job(self.start(overwrite=True))
        record = claim_output(save / "fastfib" / "InLens_aligned", "record")
        (record / "keep.txt").write_text("earlier run")
        # Made after the job was queued: the job finds it when it starts.
        (save / "ESB_aligned").mkdir()
        (save / "ESB_aligned" / "mine.tif").write_text("not FastFIB's")
        with patch("fastfib_server.jobs_api._run_job_process", side_effect=_finished_run()) as process:
            jobs_api._run_align_job(job)
        self.assertEqual(job.status, "failed")
        self.assertIn("not written by an alignment run", job.error)
        process.assert_not_called()
        self.assertTrue((record / "keep.txt").is_file())

    def test_the_alignment_marker_is_the_runners(self) -> None:
        from fastfib.alignment.runner import MARKER

        self.assertEqual(jobs_api.ALIGNMENT_MARKER, MARKER)

    def test_settings_are_checked_by_the_alignment_itself(self) -> None:
        spec = {item["name"]: item for item in alignment_settings.settings_spec()}
        self.assertEqual(spec["acceptance_reduction"]["default"], 0.1)
        self.assertEqual(spec["separations"]["kind"], "ints")

        def reject(message: str) -> Exception:
            return ValueError(message)

        self.assertEqual(alignment_settings.check_settings({"acceptance_reduction": 0.1}, reject), {})
        self.assertEqual(alignment_settings.check_settings({"vote_min": 2}, reject), {"vote_min": 2})
        with self.assertRaisesRegex(ValueError, "vote_min must be a positive integer"):
            alignment_settings.check_settings({"vote_min": 0}, reject)
        with self.assertRaisesRegex(ValueError, "Unknown alignment setting"):
            alignment_settings.check_settings({"nonsense": 1}, reject)


if __name__ == "__main__":
    unittest.main()
