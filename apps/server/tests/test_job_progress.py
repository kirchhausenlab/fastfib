from __future__ import annotations

import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace

from fastfib_server import jobs_api
from fastfib_server.job_progress import Stage, StageProgress, parse_progress_line


class ParseProgressLineTests(unittest.TestCase):
    def test_reads_progress_lines_and_ignores_others(self) -> None:
        self.assertEqual(
            parse_progress_line('FASTFIB_PROGRESS {"stage": "fit", "done": 3, "total": 10, "fraction": 0.4}'),
            {"stage": "fit", "done": 3, "total": 10, "fraction": 0.4},
        )
        # What a FastFIB process writes is what the server reads.
        from fastfib.progress import progress_line

        self.assertEqual(
            parse_progress_line(progress_line("preprocess train 1/2", 3, 6, fraction=0.25)),
            {"stage": "preprocess train 1/2", "done": 3, "total": 6, "fraction": 0.25},
        )
        self.assertEqual(
            parse_progress_line(progress_line("x", 1, 2)), {"stage": "x", "done": 1, "total": 2, "fraction": None}
        )
        self.assertIsNone(parse_progress_line("fit: 3/10"))
        self.assertIsNone(parse_progress_line("FASTFIB_PROGRESS not json"))
        self.assertIsNone(parse_progress_line('FASTFIB_PROGRESS {"stage": "fit"}'))


class StageProgressTests(unittest.TestCase):
    def test_weighted_fraction_and_stage_estimate(self) -> None:
        progress = StageProgress([Stage("Preprocess", kind="pre"), Stage("Inference", kind="inf", weight=3.0)])
        progress.start(0, now=0.0)
        progress.update({"stage": "preprocess", "done": 5, "total": 10, "fraction": None})
        self.assertAlmostEqual(progress.fraction(), 0.5 / 4)
        self.assertEqual(progress.step, "preprocess 5/10")
        self.assertAlmostEqual(progress.stage_eta_seconds(now=20.0), 20.0)
        # The inference has not run yet, so the whole job has no estimate.
        self.assertIsNone(progress.eta_seconds(now=20.0))
        progress.finish(now=40.0)
        progress.start(1, now=40.0)
        progress.update({"stage": "infer", "done": 1, "total": 4, "fraction": 0.25})
        self.assertAlmostEqual(progress.fraction(), (1 + 0.75) / 4)
        self.assertAlmostEqual(progress.eta_seconds(now=50.0), 30.0)

    def test_later_stages_of_a_finished_kind_use_its_duration(self) -> None:
        stages = [Stage(f"Inference {idx}", kind="inf") for idx in (1, 2, 3)]
        progress = StageProgress(stages)
        progress.start(0, now=0.0)
        progress.update({"stage": "infer", "done": 1, "total": 2, "fraction": None})
        # Same kind as the running stage: its projected duration stands in.
        self.assertAlmostEqual(progress.eta_seconds(now=10.0), 10.0 + 20.0 + 20.0)
        progress.finish(now=30.0)
        progress.start(1, now=30.0)
        progress.update({"stage": "infer", "done": 1, "total": 2, "fraction": None})
        self.assertAlmostEqual(progress.eta_seconds(now=40.0), 10.0 + 30.0)

    def test_step_weights_cover_a_process_with_several_steps(self) -> None:
        progress = StageProgress([Stage("Fine-tune", kind="ft", steps={"finetune.base": 100, "finetune.deblur": 300})])
        progress.start(0, now=0.0)
        progress.update({"stage": "finetune.base step", "done": 50, "total": 100, "fraction": None})
        self.assertAlmostEqual(progress.fraction(), 50 / 400)
        progress.update({"stage": "finetune.deblur step", "done": 150, "total": 300, "fraction": None})
        self.assertAlmostEqual(progress.fraction(), 250 / 400)
        # A restarted count never moves the fraction back.
        progress.update({"stage": "finetune.base step", "done": 1, "total": 100, "fraction": None})
        self.assertAlmostEqual(progress.fraction(), 250 / 400)

    def test_no_estimate_before_enough_progress(self) -> None:
        progress = StageProgress([Stage("Align", kind="align")])
        progress.start(0, now=0.0)
        progress.update({"stage": "fit", "done": 1, "total": 1000, "fraction": 0.001})
        self.assertIsNone(progress.stage_eta_seconds(now=100.0))
        progress.update({"stage": "fit", "done": 100, "total": 1000, "fraction": 0.1})
        self.assertIsNone(progress.stage_eta_seconds(now=2.0))


class RunJobProcessTests(unittest.TestCase):
    def test_progress_lines_update_the_job_and_stay_out_of_the_log(self) -> None:
        script = (
            "import os\n"
            "print('starting', flush=True)\n"
            "assert os.environ['FASTFIB_PROGRESS_LINES'] == '1'\n"
            'print(\'FASTFIB_PROGRESS {"stage": "fit", "done": 2, "total": 4, "fraction": 0.5}\', flush=True)\n'
            "print('done', flush=True)\n"
        )
        job = SimpleNamespace(
            lock=threading.Lock(),
            stop_event=threading.Event(),
            current=None,
            log_tail=[],
            processed=0,
            total=0,
            status="running",
            progress=None,
        )
        jobs_api._plan_stages(job, [Stage("Aligning", kind="align")])
        jobs_api._start_stage(job, 0)
        with tempfile.TemporaryDirectory() as tmp:
            jobs_api._run_job_process(job, "Aligning", [sys.executable, "-c", script], {}, Path(tmp))
        self.assertEqual(job.log_tail, ["starting", "done"])
        self.assertAlmostEqual(job.progress.fraction(), 0.5)
        self.assertEqual(jobs_api._progress_summary(job)["step"], "fit 2/4")


if __name__ == "__main__":
    unittest.main()
