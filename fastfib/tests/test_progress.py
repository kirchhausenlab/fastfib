from __future__ import annotations

import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
from omegaconf import OmegaConf

from fastfib.commands.preprocess import compute_mean_std, compute_stats
from fastfib.data import utils
from fastfib.progress import PREFIX, ProgressReporter, progress_line


def _records(text: str) -> list[dict]:
    return [json.loads(line[len(PREFIX) :]) for line in text.splitlines() if line.startswith(PREFIX)]


def _inference_section(run_dir: Path, **values):
    return OmegaConf.create(
        {
            "inference_dir": str(run_dir),
            "output_dir": "",
            "output_bits": 8,
            "compress": False,
            "max_save_workers": 2,
            **values,
        }
    )


class ProgressReporterTests(unittest.TestCase):
    def test_progress_lines_need_the_server_variable(self) -> None:
        out, err = io.StringIO(), io.StringIO()
        with patch.dict(os.environ, {}, clear=False), redirect_stdout(out), redirect_stderr(err):
            os.environ.pop("FASTFIB_PROGRESS_LINES", None)
            ProgressReporter()("fit", 1, 4)
        self.assertEqual(out.getvalue(), "")
        self.assertEqual(err.getvalue(), "fit: 1/4\n")

    def test_weighted_fraction_is_monotone_and_throttled(self) -> None:
        out = io.StringIO()
        with patch.dict(os.environ, {"FASTFIB_PROGRESS_LINES": "1"}), redirect_stdout(out):
            report = ProgressReporter(interval=3600, weights={"fit": 3, "proposals": 1, "proposals2": 1})
            report("fit", 0, 10)
            report("fit", 5, 10)  # throttled: same step, not finished
            report("fit", 10, 10)
            report("proposals2", 1, 2)
            report("proposals", 0, 4)  # an earlier step again never moves the fraction back
        records = _records(out.getvalue())
        self.assertEqual(
            [(r["stage"], r["done"]) for r in records],
            [("fit", 0), ("fit", 10), ("proposals2", 1), ("proposals", 0)],
        )
        self.assertEqual([r["fraction"] for r in records], [0.0, 0.6, 0.9, 0.9])

    def test_explicit_fraction_and_line_round_trip(self) -> None:
        out = io.StringIO()
        with patch.dict(os.environ, {"FASTFIB_PROGRESS_LINES": "1"}), redirect_stdout(out):
            ProgressReporter()("preprocess train 1/2", 3, 6, fraction=0.25)
        (line,) = out.getvalue().splitlines()
        self.assertTrue(line.startswith(PREFIX))
        self.assertEqual(
            json.loads(line[len(PREFIX) :]),
            {"stage": "preprocess train 1/2", "done": 3, "total": 6, "fraction": 0.25},
        )
        self.assertEqual(json.loads(progress_line("x", 1, 2)[len(PREFIX) :]), {"stage": "x", "done": 1, "total": 2})


class PreprocessStatisticsTests(unittest.TestCase):
    def test_fully_masked_slices_carry_no_weight_in_the_statistics(self) -> None:
        rng = np.random.default_rng(3)
        slices = [rng.integers(0, 255, size=(16, 16)).astype(np.uint8) for _ in range(3)]
        masked = np.full((16, 16), 255, dtype=np.uint8)
        with_mask = compute_mean_std([compute_stats(s) for s in slices] + [compute_stats(masked)])
        without = compute_mean_std([compute_stats(s) for s in slices])
        self.assertTrue(np.isfinite(with_mask).all())
        self.assertEqual(with_mask, without)
        values = np.concatenate([s[s != 255] for s in slices]).astype(np.float64)
        np.testing.assert_allclose(without, (values.mean(), values.std()), rtol=1e-12)
        with self.assertRaisesRegex(ValueError, "fully masked"):
            compute_mean_std([compute_stats(masked)])


class SaveDataTests(unittest.TestCase):
    def test_save_data_raises_the_first_failed_plane(self) -> None:
        def fail_on_plane_two(i, *args):
            if i == 2:
                raise OSError("disk full")

        seen = []
        with tempfile.TemporaryDirectory() as tmp, patch.object(utils, "save_plane", fail_on_plane_two):
            with self.assertRaisesRegex(OSError, "disk full"):
                utils.save_data(
                    _inference_section(Path(tmp)),
                    "output",
                    np.zeros((5, 4, 4)),
                    {},
                    {"min": 0.0, "max": 1.0},
                    progress=lambda *a: seen.append(a),
                )
        self.assertTrue(all(stage == "save" and total == 5 for stage, _, total in seen))

    def test_save_data_writes_planes_to_output_dir(self) -> None:
        written = []
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(utils, "save_plane", lambda i, plane, save_dir, *a: written.append(save_dir)),
        ):
            run_dir, output_dir = Path(tmp) / "run", Path(tmp) / "denoised"
            utils.save_data(
                _inference_section(run_dir, output_dir=str(output_dir)), "output", np.zeros((3, 4, 4)), {}, None
            )
            self.assertEqual(set(written), {output_dir})
            self.assertTrue(output_dir.is_dir())
            written.clear()
            utils.save_data(_inference_section(run_dir), "output", np.zeros((3, 4, 4)), {}, None)
            self.assertEqual(set(written), {run_dir / "output"})


if __name__ == "__main__":
    unittest.main()
