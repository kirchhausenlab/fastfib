from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from fastfib.alignment import deformation, depth, runner
from fastfib.alignment._kernels.regional_candidates import InsufficientSupport
from fastfib.alignment._kernels.smooth_stable import solve as smooth_solve
from fastfib.commands import align as align_cmd


class AlignmentGuardAndNumericsTests(unittest.TestCase):
    def test_depth_distances_interpolates_in_range_pairs_when_ruler_tail_flattens(self) -> None:
        # 5 slices, 1 lag=1; sideways ruler flattens at its last two shifts (0.2, 0.2).
        n = 5
        along = np.ones((n, 2), dtype=float)
        along[:, 1] = 0.6  # strictly inside [0.2, 1.0]
        # shape: (n, 2_directions, 4_shifts)
        sideways = np.zeros((n, 2, 4), dtype=float)
        sideways[:, :, 0] = 1.0
        sideways[:, :, 1] = 0.5
        sideways[:, :, 2] = 0.2
        sideways[:, :, 3] = 0.2  # flattened tail: curve[-2] - curve[-1] == 0
        shifts_px = np.array([0.0, 1.0, 2.0, 3.0])

        index, lag_of, wanted = depth._distances(along, sideways, [1], shifts_px)
        self.assertEqual(len(index), n - 1)
        self.assertTrue(np.all(lag_of == 1))
        np.testing.assert_allclose(wanted, 0.8, atol=1e-6)

    def test_deformation_near_respects_overridden_acceptance_thresholds(self) -> None:
        # Construct sums/counts giving a clean 0.05 reduction (below default SCREEN_FLOOR=0.07)
        # with high z across one band of 80 rows.
        rows = 80
        # sums shape: (rows, sides=2, methods=2 (rigid, field), parts=2)
        # Actually _band_table expects (rows, sides, channels, parts) Wait: check shape in deformation._near!
        # Let's build counts=(rows, 2) and sums=(rows, 2, 2, 2) -> Wait: check exact axes in _band_table.
        counts = np.full((rows, 2), 100.0)
        # sums[:, :, 0] = rigid error (channel 0 & 1?), check via _band_table directly.
        sums = np.zeros((rows, 2, 2, 2), dtype=float)
        # Rigid (index 0) error = 100, Field (index 1) error = 95 => reduction = 0.05 on channel 0?
        # Wait: let's inspect exact dimensions via calling _near with lowered FLOOR/MIN_Z.
        with (
            patch.object(deformation, "_band_table") as mock_table,
            patch.object(deformation, "_band_edges", return_value=np.array([0, rows])),
        ):
            reduction = np.full((2, 2, 2, 1), 0.05, dtype=float)
            z = np.full((2, 2, 2, 1), 1.5, dtype=float)
            mock_table.return_value = (reduction, z)

            self.assertFalse(deformation._near(sums, counts))
            with patch.object(deformation, "FLOOR", 0.04), patch.object(deformation, "MIN_Z", 1.0):
                self.assertTrue(deformation._near(sums, counts))

    def test_far_stage_catches_insufficient_support(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            (tmp / "checkpoints").mkdir()
            with (
                patch.object(runner, "_ROOT", tmp, create=True),
                patch.object(runner, "_corrected", return_value=[]),
                patch(
                    "fastfib.alignment._kernels.dense_selection.direct_shift", side_effect=InsufficientSupport("flat")
                ),
            ):
                runner._work("far4", 0, [0.0, 0.0])
            ckpt = json.loads((tmp / "checkpoints" / "far4-0000000.json").read_text())
            self.assertEqual(ckpt["result"], {"resolved": False, "reason": "insufficient_support"})

    def test_validate_claim_refuses_symlinks_and_foreign_folders_without_deleting_root(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            root = tmp / "run_root"
            root.mkdir()
            (root / "run.json").write_text(json.dumps({"format": 1}))
            (root / "sentinel.txt").write_text("keep")

            foreign = tmp / "foreign"
            foreign.mkdir()
            (foreign / "important.txt").write_text("do not delete")

            with self.assertRaisesRegex(ValueError, "not written by an alignment run"):
                runner._validate_claim(foreign, root, overwrite=True, resume=False)
            self.assertTrue((root / "sentinel.txt").exists())

            empty_dir = tmp / "empty"
            empty_dir.mkdir()
            # Empty directories are replaceable (consistent with fastfib.outputs.replace_problem).
            runner._validate_claim(empty_dir, root, overwrite=True, resume=False)

            symlink = tmp / "link_out"
            symlink.symlink_to(foreign)
            with self.assertRaisesRegex(ValueError, "symbolic link"):
                runner._validate_claim(symlink, root, overwrite=True, resume=False)

    def test_align_cli_z_nm_zero_does_not_fall_back_to_xy_nm_and_rejects_inf_or_bool(self) -> None:
        with patch.object(align_cmd, "align_dataset", side_effect=ValueError("z_nm invalid")) as mock_align:
            code = align_cmd.main(["--primary", "/tmp/d0", "--output", "/tmp/out", "--xy-nm", "5", "--z-nm", "0"])
            self.assertEqual(code, 1)
            self.assertEqual(mock_align.call_args.kwargs["z_nm"], 0.0)

        for bad_z in (0.0, -1.0, float("inf"), float("nan"), True):
            with self.subTest(z_nm=bad_z), self.assertRaisesRegex(ValueError, "z_nm"):
                runner.align_dataset(["/tmp/d0"], "/tmp/out", xy_nm=5.0, z_nm=bad_z)

    def test_smooth_stable_solve_handles_five_or_fewer_strips(self) -> None:
        # 4 strips -> point has length 8 (< 10); previously raised IndexError at index 10.
        centers = np.array([10.0, 30.0, 50.0, 70.0])
        radius = 2
        axis = np.arange(-radius, radius + 1, dtype=float)
        yy, xx = np.meshgrid(axis, axis, indexing="ij")
        # Positive score peak at (0, 0) per strip.
        scores = np.stack([np.exp(-0.2 * (xx**2 + yy**2)) for _ in centers], axis=0)
        shifts, detail = smooth_solve(scores, centers, radius=radius)
        self.assertEqual(shifts.shape, (4, 2))
        self.assertTrue(np.all(np.isfinite(shifts)))
        self.assertIn("success", detail)


if __name__ == "__main__":
    unittest.main()
