"""Regression tests for the standalone fibsem-fiji edge-transition port."""

from __future__ import annotations

import csv
from dataclasses import replace
import importlib.util
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import tifffile

sys.path.insert(0, str(Path(__file__).resolve().parent))

from edge_transition import (
    EdgeTransitionParameters,
    analyze_edge_transitions,
    analyze_edge_transitions_at_fixed_geometry,
    fit_centered_ellipse,
    fixed_geometry_valid_result,
    normalize_roi,
)
from edge_transition_io import (
    _sample_plane_indices,
    analyze_tiff_files,
    combine_edge_transition_results,
    discover_tiff_files,
)


def _upstream_reference_image() -> np.ndarray:
    """Deterministic diagonal edge used with the released v1.6.1 JAR."""

    height, width = 112, 128
    y, x = np.mgrid[:height, :width]
    signed_distance = x + 0.55 * y - 75.3
    return np.asarray(
        100.0 + 800.0 / (1.0 + np.exp(-signed_distance / 1.8)) + 3.0 * np.sin(0.17 * x) + 2.0 * np.cos(0.11 * y),
        dtype=np.float32,
    )


class UpstreamParityTests(unittest.TestCase):
    """Expected values were emitted by fibsem-fiji v1.6.1's released JAR."""

    def setUp(self) -> None:
        self.parameters = EdgeTransitionParameters(neighbor_exclusion_radius=9.0)
        self.result = analyze_edge_transitions(
            _upstream_reference_image(),
            self.parameters,
            roi=(7, 5, 110, 96),
        )

    def test_counts_point_order_and_statistics_match_upstream(self) -> None:
        self.assertEqual(self.result.initial_edge_count, 45)
        self.assertEqual(self.result.selected_edge_count, 8)
        self.assertEqual(self.result.analyzed_count, 8)
        self.assertEqual(self.result.valid_count, 8)
        np.testing.assert_array_equal(
            self.result.x_selected,
            [32, 27, 37, 21, 59, 43, 54, 48],
        )
        np.testing.assert_array_equal(
            self.result.y_selected,
            [61, 70, 52, 81, 12, 41, 21, 32],
        )
        self.assertAlmostEqual(
            self.result.mean_transition_px,
            1.7074139869974305,
            places=15,
        )
        self.assertAlmostEqual(
            self.result.std_transition_px,
            0.0026899257214303943,
            places=15,
        )
        self.assertAlmostEqual(
            self.result.min_transition_px,
            1.7036783556736306,
            places=15,
        )
        self.assertAlmostEqual(
            self.result.max_transition_px,
            1.7107732950827040,
            places=15,
        )

    def test_transition_values_and_directions_match_upstream(self) -> None:
        np.testing.assert_allclose(
            self.result.transition_distances_px,
            [
                1.7098963131127420,
                1.7107732950827040,
                1.7073402213144595,
                1.7099513398632151,
                1.7078512346797647,
                1.7051094009728183,
                1.7047117352801104,
                1.7036783556736306,
            ],
            rtol=0.0,
            atol=5e-15,
        )
        np.testing.assert_allclose(
            self.result.cos_x_selected,
            [
                0.87658551566417500,
                0.87660019643116940,
                0.87508421500611220,
                0.87468030309814250,
                0.87585422269963180,
                0.87300730228420650,
                0.87421992170261840,
                0.87265993599166260,
            ],
            rtol=0.0,
            atol=5e-16,
        )
        np.testing.assert_allclose(
            self.result.cos_y_selected,
            [
                0.48124616728606073,
                0.48121930689966386,
                0.48397065683329166,
                0.48470027182334713,
                0.48257580554219776,
                0.48770708607845814,
                0.48553012421268327,
                0.48832839141616110,
            ],
            rtol=0.0,
            atol=5e-16,
        )

    def test_bilinear_profile_matches_upstream(self) -> None:
        expected_first_profile = [
            99.752006593394820,
            100.54072520781230,
            101.96472598864152,
            104.47849256372180,
            109.30492901988187,
            117.98764963591694,
            133.92024170117725,
            161.34937452580806,
            208.16699296779157,
            279.39300807666490,
            380.45251312347557,
            502.13903808593750,
            623.79328340841400,
            724.77688336914990,
            795.87296755665440,
            842.51998095293410,
            869.73127939556150,
            885.41141762074120,
            893.80410469342610,
            898.31458732981830,
            900.48537630419900,
            901.55332489984140,
            901.97632155612770,
            902.02756080427500,
            901.85316878565050,
        ]
        np.testing.assert_allclose(
            self.result.intensity_profiles[0],
            expected_first_profile,
            rtol=0.0,
            atol=5e-13,
        )
        np.testing.assert_array_equal(
            self.result.distance_axis_px(),
            np.arange(-11, 14),
        )

    def test_roi_coordinates_match_fiji_and_full_image_coordinates_are_available(
        self,
    ) -> None:
        self.assertEqual(self.result.roi, (7, 5, 110, 96))
        np.testing.assert_array_equal(
            self.result.x_image,
            self.result.x_selected + 7,
        )
        np.testing.assert_array_equal(
            self.result.y_image,
            self.result.y_selected + 5,
        )

    @unittest.skipUnless(importlib.util.find_spec("scipy"), "scipy is not installed")
    def test_directional_ellipse_matches_upstream_optimizer_solution(self) -> None:
        ellipse = fit_centered_ellipse(self.result)
        self.assertIsNotNone(ellipse)
        assert ellipse is not None
        # Apache Commons Math and SciPy converge to the same solution; their
        # stopping criteria differ at roughly the eighth decimal place.
        self.assertAlmostEqual(ellipse.semi_major_px, 1.7279379282279597, places=7)
        self.assertAlmostEqual(ellipse.semi_minor_px, 0.5671852691049145, places=7)
        self.assertAlmostEqual(ellipse.angle_rad, -2.689898343947998, places=7)
        self.assertAlmostEqual(ellipse.ellipticity, 0.6717559931758799, places=7)


class EdgeCaseTests(unittest.TestCase):
    def test_uniform_image_returns_the_upstream_empty_result(self) -> None:
        result = analyze_edge_transitions(
            np.full((64, 64), 17, dtype=np.uint16),
            EdgeTransitionParameters(),
        )
        self.assertEqual(result.initial_edge_count, 0)
        self.assertEqual(result.selected_edge_count, 0)
        self.assertEqual(result.valid_count, 0)
        self.assertEqual(result.mean_transition_px, 0.0)
        self.assertEqual(result.std_transition_px, 0.0)
        self.assertTrue(math.isnan(result.gradient_threshold_absolute))

    def test_non_finite_pixels_are_refused_instead_of_reporting_no_edges(self) -> None:
        image = _upstream_reference_image().astype(np.float32)
        clean = analyze_edge_transitions(image, EdgeTransitionParameters(neighbor_exclusion_radius=9.0))
        self.assertGreater(clean.valid_count, 0)
        for bad_value in (np.nan, np.inf, -np.inf):
            with self.subTest(value=bad_value):
                broken = image.copy()
                broken[40, 50] = bad_value
                with self.assertRaisesRegex(ValueError, "1 NaN or infinite pixel"):
                    analyze_edge_transitions(broken, EdgeTransitionParameters(neighbor_exclusion_radius=9.0))
                with self.assertRaisesRegex(ValueError, "1 NaN or infinite pixel"):
                    analyze_edge_transitions_at_fixed_geometry(
                        broken,
                        clean.x_selected,
                        clean.y_selected,
                        clean.cos_x_selected,
                        clean.cos_y_selected,
                        EdgeTransitionParameters(neighbor_exclusion_radius=9.0),
                    )
        # Only the analysed region counts: a bad pixel outside the ROI does not stop the analysis.
        broken = image.copy()
        broken[0, 0] = np.nan
        inside = analyze_edge_transitions(
            broken, EdgeTransitionParameters(neighbor_exclusion_radius=9.0), roi=(7, 5, 110, 96)
        )
        self.assertGreater(inside.valid_count, 0)

    def test_an_ellipse_fit_that_did_not_converge_is_no_fit(self) -> None:
        from types import SimpleNamespace
        from unittest.mock import patch

        result = analyze_edge_transitions(
            _upstream_reference_image(), EdgeTransitionParameters(neighbor_exclusion_radius=9.0)
        )
        self.assertIsNotNone(fit_centered_ellipse(result))
        # The optimizer stops at its evaluation limit, wherever the search is.
        stopped = SimpleNamespace(success=False, status=0, x=np.array([3.0, 2.0, 0.5]))
        with patch("scipy.optimize.least_squares", return_value=stopped):
            self.assertIsNone(fit_centered_ellipse(result))

    def test_roi_validation_uses_xy_width_height(self) -> None:
        self.assertEqual(normalize_roi((3, 4, 10, 11), (20, 30)), (3, 4, 10, 11))
        with self.assertRaises(ValueError):
            normalize_roi((25, 4, 10, 11), (20, 30))
        with self.assertRaises(ValueError):
            normalize_roi((3, 4, 0, 11), (20, 30))

    def test_input_folder_discovers_only_tif_and_tiff_files(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            folder = Path(temporary_directory)
            (folder / "b.TIFF").touch()
            (folder / "a.tif").touch()
            (folder / "ignored.png").touch()
            (folder / "nested").mkdir()
            (folder / "nested" / "not_recursive.tif").touch()

            discovered = discover_tiff_files(folder)

        self.assertEqual([path.name for path in discovered], ["a.tif", "b.TIFF"])

    def test_secondary_filename_mismatch_is_rejected_before_output(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            primary = root / "primary"
            secondary = root / "secondary"
            output = root / "output"
            primary.mkdir()
            secondary.mkdir()
            image = np.zeros((32, 32), dtype=np.uint8)
            tifffile.imwrite(primary / "a.tif", image)
            tifffile.imwrite(primary / "b.tif", image)
            tifffile.imwrite(secondary / "a.tif", image)

            with self.assertRaisesRegex(ValueError, "Missing"):
                analyze_tiff_files(
                    discover_tiff_files(primary),
                    output,
                    EdgeTransitionParameters(),
                    secondary_datasets={"secondary": secondary},
                    max_workers=1,
                )
            self.assertFalse(output.exists())

    def test_secondary_shape_mismatch_is_rejected_before_output(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            primary = root / "primary"
            secondary = root / "secondary"
            output = root / "output"
            primary.mkdir()
            secondary.mkdir()
            tifffile.imwrite(
                primary / "a.tif",
                np.zeros((32, 32), dtype=np.uint8),
            )
            tifffile.imwrite(
                primary / "b.tif",
                np.zeros((32, 32), dtype=np.uint8),
            )
            tifffile.imwrite(
                secondary / "a.tif",
                np.zeros((32, 32), dtype=np.uint8),
            )
            tifffile.imwrite(
                secondary / "b.tif",
                np.zeros((31, 32), dtype=np.uint8),
            )

            with self.assertRaisesRegex(ValueError, "selected shapes"):
                analyze_tiff_files(
                    discover_tiff_files(primary),
                    output,
                    EdgeTransitionParameters(),
                    secondary_datasets={"secondary": secondary},
                    max_workers=1,
                    max_planes=1,
                )
            self.assertFalse(output.exists())

    def test_max_planes_must_be_a_positive_integer(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            input_path = root / "a.tif"
            output = root / "output"
            tifffile.imwrite(input_path, np.zeros((32, 32), dtype=np.uint8))

            for invalid in (0, -1, 1.5, True):
                with self.subTest(max_planes=invalid):
                    with self.assertRaises((TypeError, ValueError)):
                        analyze_tiff_files(
                            [input_path],
                            output,
                            EdgeTransitionParameters(),
                            max_workers=1,
                            max_planes=invalid,
                        )
            self.assertFalse(output.exists())

    def test_random_seed_must_be_a_nonnegative_integer(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            input_path = root / "a.tif"
            output = root / "output"
            tifffile.imwrite(input_path, np.zeros((32, 32), dtype=np.uint8))

            for invalid in (-1, 1.5, True):
                with self.subTest(random_seed=invalid):
                    with self.assertRaises((TypeError, ValueError)):
                        analyze_tiff_files(
                            [input_path],
                            output,
                            EdgeTransitionParameters(),
                            max_workers=1,
                            max_planes=1,
                            random_seed=invalid,
                        )
            self.assertFalse(output.exists())

    def test_plane_sampling_is_reproducible_uniform_and_sorted(self) -> None:
        first = _sample_plane_indices(20, 6, 12345)
        repeated = _sample_plane_indices(20, 6, 12345)
        different = _sample_plane_indices(20, 6, 54321)

        np.testing.assert_array_equal(first, repeated)
        self.assertEqual(first.size, 6)
        self.assertEqual(np.unique(first).size, 6)
        self.assertTrue(np.all(first[:-1] < first[1:]))
        self.assertFalse(np.array_equal(first, different))
        np.testing.assert_array_equal(
            _sample_plane_indices(4, None, 12345),
            np.arange(4),
        )
        np.testing.assert_array_equal(
            _sample_plane_indices(4, 4, 12345),
            np.arange(4),
        )


class FixedGeometryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.image = _upstream_reference_image()
        self.parameters = EdgeTransitionParameters(neighbor_exclusion_radius=9.0)
        self.roi = (7, 5, 110, 96)
        self.primary = analyze_edge_transitions(
            self.image,
            self.parameters,
            roi=self.roi,
        )

    def test_primary_geometry_reproduces_primary_measurements_exactly(self) -> None:
        fixed = analyze_edge_transitions_at_fixed_geometry(
            self.image,
            self.primary.x_selected,
            self.primary.y_selected,
            self.primary.cos_x_selected,
            self.primary.cos_y_selected,
            self.parameters,
            roi=self.roi,
        )
        valid = fixed_geometry_valid_result(fixed)

        self.assertEqual(fixed.reference_count, self.primary.valid_count)
        self.assertEqual(fixed.valid_count, self.primary.valid_count)
        np.testing.assert_array_equal(fixed.error_flags, 0)
        np.testing.assert_array_equal(
            fixed.transition_distances_px,
            self.primary.transition_distances_px,
        )
        np.testing.assert_array_equal(
            fixed.intensity_profiles,
            self.primary.intensity_profiles,
        )
        np.testing.assert_array_equal(
            valid.transition_distances_px,
            self.primary.transition_distances_px,
        )
        np.testing.assert_array_equal(
            valid.intensity_profiles,
            self.primary.intensity_profiles,
        )

    def test_failed_secondary_rows_keep_profiles_and_error_flags(self) -> None:
        fixed = analyze_edge_transitions_at_fixed_geometry(
            np.full_like(self.image, 17),
            self.primary.x_selected,
            self.primary.y_selected,
            self.primary.cos_x_selected,
            self.primary.cos_y_selected,
            self.parameters,
            roi=self.roi,
        )

        self.assertEqual(fixed.reference_count, self.primary.valid_count)
        self.assertEqual(fixed.valid_count, 0)
        # A uniform image has no local intensity range: both threshold criteria fail (1 + 2).
        np.testing.assert_array_equal(
            fixed.error_flags,
            np.full(self.primary.valid_count, 3, dtype=np.int64),
        )
        self.assertTrue(np.all(np.isnan(fixed.transition_distances_px)))
        self.assertTrue(np.all(np.isfinite(fixed.intensity_profiles)))

    def test_a_uniform_secondary_is_rejected_whatever_the_transition_limits(self) -> None:
        # Without a lower transition limit, a flat profile used to pass as a zero-width transition.
        parameters = replace(self.parameters, transition_low_limit=0.0)
        primary = analyze_edge_transitions(self.image, parameters, roi=self.roi)
        self.assertGreater(primary.valid_count, 0)
        fixed = analyze_edge_transitions_at_fixed_geometry(
            np.full_like(self.image, 17),
            primary.x_selected,
            primary.y_selected,
            primary.cos_x_selected,
            primary.cos_y_selected,
            parameters,
            roi=self.roi,
        )
        self.assertEqual(fixed.valid_count, 0)
        np.testing.assert_array_equal(fixed.error_flags, 3)
        self.assertTrue(np.all(np.isnan(fixed.transition_distances_px)))


class PooledAnalysisTests(unittest.TestCase):
    def test_combination_uses_transition_level_weighting(self) -> None:
        first_image = _upstream_reference_image()
        second_image = (np.roll(first_image, 1, axis=1) + 2.0 * first_image + np.roll(first_image, -1, axis=1)) / 4.0
        parameters = EdgeTransitionParameters(neighbor_exclusion_radius=9.0)
        first = analyze_edge_transitions(
            first_image,
            parameters,
            roi=(7, 5, 110, 96),
        )
        second = analyze_edge_transitions(
            second_image,
            parameters,
            roi=(7, 5, 90, 80),
        )

        pooled = combine_edge_transition_results([first, second])
        expected_transitions = np.concatenate([first.transition_distances_px, second.transition_distances_px])

        self.assertEqual((first.valid_count, second.valid_count), (8, 5))
        self.assertEqual(pooled.valid_count, 13)
        self.assertEqual(
            pooled.initial_edge_count,
            first.initial_edge_count + second.initial_edge_count,
        )
        self.assertEqual(
            pooled.selected_edge_count,
            first.selected_edge_count + second.selected_edge_count,
        )
        np.testing.assert_array_equal(
            pooled.transition_distances_px,
            expected_transitions,
        )
        np.testing.assert_array_equal(
            pooled.intensity_profiles,
            np.concatenate(
                [first.intensity_profiles, second.intensity_profiles],
                axis=0,
            ),
        )
        self.assertAlmostEqual(
            pooled.mean_transition_px,
            float(np.mean(expected_transitions)),
            places=15,
        )
        self.assertAlmostEqual(
            pooled.std_transition_px,
            float(np.std(expected_transitions, ddof=1)),
            places=15,
        )
        equal_plane_mean = (first.mean_transition_px + second.mean_transition_px) / 2.0
        self.assertNotAlmostEqual(
            pooled.mean_transition_px,
            equal_plane_mean,
            places=8,
        )
        self.assertTrue(math.isnan(pooled.gradient_threshold_absolute))

    @unittest.skipUnless(
        importlib.util.find_spec("scipy") and importlib.util.find_spec("matplotlib"),
        "full export test requires scipy and matplotlib",
    )
    def test_parallel_and_sequential_exports_are_numerically_identical(self) -> None:
        first_image = _upstream_reference_image()
        second_image = (np.roll(first_image, 1, axis=1) + 2.0 * first_image + np.roll(first_image, -1, axis=1)) / 4.0
        parameters = EdgeTransitionParameters(
            neighbor_exclusion_radius=9.0,
            pixel_size_nm=2.0,
        )

        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            input_folder = root / "inputs"
            sequential_output = root / "sequential"
            parallel_output = root / "parallel"
            input_folder.mkdir()
            parallel_output.mkdir()
            first_path = input_folder / "first.tif"
            second_path = input_folder / "second.tiff"
            tifffile.imwrite(first_path, first_image)
            tifffile.imwrite(second_path, second_image)
            legacy_csv = parallel_output / "combined_edge_transitions.csv"
            legacy_csv.write_text("obsolete\n", encoding="utf-8")

            expected_first = analyze_edge_transitions(
                first_image,
                parameters,
                roi=(7, 5, 110, 96),
            )
            expected_second = analyze_edge_transitions(
                second_image,
                parameters,
                roi=(7, 5, 110, 96),
            )
            sequential = analyze_tiff_files(
                [first_path, second_path],
                sequential_output,
                parameters,
                roi=(7, 5, 110, 96),
                max_workers=1,
            )
            parallel = analyze_tiff_files(
                [first_path, second_path],
                parallel_output,
                parameters,
                roi=(7, 5, 110, 96),
                max_workers=2,
            )

            expected_names = {
                "combined_analysis_arrays.npz",
                "combined_intensity_profiles.png",
                "combined_summary.json",
                "combined_transition_directional_distribution.png",
                "combined_transition_histogram.png",
                "per_plane_summary.csv",
            }
            for output_folder in (sequential_output, parallel_output):
                self.assertEqual(
                    {path.name for path in output_folder.iterdir()},
                    expected_names,
                )
                self.assertTrue(all(path.is_file() for path in output_folder.iterdir()))
            self.assertFalse(legacy_csv.exists())
            self.assertEqual((sequential.worker_count, parallel.worker_count), (1, 2))
            self.assertEqual(sequential.plane_count, parallel.plane_count)
            self.assertEqual(sequential.common_valid_count, parallel.common_valid_count)
            self.assertEqual(
                parallel.common_valid_count,
                expected_first.valid_count + expected_second.valid_count,
            )
            self.assertEqual(
                sequential.mean_transition_px,
                parallel.mean_transition_px,
            )
            self.assertEqual(
                sequential.std_transition_px,
                parallel.std_transition_px,
            )
            self.assertIn("plane_analysis", sequential.timings_seconds)
            self.assertIn("plane_analysis", parallel.timings_seconds)

            with (parallel_output / "per_plane_summary.csv").open(
                newline="",
                encoding="utf-8",
            ) as handle:
                plane_rows = list(csv.DictReader(handle))
            self.assertEqual(len(plane_rows), 2)
            self.assertEqual(
                [row["source_filename"] for row in plane_rows],
                ["first.tif", "second.tiff"],
            )

            with (
                np.load(
                    sequential_output / "combined_analysis_arrays.npz",
                    allow_pickle=False,
                ) as sequential_arrays,
                np.load(
                    parallel_output / "combined_analysis_arrays.npz",
                    allow_pickle=False,
                ) as parallel_arrays,
            ):
                self.assertEqual(
                    set(sequential_arrays.files),
                    set(parallel_arrays.files),
                )
                for name in sequential_arrays.files:
                    np.testing.assert_array_equal(
                        sequential_arrays[name],
                        parallel_arrays[name],
                    )
                self.assertEqual(
                    parallel_arrays["intensity_profiles"].shape[0],
                    parallel.common_valid_count,
                )
                np.testing.assert_array_equal(
                    parallel_arrays["transition_plane_index"],
                    np.concatenate(
                        [
                            np.zeros(expected_first.valid_count, dtype=np.int64),
                            np.ones(expected_second.valid_count, dtype=np.int64),
                        ]
                    ),
                )
                np.testing.assert_array_equal(
                    parallel_arrays["plane_source_filename"],
                    ["first.tif", "second.tiff"],
                )

            with (parallel_output / "combined_summary.json").open(encoding="utf-8") as handle:
                summary = json.load(handle)
            self.assertEqual(summary["dataset"]["plane_count"], 2)
            self.assertEqual(
                summary["counts"]["common_valid_count"],
                parallel.common_valid_count,
            )
            self.assertEqual(
                summary["pooling"]["unit"],
                "common-valid edge transition",
            )
            self.assertEqual(summary["execution"]["worker_count"], 2)
            self.assertIn("plane_analysis", summary["execution"]["timings_seconds"])
            self.assertNotIn("transitions", summary["outputs"])

    @unittest.skipUnless(
        importlib.util.find_spec("scipy") and importlib.util.find_spec("matplotlib"),
        "full export test requires scipy and matplotlib",
    )
    def test_common_edge_intersection_reuses_primary_geometry_end_to_end(
        self,
    ) -> None:
        first_image = _upstream_reference_image()
        second_image = (np.roll(first_image, 1, axis=1) + 2.0 * first_image + np.roll(first_image, -1, axis=1)) / 4.0
        parameters = EdgeTransitionParameters(
            neighbor_exclusion_radius=9.0,
            pixel_size_nm=2.0,
        )

        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            primary_folder = root / "primary"
            secondary_folder = root / "secondary"
            partial_secondary_folder = root / "partial_secondary"
            output_folder = root / "outputs"
            sequential_output_folder = root / "outputs_sequential"
            primary_folder.mkdir()
            secondary_folder.mkdir()
            partial_secondary_folder.mkdir()
            for filename, image in (
                ("first.tif", first_image),
                ("second.tiff", second_image),
                ("third.tif", first_image),
            ):
                tifffile.imwrite(primary_folder / filename, image)
                tifffile.imwrite(secondary_folder / filename, image)
                tifffile.imwrite(
                    partial_secondary_folder / filename,
                    np.full_like(image, 17) if filename == "first.tif" else image,
                )

            analysis_kwargs = {
                "input_paths": discover_tiff_files(primary_folder),
                "parameters": parameters,
                "secondary_datasets": {
                    "copy": secondary_folder,
                    "partial": partial_secondary_folder,
                },
                "roi": (7, 5, 110, 96),
                "max_planes": 2,
            }
            sequential_result = analyze_tiff_files(
                output_folder=sequential_output_folder,
                max_workers=1,
                **analysis_kwargs,
            )
            result = analyze_tiff_files(
                output_folder=output_folder,
                max_workers=2,
                **analysis_kwargs,
            )

            self.assertEqual(sequential_result.common_valid_count, result.common_valid_count)
            self.assertEqual(
                sequential_result.primary_valid_candidate_count,
                result.primary_valid_candidate_count,
            )
            self.assertEqual(
                sequential_result.mean_transition_px,
                result.mean_transition_px,
            )
            self.assertEqual(
                sequential_result.std_transition_px,
                result.std_transition_px,
            )

            for relative_path in (
                Path("combined_analysis_arrays.npz"),
                Path("common_edge_selection.npz"),
                Path("secondary_copy/combined_analysis_arrays.npz"),
                Path("secondary_partial/combined_analysis_arrays.npz"),
            ):
                with (
                    np.load(
                        sequential_output_folder / relative_path,
                        allow_pickle=False,
                    ) as sequential_arrays,
                    np.load(
                        output_folder / relative_path,
                        allow_pickle=False,
                    ) as parallel_arrays,
                ):
                    self.assertEqual(
                        set(sequential_arrays.files),
                        set(parallel_arrays.files),
                    )
                    for name in sequential_arrays.files:
                        np.testing.assert_array_equal(
                            sequential_arrays[name],
                            parallel_arrays[name],
                        )

            self.assertEqual(result.validated_volume_shape_zyx, (3, 112, 128))
            self.assertEqual(result.available_plane_count, 3)
            self.assertEqual(result.requested_max_planes, 2)
            self.assertEqual(result.plane_count, 2)
            self.assertEqual(result.primary_valid_candidate_count, 16)
            self.assertEqual(result.common_valid_count, 8)
            self.assertEqual(result.common_excluded_count, 8)
            self.assertEqual(result.common_retention_fraction, 0.5)
            self.assertEqual(set(result.secondary_results), {"copy", "partial"})
            secondary = result.secondary_results["copy"]
            self.assertEqual(secondary.plane_count, 2)
            self.assertEqual(secondary.available_plane_count, 3)
            self.assertEqual(secondary.requested_max_planes, 2)
            self.assertEqual(secondary.reference_count, 16)
            self.assertEqual(secondary.individual_valid_count, 16)
            self.assertEqual(secondary.individual_failed_count, 0)
            self.assertEqual(secondary.common_valid_count, result.common_valid_count)
            self.assertEqual(secondary.common_excluded_count, 8)
            self.assertEqual(
                secondary.mean_transition_px,
                result.mean_transition_px,
            )
            self.assertEqual(
                secondary.std_transition_px,
                result.std_transition_px,
            )
            partial_secondary = result.secondary_results["partial"]
            self.assertEqual(partial_secondary.reference_count, 16)
            self.assertEqual(partial_secondary.individual_valid_count, 8)
            self.assertEqual(partial_secondary.individual_failed_count, 8)
            self.assertEqual(partial_secondary.common_valid_count, result.common_valid_count)
            self.assertEqual(partial_secondary.common_excluded_count, 8)
            self.assertEqual(
                partial_secondary.mean_transition_px,
                result.mean_transition_px,
            )
            self.assertEqual(
                partial_secondary.std_transition_px,
                result.std_transition_px,
            )

            expected_secondary_names = {
                "combined_analysis_arrays.npz",
                "combined_intensity_profiles.png",
                "combined_summary.json",
                "combined_transition_directional_distribution.png",
                "combined_transition_histogram.png",
                "per_plane_summary.csv",
            }
            secondary_output = output_folder / "secondary_copy"
            self.assertEqual(
                {path.name for path in secondary_output.iterdir()},
                expected_secondary_names,
            )
            self.assertTrue((output_folder / "datasets_summary.csv").is_file())
            self.assertTrue((output_folder / "common_edge_selection.npz").is_file())
            self.assertFalse((secondary_output / "combined_edge_transitions.csv").exists())
            partial_secondary_output = output_folder / "secondary_partial"
            self.assertEqual(
                {path.name for path in partial_secondary_output.iterdir()},
                expected_secondary_names,
            )

            with (
                np.load(
                    output_folder / "combined_analysis_arrays.npz",
                    allow_pickle=False,
                ) as primary_arrays,
                np.load(
                    secondary_output / "combined_analysis_arrays.npz",
                    allow_pickle=False,
                ) as secondary_arrays,
                np.load(
                    partial_secondary_output / "combined_analysis_arrays.npz",
                    allow_pickle=False,
                ) as partial_arrays,
            ):
                np.testing.assert_array_equal(
                    primary_arrays["primary_reference_index"],
                    np.arange(8, 16, dtype=np.int64),
                )
                for arrays in (secondary_arrays, partial_arrays):
                    for name in (
                        "primary_reference_index",
                        "transition_plane_index",
                        "x_roi",
                        "y_roi",
                        "x_image",
                        "y_image",
                        "normal_x",
                        "normal_y",
                        "transition_distances_px",
                        "intensity_profiles",
                    ):
                        np.testing.assert_array_equal(
                            arrays[name],
                            primary_arrays[name],
                        )
                np.testing.assert_array_equal(
                    primary_arrays["transition_plane_index"],
                    np.ones(8, dtype=np.int64),
                )

            with np.load(
                output_folder / "common_edge_selection.npz",
                allow_pickle=False,
            ) as selection:
                np.testing.assert_array_equal(
                    selection["dataset_labels"],
                    ["copy", "partial"],
                )
                np.testing.assert_array_equal(
                    selection["primary_reference_index"],
                    np.arange(16, dtype=np.int64),
                )
                expected_partial_mask = np.concatenate([np.zeros(8, dtype=bool), np.ones(8, dtype=bool)])
                np.testing.assert_array_equal(
                    selection["secondary_individual_valid_mask"],
                    np.stack(
                        [
                            np.ones(16, dtype=bool),
                            expected_partial_mask,
                        ]
                    ),
                )
                np.testing.assert_array_equal(
                    selection["common_valid_mask"],
                    expected_partial_mask,
                )
                np.testing.assert_array_equal(
                    selection["common_primary_reference_index"],
                    np.arange(8, 16, dtype=np.int64),
                )
                np.testing.assert_array_equal(
                    selection["secondary_error_flags"][1],
                    np.concatenate(
                        [
                            np.full(8, 3, dtype=np.uint8),
                            np.zeros(8, dtype=np.uint8),
                        ]
                    ),
                )

            with (output_folder / "datasets_summary.csv").open(
                newline="",
                encoding="utf-8",
            ) as handle:
                dataset_rows = list(csv.DictReader(handle))
            self.assertEqual(
                [row["dataset_label"] for row in dataset_rows],
                ["primary", "copy", "partial"],
            )
            self.assertEqual(
                [row["individual_valid_count"] for row in dataset_rows],
                ["16", "16", "8"],
            )
            self.assertEqual(
                [row["common_valid_count"] for row in dataset_rows],
                ["8", "8", "8"],
            )
            self.assertEqual(dataset_rows[0]["available_plane_count"], "3")
            self.assertEqual(dataset_rows[0]["requested_max_planes"], "2")

            with (output_folder / "per_plane_summary.csv").open(
                newline="",
                encoding="utf-8",
            ) as handle:
                primary_plane_rows = list(csv.DictReader(handle))
            self.assertEqual(
                [row["source_filename"] for row in primary_plane_rows],
                ["first.tif", "second.tiff"],
            )
            self.assertEqual(
                [row["primary_valid_candidate_count"] for row in primary_plane_rows],
                ["8", "8"],
            )
            self.assertEqual(
                [row["common_valid_count"] for row in primary_plane_rows],
                ["0", "8"],
            )
            self.assertEqual(primary_plane_rows[0]["mean_transition_px"], "")

            with (output_folder / "combined_summary.json").open(encoding="utf-8") as handle:
                primary_summary = json.load(handle)
            self.assertEqual(primary_summary["dataset"]["plane_count"], 2)
            self.assertEqual(
                primary_summary["dataset"]["available_plane_count"],
                3,
            )
            self.assertEqual(primary_summary["dataset"]["requested_max_planes"], 2)
            self.assertEqual(
                primary_summary["dataset"]["plane_sampling"],
                {
                    "method": "uniform_without_replacement",
                    "population_order": ("input path order, then page_indices order within each TIFF"),
                    "random_seed": 12345,
                    "selected_flattened_plane_indices": [0, 1],
                },
            )
            self.assertEqual(
                primary_summary["counts"]["primary_valid_candidate_count"],
                16,
            )
            self.assertEqual(primary_summary["counts"]["common_valid_count"], 8)

            with (secondary_output / "combined_summary.json").open(encoding="utf-8") as handle:
                secondary_summary = json.load(handle)
            geometry = secondary_summary["reference_geometry"]
            self.assertFalse(geometry["secondary_edge_detection"])
            self.assertFalse(geometry["contrast_polarity_adjustment"])
            self.assertEqual(
                secondary_summary["counts"]["reference_count"],
                16,
            )
            self.assertEqual(
                secondary_summary["counts"]["individual_valid_count"],
                16,
            )
            self.assertEqual(secondary_summary["counts"]["common_valid_count"], 8)
            self.assertEqual(secondary_summary["dataset"]["plane_count"], 2)
            self.assertEqual(
                secondary_summary["dataset"]["available_plane_count"],
                3,
            )
            self.assertEqual(
                secondary_summary["dataset"]["plane_sampling"],
                primary_summary["dataset"]["plane_sampling"],
            )

            with (partial_secondary_output / "combined_summary.json").open(encoding="utf-8") as handle:
                partial_summary = json.load(handle)
            self.assertEqual(partial_summary["counts"]["individual_valid_count"], 8)
            self.assertEqual(partial_summary["counts"]["common_valid_count"], 8)
            self.assertEqual(
                partial_summary["statistics"]["mean_transition_px"],
                result.mean_transition_px,
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
