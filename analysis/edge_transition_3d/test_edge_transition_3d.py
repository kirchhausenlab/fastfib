"""Tests for the standalone sampled isotropic 3D edge-transition analysis."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import tifffile

sys.path.insert(0, str(Path(__file__).resolve().parent))

from edge_transition_3d import (
    CropLayout,
    EdgeTransition3DParameters,
    UndefinedGradientDirectionError,
    analyze_edge_transitions_3d,
    analyze_edge_transitions_at_fixed_geometry_3d,
    compute_gradient_components_3d,
)
import edge_transition_3d
import edge_transition_3d_io
from edge_transition_3d_io import (
    analyze_volume_folders,
    generate_random_crop_specs,
    normalize_sampling_roi,
)


def _oblique_edge_volume(size: int, offset: float | None = None) -> np.ndarray:
    z, y, x = np.mgrid[:size, :size, :size]
    signed_distance = x + 0.55 * y + 0.2 * z - (float(offset) if offset is not None else 0.875 * size)
    return np.asarray(
        100.0 + 800.0 / (1.0 + np.exp(-signed_distance / 1.8)) + 3.0 * np.sin(0.17 * x) + 2.0 * np.cos(0.11 * y),
        dtype=np.float32,
    )


def _test_parameters() -> EdgeTransition3DParameters:
    return EdgeTransition3DParameters(
        neighbor_exclusion_radius=6.0,
        transition_high_limit=20.0,
    )


def _write_volume(folder: Path, volume: np.ndarray) -> None:
    folder.mkdir()
    for z_index, plane in enumerate(volume):
        tifffile.imwrite(folder / f"plane_{z_index:04d}.tif", plane)


class Core3DTests(unittest.TestCase):
    def test_default_layout_is_192_outer_and_128_core(self) -> None:
        layout = CropLayout()
        self.assertEqual(layout.crop_size, 192)
        self.assertEqual(layout.core_size, 128)
        self.assertEqual(layout.halo, 32)
        layout.validate(EdgeTransition3DParameters())

    def test_halo_holds_the_farthest_profile_sample_and_its_neighbor(self) -> None:
        # section_length 25 samples up to 13 voxels from a center: with a 13-voxel halo the last
        # sample of a center on the core's last voxel lands on the crop's last voxel, where trilinear
        # interpolation has no neighbor to read.
        parameters = EdgeTransition3DParameters(neighbor_exclusion_radius=5.0, subset_size=11)
        farthest = 13
        with self.assertRaisesRegex(ValueError, "requires at least 14"):
            CropLayout(crop_size=32 + 2 * farthest, core_size=32).validate(parameters)
        layout = CropLayout(crop_size=32 + 2 * (farthest + 1), core_size=32)
        layout.validate(parameters)

        rng = np.random.default_rng(0)
        volume = rng.random((layout.crop_size,) * 3, dtype=np.float32)
        last = np.array([layout.core_stop - 1])
        first = np.array([layout.core_start])
        for center, normal in ((last, 1.0), (first, -1.0), (last, -1.0), (first, 1.0)):
            for axis in range(3):
                normals = np.zeros((1, 3))
                normals[0, axis] = normal
                profiles = edge_transition_3d._sample_profiles_trilinear(
                    volume, center, center, center, normals, parameters.section_length
                )
                self.assertTrue(np.all(np.isfinite(profiles)))

        # In the refused layout that sample is not a complete one.
        short = CropLayout(crop_size=32 + 2 * farthest, core_size=32)
        center = np.array([short.core_stop - 1])
        profiles = edge_transition_3d._sample_profiles_trilinear(
            volume[: short.crop_size, : short.crop_size, : short.crop_size],
            center,
            center,
            center,
            np.array([[1.0, 0.0, 0.0]]),
            parameters.section_length,
        )
        self.assertTrue(np.isnan(profiles[0, -1]))

    def test_gradient_components_include_z(self) -> None:
        z, y, x = np.mgrid[:12, :13, :14]
        volume = np.asarray(2.0 * x + 3.0 * y + 5.0 * z, dtype=np.float32)
        gradient_x, gradient_y, gradient_z = compute_gradient_components_3d(volume)
        np.testing.assert_array_equal(gradient_x[1:-1, 1:-1, 1:-1], 2.0)
        np.testing.assert_array_equal(gradient_y[1:-1, 1:-1, 1:-1], 3.0)
        np.testing.assert_array_equal(gradient_z[1:-1, 1:-1, 1:-1], 5.0)

    def test_production_192_crop_smoke(self) -> None:
        size = 192
        y, x = np.ogrid[:size, :size]
        signed_distance = x + 0.55 * y - 145.0
        plane = np.asarray(
            100.0 + 800.0 / (1.0 + np.exp(-signed_distance / 1.8)),
            dtype=np.float32,
        )
        volume = np.broadcast_to(plane, (size, size, size)).copy()
        result = analyze_edge_transitions_3d(volume)
        self.assertGreater(result.valid_count, 100)
        self.assertTrue(np.all(result.z_selected >= 32))
        self.assertTrue(np.all(result.z_selected < 160))

    def test_oblique_surface_recovers_3d_normal_and_transition(self) -> None:
        volume = _oblique_edge_volume(64)
        result = analyze_edge_transitions_3d(
            volume,
            _test_parameters(),
            CropLayout(crop_size=64, core_size=32),
        )
        self.assertGreater(result.valid_count, 10)
        expected_normal = np.asarray([1.0, 0.55, 0.2], dtype=np.float64)
        expected_normal /= np.linalg.norm(expected_normal)
        measured_normal = np.mean(
            np.column_stack([result.normal_x, result.normal_y, result.normal_z]),
            axis=0,
        )
        np.testing.assert_allclose(measured_normal, expected_normal, atol=0.004)
        self.assertGreater(float(np.mean(result.transition_distances_voxels)), 1.65)
        self.assertLess(float(np.mean(result.transition_distances_voxels)), 1.75)
        self.assertTrue(np.all((result.x_selected >= 16) & (result.x_selected < 48)))
        self.assertTrue(np.all((result.y_selected >= 16) & (result.y_selected < 48)))
        self.assertTrue(np.all((result.z_selected >= 16) & (result.z_selected < 48)))

    def test_undefined_averaged_direction_rejects_crop_before_sampling(self) -> None:
        volume = _oblique_edge_volume(64)

        def zero_averaged_gradients(gradient_x, gradient_y, gradient_z, x, y, z, average_size):
            del gradient_x, gradient_y, gradient_z, y, z, average_size
            return np.zeros((x.size, 3), dtype=np.float64)

        with patch(
            "edge_transition_3d._average_gradients_at_centers",
            side_effect=zero_averaged_gradients,
        ):
            with self.assertRaises(UndefinedGradientDirectionError) as caught:
                analyze_edge_transitions_3d(
                    volume,
                    _test_parameters(),
                    CropLayout(crop_size=64, core_size=32),
                )
        self.assertGreater(caught.exception.undefined_direction_count, 0)

    def test_fixed_geometry_reproduces_identical_volume(self) -> None:
        parameters = _test_parameters()
        volume = _oblique_edge_volume(64)
        primary = analyze_edge_transitions_3d(
            volume,
            parameters,
            CropLayout(crop_size=64, core_size=32),
        )
        fixed = analyze_edge_transitions_at_fixed_geometry_3d(
            volume,
            primary.x_selected,
            primary.y_selected,
            primary.z_selected,
            primary.normal_x,
            primary.normal_y,
            primary.normal_z,
            parameters,
        )
        self.assertEqual(fixed.valid_count, primary.valid_count)
        np.testing.assert_array_equal(
            fixed.transition_distances_voxels,
            primary.transition_distances_voxels,
        )
        np.testing.assert_array_equal(fixed.intensity_profiles, primary.intensity_profiles)

    def test_uniform_secondary_rejects_every_reference(self) -> None:
        parameters = _test_parameters()
        primary = analyze_edge_transitions_3d(
            _oblique_edge_volume(64),
            parameters,
            CropLayout(crop_size=64, core_size=32),
        )
        fixed = analyze_edge_transitions_at_fixed_geometry_3d(
            np.full((64, 64, 64), 17.0, dtype=np.float32),
            primary.x_selected,
            primary.y_selected,
            primary.z_selected,
            primary.normal_x,
            primary.normal_y,
            primary.normal_z,
            parameters,
        )
        self.assertEqual(fixed.valid_count, 0)
        self.assertTrue(np.all(fixed.error_flags != 0))


class PlaneReadingTests(unittest.TestCase):
    def test_planes_are_read_with_the_byte_order_of_their_file(self) -> None:
        rng = np.random.default_rng(7)
        cases = {
            "uint16": rng.integers(0, 65536, size=(12, 14), dtype=np.uint16),
            "int16": rng.integers(-32768, 32768, size=(12, 14), dtype=np.int16),
            "float32": rng.normal(size=(12, 14)).astype(np.float32),
            "uint8": rng.integers(0, 256, size=(12, 14), dtype=np.uint8),
        }
        # A value whose two bytes swapped give another number (51037 would read as 24007).
        cases["uint16"][3, 4] = 51037
        with tempfile.TemporaryDirectory() as directory:
            for name, plane in cases.items():
                for byteorder in ("<", ">"):
                    for compression in (None, "zlib"):
                        with self.subTest(dtype=name, byteorder=byteorder, compression=compression):
                            path = Path(directory) / f"{name}_{ord(byteorder)}_{compression}.tif"
                            tifffile.imwrite(path, plane, byteorder=byteorder, compression=compression)
                            _, metadata = edge_transition_3d_io._inspect_plane(str(path))
                            # Uncompressed planes are mapped from the file; compressed ones are decoded.
                            self.assertEqual(metadata.memmap_offset is not None, compression is None)
                            region = edge_transition_3d_io._read_plane_region(
                                str(path),
                                shape_yx=metadata.shape_yx,
                                dtype_string=metadata.dtype_string,
                                memmap_offset=metadata.memmap_offset,
                                x_start=2,
                                y_start=1,
                                size=10,
                            )
                            np.testing.assert_array_equal(region, plane[1:11, 2:12].astype(np.float32))


class SamplingTests(unittest.TestCase):
    def test_random_crops_are_reproducible_and_inside_roi(self) -> None:
        roi = (100, 200, 300, 800, 900, 1000)
        first = generate_random_crop_specs(
            sampling_roi_xyzwhd=roi,
            crop_size=192,
            number_of_crops=20,
            random_seed=9182,
        )
        second = generate_random_crop_specs(
            sampling_roi_xyzwhd=roi,
            crop_size=192,
            number_of_crops=20,
            random_seed=9182,
        )
        self.assertEqual(first, second)
        self.assertEqual(len({(c.x_start, c.y_start, c.z_start) for c in first}), 20)
        for crop in first:
            self.assertGreaterEqual(crop.x_start, 100)
            self.assertGreaterEqual(crop.y_start, 200)
            self.assertGreaterEqual(crop.z_start, 300)
            self.assertLessEqual(crop.x_start + 192, 900)
            self.assertLessEqual(crop.y_start + 192, 1100)
            self.assertLessEqual(crop.z_start + 192, 1300)

    def test_sampling_roi_uses_xyz_width_height_depth(self) -> None:
        self.assertEqual(
            normalize_sampling_roi((7, 8, 9, 30, 40, 50), (100, 90, 80)),
            (7, 8, 9, 30, 40, 50),
        )
        with self.assertRaisesRegex(ValueError, "exceeds volume"):
            normalize_sampling_roi((70, 0, 0, 20, 20, 20), (100, 90, 80))


class EndToEndTests(unittest.TestCase):
    def test_rejected_crop_is_replaced_and_audited(self) -> None:
        size = 66
        primary_volume = _oblique_edge_volume(size, offset=57.0)

        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            primary_folder = root / "primary"
            output_folder = root / "output"
            _write_volume(primary_folder, primary_volume)

            original_analyzer = edge_transition_3d_io.analyze_edge_transitions_3d
            call_count = 0

            def reject_first_proposal_and_first_replacement(*args, **kwargs):
                nonlocal call_count
                call_count += 1
                if call_count in {1, 3}:
                    raise UndefinedGradientDirectionError(4 - call_count)
                return original_analyzer(*args, **kwargs)

            with patch.object(
                edge_transition_3d_io,
                "analyze_edge_transitions_3d",
                side_effect=reject_first_proposal_and_first_replacement,
            ):
                result = analyze_volume_folders(
                    primary_folder,
                    output_folder,
                    _test_parameters(),
                    sampling_roi=(0, 0, 0, size, size, size),
                    number_of_crops=2,
                    random_seed=11,
                    max_workers=1,
                    crop_size=64,
                    core_size=32,
                )

            self.assertEqual(result.crop_count, 2)
            self.assertEqual(result.crop_attempt_count, 4)
            self.assertEqual(result.rejected_crop_count, 2)

            with (output_folder / "crop_manifest.csv").open(newline="", encoding="utf-8") as handle:
                manifest = list(csv.DictReader(handle))
            self.assertEqual([row["crop_index"] for row in manifest], ["1", "3"])

            with (output_folder / "crop_attempts.csv").open(newline="", encoding="utf-8") as handle:
                attempts = list(csv.DictReader(handle))
            self.assertEqual(len(attempts), 4)
            self.assertEqual(
                [row["status"] for row in attempts],
                [
                    "rejected_undefined_gradient_direction",
                    "accepted",
                    "rejected_undefined_gradient_direction",
                    "accepted",
                ],
            )
            self.assertEqual(attempts[0]["undefined_direction_count"], "3")
            self.assertEqual(attempts[0]["final_accepted_proposal_index"], "3")
            self.assertEqual(attempts[2]["undefined_direction_count"], "1")
            self.assertEqual(attempts[2]["replacement_for_proposal_index"], "0")
            self.assertEqual(attempts[2]["final_accepted_proposal_index"], "3")
            self.assertEqual(attempts[3]["replacement_for_proposal_index"], "0")
            self.assertEqual(attempts[3]["accepted_crop_index"], "1")

            with (output_folder / "combined_summary.json").open(encoding="utf-8") as handle:
                summary = json.load(handle)
            self.assertEqual(summary["dataset"]["crop_count"], 2)
            self.assertEqual(summary["dataset"]["crop_attempt_count"], 4)
            self.assertEqual(summary["dataset"]["rejected_crop_count"], 2)
            self.assertEqual(summary["outputs"]["crop_attempts"], "crop_attempts.csv")

    def test_common_intersection_and_parallel_ordering(self) -> None:
        size = 66
        primary_volume = _oblique_edge_volume(size, offset=57.0)
        copy_volume = primary_volume.copy()
        partial_volume = primary_volume.copy()
        partial_volume[:33] = 17.0

        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            primary_folder = root / "primary"
            copy_folder = root / "copy"
            partial_folder = root / "partial"
            _write_volume(primary_folder, primary_volume)
            _write_volume(copy_folder, copy_volume)
            _write_volume(partial_folder, partial_volume)

            sequential_output = root / "output_sequential"
            output_folder = root / "output_parallel"
            analysis_kwargs = {
                "secondary_folders": {
                    "copy": copy_folder,
                    "partial": partial_folder,
                },
                "sampling_roi": (0, 0, 0, size, size, size),
                "number_of_crops": 2,
                "random_seed": 11,
                "crop_size": 64,
                "core_size": 32,
            }
            sequential_result = analyze_volume_folders(
                primary_folder,
                sequential_output,
                _test_parameters(),
                max_workers=1,
                **analysis_kwargs,
            )
            result = analyze_volume_folders(
                primary_folder,
                output_folder,
                _test_parameters(),
                max_workers=2,
                **analysis_kwargs,
            )

            self.assertEqual(
                sequential_result.primary_valid_candidate_count,
                result.primary_valid_candidate_count,
            )
            self.assertEqual(
                sequential_result.common_valid_count,
                result.common_valid_count,
            )
            self.assertEqual(
                sequential_result.mean_transition_voxels,
                result.mean_transition_voxels,
            )
            for relative_path in (
                Path("combined_analysis_arrays.npz"),
                Path("common_edge_selection.npz"),
                Path("secondary_copy/combined_analysis_arrays.npz"),
                Path("secondary_partial/combined_analysis_arrays.npz"),
            ):
                with (
                    np.load(sequential_output / relative_path, allow_pickle=False) as a,
                    np.load(output_folder / relative_path, allow_pickle=False) as b,
                ):
                    self.assertEqual(set(a.files), set(b.files))
                    for name in a.files:
                        np.testing.assert_array_equal(a[name], b[name])

            self.assertEqual(result.volume_shape_zyx, (size, size, size))
            self.assertEqual(result.crop_count, 2)
            self.assertGreater(result.primary_valid_candidate_count, 0)
            self.assertGreater(result.common_valid_count, 0)
            self.assertLess(
                result.common_valid_count,
                result.primary_valid_candidate_count,
            )
            self.assertEqual(set(result.secondary_results), {"copy", "partial"})
            self.assertEqual(
                result.secondary_results["copy"].individual_valid_count,
                result.primary_valid_candidate_count,
            )
            self.assertLess(
                result.secondary_results["partial"].individual_valid_count,
                result.primary_valid_candidate_count,
            )
            for secondary in result.secondary_results.values():
                self.assertEqual(secondary.common_valid_count, result.common_valid_count)

            with (
                np.load(
                    output_folder / "combined_analysis_arrays.npz",
                    allow_pickle=False,
                ) as primary_arrays,
                np.load(
                    output_folder / "secondary_copy" / "combined_analysis_arrays.npz",
                    allow_pickle=False,
                ) as copy_arrays,
                np.load(
                    output_folder / "secondary_partial" / "combined_analysis_arrays.npz",
                    allow_pickle=False,
                ) as partial_arrays,
            ):
                for arrays in (copy_arrays, partial_arrays):
                    for name in (
                        "primary_reference_index",
                        "transition_crop_index",
                        "x_crop",
                        "y_crop",
                        "z_crop",
                        "x_global",
                        "y_global",
                        "z_global",
                        "normal_x",
                        "normal_y",
                        "normal_z",
                    ):
                        np.testing.assert_array_equal(arrays[name], primary_arrays[name])

            with np.load(
                output_folder / "common_edge_selection.npz",
                allow_pickle=False,
            ) as selection:
                np.testing.assert_array_equal(
                    selection["dataset_labels"],
                    ["copy", "partial"],
                )
                self.assertEqual(
                    int(np.count_nonzero(selection["common_valid_mask"])),
                    result.common_valid_count,
                )
                np.testing.assert_array_equal(
                    selection["common_primary_reference_index"],
                    np.flatnonzero(selection["common_valid_mask"]),
                )
                self.assertTrue(np.all(selection["secondary_individual_valid_mask"][0]))

            with (output_folder / "crop_manifest.csv").open(
                newline="",
                encoding="utf-8",
            ) as handle:
                manifest = list(csv.DictReader(handle))
            self.assertEqual([row["crop_index"] for row in manifest], ["0", "1"])
            self.assertEqual({row["crop_size"] for row in manifest}, {"64"})
            self.assertEqual({row["core_size"] for row in manifest}, {"32"})

            with (output_folder / "combined_summary.json").open(encoding="utf-8") as handle:
                summary = json.load(handle)
            self.assertTrue(summary["method"]["isotropic_voxels_only"])
            self.assertEqual(summary["dataset"]["random_seed"], 11)
            self.assertEqual(summary["counts"]["common_valid_count"], result.common_valid_count)

    def test_filename_mismatch_is_rejected_before_output(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            primary = root / "primary"
            secondary = root / "secondary"
            primary.mkdir()
            secondary.mkdir()
            plane = np.zeros((32, 32), dtype=np.uint8)
            tifffile.imwrite(primary / "a.tif", plane)
            tifffile.imwrite(secondary / "b.tif", plane)
            output = root / "output"
            with self.assertRaisesRegex(ValueError, "does not match"):
                analyze_volume_folders(
                    primary,
                    output,
                    EdgeTransition3DParameters(),
                    secondary_folders={"other": secondary},
                    sampling_roi=None,
                    number_of_crops=1,
                    max_workers=1,
                )
            self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
