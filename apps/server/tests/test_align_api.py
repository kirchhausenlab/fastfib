from __future__ import annotations

import unittest
from pathlib import Path
from unittest.mock import patch

from fastfib_server import align_api
from fastfib_server.fs_roots import FsRoots


class AlignApiTests(unittest.TestCase):
    def test_validate_align_datasets_uses_exact_pair_shape_validation(self) -> None:
        fake_cfg = FsRoots(roots=[Path("/tmp/root")], invalid=[])
        fake_result = {
            "valid": True,
            "reasons": [],
            "tifCountExpected": 1,
            "xyzShapeExpected": [1, 1, 1],
            "datasets": [],
        }
        with (
            patch("fastfib_server.fs_roots.configured_fs_roots", return_value=fake_cfg),
            patch("fastfib_server.align_api.validate_datasets", return_value=fake_result) as validate_mock,
        ):
            body = align_api.validate_align_datasets_endpoint(
                align_api.ValidateAlignDatasetsRequest(
                    pairs=[
                        {"primary_dir": "/tmp/root/a", "secondary_dir": "/tmp/root/b"},
                        {"primary_dir": "/tmp/root/c", "secondary_dir": "/tmp/root/d"},
                    ]
                )
            )

        self.assertTrue(body["valid"])
        self.assertEqual(len(body["pairs"]), 2)
        self.assertEqual(validate_mock.call_count, 2)
        for paths in (["/tmp/root/a", "/tmp/root/b"], ["/tmp/root/c", "/tmp/root/d"]):
            validate_mock.assert_any_call(
                paths, allowed_roots=[Path("/tmp/root")], round_down_shapes=False, consumer="align"
            )

    def test_validate_align_datasets_fails_if_any_pair_invalid(self) -> None:
        fake_cfg = FsRoots(roots=[Path("/tmp/root")], invalid=[])
        fake_results = [
            {"valid": True, "reasons": [], "tifCountExpected": 1, "xyzShapeExpected": [1, 1, 1], "datasets": []},
            {
                "valid": False,
                "reasons": ["Shape mismatch"],
                "tifCountExpected": 1,
                "xyzShapeExpected": [1, 1, 1],
                "datasets": [],
            },
        ]
        with (
            patch("fastfib_server.fs_roots.configured_fs_roots", return_value=fake_cfg),
            patch("fastfib_server.align_api.validate_datasets", side_effect=fake_results),
        ):
            body = align_api.validate_align_datasets_endpoint(
                align_api.ValidateAlignDatasetsRequest(
                    pairs=[
                        {"primary_dir": "/tmp/root/a", "secondary_dir": "/tmp/root/b"},
                        {"primary_dir": "/tmp/root/c", "secondary_dir": "/tmp/root/d"},
                    ]
                )
            )

        self.assertFalse(body["valid"])
        self.assertTrue(any("Pair 2" in reason and "Shape mismatch" in reason for reason in body["reasons"]))

    def test_sets_may_differ_in_type_but_not_in_having_a_secondary_detector(self) -> None:
        fake_cfg = FsRoots(roots=[Path("/tmp/root")], invalid=[])

        def result(dtype: str, *paths: str) -> dict:
            return {
                "valid": True,
                "reasons": [],
                "tifCountExpected": 1,
                "xyzShapeExpected": [1, 1, 1],
                "datasets": [{"path": path, "dtype": dtype, "valid": True, "reasons": []} for path in paths],
            }

        def validate(pairs: list[dict], results: list[dict], consumer: str = "align") -> dict:
            with (
                patch("fastfib_server.fs_roots.configured_fs_roots", return_value=fake_cfg),
                patch("fastfib_server.align_api.validate_datasets", side_effect=results) as validate_mock,
            ):
                body = align_api.validate_align_datasets_endpoint(
                    align_api.ValidateAlignDatasetsRequest(pairs=pairs, consumer=consumer)
                )
            self.assertTrue(all(call.kwargs["consumer"] == consumer for call in validate_mock.call_args_list))
            return body

        mixed_types = validate(
            [
                {"primary_dir": "/tmp/root/a", "secondary_dir": "/tmp/root/b"},
                {"primary_dir": "/tmp/root/c", "secondary_dir": "/tmp/root/d"},
            ],
            [result("uint8", "/tmp/root/a", "/tmp/root/b"), result("uint16", "/tmp/root/c", "/tmp/root/d")],
        )
        self.assertTrue(mixed_types["valid"])

        mixed_secondary = validate(
            [
                {"primary_dir": "/tmp/root/a", "secondary_dir": "/tmp/root/b"},
                {"primary_dir": "/tmp/root/c"},
            ],
            [result("uint8", "/tmp/root/a", "/tmp/root/b"), result("uint8", "/tmp/root/c")],
            consumer="denoise",
        )
        self.assertFalse(mixed_secondary["valid"])
        self.assertTrue(all(pair["valid"] for pair in mixed_secondary["pairs"]))
        self.assertIn(
            "Set 2 has no secondary detector, but set 1 does. Within one run, either every set has a "
            "secondary detector or none does: run set 2 on its own.",
            mixed_secondary["reasons"],
        )

    def test_validate_align_datasets_rejects_same_primary_secondary(self) -> None:
        fake_cfg = FsRoots(roots=[Path("/tmp/root")], invalid=[])
        fake_result = {
            "valid": True,
            "reasons": [],
            "tifCountExpected": 1,
            "xyzShapeExpected": [1, 1, 1],
            "datasets": [],
        }
        with (
            patch("fastfib_server.fs_roots.configured_fs_roots", return_value=fake_cfg),
            patch("fastfib_server.align_api.validate_datasets", return_value=fake_result),
        ):
            body = align_api.validate_align_datasets_endpoint(
                align_api.ValidateAlignDatasetsRequest(
                    pairs=[{"primary_dir": "/tmp/root/a", "secondary_dir": "/tmp/root/a"}]
                )
            )

        self.assertFalse(body["valid"])
        self.assertTrue(any("must be different" in reason for reason in body["reasons"]))


if __name__ == "__main__":
    unittest.main()
