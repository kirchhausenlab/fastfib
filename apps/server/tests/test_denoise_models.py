from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path

from fastfib_server import fastfib_env, jobs_api
from fastfib_server.denoise_models import BUNDLED_MODELS, get_bundled_model, get_denoise_run_spec

_NETWORK = (
    "{'chs_in': 1, 'chs_out': 1, 'chs_hidden': 2, 'depth': 1, 'kernel_size': 3, 'condition_on_input_stats': True}"
)


def _write_small_checkpoint(path: Path, *, deblur: bool, record: str | None = "auto", ndim: int = 2) -> None:
    """A tiny checkpoint; ``record``: "auto" (a matching record), None (no record) or a Python literal."""
    script = f"""
import sys
import torch
path, deblur, record, ndim = sys.argv[1], sys.argv[2] == 'true', sys.argv[3], int(sys.argv[4])
base = {{'network.in_conv.weight': torch.zeros((2, 1) + (3,) * ndim)}}
if deblur:
    payload = {{'checkpoint_type': 'fastfib_deblur_v1', 'base_model': base,
               'deblur_model': {{'decoder.weight': torch.zeros((2, 2, 1, 1))}}, 'step': 3}}
else:
    payload = {{'model': base, 'step': 3}}
if record == 'auto':
    payload['fastfib_record'] = {{'format': 1, 'kind': 'deblur' if deblur else 'base', 'model_ndim': ndim,
                                 'network': {_NETWORK}, **({{'sigma_max': [6.0] * ndim}} if deblur else {{}})}}
elif record != 'none':
    payload['fastfib_record'] = eval(record)
torch.save(payload, path)
"""
    subprocess.run(
        [
            fastfib_env.python_executable(),
            "-c",
            script,
            str(path),
            "true" if deblur else "false",
            "none" if record is None else record,
            str(ndim),
        ],
        cwd=fastfib_env.repo_root(),
        check=True,
    )


class DenoiseRunSpecTests(unittest.TestCase):
    def test_one_template_per_dimension(self) -> None:
        spec_2d = get_denoise_run_spec("2d")
        spec_3d = get_denoise_run_spec("3d")

        self.assertEqual(spec_2d.model_ndim, 2)
        self.assertFalse(spec_2d.channels_last_3d)
        self.assertEqual(spec_3d.model_ndim, 3)
        self.assertTrue(spec_3d.channels_last_3d)
        self.assertTrue(spec_2d.template_path(fastfib_env.fastfib_root()).is_file())
        self.assertTrue(spec_3d.template_path(fastfib_env.fastfib_root()).is_file())

    def test_bundled_models_are_named_files(self) -> None:
        self.assertEqual(
            [model.id for model in BUNDLED_MODELS],
            [
                f"{dim}-{res}-{direction}"
                for dim in ("3d", "2d")
                for res in ("1nm", "5nm")
                for direction in ("se-bse", "bse-se")
            ],
        )
        model = get_bundled_model("3d-5nm-se-bse")
        self.assertEqual(model.label, "3D 5 nm SE → BSE")
        self.assertEqual(
            model.checkpoint_path(Path("/root"), "deblur"), Path("/root/models/3d/5nm-se-bse/deblur/last.pt")
        )
        model = get_bundled_model("2d-1nm-bse-se")
        self.assertEqual(model.label, "2D 1 nm BSE → SE")
        self.assertEqual(model.checkpoint_path(Path("/root"), "base"), Path("/root/models/2d/1nm-bse-se/base/last.pt"))
        with self.assertRaisesRegex(ValueError, "Unknown bundled"):
            get_bundled_model("3d-1nm")


class CheckpointInspectionTests(unittest.TestCase):
    def inspect(self, **options) -> dict:
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = Path(tmp) / "last.pt"
            _write_small_checkpoint(checkpoint, **options)
            return jobs_api._inspect_denoise_checkpoint(checkpoint)

    def test_reads_kind_dimension_and_sigma_max_from_the_record(self) -> None:
        inspected = self.inspect(deblur=True)
        self.assertEqual((inspected["kind"], inspected["dimension"]), ("deblur", "2d"))
        self.assertEqual(inspected["sigma_max"], [6.0, 6.0])
        base = self.inspect(deblur=False, ndim=3)
        self.assertEqual((base["kind"], base["dimension"], base["sigma_max"]), ("base", "3d", None))

    def test_a_checkpoint_without_a_record_is_refused(self) -> None:
        with self.assertRaisesRegex(ValueError, r"last\.pt has no FastFIB model record\.$"):
            self.inspect(deblur=True, record=None)

    def test_a_record_that_disagrees_with_the_weights_is_refused(self) -> None:
        wrong_ndim = f"{{'format': 1, 'kind': 'base', 'model_ndim': 3, 'network': {_NETWORK}}}"
        with self.assertRaisesRegex(ValueError, "records a 3D model, but its weights are not"):
            self.inspect(deblur=False, record=wrong_ndim)
        wrong_kind = f"{{'format': 1, 'kind': 'base', 'model_ndim': 2, 'network': {_NETWORK}}}"
        with self.assertRaisesRegex(ValueError, "records a base model, but its weights are not"):
            self.inspect(deblur=True, record=wrong_kind)


if __name__ == "__main__":
    unittest.main()
