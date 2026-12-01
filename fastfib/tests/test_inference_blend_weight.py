from __future__ import annotations

import unittest
from types import SimpleNamespace

import numpy as np
import torch

from fastfib.commands.inference import Inference
from fastfib.data.utils import get_valid_coords, get_volume_pad


def blend_weight(shape, patch, overlap, extra_pad, model_ndim=3):
    """Total weight Inference's blending window gives each voxel of a volume, over the preprocessing patch grid."""
    ndim = len(shape)
    args = SimpleNamespace(
        patch_shape=[patch] * ndim, patch_overlap=[overlap] * ndim, patch_extra_pad=[extra_pad] * ndim
    )
    metadata = get_volume_pad(args, {"shape": tuple(shape)})

    task = Inference.__new__(Inference)
    task.model_ndim = model_ndim
    task.device = torch.device("cpu")
    task.compute_dtype = torch.float32
    task.patch_shape = torch.tensor(metadata["patch_shape"])
    task.overlap = torch.tensor([overlap] * ndim)
    task.metadata = metadata
    task.cfg = SimpleNamespace(inference=SimpleNamespace(batch_size=1))
    task.window_mask = task.make_window_mask()

    total = np.zeros(shape)
    for z in metadata["axes"][0]:
        for y in metadata["axes"][1]:
            for x in metadata["axes"][2]:
                window = task.batch_window_mask([{"z_coords": z, "y_coords": y, "x_coords": x}], 1)[0, 0].numpy()
                cores = [np.asarray(c[extra_pad : len(c) - extra_pad]) for c in (z, y, x)]
                valid = [get_valid_coords(c, n) for c, n in zip(cores, shape)]
                crop = window[tuple(slice(p[0], len(c) - p[1]) for c, (_, p) in zip(cores, valid))]
                total[tuple(slice(v[0], v[-1] + 1) for v, _ in valid)] += crop
    return total


class BlendWeightTests(unittest.TestCase):
    def test_every_voxel_gets_full_weight(self) -> None:
        # patch 16, overlap 4 (step 12). Sizes ending inside the last patch's trailing overlap (size % 12 in
        # 9..11, or 0) used to fade out to a weight near zero over the last slices.
        for shape in [(21, 23, 24), (35, 22, 13), (12, 36, 30)]:
            with self.subTest(shape=shape):
                np.testing.assert_allclose(blend_weight(shape, 16, 4, 2), 1.0, atol=1e-5)

    def test_every_voxel_gets_full_weight_when_overlap_exceeds_half_patch(self) -> None:
        for overlap in (8, 10, 12):
            for shape in [(7, 9, 11), (19, 25, 24), (30, 17, 16)]:
                with self.subTest(overlap=overlap, shape=shape):
                    np.testing.assert_allclose(blend_weight(shape, 16, overlap, 2), 1.0, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
