from __future__ import annotations

import multiprocessing as mp
import tempfile
import unittest
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from fastfib.commands.inference import Inference
from fastfib.data.utils import get_volume_pad

PATCH, OVERLAP, EXTRA = 16, 4, 2


def make_task(shape, tmp: Path, *, patch: int = PATCH, overlap: int = OVERLAP, extra: int = EXTRA) -> Inference:
    args = SimpleNamespace(patch_shape=[patch] * 3, patch_overlap=[overlap] * 3, patch_extra_pad=[extra] * 3)
    task = Inference.__new__(Inference)
    task.metadata = get_volume_pad(args, {"shape": tuple(shape)})
    task.patch_shape = torch.tensor(task.metadata["patch_shape"])
    task.overlap = torch.tensor([overlap] * 3)
    task.world_size = 1
    task.temp_file = tmp / "temp.dat"
    task.cfg = SimpleNamespace(inference=SimpleNamespace(inference_dir=str(tmp)))
    task.open_overlap_locks()
    return task


def cores(task, *, patch: int = PATCH, extra: int = EXTRA):
    """(core starts, region) of every patch in the grid, as inference computes them."""
    out = []
    for chunks in product(*task.metadata["axes"]):
        starts = [int(c[extra]) for c in chunks]
        region = tuple(slice(max(s, 0), min(s + patch, n)) for s, n in zip(starts, task.metadata["shape"]))
        out.append((starts, region))
    return out


def add_patches(args):
    shape, tmp, patches, use_locks, repeats = args
    task = make_task(shape, Path(tmp))
    task.output_array = np.memmap(Path(tmp) / "out.dat", dtype=np.float32, mode="r+", shape=shape)
    task.output_mask = np.memmap(Path(tmp) / "mask.dat", dtype=bool, mode="r+", shape=shape)
    for _ in range(repeats):
        for starts, region in patches:
            crop = np.ones([r.stop - r.start for r in region], dtype=np.float32)
            if use_locks:
                task.add_to_output(starts, region, crop, crop > 0)
            else:
                task.output_array[region] += crop
    task.output_array.flush()
    task.close_overlap_locks()


class OverlapLockTests(unittest.TestCase):
    def test_patches_share_a_lock_exactly_when_they_overlap(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            task = make_task((40, 30, 25), Path(tmp))
            patches = cores(task)
            for (sa, ra), (sb, rb) in product(patches, repeat=2):
                if sa == sb:
                    continue
                overlap = all(a.start < b.stop and b.start < a.stop for a, b in zip(ra, rb))
                shared = bool(set(task.overlap_lock_keys(sa)) & set(task.overlap_lock_keys(sb)))
                self.assertEqual(overlap, shared, (sa, sb))
            task.close_overlap_locks()
            task.lock_file.unlink()

    def test_patches_share_a_lock_when_overlap_exceeds_half_patch(self) -> None:
        for overlap in (8, 10, 12):
            with self.subTest(overlap=overlap), tempfile.TemporaryDirectory() as tmp:
                task = make_task((22, 20, 18), Path(tmp), patch=16, overlap=overlap, extra=2)
                patches = cores(task, patch=16, extra=2)
                for (sa, ra), (sb, rb) in product(patches, repeat=2):
                    if sa == sb:
                        continue
                    overlaps = all(a.start < b.stop and b.start < a.stop for a, b in zip(ra, rb))
                    shared = bool(set(task.overlap_lock_keys(sa)) & set(task.overlap_lock_keys(sb)))
                    if overlaps:
                        self.assertTrue(shared, (overlap, sa, sb))
                    self.assertEqual(overlaps, shared, (overlap, sa, sb))
                task.close_overlap_locks()
                task.lock_file.unlink()

    def test_concurrent_overlapping_adds_are_not_lost(self) -> None:
        # Two processes add every patch of the same grid many times; each voxel must end at the exact count.
        shape, repeats = (28, 28, 28), 300
        results = {}
        for use_locks in (False, True):
            with tempfile.TemporaryDirectory() as tmp:
                np.memmap(Path(tmp) / "out.dat", dtype=np.float32, mode="w+", shape=shape).flush()
                np.memmap(Path(tmp) / "mask.dat", dtype=bool, mode="w+", shape=shape).flush()
                patches = cores(make_task(shape, Path(tmp)))
                expected = np.zeros(shape, dtype=np.float32)
                for _, region in patches:
                    expected[region] += 2 * repeats
                with mp.get_context("fork").Pool(2) as pool:
                    pool.map(add_patches, [(shape, tmp, patches, use_locks, repeats)] * 2)
                out = np.memmap(Path(tmp) / "out.dat", dtype=np.float32, mode="r", shape=shape)
                results[use_locks] = int((out != expected).sum())
                make_task(shape, Path(tmp)).lock_file.unlink()
        self.assertEqual(results[True], 0)
        # Without the locks the race shows up; this documents why the locks are there.
        self.assertGreater(results[False], 0)


if __name__ == "__main__":
    unittest.main()
