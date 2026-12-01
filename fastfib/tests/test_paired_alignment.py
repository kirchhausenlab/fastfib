"""Numerical and full-run checks for the paired standalone alignment path."""

import json

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter, minimum_filter, shift
import tifffile
import torch

from fastfib.alignment._kernels.field import sample_field
from fastfib.alignment.numerics import worker_device
from fastfib.alignment.render import render
from fastfib.alignment.runner import AlignmentCancelled, _assemble, align_dataset

# The alignment runs on the GPU only; without one these tests cannot run, and say so.
requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="the alignment requires a CUDA GPU; none is available"
)


@requires_cuda
def test_renderer_matches_original_sampler():
    rng = np.random.default_rng(187)
    image = rng.integers(0, 254, (81, 103), dtype=np.uint8)
    image[:17, :24] = 255
    field = np.column_stack(
        (
            np.linspace(-2.3, 3.1, len(image)),
            np.where(np.arange(len(image)) < 39, -5.7, 2.4),
        )
    )
    origin, shape = [-7, -10], [99, 121]
    y, x = np.indices(shape)
    values, valid = sample_field(
        image,
        minimum_filter((image != 255).astype(np.uint8), size=7, mode="constant"),
        field,
        y + origin[0],
        x + origin[1],
    )
    expected = np.where(valid, np.clip(np.rint(values), 0, 254), 255).astype(np.uint8)
    device = worker_device()
    np.testing.assert_array_equal(render(image, field, origin, shape, device, block_rows=13), expected)
    rigid = np.tile([2.1, -3.7], (len(image), 1))
    large_origin, large_shape = [-200, -10], [500, 121]
    y, x = np.indices(large_shape)
    values, valid = sample_field(
        image,
        minimum_filter((image != 255).astype(np.uint8), size=7, mode="constant"),
        rigid,
        y + large_origin[0],
        x + large_origin[1],
    )
    np.testing.assert_array_equal(
        render(image, rigid, large_origin, large_shape, device),
        np.where(valid, np.clip(np.rint(values), 0, 254), 255).astype(np.uint8),
    )
    field[40, 0] = -100
    with pytest.raises(ValueError, match="row order"):
        render(image, field, origin, shape, device)


def test_assembly_composes_corrections_with_rigid_shifts(tmp_path):
    (tmp_path / "checkpoints").mkdir()
    local = np.tile([3.0, -2.0], (32, 1))
    local[10:] += [0.5, 1.0]
    np.savez(
        tmp_path / "checkpoints/correct-0000001.npz",
        field=local,
        deviation=local - [3.0, -2.0],
    )
    run = dict(
        inputs=dict(shape=[32, 40], slices=[dict(name=f"{i}.tif") for i in range(5)]),
        xy_nm=5,
        deformations=True,
    )
    rigid = [dict(shift_yx=[1, 2], resolved=True) for _ in range(4)]
    fits = {
        1: dict(status="accepted"),
        2: dict(status="rejected"),
        3: dict(status="accepted"),
    }
    outcomes = {1: dict(status="applied"), 3: dict(status="withheld")}
    positions = np.vstack([np.zeros(2), np.cumsum([r["shift_yx"] for r in rigid], 0)])
    result = _assemble(tmp_path, run, positions, rigid, fits, outcomes)
    np.testing.assert_array_equal(
        [r["offset_yx"] for r in result["slices"]],
        [[0, 0], [1, 2], [2, 4], [3, 6], [4, 8]],
    )
    assert [r["status"] for r in result["slices"]] == [
        "endpoint_not_tested",
        "applied",
        "rejected",
        "withheld",
        "endpoint_not_tested",
    ]
    assert result["slices"][1]["local_field"] == "checkpoints/correct-0000001.npz"
    assert result["slices"][1]["search_boundary"] is False


@requires_cuda
def test_row_errors_integrate_every_subpixel_position():
    from scipy.ndimage import map_coordinates
    from fastfib.alignment._kernels.row_errors import row_errors

    rng = np.random.default_rng(3)
    h, w = 72, 130
    images = [[rng.integers(40, 200, (h, w)).astype(np.uint8) for _ in range(3)] for _ in range(2)]
    field = np.column_stack(
        (
            np.cumsum(rng.normal(0, 0.15, h)) + 2.3,
            np.cumsum(rng.normal(0, 0.1, h)) - 1.7,
        )
    )
    outer = np.array([1.4, -0.6])
    checking = np.zeros((h, w), bool)
    checking[12 : h - 12, 20 : w - 20] = True
    device = worker_device()
    sums, counts = row_errors(images, {"field": field}, outer, checking, device)
    assert (counts[:, :2].sum(1)[:, 12 : h - 12] == w - 40).all()
    phases = (np.arange(48) + 0.5) / 48
    yy, xx = np.mgrid[12 : h - 12, 20 : w - 20].astype(float)
    for side, index in enumerate((0, 2)):
        f = (field - (outer if index == 2 else 0))[12 : h - 12]
        for channel in (0, 1):
            dense = np.zeros(yy.shape)
            for u in phases:
                for v in phases:
                    a = map_coordinates(images[channel][1].astype(float), [yy + u, xx + v], order=1)
                    b = map_coordinates(
                        images[channel][index].astype(float),
                        [yy + u + f[:, :1], xx + v + f[:, 1:]],
                        order=1,
                    )
                    dense += (a - b) ** 2
            np.testing.assert_allclose(
                sums[side, channel, 0, :2].sum(0)[12 : h - 12],
                dense.sum(1) / len(phases) ** 2,
                rtol=2e-3,
            )
    # A whole-pixel shift and a half-pixel shift of pure noise have the same expected error.
    noise = [[rng.integers(1, 254, (h, 900)).astype(np.uint8) for _ in range(3)]] * 2
    flat = {name: np.tile([value, value], (h, 1)) for name, value in (("whole", 2.0), ("half", 2.5))}
    sums, _ = row_errors(noise, flat, np.zeros(2), np.ones((h, 900), bool), device)
    totals = sums[:, 0, :, 2].sum(-1)
    np.testing.assert_allclose(totals[:, 1] / totals[:, 0], 1, atol=0.02)


@requires_cuda
def test_deformed_slice_is_corrected_and_clean_slice_is_not():
    from fastfib.alignment import deformation

    rng = np.random.default_rng(154)
    texture = gaussian_filter(rng.normal(size=(600, 900)), 1)
    image = np.clip(120 + texture * 80, 1, 253).astype(np.uint8)
    noisy = [np.clip(image + rng.normal(0, 4, image.shape), 1, 253).astype(np.uint8) for _ in range(5)]
    deformed = noisy[2].copy()
    deformed[200:330] = np.roll(noisy[2][200:330], 4, axis=1)
    planes = [noisy[0], noisy[1], deformed, noisy[3], noisy[4]]

    def images(a, b, c):
        return [[planes[a], planes[b], planes[c]] for _ in range(2)]

    device = worker_device()
    clean = deformation.fit(images(0, 1, 3), 5, device)
    assert deformation.accepted(clean["sums"], clean["counts"]) is None
    fitted = deformation.fit(images(1, 2, 3), 5, device)
    assert deformation.accepted(fitted["sums"], fitted["counts"]) > 0.5
    field, deviation, record = deformation.settle(
        2, 5, set(), set(), lambda j: [planes[j], planes[j]], fitted, 5, device, False
    )
    assert record["two_away"] == "checked" and record["references"] == [1, 3]
    np.testing.assert_allclose(deviation[220:270, 1], -4, atol=0.3)
    np.testing.assert_allclose(deviation[:120], 0, atol=0.3)
    np.testing.assert_allclose(deviation[420:], 0, atol=0.3)


@requires_cuda
def test_full_run_resume_and_input_guards(tmp_path):
    folders = [tmp_path / c for c in ("raw-InLens", "raw-ESB")]
    for folder in folders:
        folder.mkdir()
    rng = np.random.default_rng(712)
    texture = gaussian_filter(rng.normal(size=(600, 700)), 1)
    image = np.clip(120 + texture * 80, 1, 253).astype(np.uint8)
    for i in range(3):
        moved = shift(image, (i * 2, -i * 3), order=0, mode="constant", cval=255)
        for folder in folders:
            tifffile.imwrite(folder / f"{i:05d}.tif", moved)
    output = tmp_path / "aligned"
    result = align_dataset(folders, output, xy_nm=5, workers=2)
    assert result["exported_tiffs"] == 6
    assert result["warnings"]["deformation_fit_failed"] == 0
    rigid = json.loads((output / "rigid.json").read_text())["pairs"]
    np.testing.assert_allclose([r["shift_yx"] for r in rigid], [[-2, 3], [-2, 3]], atol=0.08)
    for i in range(3):
        a, b = [tifffile.imread(output / c / f"{i:05d}.tif") for c in ("raw-InLens", "raw-ESB")]
        np.testing.assert_array_equal(a, b)
    stamps = {p: p.stat().st_mtime_ns for p in (output / "raw-InLens").glob("*.tif")}
    align_dataset(folders, output, xy_nm=5, workers=1, resume=True)
    assert stamps == {p: p.stat().st_mtime_ns for p in stamps}
    with pytest.raises(FileExistsError):
        align_dataset(folders, output, xy_nm=5)
    with pytest.raises(ValueError, match="overlap"):
        align_dataset(folders, folders[0] / "output", xy_nm=5)
    unmanaged = tmp_path / "unmanaged"
    unmanaged.mkdir()
    with pytest.raises(ValueError, match="not owned"):
        align_dataset(folders, unmanaged, xy_nm=5, overwrite=True)
    with pytest.raises(ValueError, match="identical"):
        align_dataset(folders, output, xy_nm=1, resume=True)
    cancelled = []
    with pytest.raises(AlignmentCancelled):
        align_dataset(
            folders,
            tmp_path / "cancelled",
            xy_nm=5,
            workers=1,
            cancel=lambda: bool(cancelled),
            progress=lambda *_: cancelled.append(True),
        )
    assert json.loads((tmp_path / "cancelled/status.json").read_text())["status"] == "cancelled"
    checkpoint = output / "checkpoints/proposals-0000000.json"
    original = checkpoint.read_text()
    changed = json.loads(original)
    changed["result"]["multiscale"][0][0][0] += 1
    checkpoint.write_text(json.dumps(changed))
    with pytest.raises(RuntimeError, match="Damaged checkpoint metadata"):
        align_dataset(folders, output, xy_nm=5, workers=1, resume=True)
    checkpoint.write_text(original)
    (output / "raw-InLens/00000.tif").write_bytes(b"corrupt")
    with pytest.raises(RuntimeError, match="Damaged checkpoint"):
        align_dataset(folders, output, xy_nm=5, workers=1, resume=True)
    (folders[0] / "00000.tif").touch()
    with pytest.raises(ValueError, match="identical"):
        align_dataset(folders, output, xy_nm=5, workers=1, resume=True)
    plain = align_dataset(folders, tmp_path / "plain", xy_nm=5, workers=1, compress=False)
    assert plain["evenly_spaced"] is False and plain["exported_tiffs"] == 6
    assert not (tmp_path / "plain/depths.json").exists()
    with tifffile.TiffFile(tmp_path / "plain/raw-InLens/00001.tif") as saved:
        assert saved.pages[0].compression.name == "NONE"
        packed = tifffile.imread(output / "raw-InLens/00001.tif")
        np.testing.assert_array_equal(saved.asarray(), packed)
    with pytest.raises(ValueError, match="too few"):
        align_dataset(folders, tmp_path / "short", xy_nm=5, z_nm=5)
    assert not (tmp_path / "short").exists()


def _shifted_stack(folders, slices=3, prefixes=None):
    rng = np.random.default_rng(712)
    texture = gaussian_filter(rng.normal(size=(600, 700)), 1)
    image = np.clip(120 + texture * 80, 1, 253).astype(np.uint8)
    for folder in folders:
        folder.mkdir()
    for i in range(slices):
        moved = shift(image, (i * 2, -i * 3), order=0, mode="constant", cval=255)
        for folder, prefix in zip(folders, prefixes or [""] * len(folders)):
            tifffile.imwrite(folder / f"{prefix}{i:05d}.tif", moved)


@requires_cuda
def test_16_bit_input_is_measured_on_its_window_and_rendered_from_the_originals(tmp_path):
    """257·X as 16-bit with the window 0…254·257 is measured exactly as the 8-bit X."""
    rng = np.random.default_rng(712)
    texture = gaussian_filter(rng.normal(size=(600, 700)), 1)
    image = np.clip(120 + texture * 80, 1, 253).astype(np.uint8)
    image[300, 300], image[301, 301] = 0, 254  # the window's ends, inside every slice
    stacks = {}
    for bits in (8, 16):
        folders = [tmp_path / f"in{bits}" / c for c in ("raw-InLens", "raw-ESB")]
        for folder in folders:
            folder.mkdir(parents=True)
        for i in range(3):
            moved = shift(image, (i * 2, -i * 3), order=0, mode="constant", cval=255)
            plane = moved if bits == 8 else moved.astype(np.uint16) * 257  # 255 → 65535, no data
            for folder in folders:
                tifffile.imwrite(folder / f"{i:05d}.tif", plane)
        stacks[bits] = folders

    eight = align_dataset(stacks[8], tmp_path / "out8", xy_nm=5, workers=2)
    sixteen = align_dataset(stacks[16], tmp_path / "out16", xy_nm=5, workers=2, window_quantiles=(0.0, 1.0))
    to_eight = align_dataset(stacks[16], tmp_path / "out16to8", xy_nm=5, workers=2, bits=8, window_quantiles=(0.0, 1.0))
    assert eight["exported_tiffs"] == sixteen["exported_tiffs"] == to_eight["exported_tiffs"] == 6

    run = json.loads((tmp_path / "out16" / "run.json").read_text())
    assert run["inputs"]["dtype"] == "uint16" and run["bits"] == 16
    assert run["windows"] == {"0": [0, 254 * 257], "1": [0, 254 * 257]}
    run8 = json.loads((tmp_path / "out8" / "run.json").read_text())
    assert run8["inputs"]["dtype"] == "uint8" and run8["bits"] == 8 and run8["windows"] is None
    for record in ("geometry.json", "rigid.json", "bands.json", "decisions.csv"):
        a, b = ((tmp_path / out / record).read_text() for out in ("out8", "out16"))
        assert a == b, record
    for i in range(3):
        reference = tifffile.imread(tmp_path / "out8" / "raw-InLens" / f"{i:05d}.tif")
        wide = tifffile.imread(tmp_path / "out16" / "raw-InLens" / f"{i:05d}.tif")
        narrow = tifffile.imread(tmp_path / "out16to8" / "raw-InLens" / f"{i:05d}.tif")
        assert wide.dtype == np.uint16 and narrow.dtype == np.uint8
        np.testing.assert_array_equal(wide == 65535, reference == 255)
        valid = reference != 255
        assert np.abs(np.rint(wide[valid] / 257.0) - reference[valid]).max() <= 1
        assert np.abs(narrow.astype(int) - reference.astype(int)).max() <= 1


def test_even_spacing_rounds_once_from_an_intermediate_with_fractions(tmp_path):
    from fastfib.alignment.intensity import encode_intermediate
    from fastfib.alignment.runner import _even_spacing

    rng = np.random.default_rng(5)
    n = 40
    volume = gaussian_filter(rng.standard_normal((n, 160, 160)), (1.5, 3, 3))
    values = 120 + 60 * volume / volume.std() + 0.4  # fractions of a level, as rendering leaves them
    values = np.clip(values, 1, 250)
    valid = np.ones(values.shape, bool)
    valid[:, :4] = False
    names = [f"slice_{i:05d}.tif" for i in range(n)]
    for channel in ("detector1", "detector2"):
        (tmp_path / "unspaced" / channel).mkdir(parents=True)
        for name, plane, ok in zip(names, values, valid):
            tifffile.imwrite(tmp_path / "unspaced" / channel / name, encode_intermediate(plane, ok, 8))
    (tmp_path / "geometry.json").write_text(json.dumps(dict(slices=[dict(name=name) for name in names])))
    (tmp_path / "run.json").write_text(json.dumps(dict(xy_nm=5)))
    (tmp_path / "checkpoints").mkdir()
    run = dict(
        xy_nm=5.0,
        even_z_nm=5.0,
        compress=False,
        align_with=[0, 1],
        bits=16,
        windows=None,
        inputs=dict(
            dtype="uint8",
            detectors=["/raw/InLens", "/raw/ESB"],
            slices=[dict(channels=[dict(path=f"/raw/{c}/{name}") for c in ("InLens", "ESB")]) for name in names],
        ),
        folders=dict(
            aligned={str(k): str(tmp_path / "unspaced" / f"detector{k + 1}") for k in (0, 1)},
            even={str(k): str(tmp_path / name) for k, name in enumerate(("InLens", "ESB"))},
        ),
    )
    _, written = _even_spacing(tmp_path, run, 2, None, None, {})
    assert written == n
    first = tifffile.imread(sorted((tmp_path / "InLens").glob("*.tif"))[0])
    # The first even slice is the first aligned slice: its fractions survive into the 16-bit output.
    assert first.dtype == np.uint16
    np.testing.assert_array_equal(first[4:], np.rint(values[0, 4:] * 257).astype(np.uint16))
    assert np.all(first[:4] == 65535)


def test_even_spacing_copies_a_slice_whose_depth_it_reaches_to_rounding(tmp_path):
    from fastfib.alignment.depth import export_even
    from fastfib.alignment.intensity import encode_intermediate

    # The summed depths put the last slice a float rounding past 2 nm: the target 2 nm is then a share
    # of 1 − 2e-16 from slice 1 to slice 2, and must be a copy of slice 2, not take slice 1's padding.
    depths = [0.0, 1.0, 2.0000000000000004]
    names = [f"{i:05d}.tif" for i in range(3)]
    planes = [np.full((8, 8), 10 * (i + 1), np.uint8) for i in range(3)]
    planes[1][:, :3] = 255
    (tmp_path / "aligned").mkdir()
    for name, plane in zip(names, planes):
        tifffile.imwrite(tmp_path / "aligned" / name, encode_intermediate(plane, plane != 255, 8))
    (tmp_path / "depths.json").write_text(
        json.dumps(dict(z_nm=1.0, slices=[dict(name=n, depth_nm=d) for n, d in zip(names, depths)]))
    )
    (tmp_path / "run.json").write_text(json.dumps(dict(xy_nm=5)))
    written = export_even(tmp_path, [(tmp_path / "aligned", tmp_path / "even", names)], workers=1, compress=False)
    assert len(written) == 3
    for name, plane in zip(written, planes):
        np.testing.assert_array_equal(tifffile.imread(tmp_path / "even" / name), plane)


@requires_cuda
def test_detectors_are_paired_by_file_order_whatever_their_names(tmp_path):
    folders = [tmp_path / c for c in ("raw-SESI", "raw-ESB")]
    # Natural order: slice 9 comes before slice 10 although "10" sorts first as text.
    _shifted_stack(folders, prefixes=("SESI-_", "ESB-slice_"))
    for folder, prefix in zip(folders, ("SESI-_", "ESB-slice_")):
        (folder / f"{prefix}00002.tif").rename(folder / f"{prefix}10.tif")
        (folder / f"{prefix}00001.tif").rename(folder / f"{prefix}9.tif")
    report = align_dataset(folders, tmp_path / "run", xy_nm=5, workers=1)
    assert report["exported_tiffs"] == 6
    rigid = json.loads((tmp_path / "run/rigid.json").read_text())["pairs"]
    np.testing.assert_allclose([r["shift_yx"] for r in rigid], [[-2, 3], [-2, 3]], atol=0.08)
    assert sorted(p.name for p in (tmp_path / "run/raw-ESB").glob("*.tif")) == [
        "ESB-slice_00000.tif",
        "ESB-slice_10.tif",
        "ESB-slice_9.tif",
    ]
    for a, b in (("SESI-_9", "ESB-slice_9"), ("SESI-_10", "ESB-slice_10")):
        np.testing.assert_array_equal(
            tifffile.imread(tmp_path / f"run/raw-SESI/{a}.tif"), tifffile.imread(tmp_path / f"run/raw-ESB/{b}.tif")
        )
    (folders[1] / "ESB-slice_10.tif").unlink()
    with pytest.raises(ValueError, match="same number of TIFFs"):
        align_dataset(folders, tmp_path / "short", xy_nm=5)


@requires_cuda
def test_one_detector_explicit_outputs_and_their_ownership(tmp_path):
    folders = [tmp_path / c for c in ("raw-A", "raw-B")]
    _shifted_stack(folders)
    out = tmp_path / "out"
    # One detector takes both roles of the method.
    single = align_dataset([folders[0]], tmp_path / "run-single", xy_nm=5, workers=1, outputs={0: out / "A"})
    assert single["exported_tiffs"] == 3 and single["align_with"] == [0]
    rigid = json.loads((tmp_path / "run-single/rigid.json").read_text())["pairs"]
    np.testing.assert_allclose([r["shift_yx"] for r in rigid], [[-2, 3], [-2, 3]], atol=0.08)
    assert (out / "A" / ".fastfib-alignment").is_file()
    assert sorted(p.name for p in (out / "A").glob("*.tif")) == ["00000.tif", "00001.tif", "00002.tif"]

    # Aligned on the primary detector, only the secondary written: the same placement.
    paired = align_dataset(folders, tmp_path / "run-paired", xy_nm=5, workers=1, align_with=[0], outputs={1: out / "B"})
    assert paired["exported_tiffs"] == 3 and not (out / "A_unused").exists()
    assert json.loads((tmp_path / "run-paired/geometry.json").read_text()) == json.loads(
        (tmp_path / "run-single/geometry.json").read_text()
    )
    for i in range(3):
        np.testing.assert_array_equal(
            tifffile.imread(out / "B" / f"{i:05d}.tif"), tifffile.imread(out / "A" / f"{i:05d}.tif")
        )

    # A non-empty folder no alignment run wrote is never replaced, and nothing is replaced without consent.
    foreign = tmp_path / "foreign"
    foreign.mkdir()
    (foreign / "other.txt").write_text("foreign")
    with pytest.raises(ValueError, match="not written by an alignment run"):
        align_dataset([folders[0]], tmp_path / "run-x", xy_nm=5, outputs={0: foreign}, overwrite=True)
    with pytest.raises(FileExistsError):
        align_dataset([folders[0]], tmp_path / "run-y", xy_nm=5, outputs={0: out / "A"})
    with pytest.raises(FileNotFoundError, match="No run to resume"):
        align_dataset([folders[0]], tmp_path / "run-z", xy_nm=5, outputs={0: out / "A"}, resume=True)
    replaced = align_dataset(
        [folders[0]], tmp_path / "run-w", xy_nm=5, workers=1, outputs={0: out / "A"}, overwrite=True
    )
    assert replaced["status"] in ("complete", "complete_with_warnings")
    with pytest.raises(ValueError, match="align_with"):
        align_dataset([folders[0]], tmp_path / "run-v", xy_nm=5, align_with=[1])
    with pytest.raises(ValueError, match="overlap"):
        align_dataset([folders[0]], tmp_path / "run-u", xy_nm=5, outputs={0: folders[0] / "x"})


def test_fine_fit_is_on_by_default_for_small_pixels_only():
    from fastfib.alignment.runner import fine_fit_choice

    for xy, chosen, expected in ((2.0, None, True), (2.5, None, False), (10.0, True, True), (1.0, False, False)):
        assert fine_fit_choice(xy, chosen) is expected


@requires_cuda
def test_any_square_pixel_size(tmp_path):
    folders = [tmp_path / c for c in ("raw-A", "raw-B")]
    _shifted_stack(folders)
    report = align_dataset(folders, tmp_path / "run", xy_nm=3.5, workers=1)
    run = json.loads((tmp_path / "run/run.json").read_text())
    assert run["xy_nm"] == 3.5 and run["fine_fit"] is False
    assert report["status"] in ("complete", "complete_with_warnings")
    with tifffile.TiffFile(tmp_path / "run/raw-A/00001.tif") as saved:
        x = saved.pages[0].tags["XResolution"].value
        assert abs(x[0] / x[1] - 1e7 / 3.5) < 1
    for bad in (0, -1, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="positive pixel size"):
            align_dataset(folders, tmp_path / "bad", xy_nm=bad)


@requires_cuda
def test_steps_can_be_switched_off_and_constants_overridden(tmp_path):
    from fastfib.alignment import runner

    folders = [tmp_path / c for c in ("raw-A", "raw-B")]
    _shifted_stack(folders)
    report = align_dataset(
        folders,
        tmp_path / "run",
        xy_nm=5,
        workers=1,
        deformations=False,
        multi_separation=False,
        band_correction=False,
        constants={"vote_radius": 6, "separations": [4, 2]},
    )
    assert set(report["stages"]) == {"preflight", "proposals", "proposals2", "outer", "rigid", "bands", "export"}
    run = json.loads((tmp_path / "run/run.json").read_text())
    assert run["constants"]["vote_radius"] == 6 and run["constants"]["separations"] == [2, 4]
    assert not run["multi_separation"] and not run["band_correction"]
    assert run["remove_lean"] is False and not (tmp_path / "run/lean.json").exists()
    assert json.loads((tmp_path / "run/bands.json").read_text()) == {"passes": []}
    assert json.loads((tmp_path / "run/rigid.json").read_text())["multi_separation"] is False
    # The overrides end with the run.
    assert runner.VOTE_RADIUS == 8 and runner.SEPARATIONS == (2, 4, 8, 16)
    with pytest.raises(ValueError, match="Unknown alignment setting"):
        align_dataset(folders, tmp_path / "bad", xy_nm=5, constants={"nonsense": 1})


@requires_cuda
def test_lean_is_the_slow_drift_and_its_removal_is_recorded(tmp_path):
    from fastfib.alignment.runner import LEAN_SLICES, _lean

    n = 2000
    index = np.arange(n, dtype=float)
    slow = np.stack([-0.2 * index + 40 * np.sin(index / 1000), 0.01 * index], 1)
    fast = np.stack([3 * np.sin(index * 2.1), 2 * np.cos(index * 1.7)], 1)
    lean = _lean(slow + fast, LEAN_SLICES)
    # A straight drift is removed exactly, a slow curve nearly (a local line misses about
    # width**2 / 2 times its curvature, here 1.8 px), and slice-to-slice jitter is kept.
    straight = np.stack([-0.2 * index, 0.01 * index], 1)
    assert np.allclose(_lean(straight, LEAN_SLICES), straight - straight.mean(0))
    assert np.abs(lean - (slow - slow.mean(0)))[300:-300].max() < 2.5
    assert np.abs(np.diff(slow + fast - lean, axis=0) - np.diff(fast, axis=0)).max() < 0.05

    folders = [tmp_path / c for c in ("raw-A", "raw-B")]
    _shifted_stack(folders, slices=6)
    plain = align_dataset(folders, tmp_path / "plain", xy_nm=5, workers=1, deformations=False)
    removed = align_dataset(folders, tmp_path / "run", xy_nm=5, workers=1, deformations=False, remove_lean=True)
    assert json.loads((tmp_path / "run/run.json").read_text())["remove_lean"] is True
    record = json.loads((tmp_path / "run/lean.json").read_text())
    assert record["width_slices"] == LEAN_SLICES and len(record["removed_px_yx"]) == 6
    before = json.loads((tmp_path / "plain/geometry.json").read_text())["slices"]
    after = json.loads((tmp_path / "run/geometry.json").read_text())["slices"]
    for b, a, step in zip(before, after, record["removed_px_yx"]):
        assert np.allclose(np.subtract(b["offset_yx"], a["offset_yx"]), step)
    assert plain["slices"] == removed["slices"] == 6
    with pytest.raises(ValueError, match="lean_slices must be positive"):
        align_dataset(folders, tmp_path / "bad", xy_nm=5, remove_lean=True, constants={"lean_slices": 0})


@pytest.mark.parametrize("compress", [True, False])
def test_even_spacing_keeps_only_the_evenly_spaced_stack(tmp_path, compress):
    from fastfib.alignment.intensity import encode_intermediate
    from fastfib.alignment.runner import _even_spacing

    rng = np.random.default_rng(5)
    n = 40
    volume = gaussian_filter(rng.standard_normal((n, 160, 160)), (1.5, 3, 3))
    volume = np.clip(120 + 60 * volume / volume.std(), 1, 250).astype(np.uint8)
    volume[:, :4] = 255
    names = [f"slice_{i:05d}.tif" for i in range(n)]
    for channel in ("detector1", "detector2"):
        (tmp_path / "unspaced" / channel).mkdir(parents=True)
        for name, plane in zip(names, volume):
            tifffile.imwrite(tmp_path / "unspaced" / channel / name, encode_intermediate(plane, plane != 255, 8))
    (tmp_path / "geometry.json").write_text(json.dumps(dict(slices=[dict(name=name) for name in names])))
    (tmp_path / "run.json").write_text(json.dumps(dict(xy_nm=5)))
    (tmp_path / "checkpoints").mkdir()
    (tmp_path / "checkpoints/export-0000000.json").write_text("{}")
    timings = {}
    run = dict(
        xy_nm=5.0,
        even_z_nm=5.0,
        compress=compress,
        align_with=[0, 1],
        bits=8,
        windows=None,
        inputs=dict(
            dtype="uint8",
            detectors=["/raw/InLens", "/raw/ESB"],
            slices=[dict(channels=[dict(path=f"/raw/{c}/{name}") for c in ("InLens", "ESB")]) for name in names],
        ),
        folders=dict(
            aligned={str(k): str(tmp_path / "unspaced" / f"detector{k + 1}") for k in (0, 1)},
            even={str(k): str(tmp_path / name) for k, name in enumerate(("InLens", "ESB"))},
        ),
    )
    summary, written = _even_spacing(tmp_path, run, 2, None, None, timings)
    assert written == n and set(timings) == {"depths", "even"}
    assert summary["total_depth_nm"] == (n - 1) * 5.0
    assert not (tmp_path / "unspaced").exists()
    assert not list((tmp_path / "checkpoints").glob("export-*"))
    report = json.loads((tmp_path / "depths.json").read_text())
    assert report["even"]["spacing_nm"] == 5.0 and len(report["even"]["slices"]) == n
    assert report["detectors"] == ["InLens", "ESB"] and summary["channel_agreement_by_smoothing_width"]
    for channel in ("InLens", "ESB"):
        files = sorted((tmp_path / channel).glob("*.tif"))
        assert [f.name for f in files] == report["even"]["slices"]
        with tifffile.TiffFile(files[0]) as first:
            assert first.pages[0].compression.name == ("ADOBE_DEFLATE" if compress else "NONE")
            np.testing.assert_array_equal(first.asarray(), volume[0])


def test_fine_evidence_matches_all_window_computation():
    import cv2
    from scipy.ndimage import map_coordinates
    from fastfib.alignment.algorithm import fine_evidence

    rng = np.random.default_rng(619)
    images = [[rng.integers(5, 250, (280, 1100), dtype=np.uint8) for _ in range(3)] for _ in range(2)]
    initial = np.zeros((280, 2))
    outer = np.array([2.25, -3.6])
    actual = fine_evidence(images, initial, outer)
    yy, xx = np.indices((201, 201), dtype=float)
    expected = []
    for y, (left, right) in zip(actual["centers"], actual["domains"], strict=True):
        edges = np.linspace(left, right, 9, dtype=int)
        sides = []
        for index in (0, 2):
            windows = [
                cv2.matchTemplate(
                    images[1][index][y - 100 : y + 101, lo - 100 : hi + 100].astype(np.float32),
                    images[1][1][y : y + 1, lo:hi].astype(np.float32),
                    cv2.TM_CCOEFF_NORMED,
                )
                for lo, hi in zip(edges[:-1], edges[1:], strict=True)
            ]
            sides.append(np.stack(windows)[::2].mean(0))
        expected.append(
            0.5
            * (
                sides[0]
                + map_coordinates(
                    sides[1],
                    [yy - outer[0], xx - outer[1]],
                    order=1,
                    prefilter=False,
                    mode="constant",
                    cval=-1,
                )
            )
        )
    np.testing.assert_array_equal(actual["joint"], expected)


def _crash_alignment_worker(task):
    import os

    os._exit(17)


def test_worker_death_is_reported(tmp_path, monkeypatch):
    import multiprocessing
    from fastfib.alignment import runner

    monkeypatch.setattr(runner, "_worker", _crash_alignment_worker)
    with multiprocessing.get_context("spawn").Pool(1) as pool:
        with pytest.raises(RuntimeError, match="worker exited unexpectedly"):
            runner._stage(pool, tmp_path, "crash", [(0, None)], 1, None, None)


def test_equivalent_fast_numerics():
    import cv2
    from scipy.interpolate import RectBivariateSpline
    from fastfib.alignment.numerics import CachedSpline, erode_mask, masked_strip_ncc

    rng = np.random.default_rng(992)
    mask = rng.random((99, 107)) > 0.02
    for size in (7, 25):
        np.testing.assert_array_equal(erode_mask(mask, size), minimum_filter(mask, size=size, mode="constant"))
    axis = np.arange(41, dtype=float)
    values = rng.normal(size=(41, 41))
    reference, cached = (
        RectBivariateSpline(axis, axis, values),
        CachedSpline(axis, axis, values),
    )
    y, x = rng.random((2, 100)) * 40
    for dy, dx in ((0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2)):
        np.testing.assert_array_equal(reference.ev(y, x, dx=dy, dy=dx), cached.ev(y, x, dx=dy, dy=dx))
    for width, radius in ((257, 20), (517, 100), (2000, 100)):
        a = rng.integers(1, 254, (16 + 2 * radius, width + 2 * radius)).astype(np.float32)
        b = rng.integers(1, 254, (16, width)).astype(np.float32)
        for half in (0, 1):
            mask = np.broadcast_to((np.arange(width) * 8 // width % 2 == half).astype(np.uint8), b.shape).copy()
            expected = cv2.matchTemplate(a, b, cv2.TM_CCOEFF_NORMED, mask=mask)
            np.testing.assert_array_equal(masked_strip_ncc(a, b, mask), expected)


def test_grouped_candidate_support_is_exact():
    from fastfib.alignment._kernels.regional_candidates import (
        candidate_grid,
        common_samples,
    )

    rng = np.random.default_rng(827)
    images = [[rng.integers(1, 254, (280, 400), dtype=np.uint8) for _ in range(2)] for _ in range(2)]
    # Irregular padding and holes, not just an axis-aligned valid rectangle.
    y, x = np.indices(images[0][0].shape)
    for row in images:
        for a in row:
            a[x < y // 3] = 255
            a[110:135, 270:290] = 255
    centers = [[0, 0], [12.3, -7.5], [-20.1, 14.7], [35, 40]]
    candidates = candidate_grid(centers, 3)
    a, detail_a = common_samples(images, candidates, per_region=256)
    b, detail_b = common_samples(images, candidates, per_region=256, support_centers=centers)
    assert detail_a == detail_b
    for first, second in zip(a, b, strict=True):
        for v, w in zip(first, second, strict=True):
            np.testing.assert_array_equal(v, w)


@requires_cuda
def test_cuda_strip_scores_match_cpu_precision():
    from fastfib.alignment.numerics import masked_strip_ncc, masked_strip_ncc_cuda_batch

    rng = np.random.default_rng(154)
    reference = rng.integers(1, 254, (216, 900)).astype(np.float32)
    template = reference[100:116, 100:800].copy()
    mask = np.broadcast_to((np.arange(700) * 8 // 700 % 2 == 0).astype(np.uint8), template.shape).copy()
    cpu = masked_strip_ncc(reference, template, mask)
    cuda = masked_strip_ncc_cuda_batch([(reference, template, mask)])[0]
    np.testing.assert_allclose(cuda, cpu, atol=2e-6, rtol=0)
    assert cuda.argmax() == cpu.argmax()


def test_concurrent_strip_calls_do_not_share_scratch():
    import cv2
    from concurrent.futures import ThreadPoolExecutor
    from fastfib.alignment.numerics import masked_strip_ncc

    rng = np.random.default_rng(37)
    items = []
    for _ in range(12):
        a = rng.integers(1, 254, (56, 600)).astype(np.float32)
        b = rng.integers(1, 254, (16, 560)).astype(np.float32)
        m = np.broadcast_to((np.arange(560) * 8 // 560 % 2 == 0).astype(np.uint8), b.shape).copy()
        items.append((a, b, m))
    expected = [cv2.matchTemplate(a, b, cv2.TM_CCOEFF_NORMED, mask=m) for a, b, m in items]
    with ThreadPoolExecutor(4) as pool:
        actual = list(pool.map(lambda args: masked_strip_ncc(*args), items))
    for a, b in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(a, b)


def test_private_gpu_sharing_preserves_device_selection(tmp_path, monkeypatch):
    import os
    from types import SimpleNamespace
    from fastfib.alignment import runner

    calls = []
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,3")
    monkeypatch.delenv("CUDA_MPS_PIPE_DIRECTORY", raising=False)
    monkeypatch.setattr(runner.shutil, "which", lambda _: "/fake/mps")
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda i: SimpleNamespace(uuid=f"physical-{i + 2}"),
    )
    monkeypatch.setattr(runner.subprocess, "run", lambda args, **kwargs: calls.append((args, kwargs)))
    (tmp_path / "logs").mkdir()
    with runner._gpu_sharing(tmp_path) as child_env:
        assert child_env["CUDA_VISIBLE_DEVICES"] == "GPU-physical-2,GPU-physical-3"
        assert calls[0][1]["env"]["CUDA_VISIBLE_DEVICES"] == child_env["CUDA_VISIBLE_DEVICES"]
        assert os.environ["CUDA_VISIBLE_DEVICES"] == "2,3"
    assert calls[1][1]["input"] == "quit\n"
    assert calls[0][1]["env"] == calls[1][1]["env"]
    monkeypatch.setenv("CUDA_MPS_PIPE_DIRECTORY", "/external/service")
    with runner._gpu_sharing(tmp_path) as child_env:
        assert child_env == {}
    assert len(calls) == 2  # Never start or stop a caller-owned service.


@requires_cuda
def test_all_pixel_selection_matches_direct_scoring_and_known_shifts():
    from fastfib.alignment._kernels.dense_selection import lanczos_peak, score

    rng = np.random.default_rng(17)
    images = [[rng.integers(0, 254, (128, 140), dtype=np.uint8) for _ in range(2)] for _ in range(2)]
    for row in images:
        for a in row:
            a[:5, :] = 255
            a[30:35, 10:20] = 255
    device = worker_device()
    _, candidates, values, mask = score(images, [[0, 0], [7, -4], [-5, 6]], device)
    y, x = np.nonzero(mask)
    for channel, (a, b) in enumerate(images):
        av = a[y, x].astype(float)
        av -= av.mean()
        expected = []
        for dy, dx in candidates:
            bv = b[y - dy, x - dx].astype(float)
            bv -= bv.mean()
            expected.append((av @ bv) / np.sqrt((av @ av) * (bv @ bv)))
        np.testing.assert_allclose(values[channel], expected, rtol=0, atol=2e-12)
    truth = np.array([12, -7])
    a = rng.integers(0, 254, (128, 140), dtype=np.uint8)
    b = np.roll(a, tuple(-truth), axis=(0, 1))
    results, _, _, _ = score([[a, b], [a, b]], [[0, 0], truth.tolist()], device)
    np.testing.assert_array_equal(results[0]["integer_shift_yx"], truth)
    assert results[0]["integer_ncc"] > 1 - 1e-12
    yy, xx = np.mgrid[-3:4, -3:4]
    peak, _ = lanczos_peak(np.exp(-((yy - 0.23) ** 2 + (xx + 0.31) ** 2) / 2))
    np.testing.assert_allclose(peak, [0.23, -0.31], atol=0.01)


def test_joint_solve_bridges_a_wrong_adjacent_shift():
    from fastfib.alignment.runner import _far_pairs, _solve_positions

    rng = np.random.default_rng(5)
    n = 60
    truth = np.cumsum(rng.normal(0, 2, (n, 2)), 0)
    truth -= truth[0]
    measurements = []
    for i in range(n - 1):
        shift = truth[i + 1] - truth[i] + rng.normal(0, 0.02, 2)
        if i in (30, 31):  # a damaged slice 31: both shifts through it are wrong
            shift = shift + [4.0, -3.0] * (1 if i == 30 else 1)
        measurements.append((i, i + 1, shift, [0.02, 0.02]))
    for k, i in _far_pairs(n):
        measurements.append((i, i + k, truth[i + k] - truth[i] + rng.normal(0, 0.02, 2), [0.02, 0.02]))
    positions, residual = _solve_positions(n, measurements)
    chain = np.vstack([np.zeros(2), np.cumsum([m[2] for m in measurements[: n - 1]], 0)])
    assert np.abs(chain[40:] - truth[40:]).max() > 5  # the chain alone carries the error on
    others = np.r_[0:31, 32:n]
    assert np.abs(positions[others] - truth[others]).max() < 0.2
    assert residual[30] > 1 and residual[31] > 1


def test_band_deviation_sees_one_slice_and_ignores_trend():
    from fastfib.alignment.runner import BAND_REACH, _band_deviations

    n, bands = 12, 3
    position = np.arange(n)[:, None, None] * np.array([0.3, -0.1]) * np.ones((1, bands, 1))
    odd = np.array([[0.5, 0.0], [0.0, 0.0], [-0.4, 0.2]])
    position[6] += odd  # one slice stretched against a steady trend
    shifts = {(i, k): position[i + k] - position[i] for k in range(1, BAND_REACH + 1) for i in range(n - k)}
    deviation = _band_deviations(shifts, n, bands)
    np.testing.assert_allclose(deviation[6], odd, atol=1e-12)
    np.testing.assert_allclose(deviation[1], 0, atol=1e-12)


def test_band_weight_is_the_repeatable_share():
    from fastfib.alignment.runner import _band_weights

    rng = np.random.default_rng(5)
    true = rng.normal(0, 0.3, (4000, 2, 2))
    true[:, 1] = 0  # second band: nothing but noise
    a, b = (true + rng.normal(0, 0.2, true.shape) for _ in range(2))
    weights = _band_weights((a + b) / 2, a, b)
    np.testing.assert_allclose(weights[0], 0.09 / (0.09 + 0.02), atol=0.03)
    assert weights[1].max() < 0.05
    assert not _band_weights(true[:5], true[:5], true[:5]).any()  # too few slices: unsupported


def test_vote_is_the_middle_band_whatever_one_band_says():
    from fastfib.alignment.runner import _vote

    bands = [[0.1, 0.0], [0.2, 0.1], [0.3, 0.2], None, [0.2, 0.1], [0.25, 0.1]]
    assert _vote(bands) == [0.2, 0.1]
    assert _vote([[50.0, -50.0]] + bands[1:]) == [0.25, 0.1]
    assert _vote([[0.1, 0.0], None, [0.2, 0.0], None]) is None


def test_step_thickness_is_recovered_where_the_sample_changes_coarseness():
    """A random volume, coarse in its first half and fine in its second, cut at uneven depths: the
    estimated steps follow the true ones and neither half is squeezed."""
    from scipy.ndimage import gaussian_filter

    from fastfib.alignment.depth import measure, thickness

    rng = np.random.default_rng(3)
    n, fine, lags, shifts = 260, 4, (4, 8, 16), (0, 1, 2, 3, 4, 6, 8, 12, 16)
    true = 1.0 + 0.5 * np.sin(np.arange(n - 1) / 17.0)
    depth = np.r_[0.0, np.cumsum(true)]
    planes_fine = int(depth[-1] * fine) + 2

    def texture(size):  # the same grain in every direction, in px and in nominal steps
        noise = rng.standard_normal((planes_fine, 96, 96)).astype(np.float32)
        out = gaussian_filter(noise, (size * fine, size, size))
        return out / out.std()

    blend = np.clip((np.arange(planes_fine) / planes_fine - 0.4) / 0.2, 0, 1)[:, None, None]
    volume = (1 - blend) * texture(8) + blend * texture(4)
    position = depth * fine
    below = np.floor(position).astype(int)
    share = (position - below)[:, None, None]
    planes = (1 - share) * volume[below] + share * volume[below + 1]
    planes = planes + 0.3 * rng.standard_normal(planes.shape).astype(np.float32)
    rows = [measure(planes, i, lags, shifts) for i in range(n)]
    along = np.array([[r[0] for r in rows]] * 2)
    sideways = np.array([[r[1] for r in rows]] * 2)
    steps = thickness(along, sideways, depth[-1], lags, np.array(shifts, float))["both"]
    # One detector: its own steps are the ones used.
    single = thickness(along[:1], sideways[:1], depth[-1], lags, np.array(shifts, float), ("A",))
    np.testing.assert_array_equal(single["both"], single["A"])
    assert abs(steps.sum() - depth[-1]) < 1e-6 and steps.min() > 0
    window = np.ones(9) / 9
    assert np.corrcoef(np.convolve(steps, window, "valid"), np.convolve(true, window, "valid"))[0, 1] > 0.8
    half = (n - 1) // 2
    assert abs(steps[:half].sum() / true[:half].sum() - 1) < 0.1

    # two pictures in a row with their contrast lost are bad pictures, not a thick step
    from fastfib.alignment.depth import SUSPECT, damaged_slices

    spoiled = planes.copy()
    for j in (100, 101):
        spoiled[j] = 0.1 * planes[j] + rng.standard_normal(planes[j].shape)
    rows = [measure(spoiled, i, lags, shifts) for i in range(n)]
    along = np.array([[r[0] for r in rows]] * 2)
    sideways = np.array([[r[1] for r in rows]] * 2)
    assert np.flatnonzero(damaged_slices(along)).tolist() == [100, 101]
    again = thickness(along, sideways, depth[-1], lags, np.array(shifts, float))["both"]
    assert again.max() < SUSPECT and np.abs(again - steps).max() < 0.5


def test_keep_clipped_lets_speckled_slices_be_compared():
    """Scattered clipped pixels (here 10%, as in 555 ESB) empty the default proposal mask."""
    from fastfib.alignment.algorithm import multiscale_proposals

    rng = np.random.default_rng(555)
    texture = gaussian_filter(rng.normal(size=(800, 900)), 2)
    image = np.clip(120 + texture * 300, 2, 253).astype(np.uint8)
    image[rng.random(image.shape) < 0.1] = 1
    moved = shift(image, (4, -6), order=0, mode="constant", cval=255)
    with pytest.raises(RuntimeError, match="Keep clipped pixels"):
        multiscale_proposals(image, moved, False)
    proposals = multiscale_proposals(image, moved, True)
    assert np.allclose(proposals, [(-4, 6)] * len(proposals), atol=0.25)


@requires_cuda
def test_keep_clipped_is_recorded(tmp_path):
    folders = [tmp_path / c for c in ("raw-A", "raw-B")]
    _shifted_stack(folders)
    align_dataset(folders, tmp_path / "plain", xy_nm=5, workers=1, deformations=False)
    align_dataset(folders, tmp_path / "kept", xy_nm=5, workers=1, deformations=False, keep_clipped=True)
    assert json.loads((tmp_path / "plain/run.json").read_text())["keep_clipped"] is False
    assert json.loads((tmp_path / "kept/run.json").read_text())["keep_clipped"] is True


def test_command_refuses_to_run_without_cuda(tmp_path, monkeypatch, capsys):
    from fastfib.commands import align

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    folders = [tmp_path / c for c in ("raw-A", "raw-B")]
    for folder in folders:
        folder.mkdir()
    code = align.main(
        [
            "--primary",
            str(folders[0]),
            "--secondary",
            str(folders[1]),
            "--xy-nm",
            "5",
            "--output",
            str(tmp_path / "run"),
        ]
    )
    assert code == 1
    assert "requires a CUDA GPU" in capsys.readouterr().err
    assert not (tmp_path / "run").exists()


def test_command_settings_and_output_names(tmp_path, monkeypatch):
    import argparse

    from fastfib.commands import align

    assert align._setting("separations=2, 4,8") == ("separations", [2, 4, 8])
    assert align._setting("band_passes=8") == ("band_passes", [8])
    assert align._setting(" vote_radius = 6 ") == ("vote_radius", 6)
    assert align._setting("harm_rise=-0.5") == ("harm_rise", -0.5)
    assert align._setting("acceptance_z=3") == ("acceptance_z", 3)
    for bad in ("vote_radius", "=3", "vote_radius=six", "separations=2,x"):
        with pytest.raises(argparse.ArgumentTypeError):
            align._setting(bad)

    calls = []

    def fake(detectors, output, **options):
        calls.append(dict(options, detectors=detectors, output=output))
        return dict(slices=3, applied_deformations=0, status="complete")

    monkeypatch.setattr(align, "align_dataset", fake)
    base = ["--xy-nm", "5", "--output", str(tmp_path / "run"), "--no-report"]
    # Two input folders of the same name: the written stacks are named by role instead.
    same = ["--primary", str(tmp_path / "a" / "InLens"), "--secondary", str(tmp_path / "b" / "InLens")]
    assert align.main(same + base + ["--setting", "vote_radius=6"]) == 0
    assert calls[-1]["outputs"] == {0: tmp_path / "run" / "primary", 1: tmp_path / "run" / "secondary"}
    assert calls[-1]["constants"] == {"vote_radius": 6}
    assert calls[-1]["z_nm"] == 5.0 and calls[-1]["unspaced_outputs"] is None
    distinct = ["--primary", str(tmp_path / "InLens"), "--secondary", str(tmp_path / "ESB")]
    assert align.main(distinct + base + ["--keep-unspaced"]) == 0
    assert calls[-1]["outputs"] == {0: tmp_path / "run" / "InLens", 1: tmp_path / "run" / "ESB"}
    assert calls[-1]["unspaced_outputs"] == {
        0: tmp_path / "run" / "InLens_unspaced",
        1: tmp_path / "run" / "ESB_unspaced",
    }
    # Given output folders are kept even when their names are the same.
    given = ["--output-primary", str(tmp_path / "x" / "out"), "--output-secondary", str(tmp_path / "y" / "out")]
    assert align.main(same + base + given + ["--no-even"]) == 0
    assert calls[-1]["outputs"] == {0: tmp_path / "x" / "out", 1: tmp_path / "y" / "out"}
    assert calls[-1]["z_nm"] is None
