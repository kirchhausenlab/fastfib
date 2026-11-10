# Sampled isotropic 3D edge-transition analysis

This folder is a standalone 3D extension of the `fibsem-fiji` Edge Transition
Analysis estimator. It does not import from or modify the separate 2D
`edge_transition` script.

For the scientific rationale, equations, exact upstream 2D algorithm, changes
in our 2D port, and the full 3D extension, see
[`SCIENTIFIC_METHOD.md`](SCIENTIFIC_METHOD.md).
The [analysis index](../README.md) links the other analysis
workflows.

There is no upstream Fiji 3D implementation to reproduce exactly. This method
extends the same basic measurement to a scalar `(z, y, x)` volume: it detects
sparse points on 3D edge surfaces, estimates their 3D gradient normals, samples
one-dimensional profiles through the volume with trilinear interpolation, and
measures the 37–63% transition width.

Only isotropic cubic voxels are supported. One scalar `voxel_size_nm` converts
voxel distances to nanometers; no anisotropic-spacing or directional-resolution
model is included.

## Run

Python 3.10 or newer is needed. Create a standalone environment with the local
requirements and open the notebook from this directory:

```bash
uv venv .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/jupyter lab edge_transition_3d_analysis.ipynb
```

Edit the first configuration cell and run all cells.

## Inputs

Each folder represents one volume. Every file directly inside it whose suffix
is `.tif` or `.tiff` is one XY plane. Planes are ordered lexically by filename,
so Z filenames must sort correctly, normally by using zero-padded numbers:

```text
plane_0000.tif
plane_0001.tif
...
plane_2499.tif
```

Each TIFF must contain exactly one scalar 2D page. Every primary plane must have
the same XY shape and dtype. Secondary folders must contain exactly the same
filenames and plane shapes; their dtype and intensity scale may differ. All
volumes must already be registered.

The main inputs are:

- `INPUT_FOLDER`: primary TIFF volume.
- `SECONDARY_FOLDERS`: optional `{label: folder}` mapping.
- `OUTPUT_FOLDER`: result folder.
- `SAMPLING_ROI`: `(x, y, z, width, height, depth)`. Random outer crops are
  selected only when the complete crop fits inside this user-chosen useful
  region. Set it explicitly to avoid irrelevant volume borders.
- `NUMBER_OF_CROPS`: number of unique random crop starts.
- `RANDOM_SEED`: makes the crop manifest reproducible.
- `MAX_WORKERS`: maximum simultaneous crop processes.
- `PARAMETERS`: 3D transition settings, including `voxel_size_nm`.

## Crop behavior

The production defaults are fixed at a `192³` outer crop and a central `128³`
accepted core. The 32-voxel shell on every side supplies context for local
thresholds, gradient averaging, spherical neighbor exclusion, and complete
profiles. The code rejects parameter combinations requiring a larger halo: the
halo must hold half the local-threshold cube, half the direction-averaging
cube, the neighbor-exclusion radius, and the farthest profile sample plus one
voxel (trilinear interpolation reads the neighbor beyond it).

Each crop is an independent analysis unit:

1. Read only the requested 192 XY regions from 192 consecutive TIFF planes.
2. Calculate float32 central-difference `(gx, gy, gz)` and magnitude arrays.
3. Calculate one 256-bin upper-CDF gradient threshold for that crop.
4. Stable-sort candidate voxels by gradient magnitude.
5. Apply greedy spherical neighbor exclusion using a 3D spatial hash.
6. Retain selected centers only when they lie in the central `128³` core.
7. Average the local 3D gradient and normalize it to a surface normal.
8. Calculate local thresholds from a cubic intensity neighborhood.
9. Sample a profile along the normal using trilinear interpolation.
10. Apply the original-style local min/max criteria and interpolated 37–63%
    transition estimator.

Valid transitions from all requested crops are pooled with one row per edge.
This is deliberately a sampled-region result, not an exhaustive analysis or a
claim about unsampled parts of the volume. Greedy neighbor exclusion is also
performed independently inside every crop, not globally across the full
volume.

Random crops can overlap. For the intended huge volumes and moderate crop
counts this is normally rare; every exact crop location is recorded so it is
visible and reproducible.

### Rejected crops

A crop is rejected in full when any of its selected edge candidates has an
undefined direction: its averaged gradient is not finite or shorter than
10⁻⁶, so there is no normal to sample along. The crop is not analyzed partially. Sampling continues
from the same seeded sequence, so the next proposal takes its place and the
run still ends with `NUMBER_OF_CROPS` accepted crops; the accepted set is
reproducible for a given seed. The run stops with an error when it would need
more proposals than `max_crop_attempts` (by default the larger of ten times
`NUMBER_OF_CROPS` and `NUMBER_OF_CROPS` + 100, and never more than the number
of crop positions the sampling ROI holds). `crop_manifest.csv` lists the
accepted crops only; `crop_attempts.csv` lists every proposal.

## Secondary folders and the common set

Edges are detected only in each primary crop. Every paired secondary crop is
measured at the exact primary `(x, y, z)` coordinates and `(nx, ny, nz)`
normals. A primary-valid edge is retained in final results only when it is also
valid in every secondary dataset. Therefore all final dataset NPZ files share
the same `primary_reference_index`, coordinates, normals, crop mapping, and row
order. Widths and intensity profiles remain dataset-specific.

No contrast inversion or direction flipping is performed.

## Performance

The full volume is never assembled. Each worker holds one crop and its working
arrays, with roughly a few hundred megabytes of peak memory for the default
layout. The main numerical operations are vectorized, local histogram
thresholds are evaluated in bounded batches, and neighbor exclusion uses a 3D
spatial hash rather than a quadratic comparison.

Uncompressed contiguous TIFF planes are read through memory maps, in the byte
order of the file, so only the requested XY region is copied. Compressed or non-memory-mappable TIFFs must be
decoded as complete planes by `tifffile`; the startup message reports how many
primary planes support direct memory mapping. If input decoding becomes the
measured bottleneck, reduce `MAX_WORKERS` to avoid overwhelming shared storage.

Crop processes restore results to manifest order before pooling, so parallel
completion order does not change numeric row order.

## Outputs

The root output folder contains the primary common-edge results:

- `combined_analysis_arrays.npz`: global and crop-local XYZ coordinates, 3D
  normals, transition widths, profiles, profile aggregates, crop mapping, and
  the shared `primary_reference_index`.
- `common_edge_selection.npz`: all primary-valid candidate identities and
  geometry, each secondary's individual validity mask and error flags, and the
  final common mask. Rejected profiles are not retained.
- `crop_manifest.csv`: exact random outer/core positions of the accepted crops.
- `crop_attempts.csv`: one row per proposed crop, accepted or rejected: its
  position, its `status` (`accepted` or
  `rejected_undefined_gradient_direction`), the number of candidates with an
  undefined direction, which rejected proposal it replaces, the proposal that
  finally filled that place, and its read and analysis times.
- `per_crop_summary.csv`: primary candidate/common counts, threshold, timing,
  and transition statistics per crop.
- `datasets_summary.csv`: directly comparable primary and secondary totals,
  with the mean, standard deviation, minimum and maximum width in voxels and
  in nanometers.
- `combined_summary.json`: complete parameters, sampling description, counts,
  statistics, input shape, and execution timings.
- `combined_transition_histogram.png`.
- `combined_intensity_profiles.png`.

Each secondary receives `secondary_<label>/` with its common-row NPZ, summary,
per-crop QC, histogram, and aggregate profile plot.

The error-flag bits in the selection audit are `1` for the local-minimum
criterion, `2` for the local-maximum criterion, `4` for a missing crossing or
width below the lower limit, `8` for width above the upper limit, and `16` for
non-finite profile/width data. A location whose local neighborhood is uniform
has no intensity range to take thresholds from and fails both criteria (`3`).

Counts and directions use the same names as the
[2D tool](../edge_transition/README.md): `initial_edge_count`,
`selected_edge_count`, `primary_valid_candidate_count`,
`individual_valid_count`, `common_valid_count`, and `normal_x`/`normal_y`
(with `normal_z` here).

The upstream BSD 3-Clause terms are retained in `LICENSE.fibsem-fiji`.
