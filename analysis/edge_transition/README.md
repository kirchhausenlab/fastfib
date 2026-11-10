# Standalone edge-transition analysis

This folder is a standalone Python port of **Edge Transition Analysis** from
[`davidshtengel/fibsem-fiji`](https://github.com/davidshtengel/fibsem-fiji),
release `v1.6.1`, commit `7e4d9e45afe3922acab487dfdd4ae78e8dae202f`.
It imports no FastFIB modules.

See the [scientific method](../edge_transition_3d/SCIENTIFIC_METHOD.md) for
equations and provenance, or the [analysis index](../README.md)
for other analysis workflows.

The numerical path mirrors the Fiji implementation: float32 central-difference
gradients, 256-bin CDF thresholds, stable gradient sorting, greedy neighbor
exclusion, 7 x 7 direction averaging, bilinear profiles, local min/max
criteria, and interpolated lower/upper crossings. The original profile and
aperture indexing conventions (including their asymmetries) are intentionally
retained because changing them changes results.

## Run

Python 3.10 or newer is needed. Create an environment with the local
requirements, then open the notebook from this directory:

```bash
uv venv .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/jupyter lab edge_transition_analysis.ipynb
```

Edit only the configuration cell near the top of the notebook. The key inputs
are:

- `INPUT_FOLDER`: the directory containing the images. Every `.tif` and `.tiff`
  file directly inside it is analyzed automatically (case-insensitively), and
  all accepted transitions are pooled into one result.
- `SECONDARY_DATASETS`: optional mapping of short labels to folders containing
  alternate versions of the same planes. Leave it as `{}` for primary-only
  analysis. For example:

  ```python
  SECONDARY_DATASETS = {
      "deblurred": Path("/path/to/deblurred"),
      "other_detector": Path("/path/to/other_detector"),
  }
  ```

  Labels are used in output directory names, so they may contain only letters,
  numbers, `.`, `_`, and `-`, and must start with a letter or number.
- `OUTPUT_FOLDER`: destination directory.
- `ROI`: `None` for the whole image, or `(x, y, width, height)` using zero-based
  ImageJ pixel coordinates. The right and bottom bounds are exclusive.
- `PAGE_INDICES`: pages to analyze. `[0]` matches Fiji opening the first/current
  slice. Each page is measured independently before its valid transitions are
  added to the common pool.
- `MAX_PLANES`: `None` to analyze every plane, or a positive integer such as
  `100` to sample that many planes uniformly without replacement. Keep
  `input_paths` as the complete discovered list: all configured folders are
  fully validated first, and only then is this sampling applied. `RANDOM_SEED`
  makes the sample reproducible. Selected planes are restored to sorted primary
  TIFF order, followed by `PAGE_INDICES` order within each TIFF, before they are
  analyzed and pooled.
- `RANDOM_SEED`: nonnegative integer used when `MAX_PLANES` is smaller than the
  available plane count. The summary records the seed and exact sampled plane
  indices, while `per_plane_summary.csv` records their filenames and pages.
- `MAX_WORKERS`: number of plane-analysis worker processes. The notebook
  defaults to 8, which was fastest in a small benchmark on a network
  filesystem. Use 1 for sequential debugging and benchmark nearby values on
  other machines rather than assuming more workers are always faster.
- `PARAMETERS`: the Fiji dialog parameters. Set `pixel_size_nm` explicitly for
  ordinary TIFFs; it only converts pixels to nanometers.

Only scalar 2D grayscale TIFF pages are accepted. RGB data and an unsliced 3D
volume are rejected instead of being converted implicitly. Every selected
plane of the primary input must have the same 2D shape, with or without
secondary datasets: the planes are validated as one `(z, y, x)` volume, and a
run with mixed shapes stops before anything is measured. Every pixel of the
analysed region (the ROI, or the whole plane) must be finite; a plane with NaN
or infinite pixels there stops the run instead of reporting "no edges".

To analyze one particular file, replace the discovered list in the input cell
with, for example:

```python
input_paths = [INPUT_FOLDER / "slice_01300_z=2.3451um.tif"]
```

When secondary datasets are enabled, use `MAX_PLANES` for a reproducible random
subset instead of slicing `input_paths`. An explicit one-file primary override still
requires each secondary folder to contain exactly that selected filename and
no extra TIFFs, because the complete primary input list defines the dataset
that is validated.

## Pooling behavior

The Fiji-compatible measurement remains a 2D, per-plane operation. In
particular, the primary gradient threshold is calculated separately for every
plane; using one threshold across a whole stack would change the original
algorithm. For each plane, the final selection is the intersection of the
primary-valid candidates and every secondary dataset's individual validity
mask. Only those common rows are concatenated for every dataset. Consequently,
every dataset's mean, sample standard deviation, histogram, profile statistics,
and directional ellipse use exactly the same edge population and row order.
Individual transitions receive equal weight; planes do not receive one equal
vote.

## Secondary datasets

All datasets are validated before the output folder is created or any edge is
measured. This validation covers the complete discovered folders even when
`MAX_PLANES` is set. Every secondary folder must contain exactly the same
`.tif`/`.tiff` filenames as the primary input. Matching is by exact filename,
not by the alphabetical position of a file. Each paired TIFF must also have the
same number of pages in the selected series and the same selected 2D page
shape. Together these checks establish the same selected `(z, y, x)` volume
shape. Pixel dtype and intensity scale may differ. The images must already be
spatially registered; this script does not align them.

The primary dataset is analyzed normally. For a secondary plane, the script
uses only the coordinates and unit directions of transitions that were valid
in its paired primary plane. It does not calculate a secondary gradient
threshold, detect or filter secondary edges, or perform neighbor exclusion
again. The primary sampling direction is used exactly as stored, with no
contrast-polarity detection or direction flipping. Local min/max intensity
thresholds are still recalculated from the secondary pixels because they are
part of measuring a transition at that fixed geometry.

A fixed primary location is not automatically a valid measurement in every
secondary image. The script first calculates every secondary's individual
validity mask, then ANDs all masks together. An edge rejected by any secondary
is therefore excluded from the primary and every secondary's final analysis.
The final primary and secondary NPZ files contain common edges only and share
the same `primary_reference_index`, coordinates, directions, plane mapping, and
row order. Transition distances and intensity profiles remain dataset-specific.

This is a paired complete-case comparison. It is fairer for direct
dataset-to-dataset comparisons, but a weak secondary dataset can reduce the
common population for every dataset and bias it toward easier, higher-contrast
edges. The summaries therefore report the primary candidate count, each
secondary's individually valid count, the common count, and the common
retention fraction.

## Outputs

Analysis uses one paired-plane job per selected plane. Inside a worker, the
primary candidates are detected, all paired secondary images are measured at
that geometry, and the common mask is formed before rejected profiles leave the
worker. Jobs run in separate processes and are restored to original input/page
order before pooling. Parallel and sequential runs therefore retain the same
transition order and pooled arithmetic without retaining every rejected
profile in parent-process memory. TIFF decoding inside each worker is
restricted to one thread to avoid nested oversubscription.

The output folder receives the primary combined result set and no per-image
subdirectories. A legacy `combined_edge_transitions.csv` from an earlier
version is removed when a new run starts:

- `combined_analysis_arrays.npz`: every numeric transition and intensity
  profile, aggregate profile curves, and compact per-plane identity/QC arrays.
  It contains common edges only. `primary_reference_index` is identical in
  every dataset NPZ and provides direct row identity across datasets.
  `transition_plane_index` maps each transition to the corresponding
  `plane_index` row, where source path, filename, page, and series are stored.
- `combined_summary.json`: parameters, summed counts, pooled statistics,
  per-plane threshold range, worker count, stage timings, output descriptions,
  and pooled directional ellipse fit.
- `per_plane_summary.csv`: lightweight traceability and QC, including source
  identity, image/ROI dimensions, threshold, counts, and per-plane statistics.
- `combined_transition_histogram.png` and
  `combined_transition_directional_distribution.png`. The directional
  ellipse always uses all transitions; only the displayed scatter is sampled
  deterministically when the pool exceeds 50,000 rows.
- `combined_intensity_profiles.png`: pooled raw-intensity mean and median with
  5th–95th and 25th–75th percentile bands. All individual numeric profiles
  remain in the NPZ file.

When `SECONDARY_DATASETS` is not empty, the root also receives:

- `datasets_summary.csv`, with one directly comparable row for the primary and
  each secondary. It distinguishes individual validity from common selection.
- `common_edge_selection.npz`, the compact audit trail over all primary-valid
  candidates. It stores candidate identity and geometry, each secondary's
  individual validity mask and error flags, the final common mask, and
  per-plane candidate/common counts. Rejected intensity profiles are not kept.

Each secondary gets its own `secondary_<label>/` directory containing the same
six filenames listed above. Its `combined_analysis_arrays.npz` contains only
the common rows, while its `per_plane_summary.csv` reports reference,
individual-valid, individual-failed, common-valid, common-excluded, and
failure-flag counts for every paired plane.

`x_roi`/`y_roi` reproduce the Fiji ResultsTable behavior when an ROI is used.
`x_image`/`y_image` include the ROI offset and refer to the source TIFF.
`normal_x`/`normal_y` are the unit sampling direction of each transition (the
averaged gradient direction), and `direction_deg` its angle.

Counts use the same names as the [3D tool](../edge_transition_3d/README.md):
`initial_edge_count` (above the gradient threshold), `selected_edge_count`
(after neighbor exclusion), `primary_valid_candidate_count` (valid in the
primary), `individual_valid_count` (valid in one secondary) and
`common_valid_count` (valid in every dataset, the population of every final
statistic).

The error-flag bits in the selection audit are `1` for the local-minimum
criterion, `2` for the local-maximum criterion, `4` for a missing crossing or
width below the lower limit, `8` for width above the upper limit, and `16` for
a non-finite width. A location whose local neighborhood is uniform has no
intensity range to take thresholds from and fails both criteria (`3`),
whatever the transition limits.

Adjacent planes from the same volume are usually correlated. The pooled
descriptive statistics intentionally treat their accepted edge transitions as
one measurement population; they should not be interpreted as independent
biological replicates for inferential statistics.

The core transition measurements are a direct behavioral port. The optional
directional ellipse uses SciPy's Levenberg-Marquardt solver with the same model,
Jacobian, initial guess, and evaluation limit as the Java/Apache Commons Math
implementation; only last-bit optimizer differences may occur. A fit that
reaches the evaluation limit without converging is reported as no fit.

The upstream BSD 3-Clause terms are retained in
`LICENSE.fibsem-fiji`. The associated preprint is *Image Analysis Tools for
Electron Microscopy*, DOI
[`10.64898/2026.03.11.711125`](https://doi.org/10.64898/2026.03.11.711125).
