# Neuroglancer

The Neuroglancer workflow converts TIFF stacks into a shared dataset library,
then opens selected layers in the bundled viewer. The converter also runs
without FastAPI through Python or the CLI.

## Inputs and output format

Each layer is a folder of naturally ordered 2D TIFF planes with matching shape
and dtype. All layers in a dataset share volume shape and an explicitly supplied
XYZ voxel size in nanometers. Image and integer segmentation layers are supported;
the supported dtypes and conversion defaults live in
[manifest.py](../../apps/server/fastfib_server/neuroglancer/manifest.py).

The output is OME-Zarr v0.5 metadata with sharded Zarr v3 arrays. Array axes are
ZYX; physical axis names, units, and scale transforms are explicit. An export is
a folder named by its save name, holding only:

```text
<name>/
  <name>.zarr/
    zarr.json              # a plain Zarr v3 group: {"zarr_format": 3, "node_type": "group", "attributes": {}}
    metadata/              # not a Zarr node
      manifest.json
      cover/<layer>.png
    <layer>/               # one OME-Zarr per layer, its folder named by the layer id
      zarr.json
      0/ 1/ ...            # pyramid levels
  <name>_tiff/             # only with "Include TIFFs"
    <layer>/               # copies of the layer's source TIFFs, with their names
```

Save names and layer ids use only letters, digits, `.`, `_` and `-`, and do not
start with `.`; `metadata` is not a layer id. The manifest (`schema_version` 2)
records layer order, shape, dtype, voxel size, conversion settings, status and
library metadata; its paths (`layers[].relative_path`, `cover_images[].relative_path`)
are relative to the `.zarr` folder. zarr-python opens the `.zarr` folder and lists
only the layers, with a warning that `metadata` is not part of the hierarchy.

"Include TIFFs" (off by default; `--include-tiffs` on the command line) copies
the exact TIFF files each layer was converted from, never links. The exporter
neither crops nor changes the data type, so the copies always match the Zarr
data; other files in the source folder are not copied.

Segmentation layers support label picking and slice overlays. The viewer can
also expose the same voxels as a volume-rendered image layer. It does not
generate meshes or Neuroglancer Precomputed output.

## Validation and browser state

Validation separates expensive source inspection from mutable request checks:

| Source inspection | Request preflight |
| --- | --- |
| Resolved directories, ordered TIFF list, count, shapes, dtypes, and file signatures | Dataset/save/layer names, order and role, voxel size, conversion settings, library root, overwrite conflicts |

Successful API validation returns an opaque `validationId`, scoped to
`X-FastFIB-ClientId` and held in a short-lived server-process cache. Start rebinds
the inspected sources to current metadata and reuses them only if source
membership and every file's path/size/mtime signature still match. Otherwise it
inspects again. A token from another client cannot reuse that client's inspection.
Standalone `convert_dataset()` performs full validation when no result is supplied.

Validation stops at the first error: request metadata, source access, empty
folders, unsupported dtype/role, cross-layer mismatch, or a remaining inconsistent
TIFF header. Header inspection uses a two-worker pool, selected from measurements
on a network filesystem.

Changing source paths or source-layer membership invalidates browser validation
and discards in-flight responses. Editing metadata/settings retains source
inspection while local form checks still control Start. Overwrite conflicts are
checked again at start. Submitting leaves the user on Convert without a needless
Library refresh; the selected tab survives navigation between workflows.

## Conversion and numerical guarantees

- Level 0 preserves source voxel values and dtype exactly. Every loaded plane
  must match its validated shape/dtype, and source signatures are checked again
  before a layer is finalized.
- Memory-mappable TIFFs supply regions directly. During level-0 writing,
  compressed/non-mappable planes are decoded once per natural Z-shard slab,
  avoiding whole-plane rereads for each XY shard.
- Each pyramid destination shard is assembled and written once, using source
  slabs aligned to chunk depth. Mapped inputs feed level 1 directly; other paths
  read the previous Zarr level. Concurrent writes own disjoint outer shards.
- Image pyramids preserve the exact mean, accumulation order, `np.rint`, clipping,
  and output dtype behavior. Safe integer paths use exact integer accumulators;
  float and uint64 paths retain float64 accumulation. Segmentation pyramids use
  nearest representative voxels. Odd dimensions remain supported.
- Verification samples inner chunks and compares source/output crops exactly.
  Verification may read source data separately from writing.
- Each layer's cover is the middle XY plane of the coarsest pyramid level still
  at least 768 px wide, read back from the Zarr output (see
  [covers.py](../../apps/server/fastfib_server/neuroglancer/covers.py)). Contrast
  maps the 1st–99th percentiles of the content to black and white, ignoring the
  no-data mask (pixels at the dtype minimum or maximum, plus 2 px around them);
  the mask keeps its value. The plane is then shrunk smoothly to 768 px on its
  long side. Covers are served with `Cache-Control: no-cache`, so rebuilt
  covers show up at once.
- Independent layers may convert concurrently, with results restored to request
  order. Memory follows shard geometry and bounded worker counts; there is no
  fixed memory-byte cap or user-facing speed/memory mode.

Progress counts weighted source-work bytes for level 0, pyramid reads, and
verification. The backend supplies an ETA after warmup; the frontend uses it for
Neuroglancer jobs. Preserve exact values and complete-shard ownership when tuning
performance. One measured workload (256 uint8 planes of 2216 x 4496 px, default
compression) converted in 12.5 s with a peak of 4.2 GiB of memory; reading one
chunk depth at a time lowered the peak to 1.7 GiB and took 17.1 s. That is one
workload and its time/memory tradeoff, not a general guarantee.

## Publication and serving

Source and output paths are resolved against filesystem roots. Slugs and served
relative paths are validated to prevent escaping their dataset directories.
Conversion writes to a hidden staging directory and publishes only after layer
conversion, verification and the TIFF copies; the manifest with `status: "ready"`
is written last. Existing output requires explicit overwrite, checked
again at publication. Only a dataset an earlier conversion wrote (a folder with
a readable manifest) is replaced; any other non-empty folder at the save name
is refused, as is a save name that is, holds or lies inside a source folder.
Overwrite preserves catalog tags and description from the existing manifest.

Cancellation is checked during conversion; failures clean up staging by default.
An administrative option can retain failed staging for inspection. Overwriting
renames the old dataset aside, moves the new one into place and then deletes
the old one; if the move fails, the old dataset is put back. An old dataset left
aside by a killed process is restored by the next conversion to that save name.

Data serving (`/api/neuroglancer/data/<name>/<path>`) serves files of the
export's `.zarr` folder, with `<path>` as in the manifest; a layer's Neuroglancer
source is that layer's folder with the `zarr3` driver. The TIFF copies are not
served. It supports GET/HEAD and single byte ranges. FastFIB's viewer reads the
data from its own origin, so no cross-origin (CORS) headers are sent unless
`FASTFIB_NEUROGLANCER_CORS_ORIGIN` names an origin allowed to read it (`*` for
any page). Incomplete staging directories and datasets that are not ready stay
out of the library listing; a dataset whose manifest cannot be read, or has another
schema version, is listed under `unreadable` with the reason.
Job ownership follows the [shared job contract](../architecture.md#jobs-and-ownership);
the dataset library itself is shared.

## Library layout

The Library lists the filtered datasets on the left, each with its last update
date (MM/DD/YY). The chosen dataset (the first listed by default) is shown on
the right: its title with the voxel size and dimensions below it, the
description and hashtags (edited together with the pencil), and its layers
grouped as Images and Segmentations. The checked layers open together with
"Open in Neuroglancer".

Beside the title, a preview shows the cover of one image layer, named on the
image; segmentation covers are not shown. The arrows step through the image
layers. With several image layers the preview starts on the second, usually
the denoised one. "Fit", the default, fills the frame; "Full" shows the whole
image on white. Clicking the preview opens it at full size.

## Library hashtags

Each dataset has editable hashtags stored in its manifest and one read-only
hashtag derived from its XYZ voxel size when listed, such as `#1x1x1nm` or
`#5x5x10nm`. The description and hashtags can be given when converting; when
overwriting a dataset, a field left empty keeps the dataset's existing value.
The library lists every hashtag in use with its dataset
count; choosing hashtags shows only datasets that carry all of them
(case-insensitive). The text filter also matches hashtags.

## Configuration and CLI

`FASTFIB_NEUROGLANCER_ROOT` selects the default library. If unset, it is
`~/FastFIB/neuroglancer`, as for the [Linux launcher](../../packaging/linux/README.md). One exception:
on a machine where the Kirchhausen lab's shared library, `/nfs/scratch2/shared/neuroglancer/datasets`,
exists, that folder is the default instead. The GUI or CLI can select
another allowed root. Server URL and filesystem-root configuration are documented
in the [server README](../../apps/server/README.md#configuration).

Administrative conversion controls are `FASTFIB_NEUROGLANCER_LAYER_WORKERS`
(default 2), `FASTFIB_NEUROGLANCER_WRITE_WORKERS` (default 4),
`FASTFIB_NEUROGLANCER_STAGING_TTL_SECONDS`, and
`FASTFIB_KEEP_FAILED_NEUROGLANCER_STAGING` (1/true/yes/on or 0/false/no/off).
Worker counts are positive integers and the staging TTL a non-negative number of
seconds after which leftover staging folders are removed (0: never); any other
value fails the conversion.

From the repository root, substituting existing input and output locations:

```bash
uv run fastfib-neuroglancer-convert \
  --dataset-name Example --output-slug example \
  --description "Optional *Markdown* notes" --hashtag "#mito" \
  --voxel-size 1,1,1 \
  --layer image:image:/path/to/tiffs \
  --library-root /path/to/library \
  --include-tiffs   # optional: also copy the source TIFFs
```

To rebuild the layer covers of converted datasets after the cover rule changes (all
ready datasets when no folder names are given; manifests and layers are not
touched):

```bash
uv run fastfib-neuroglancer-covers [folder names...] --library-root /path/to/library
```

## Implementation and verification

The [Neuroglancer package](../../apps/server/fastfib_server/neuroglancer) separates
validation, conversion, manifest/catalog, file serving, and viewer-state creation.
The [backend suite](../../apps/server/tests/test_neuroglancer.py) covers reuse and
invalidation, mapped/decoded equality, pyramid edge cases, work totals, and serving.
The [page tests](../../apps/web/src/pages/NeuroglancerPage.test.tsx) cover validation
retention and browser state. Use the [Python](../development.md#checks) and
[frontend](../../apps/web/README.md#checks) check commands for affected behavior.
