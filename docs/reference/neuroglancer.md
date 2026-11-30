# Neuroglancer

The Neuroglancer workflow converts TIFF stacks into a shared dataset library,
then opens selected layers in the bundled viewer. The converter also runs
without FastAPI through Python or the CLI.

## Inputs and output format

Each layer is a folder of naturally ordered 2D TIFF planes with matching shape
and dtype. All layers in a dataset share an explicitly supplied XYZ voxel size in
nanometers. Image and integer segmentation layers are supported; the supported
dtypes and conversion defaults live in
[manifest.py](../../apps/server/fastfib_server/neuroglancer/manifest.py).

The first layer sets the dataset's extent. Every other layer may be smaller and
placed inside it at an offset: whole voxels from the dataset's origin to the
layer's first voxel, XYZ, 0 by default (`LayerInput.offset_xyz`). The first layer
is at 0, and every layer must fit inside the extent at its offset; a crop and its
labels can so be shown where they lie in the full volume. Each layer keeps its own
shape and is stored as converted, without padding.

A dataset may also have boxes (`ConversionInput.boxes`): a name, an offset and a
size in voxels, XYZ, marking a region such as where a crop was cut. A box holds no
data and has no cover or TIFF copy; it must fit inside the extent, and its name
follows the layer-id rule and differs from every layer and other box. A
segmentation layer may have a color (`LayerInput.color`, `#RRGGBB`, stored
lowercase): the viewer shows every label of the layer in it. Without one,
Neuroglancer gives each label its own color.

The output is OME-Zarr v0.5 metadata with sharded Zarr v3 arrays. Array axes are
ZYX; physical axis names, units, and scale transforms are explicit. A layer placed
at an offset also has a translation, the offset in nanometers, on every pyramid
level; a layer at 0 has the scale only, as before offsets existed. An export is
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
records layer order, shape and offset (`layers[].offset_xyz`, voxels; absent in
datasets converted before offsets, read as 0), dtype, segmentation color
(`layers[].rendering.color`, only when given), boxes (`boxes[]` with `id`, `name`,
`offset_xyz` and `shape_xyz` in voxels; absent when there are none), voxel size,
conversion settings, status and library metadata; its paths (`layers[].relative_path`, `cover_images[].relative_path`)
are relative to the `.zarr` folder. zarr-python opens the `.zarr` folder and lists
only the layers, with a warning that `metadata` is not part of the hierarchy.

"Include TIFFs" (off by default; `--include-tiffs` on the command line) copies
the exact TIFF files each layer was converted from, never links. The exporter
neither crops nor changes the data type, so the copies always match the Zarr
data; other files in the source folder are not copied.

Segmentation layers support label picking and slice overlays. The viewer can
also expose the same voxels as a volume-rendered image layer, in the layer's color
when it has one. It does not generate meshes or Neuroglancer Precomputed output.
Each box opens as its own annotation layer holding one axis-aligned box, named
after the box (see [viewer.py](../../apps/server/fastfib_server/neuroglancer/viewer.py)).

## Validation and browser state

Validation separates expensive source inspection from mutable request checks:

| Source inspection | Request preflight |
| --- | --- |
| Resolved directories, ordered TIFF list, count, shapes, dtypes, and file signatures | Dataset/save/layer names, order and role, layer offsets and extent, segmentation colors, boxes and their extent, voxel size, conversion settings, library root, overwrite conflicts |

Successful API validation returns an opaque `validationId`, scoped to
`X-FastFIB-ClientId` and held in a short-lived server-process cache. Start rebinds
the inspected sources to current metadata and reuses them only if source
membership and every file's path/size/mtime signature still match. Otherwise it
inspects again. A token from another client cannot reuse that client's inspection.
Standalone `convert_dataset()` performs full validation when no result is supplied.

Validation stops at the first error: request metadata, source access, empty
folders, unsupported dtype/role, a layer outside the first layer's extent at its
offset, or a remaining inconsistent TIFF header. Header inspection uses a two-worker pool, selected from measurements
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
- The source is read once, one shard-deep Z-slab at a time (memory-mapped when
  the TIFF allows it, otherwise decoded once per plane). Every coarser level is
  derived from that slab in memory, each from the stored values of the level
  below; a level's unpaired last plane waits for the next slab, so every 2x2x2
  group is the one a whole-array step would use. A producer thread reads and
  downsamples slab k+1 while slab k is written; at most two slabs are held.
- Shards are written whole by [shards.py](../../apps/server/fastfib_server/neuroglancer/shards.py),
  which compresses inner chunks in parallel with the same Blosc codec and writes
  the files zarr-python writes for the same data, byte for byte (Morton chunk
  order, edge padding, empty chunks omitted, CRC32C-checked index at the end).
  zarr-python still creates the arrays and their metadata, and reads everything
  back. Its own sharded writes encode chunks one at a time and capped
  conversion at about 240 MiB/s. Concurrent writes own disjoint shards.
- Image pyramids take the mean of each 2x2x2 group (fewer voxels at odd edges).
  float32 and uint64 accumulate in float64 in a fixed order, then integer types
  are rounded with `np.rint` (half to even) and clipped. The 8–32-bit integer types
  get the same values in exact integer arithmetic: sums in a wider integer and a
  shift with round-half-to-even, tested against `np.rint` on every possible sum for
  8/16-bit types. Segmentation pyramids use nearest representative voxels. Odd
  dimensions remain supported.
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
  order. Memory follows shard geometry and worker counts (about two Z-slabs per
  layer plus the coarser levels' buffers); there is no fixed memory-byte cap or
  user-facing speed/memory mode.

Progress counts weighted source-work bytes for level 0, pyramid reads, and
verification. The backend supplies an ETA after warmup; the frontend uses it for
Neuroglancer jobs. Preserve exact values and complete-shard ownership when tuning
performance; compare every output file of a changed converter against the previous
one, byte for byte. Measured 2026-11-24 on the lab server (default settings,
uncompressed uint8 TIFFs on NFS, output to NFS): two layers of 1,865 planes of
2230 x 6125 px (51 GB) converted in 36–37 s, about 1.4 GB/s, with a peak of
12.8 GB of process memory (memory-mapped source pages not counted); the previous
zarr-python writer took 234–237 s, and output files were identical. Writing to
local disk instead took 29 s (before the integer pyramid path), so NFS writes are
a large share of what remains. Encode/read pool sizes from 16/8 to 32/32 changed
the time by under 10%.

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
grouped as Images and Segmentations, then its Boxes. The checked layers and boxes
open together with "Open in Neuroglancer". The tooltip of a layer placed at an
offset gives its size and offset, that of a colored segmentation its color, and
that of a box its size and offset.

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
(layers converted at once, default 2), `FASTFIB_NEUROGLANCER_ENCODE_WORKERS`
(threads per layer that compress and write shards, default 16),
`FASTFIB_NEUROGLANCER_READ_WORKERS` (threads per layer that read source planes and
downsample, default 8),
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
  --layer labels:segmentation:/path/to/crop_labels \
  --layer-offset labels:1200,800,350 \
  --layer-color labels:#f28c28 \
  --box crop:1200,800,350:500,500,200 \
  --library-root /path/to/library \
  --include-tiffs   # optional: also copy the source TIFFs
```

`--layer-offset name:x,y,z`, `--layer-color name:#RRGGBB` and
`--box name:x,y,z:w,h,d` (offset, then size, in voxels) are repeatable and optional.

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
