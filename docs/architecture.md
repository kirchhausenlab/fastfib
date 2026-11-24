# Architecture

FastFIB runs on a machine with access to microscopy datasets and compute
resources. Browsers on the local network submit work to that machine; paths in
the interface refer to the server filesystem.

## Components

| Component | Responsibility |
| --- | --- |
| [fastfib](../fastfib/src/fastfib) | Python processing, training, fine-tuning, and inference; owns the `fastfib` CLI |
| [server](../apps/server/fastfib_server) | FastAPI routes, filesystem checks, job orchestration, and serving built web assets |
| [web](../apps/web/src) | Client-rendered React/TypeScript interface for Preprocess, Align, Denoise, and Neuroglancer |
| [standalone scripts](../fastfib/scripts) | Thin command entrypoints |
| [analysis](../analysis/README.md) | Research tools kept apart from the application: no imports either way, own environments, left out of releases |

Keep processing callable without a browser or HTTP request. FastFIB commands
do not depend on the server or frontend. Server-side processing helpers such as
the Neuroglancer converter also expose Python/CLI entrypoints; API routes adapt
requests and jobs around them. Independent operations should not depend on
another workflow's UI or mutable state.

The server launches FastFIB stages in subprocesses, using the root Python
environment (`.venv/`) unless `FASTFIB_PYTHON` names another; without either it
refuses to start them. Stages report progress as `FASTFIB_PROGRESS` lines
(see [`fastfib.progress`](../fastfib/src/fastfib/progress.py)), which the server
turns into each job's completed fraction, current step and remaining time; a
stage whose later stages have no comparable finished stage reports only its own
remaining time. The server stops the job processes it started when it exits. Training uses PyTorch GPU execution; TIFF and conversion
work use CPU threads where appropriate. Select optimizations from measurements
of the actual compute and storage workload.

## Data conventions

- A source volume is a folder of ordered `.tif`/`.tiff` XY planes; the plane
  count supplies Z. Planes within a volume have matching XY shape.
- Array shapes are generally ZYX. Interfaces that request XYZ voxel sizes label
  that order explicitly. Neuroglancer stores physical voxel sizes in nanometers.
- Raw data commonly use `uint8`; supported input and output dtypes depend on
  the operation. Validate dtype at that operation's boundary: Preprocess accepts
  uint8, int8, uint16, int16 and float32; Align uint8 and uint16; Denoise
  uint8 only. Within one folder every TIFF has the same type; in Align and
  Denoise, sets may differ from each other.
- Masked (padding) pixels are the output type's maximum: 255 for 8-bit, 65535
  for 16-bit, whatever the source's mask value or Invert LUT.
- Paired detector stacks must remain spatially corresponding through cropping,
  resizing, alignment, and training-data preparation.
- Slice order is the same in Preprocess, Align, Denoise, training and
  Neuroglancer: the `.tif`/`.tiff` files directly inside the folder (suffix in
  any letter case), in natural, case-insensitive filename order, so `s_9`
  precedes `s_10`. `fastfib.slices` owns the rule. The standalone 3D edge tool
  in `analysis/` is separate and uses lexical order.

## Jobs and ownership

The browser stores a client ID and sends `X-FastFIB-ClientId` for job operations.
The server filters job listing, cancellation, and removal by that ID; Preprocess
bounding-box analyses (start, status, cancel) belong to the client that started them.
Neuroglancer validation tokens use the same ownership boundary. Preserve those
checks so one client's actions do not affect another client's jobs.

The UI submits to the queue by default. Queued work runs sequentially per
client; different clients can use the server concurrently. Stopping a queued
job takes it out of the queue; a stopped job, queued or running, ends as
`halted` (so does a stopped bounding-box analysis). An Align submission
with several detector sets becomes one independent job per set, queued in
order. Jobs and queued
runners live in server memory, so the queue survives page navigation but does
not survive a server restart. CPU/GPU resources and the Neuroglancer library
are shared. Client IDs provide application ownership, not authenticated accounts
or hardware resource isolation.

File operations resolve paths against configured filesystem roots, validate
outputs, and require explicit overwrite choices. No job writes an output that is,
contains or lies inside one of its input folders, since overwriting it would
delete input data. Overwriting deletes only what the same operation wrote: a
Save ROI or Denoise output, a command-line run folder and the record of an
output carry a `.fastfib-output` marker naming the operation (`fastfib.outputs`), an
alignment output its `.fastfib-alignment` file, a Pretrain run its
`pretrain_config.yaml`, a Neuroglancer dataset its manifest. Any other
non-empty folder at an output's place is refused, before the overwrite
question is asked. Save ROI always copies; it never links an output to its
source. See
[server configuration](../apps/server/README.md#configuration) and
[Neuroglancer publication behavior](reference/neuroglancer.md#publication-and-serving).

## Records of outputs

Each output folder that Preprocess, Align or Denoise writes in a save folder has
a record folder of the same name in that save folder's `fastfib/`
([`fastfib_server.records`](../apps/server/fastfib_server/records.py)), so
`fastfib` is not a valid output name. An output and its record are replaced
together, with the same overwrite question. The question also lists a record
whose output folder is gone. Records are FastFIB folders like any other output:
they carry a `.fastfib-output` marker, and any other folder in `fastfib/` is
refused. `fastfib/` itself must be a real folder, not a link.

| Job | Record of each output |
| --- | --- |
| Preprocess | `roi.txt` (the output folder holds only its slices and marker) |
| Align | `alignment/`: the run (`run.json`, `status.json`, checkpoints, logs) |
| Denoise | `denoise/`: settings, `manifest.yaml`, prepared data, fine-tuned model, compile cache; `inference_config.yaml` and `inference/` of that output |

Files that a job shares between its outputs (`alignment/`, `denoise/`) are in
the record of its first output; the records of the other outputs link to them
with relative symbolic links. When a record is replaced while other records
link into it, the files they link to first move into the first of those records,
the rest are relinked to it, and `MOVED.txt` there says where they came from
(paths written inside those files still name the old place). Renaming outputs or
records by hand breaks this correspondence.

Denoise deletes the prepared data (`denoise/dataset/`) once every output is
written, unless "Delete preprocessed dataset at the end" is off; a deletion
that fails leaves a warning on the finished job. A failed or stopped run keeps
it.

Pretrain writes its run folder as the output itself, and Neuroglancer writes to
its library; neither has a record.

## Further detail

- [Training and checkpoint contracts](reference/training.md)
- [Neuroglancer conversion and validation](reference/neuroglancer.md)
- [Frontend conventions and state](reference/web-ui.md)
- [Scientific methods](README.md#scientific-methods)
