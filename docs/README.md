# Documentation

Start with the [root README](../README.md) for installing and using FastFIB.
The references below describe current behavior.

## Current reference

| Document | Read it for |
| --- | --- |
| [Architecture](architecture.md) | Component boundaries, data conventions, and job ownership |
| [Training and checkpoints](reference/training.md) | Base/deblur models, objectives, fine-tuning, resume, and inference |
| [Neuroglancer](reference/neuroglancer.md) | TIFF validation, conversion, output format, and serving |
| [Web UI conventions](reference/web-ui.md) | Component ownership, styling, copy, accessibility, and verification |
| [Development](development.md) | Developer setup, the development server, tests and checks |

Component usage stays beside the code: [FastFIB CLI](../fastfib/README.md),
[server](../apps/server/README.md), [web development](../apps/web/README.md), and
the [Linux installer and releases](../packaging/linux/README.md).

## Scientific methods

| Document | Status and purpose |
| --- | --- |
| [Paired InLens/ESB alignment](methods/paired-alignment.md) | Full-dataset CLI/API and Align-page algorithm: rigid shifts, deformed slices, band corrections, slice depth; parallelism, restart, validation and known limitations |
| [Paired alignment: validation record](methods/paired-alignment-validation-record.md) | Comparisons, timings and open observations of October 2026, on the code and data of their dates |
| [Analysis tools](../analysis/README.md) | Separate research tools (2D/3D edge-transition resolution); not part of the application |

## Maintaining these docs

Update a topic's current reference when its behavior changes. Keep installing and
using FastFIB in the root README (it is written for users), developer setup and
checks in [development](development.md), component commands beside their code, and scientific detail
with its method. Link instead of repeating those sources. Use commits/PRs for
routine progress. Completed plans and reviews do not stay in the repository:
move what remains true into the current reference.
