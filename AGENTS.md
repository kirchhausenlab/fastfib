# AGENTS

## Working rules

- Run Python tests from the repository root with `.venv/bin/python -m pytest ...`
  (or `uv run`). Do not use plain `python` for repository tests.
- Use the root `uv` environment for Python work; use Ruff for Python linting.
- Keep processing code callable independently of the browser and FastAPI routes.
- Preserve client ownership checks, filesystem-root validation, cancellation,
  and explicit overwrite handling when changing jobs or file operations.
- Surface failures explicitly; avoid success-shaped fallbacks for failed work.
- Numerical correctness takes priority over speed. Before using an optimization
  that could change scientific results (including sampling, reduced precision,
  or approximate scoring), compare it against the full calculation on
  representative and difficult cases. Record per-case numerical differences
  and any changes in rankings or conclusions; a favorable average is insufficient.
  If equivalence is not demonstrated, retain the full calculation and reject
  the shortcut. Never silently trade alignment quality or evaluation validity
  for runtime. Alignment scoring must use every valid pixel in the declared
  comparison region, not a sparse spatial grid.
- This project is in development: prefer the intended schema/API over migration
  machinery or compatibility layers unless the task requires compatibility.
- Run checks appropriate to the changed behavior; commands are in the
  [development guide](docs/development.md#checks) and [web README](apps/web/README.md#checks).

## Read when relevant

- Changing component boundaries, data conventions, or job ownership: read
  [architecture](docs/architecture.md).
- Changing training, fine-tuning, checkpoints, or inference: read
  [training](docs/reference/training.md).
- Changing Neuroglancer validation, conversion, serving, or viewer behavior:
  read [Neuroglancer](docs/reference/neuroglancer.md).
- Changing frontend components, styling, copy, or interaction: read
  [web UI conventions](docs/reference/web-ui.md).
- Changing scientific methods or their documentation: start with the
  [methods index](docs/README.md#scientific-methods) and the relevant method.

## Documentation

- Update the current reference when behavior changes; link to existing guidance
  instead of copying it. Use [the docs index](docs/README.md) to find its owner.
- Plans and reviews are working documents: once completed or superseded they
  leave the repository. Move what stays true into the current reference first.
- Record routine change summaries in commits/PRs.
