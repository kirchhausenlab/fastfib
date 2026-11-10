# Development

For working on FastFIB itself. Installing and using FastFIB is in the
[root README](../README.md).

## Setup

Use Python 3.11+ and install `uv`. Node.js is needed for frontend development
and builds; use a version supported by the frontend's Vite dependency. From the
repository root:

```bash
uv sync
npm --prefix apps/web ci
packaging/fetch-models.sh
```

The last command downloads the bundled trained models (about 0.9 GB, checked
against `packaging/linux/models.sha256`) into `fastfib/models/`, where the
server looks for them; run it again after an update to fetch only what changed.
Without them the Denoise page lists every bundled model as missing, and only
custom checkpoints can be used.

The repository is one uv workspace (`fastfib` and `apps/server`), with one
environment, the root `.venv/`, and one lock file, the root `uv.lock`. The
environment holds both packages and the Python test runner. `uv run` uses it
from any folder; run `uv sync` from the root, because inside a package folder
it installs only that package. For Python-only work, omit the npm command.

| Component | Purpose |
| --- | --- |
| [fastfib](../fastfib/README.md) | Training, fine-tuning, inference, and scientific scripts |
| [server](../apps/server/README.md) | FastAPI endpoints, jobs, filesystem access, and web serving |
| [web](../apps/web/README.md) | React/TypeScript interface and frontend development |

[Architecture](architecture.md) describes their boundaries. Agent instructions
live in [AGENTS.md](../AGENTS.md).

## Development server

```bash
npm --prefix apps/web run dev
```

The command asks whether FastFIB is for this computer only or for other
computers on the network too, then starts Vite and a reloading FastAPI process
using the server's uv project. Open `http://localhost:5173`, or the machine's
network address when you chose the network. Vite proxies `/api` to the backend,
choosing an available backend port starting at 8000. See the
[web README](../apps/web/README.md#development-options) for port overrides and
for answering the question in advance.

To run the built interface instead, as a user does:

```bash
npm --prefix apps/web run build
uv run fastfib-server --port 8000
```

Node.js is unnecessary at runtime when the built assets are already present.
See [server configuration](../apps/server/README.md#configuration) for
filesystem roots, model execution, and asset locations.

## Checks

From the repository root, run the relevant Python suite or pass a specific test
file to the same command, and lint and format with Ruff:

```bash
.venv/bin/python -m pytest fastfib/tests apps/server/tests
.venv/bin/ruff check .
.venv/bin/ruff format .
```

Frontend checks and browser-test setup are in the
[web README](../apps/web/README.md#checks); the analysis tools are tested in
their own environments (see the [analysis index](../analysis/README.md)). The
[checks workflow](../.github/workflows/checks.yml) runs all of them on every
push and pull request, and before each release.

Tests that need a CUDA GPU skip without one, and the workflow's machines have
none: about half of the alignment tests do not run there. Before publishing a
release, run them on a machine with a GPU and check that none was skipped:

```bash
.venv/bin/python -m pytest fastfib/tests/test_paired_alignment.py -rs
```

Publishing a release is described in the
[Linux installer](../packaging/linux/README.md#publishing-a-release).
