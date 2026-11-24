# FastFIB server

The FastAPI server exposes `/api/*`, runs jobs, and serves the built web UI.
Use the [setup](../../docs/development.md#setup) and the [server commands](../../README.md#use-fastfib-in-the-browser). For development with
frontend hot reload, use the [web launcher](../web/README.md).

## Configuration

Set environment variables before starting the server:

| Variable | Purpose |
| --- | --- |
| `FASTFIB_FS_ROOTS` | Allowed existing filesystem roots, separated by `os.pathsep` (`:` on Linux); defaults to `/` when unset |
| `FASTFIB_DIST_DIR` | Built frontend directory; defaults to `apps/web/dist/` |
| `SERVER_HOSTNAME` | Hostname displayed in the built UI; defaults to the machine hostname |
| `FASTFIB_PYTHON` | Interpreter for FastFIB job subprocesses; normally the root `.venv/bin/python` |
| `FASTFIB_NEUROGLANCER_ROOT` | Default converted-dataset library; see [Neuroglancer](../../docs/reference/neuroglancer.md#configuration-and-cli) |
| `FASTFIB_ACCESS_TOKEN` | When set, every request except `/api/health` needs this token: opening `/?token=<token>` sets a cookie for later requests. The [Linux launcher](../../packaging/linux/README.md) sets it; unset means open access |
| `FASTFIB_PUBLIC_BASE_URL` | Browser-reachable base URL for Neuroglancer data links when the request URL is unsuitable |
| `FASTFIB_NEUROGLANCER_CORS_ORIGIN` | Origin of an external Neuroglancer allowed to read dataset files (`*` for any page); unset sends no cross-origin headers |

The server also exposes standalone `fastfib-validate-datasets`,
`fastfib-bbox-analysis`, `fastfib-neuroglancer-convert` and
`fastfib-neuroglancer-covers` commands. Run them with `uv run <command> --help`
from the repository root.

## Access from other computers

`fastfib-server` listens on `127.0.0.1` unless `--host` says otherwise: only the
computer it runs on can open it. Whoever can open FastFIB can browse, write and
delete the files of the account that runs the server, anywhere under the
filesystem roots. Before starting it with `--host 0.0.0.0` (or another
reachable address):

- Set `FASTFIB_FS_ROOTS` to the data folders FastFIB should work in. Unset, it
  is `/`: everything the account can reach.
- Set `FASTFIB_ACCESS_TOKEN` to a long random value and open
  `http://<SERVER_IP>:8000/?token=<token>` once per browser; without the token
  every request is refused. Without the variable the server is open to everyone
  who can reach the address, and it prints a warning at start.
- The token travels in clear text over plain HTTP. On a network you do not
  trust, put the server behind an HTTPS reverse proxy or reach it through an
  SSH tunnel (`ssh -L 8000:127.0.0.1:8000 <server>`) and keep the default host.
- Forwarded headers (`X-Forwarded-*`) are trusted only from the same computer.
  For a reverse proxy on another machine, set uvicorn's `FORWARDED_ALLOW_IPS`
  to its address.
- Everything the server writes belongs to the account that runs it. With
  `--world-writable` it creates files and folders that every user can change
  and delete (umask 000, inherited by the job processes), so people who submit
  jobs to a shared server can manage what their jobs wrote from their own
  accounts. Deleting a whole output folder also needs write permission on the
  save folder that holds it. Files written before the option was used keep their
  permissions.

## Development and checks

For backend-only development, from the repository root:

```bash
uv run fastfib-server --host 127.0.0.1 --port 8000 --reload
```

Target `apps/server/tests` with the [Python test command](../../docs/development.md#checks).
See [architecture](../../docs/architecture.md#jobs-and-ownership) for job lifetime
and client ownership, and the [Neuroglancer reference](../../docs/reference/neuroglancer.md)
for conversion, validation, and file-serving contracts.
