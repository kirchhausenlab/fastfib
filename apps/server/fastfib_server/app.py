from __future__ import annotations

import html
import os
import socket
from pathlib import Path

from fastapi import APIRouter, FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse

from fastfib_server import fastfib_env
from fastfib_server.access import install_access_token
from fastfib_server.align_api import router as align_router
from fastfib_server.fs_api import router as fs_router
from fastfib_server.jobs_api import router as jobs_router
from fastfib_server.neuroglancer.api import router as neuroglancer_router
from fastfib_server.preprocess_api import router as preprocess_router
from fastfib_server.status import get_cpu_activity, get_nvidia_gpu_memory


def get_dist_dir() -> Path:
    override = os.environ.get("FASTFIB_DIST_DIR")
    if override:
        return Path(override).expanduser().resolve()
    return (fastfib_env.repo_root() / "apps" / "web" / "dist").resolve()


def get_server_hostname() -> str:
    value = os.environ.get("SERVER_HOSTNAME")
    if value:
        return value
    return socket.gethostname()


def load_index_html(dist_dir: Path) -> str | None:
    index_path = dist_dir / "index.html"
    if not index_path.is_file():
        return None
    return index_path.read_text(encoding="utf-8")


def render_index_html(index_html: str) -> str:
    hostname = html.escape(get_server_hostname())
    return index_html.replace("__FASTFIB_SERVER_HOSTNAME__", hostname)


app = FastAPI(title="FastFIB")
install_access_token(app)

api = APIRouter(prefix="/api")


@api.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@api.get("/status/cpu")
async def status_cpu() -> dict:
    return await get_cpu_activity()


@api.get("/status/gpus")
def status_gpus() -> dict:
    return get_nvidia_gpu_memory()


api.include_router(fs_router)
api.include_router(preprocess_router)
api.include_router(align_router)
api.include_router(jobs_router)
api.include_router(neuroglancer_router)

app.include_router(api)


@app.get("/")
def root() -> HTMLResponse:
    dist_dir = get_dist_dir()
    index_html = load_index_html(dist_dir)
    if index_html is None:
        msg = (
            "FastFIB backend is running, but the frontend is not built.\n"
            "Build the frontend with `cd apps/web && npm install && npm run build`.\n"
        )
        return HTMLResponse(
            f"<pre>{html.escape(msg)}</pre>",
            status_code=503,
        )
    return HTMLResponse(render_index_html(index_html))


@app.get("/{path:path}")
def spa_fallback(path: str):
    if path.startswith("api/"):
        raise HTTPException(status_code=404)

    dist_dir = get_dist_dir()
    if not dist_dir.is_dir():
        raise HTTPException(status_code=404)

    requested = (dist_dir / path).resolve()
    try:
        requested.relative_to(dist_dir)
    except ValueError as exc:
        raise HTTPException(status_code=404) from exc

    if requested.is_file():
        return FileResponse(requested)

    index_html = load_index_html(dist_dir)
    if index_html is None:
        raise HTTPException(status_code=404)
    return HTMLResponse(render_index_html(index_html))
