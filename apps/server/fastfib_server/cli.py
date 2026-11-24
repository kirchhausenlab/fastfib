from __future__ import annotations

import argparse
import ipaddress
import os
import sys

import uvicorn

from fastfib_server.access import TOKEN_ENV
from fastfib_server.fs_roots import ENV as FS_ROOTS_ENV

DEFAULT_HOST = "127.0.0.1"


def is_loopback(host: str) -> bool:
    """Whether only this computer can reach a server bound to ``host``."""
    if host.strip().lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host.strip()).is_loopback
    except ValueError:
        return False


def open_access_warning(host: str, port: int) -> str | None:
    """What to tell someone who serves FastFIB to other computers without an access token."""
    if is_loopback(host) or (os.environ.get(TOKEN_ENV) or "").strip():
        return None
    return (
        f"WARNING: FastFIB is listening on {host}:{port}, which other computers can reach, and no access "
        f"token is set.\n"
        f"Anyone who can reach this address can read, write and delete this account's files under the "
        f"filesystem roots ({FS_ROOTS_ENV}; everything, when unset).\n"
        f"Set {TOKEN_ENV} to require a token, limit {FS_ROOTS_ENV}, or use --host {DEFAULT_HOST}."
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="fastfib-server", description="Run the FastFIB infrastructure server.")
    parser.add_argument(
        "--host",
        default=DEFAULT_HOST,
        help=f"Address to listen on (default: {DEFAULT_HOST}, this computer only; 0.0.0.0 for every network).",
    )
    parser.add_argument("--port", default=8000, type=int, help="Bind port (default: 8000).")
    parser.add_argument(
        "--reload",
        action="store_true",
        help="Enable auto-reload (development only).",
    )
    parser.add_argument(
        "--world-writable",
        action="store_true",
        help=(
            "Create every file and folder readable and writable by every user of this computer and its "
            "file servers (umask 000), so that people who use a shared server can change and delete what "
            "their jobs wrote."
        ),
    )
    args = parser.parse_args(argv)

    if args.world_writable:
        # Inherited by the job processes and by uvicorn's reloader and workers.
        os.umask(0)
        print(
            "FastFIB creates files and folders that every user can change and delete (--world-writable).",
            file=sys.stderr,
            flush=True,
        )

    warning = open_access_warning(args.host, args.port)
    if warning:
        print(warning, file=sys.stderr, flush=True)

    # Forwarded headers are trusted from this computer only (uvicorn's default); a reverse proxy on
    # another machine is named with uvicorn's FORWARDED_ALLOW_IPS.
    uvicorn.run(
        "fastfib_server.app:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        proxy_headers=True,
    )
