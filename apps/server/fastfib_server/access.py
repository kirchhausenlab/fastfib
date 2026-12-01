"""Optional access token for installed copies that serve a single user on localhost.

When ``FASTFIB_ACCESS_TOKEN`` is set, every request except the health check needs
the token. The launcher opens ``/?token=<token>``; the server answers with a cookie
and a redirect to the same page without the token, so the browser's later
requests (including Neuroglancer data fetched by the in-app viewer) carry it.
Without the variable, the server is open, as in development and shared-server use.
"""

from __future__ import annotations

import html
import logging
import os
import re
import secrets
import urllib.parse

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, Response

TOKEN_ENV = "FASTFIB_ACCESS_TOKEN"
COOKIE_NAME = "fastfib_access"
_OPEN_PATHS = {"/api/health"}


def configured_token() -> str | None:
    return (os.environ.get(TOKEN_ENV) or "").strip() or None


def _matches(candidate: str | None, token: str) -> bool:
    return candidate is not None and secrets.compare_digest(candidate.encode(), token.encode())


def _url_without_token(request: Request) -> str:
    query = [(k, v) for k, v in urllib.parse.parse_qsl(request.url.query, keep_blank_values=True) if k != "token"]
    path = request.url.path
    return f"{path}?{urllib.parse.urlencode(query)}" if query else path


def _forbidden(request: Request) -> Response:
    if request.url.path.startswith("/api/"):
        return JSONResponse({"detail": "Missing or invalid FastFIB access token."}, status_code=403)
    message = (
        "This FastFIB page was opened without its access key. "
        "Open FastFIB from its icon; it opens the browser with the right address."
    )
    return HTMLResponse(f"<p>{html.escape(message)}</p>", status_code=403)


_TOKEN_IN_URL = re.compile(r"([?&]token=)[^&\s\"']*")


def redact_token(text: str) -> str:
    """``text`` with the value of every ``token=`` query parameter removed."""
    return _TOKEN_IN_URL.sub(r"\1[redacted]", text)


class _RedactTokenFilter(logging.Filter):
    """Keeps the access token out of the request log: the launcher's link carries it in the address."""

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.args, tuple):
            record.args = tuple(redact_token(arg) if isinstance(arg, str) else arg for arg in record.args)
        if isinstance(record.msg, str):
            record.msg = redact_token(record.msg)
        return True


def keep_token_out_of_logs() -> None:
    """Redact the token in uvicorn's request and error logs (idempotent)."""
    for name in ("uvicorn.access", "uvicorn.error"):
        logger = logging.getLogger(name)
        if not any(isinstance(existing, _RedactTokenFilter) for existing in logger.filters):
            logger.addFilter(_RedactTokenFilter())


def install_access_token(app: FastAPI) -> None:
    keep_token_out_of_logs()

    @app.middleware("http")
    async def require_access_token(request: Request, call_next):
        token = configured_token()
        if token is None or request.url.path in _OPEN_PATHS:
            return await call_next(request)
        if (
            request.method == "OPTIONS"
            and request.url.path.startswith("/api/neuroglancer/serve/")
            and (os.environ.get("FASTFIB_NEUROGLANCER_CORS_ORIGIN") or "").strip()
        ):
            return await call_next(request)

        if _matches(request.query_params.get("token"), token):
            response = RedirectResponse(_url_without_token(request), status_code=303)
            response.set_cookie(COOKIE_NAME, token, httponly=True, samesite="lax", path="/")
            return response
        if _matches(request.cookies.get(COOKIE_NAME), token):
            return await call_next(request)
        return _forbidden(request)
