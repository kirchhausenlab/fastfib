from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi import HTTPException
from fastapi.responses import FileResponse

from fastfib_server import app as app_module


class AppHelpersTests(unittest.TestCase):
    def test_get_dist_dir_uses_env_override(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(os.environ, {"FASTFIB_DIST_DIR": tmp}, clear=False):
                self.assertEqual(app_module.get_dist_dir(), Path(tmp).resolve())

    def test_get_server_hostname_prefers_env(self) -> None:
        with patch.dict(os.environ, {"SERVER_HOSTNAME": "my-host"}, clear=False):
            self.assertEqual(app_module.get_server_hostname(), "my-host")

    def test_render_index_html_escapes_hostname(self) -> None:
        template = "<div>__FASTFIB_SERVER_HOSTNAME__</div>"
        with patch.dict(os.environ, {"SERVER_HOSTNAME": "server<&>"}, clear=False):
            rendered = app_module.render_index_html(template)
        self.assertIn("server&lt;&amp;&gt;", rendered)


class AppRoutesTests(unittest.TestCase):
    def test_root_returns_503_when_dist_not_built(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(os.environ, {"FASTFIB_DIST_DIR": tmp}, clear=False):
                resp = app_module.root()

        self.assertEqual(resp.status_code, 503)
        self.assertIn("frontend is not built", resp.body.decode("utf-8"))

    def test_root_renders_index_with_hostname(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dist = Path(tmp)
            (dist / "index.html").write_text("<p>__FASTFIB_SERVER_HOSTNAME__</p>", encoding="utf-8")
            with patch.dict(
                os.environ,
                {"FASTFIB_DIST_DIR": str(dist), "SERVER_HOSTNAME": "render-host"},
                clear=False,
            ):
                resp = app_module.root()

        self.assertEqual(resp.status_code, 200)
        self.assertIn("render-host", resp.body.decode("utf-8"))

    def test_spa_fallback_serves_static_asset(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dist = Path(tmp)
            (dist / "index.html").write_text("<html>index</html>", encoding="utf-8")
            (dist / "app.js").write_text("console.log('ok');", encoding="utf-8")
            with patch.dict(os.environ, {"FASTFIB_DIST_DIR": str(dist)}, clear=False):
                resp = app_module.spa_fallback("app.js")

        self.assertIsInstance(resp, FileResponse)
        self.assertEqual(Path(resp.path).name, "app.js")

    def test_spa_fallback_rejects_api_prefix(self) -> None:
        with self.assertRaises(HTTPException) as cm:
            app_module.spa_fallback("api/not-a-route")
        self.assertEqual(cm.exception.status_code, 404)

    def test_spa_fallback_rejects_path_traversal(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dist = Path(tmp)
            (dist / "index.html").write_text("<html>index</html>", encoding="utf-8")
            with patch.dict(os.environ, {"FASTFIB_DIST_DIR": str(dist)}, clear=False):
                with self.assertRaises(HTTPException) as cm:
                    app_module.spa_fallback("../../README.md")
        self.assertEqual(cm.exception.status_code, 404)


if __name__ == "__main__":
    unittest.main()
