from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from fastfib_server import access
from fastfib_server.app import app

TOKEN = "s3cret-token"


class AccessTokenTests(unittest.TestCase):
    def setUp(self) -> None:
        self._dist = tempfile.TemporaryDirectory()
        Path(self._dist.name, "index.html").write_text("<p>app</p>", encoding="utf-8")
        patcher = patch.dict(os.environ, {access.TOKEN_ENV: TOKEN, "FASTFIB_DIST_DIR": self._dist.name})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(self._dist.cleanup)
        self.client = TestClient(app)

    def test_requests_without_token_are_refused(self) -> None:
        self.assertEqual(self.client.get("/").status_code, 403)
        resp = self.client.get("/api/status/gpus")
        self.assertEqual(resp.status_code, 403)
        self.assertIn("access token", resp.json()["detail"])

    def test_wrong_token_is_refused(self) -> None:
        resp = self.client.get("/?token=wrong", follow_redirects=False)
        self.assertEqual(resp.status_code, 403)
        self.client.cookies.set(access.COOKIE_NAME, "wrong")
        self.assertEqual(self.client.get("/").status_code, 403)

    def test_health_check_stays_open(self) -> None:
        self.assertEqual(self.client.get("/api/health").json(), {"status": "ok"})

    def test_token_in_url_sets_cookie_and_redirects_without_it(self) -> None:
        resp = self.client.get(f"/align?token={TOKEN}&tab=2", follow_redirects=False)
        self.assertEqual(resp.status_code, 303)
        self.assertEqual(resp.headers["location"], "/align?tab=2")
        self.assertEqual(resp.cookies.get(access.COOKIE_NAME), TOKEN)

        followed = self.client.get(resp.headers["location"])
        self.assertEqual(followed.status_code, 200)
        self.assertIn("app", followed.text)

    def test_server_is_open_when_no_token_is_configured(self) -> None:
        with patch.dict(os.environ, {access.TOKEN_ENV: ""}):
            self.assertEqual(self.client.get("/").status_code, 200)


if __name__ == "__main__":
    unittest.main()


class TokenStaysOutOfLogsTests(unittest.TestCase):
    def test_the_request_log_never_shows_the_token(self) -> None:
        import logging

        access.keep_token_out_of_logs()
        access.keep_token_out_of_logs()  # installing twice adds one filter
        logger = logging.getLogger("uvicorn.access")
        self.assertEqual(sum(isinstance(f, access._RedactTokenFilter) for f in logger.filters), 1)

        with self.assertLogs("uvicorn.access", level="INFO") as captured:
            # The call uvicorn makes for each request.
            logger.info('%s - "%s %s HTTP/%s" %d', "127.0.0.1:5000", "GET", f"/?token={TOKEN}&page=align", "1.1", 303)
            logger.info('%s - "%s %s HTTP/%s" %d', "127.0.0.1:5000", "GET", "/api/jobs/list?x=1", "1.1", 200)
        first, second = (record.getMessage() for record in captured.records)
        self.assertNotIn(TOKEN, first)
        self.assertEqual(first, '127.0.0.1:5000 - "GET /?token=[redacted]&page=align HTTP/1.1" 303')
        self.assertEqual(second, '127.0.0.1:5000 - "GET /api/jobs/list?x=1 HTTP/1.1" 200')

    def test_redaction_leaves_other_parameters_alone(self) -> None:
        self.assertEqual(access.redact_token("/a?x=1&token=abc-DEF_1&y=2"), "/a?x=1&token=[redacted]&y=2")
        self.assertEqual(access.redact_token("/a?mytoken=abc"), "/a?mytoken=abc")
        self.assertEqual(access.redact_token("/a?x=1"), "/a?x=1")
