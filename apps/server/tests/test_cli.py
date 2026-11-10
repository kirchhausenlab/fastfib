from __future__ import annotations

import io
import json
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

from fastfib_server import cli as server_cli
from fastfib_server import validate_datasets


class ServerCliTests(unittest.TestCase):
    def test_main_passes_args_to_uvicorn(self) -> None:
        with patch("fastfib_server.cli.uvicorn.run") as run_mock:
            server_cli.main(["--host", "127.0.0.1", "--port", "9001", "--reload"])

        run_mock.assert_called_once()
        kwargs = run_mock.call_args.kwargs
        self.assertEqual(kwargs["host"], "127.0.0.1")
        self.assertEqual(kwargs["port"], 9001)
        self.assertTrue(kwargs["reload"])
        # Forwarded headers are trusted from this computer only, uvicorn's default.
        self.assertNotIn("forwarded_allow_ips", kwargs)

    def test_the_server_listens_on_this_computer_only_unless_told_otherwise(self) -> None:
        with patch("fastfib_server.cli.uvicorn.run") as run_mock:
            server_cli.main([])
        self.assertEqual(run_mock.call_args.kwargs["host"], "127.0.0.1")

    def test_serving_other_computers_without_a_token_is_warned_about(self) -> None:
        import os
        from contextlib import redirect_stderr

        def stderr_of(argv: list[str], token: str = "") -> str:
            err = io.StringIO()
            with (
                patch("fastfib_server.cli.uvicorn.run"),
                patch.dict(os.environ, {"FASTFIB_ACCESS_TOKEN": token}),
                redirect_stderr(err),
            ):
                server_cli.main(argv)
            return err.getvalue()

        for host in ("127.0.0.1", "localhost", "::1"):
            self.assertEqual(stderr_of(["--host", host]), "")
        for host in ("0.0.0.0", "::", "192.168.1.20", "my-server"):
            warning = stderr_of(["--host", host])
            self.assertIn("no access token is set", warning)
            self.assertIn("FASTFIB_ACCESS_TOKEN", warning)
        self.assertEqual(stderr_of(["--host", "0.0.0.0"], token="secret"), "")


class ValidateDatasetsCliTests(unittest.TestCase):
    def test_main_exits_zero_for_valid(self) -> None:
        payload = {
            "valid": True,
            "reasons": [],
            "tifCountExpected": 1,
            "xyzShapeExpected": [1, 1, 1],
            "datasets": [],
        }
        out = io.StringIO()
        with patch("fastfib_server.validate_datasets.validate_datasets", return_value=payload):
            with redirect_stdout(out):
                with self.assertRaises(SystemExit) as cm:
                    validate_datasets.main(["/tmp/path"])
        self.assertEqual(cm.exception.code, 0)
        parsed = json.loads(out.getvalue())
        self.assertTrue(parsed["valid"])

    def test_main_exits_two_for_invalid(self) -> None:
        payload = {
            "valid": False,
            "reasons": ["bad"],
            "tifCountExpected": None,
            "xyzShapeExpected": None,
            "datasets": [],
        }
        out = io.StringIO()
        with patch("fastfib_server.validate_datasets.validate_datasets", return_value=payload):
            with redirect_stdout(out):
                with self.assertRaises(SystemExit) as cm:
                    validate_datasets.main(["/tmp/path"])
        self.assertEqual(cm.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
