from __future__ import annotations

import unittest
from unittest.mock import patch

from fastfib import cli


class CliTests(unittest.TestCase):
    def test_cli_command_module_name(self) -> None:
        self.assertEqual(cli._command_module("train"), "fastfib.commands.train")
        self.assertEqual(
            cli._command_module("train-deblur"),
            "fastfib.commands.train_deblur",
        )
        self.assertEqual(cli._command_module("finetune"), "fastfib.commands.finetune")

    def test_cli_strips_leading_double_dash_for_passthrough_args(self) -> None:
        with patch("fastfib.cli._run_command", return_value=0) as mocked:
            with self.assertRaises(SystemExit) as cm:
                cli.main(["train", "--", "--config", "x.yaml"])
        self.assertEqual(cm.exception.code, 0)
        mocked.assert_called_once_with("train", ["--config", "x.yaml"])


class VersionTests(unittest.TestCase):
    def test_the_version_is_the_release_tag(self) -> None:
        import tempfile
        from pathlib import Path

        from fastfib import DEVELOPMENT_VERSION, read_version

        with tempfile.TemporaryDirectory() as tmp:
            version_file = Path(tmp) / "VERSION"
            self.assertEqual(read_version(version_file), DEVELOPMENT_VERSION)
            version_file.write_text("v1.2.3\n")
            self.assertEqual(read_version(version_file), "1.2.3")
            for not_a_tag in ("", "1.2.3", "v1.2/../..", "latest"):
                version_file.write_text(not_a_tag)
                self.assertEqual(read_version(version_file), DEVELOPMENT_VERSION)

    def test_cli_prints_the_version(self) -> None:
        import contextlib
        import io

        import fastfib

        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            cli.main(["--version"])
        self.assertEqual(out.getvalue().strip(), f"fastfib {fastfib.__version__}")


if __name__ == "__main__":
    unittest.main()
