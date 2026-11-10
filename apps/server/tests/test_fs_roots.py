from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastfib_server import fs_roots
from fastfib_server.fs_roots import PathRejected, outputs_overlap_problem, require_path


class ConfiguredRootsTests(unittest.TestCase):
    def test_defaults_to_the_filesystem_root(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            cfg = fs_roots.configured_fs_roots()
        self.assertEqual((cfg.roots, cfg.invalid), ([Path("/")], []))

    def test_keeps_existing_absolute_folders_and_lists_the_rest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            good = Path(tmp) / "good"
            good.mkdir()
            raw = os.pathsep.join([str(good), "relative-path", str(good / "missing")])
            with patch.dict(os.environ, {"FASTFIB_FS_ROOTS": raw}, clear=False):
                cfg = fs_roots.configured_fs_roots()
        self.assertEqual(cfg.roots, [good.resolve()])
        self.assertEqual(cfg.invalid, ["relative-path", str(good / "missing")])


class RequirePathTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name).resolve()
        (self.root / "folder").mkdir()
        (self.root / "file.txt").write_text("x")

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def refused(self, text: str, kind: str = "dir", roots: list[Path] | None = None) -> PathRejected:
        with self.assertRaises(PathRejected) as cm:
            require_path(text, [self.root] if roots is None else roots, kind, "Input")  # type: ignore[arg-type]
        return cm.exception

    def test_accepts_paths_of_the_asked_kind_inside_the_roots(self) -> None:
        self.assertEqual(require_path(str(self.root / "folder"), [self.root], "dir", "Input"), self.root / "folder")
        self.assertEqual(
            require_path(str(self.root / "file.txt"), [self.root], "file", "Input"), self.root / "file.txt"
        )
        self.assertEqual(require_path(str(self.root / "new"), [self.root], "any", "Input"), self.root / "new")

    def test_refuses_with_a_status_and_a_reason(self) -> None:
        cases = [
            ("a\x00b", "dir", 400, "Input is not a valid path (NUL byte)."),
            ("relative", "dir", 400, "Input must be absolute."),
            ("/", "dir", 403, "Input is outside configured filesystem roots."),
            (str(self.root / "missing"), "dir", 404, "Input does not exist."),
            (str(self.root / "file.txt"), "dir", 404, "Input is not a directory."),
            (str(self.root / "folder"), "file", 404, "Input is not a file."),
        ]
        for text, kind, status, detail in cases:
            with self.subTest(text=text, kind=kind):
                exc = self.refused(text, kind)
                self.assertEqual((exc.status_code, exc.detail), (status, detail))

    def test_a_symlink_out_of_the_roots_is_outside(self) -> None:
        with tempfile.TemporaryDirectory() as other:
            (self.root / "link").symlink_to(other)
            self.assertEqual(self.refused(str(self.root / "link")).status_code, 403)

    def test_without_roots_any_path_is_allowed(self) -> None:
        self.assertEqual(require_path(str(self.root / "folder"), None, "dir", "Input"), self.root / "folder")

    def test_no_usable_root_is_a_configuration_error(self) -> None:
        with patch.dict(os.environ, {"FASTFIB_FS_ROOTS": "relative-root"}, clear=False):
            exc = self.refused(str(self.root / "folder"), roots=[])
        self.assertEqual(exc.status_code, 503)
        self.assertIn("'relative-root'", exc.detail)


class OutputsOverlapTests(unittest.TestCase):
    def test_an_output_must_not_be_contain_or_lie_inside_an_input(self) -> None:
        source = Path("/data/stack")
        self.assertIsNone(outputs_overlap_problem([Path("/data/out")], [source]))
        for output in (source, source / "out", Path("/data")):
            with self.subTest(output=output):
                self.assertIn(
                    "must not contain or lie inside an input folder", outputs_overlap_problem([output], [source])
                )


if __name__ == "__main__":
    unittest.main()
