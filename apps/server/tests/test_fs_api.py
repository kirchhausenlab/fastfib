from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi import HTTPException

from fastfib_server import fs_api


class FsParseHelpersTests(unittest.TestCase):
    def test_parse_bool(self) -> None:
        self.assertTrue(fs_api._parse_bool("yes", default=False))
        self.assertFalse(fs_api._parse_bool("0", default=True))
        self.assertTrue(fs_api._parse_bool(None, default=True))
        with self.assertRaises(HTTPException):
            fs_api._parse_bool("maybe", default=False)

    def test_parse_int(self) -> None:
        self.assertEqual(fs_api._parse_int(None, default=3, min_value=1, max_value=9, name="x"), 3)
        self.assertEqual(fs_api._parse_int("4", default=3, min_value=1, max_value=9, name="x"), 4)
        with self.assertRaises(HTTPException):
            fs_api._parse_int("abc", default=3, min_value=1, max_value=9, name="x")
        with self.assertRaises(HTTPException):
            fs_api._parse_int("10", default=3, min_value=1, max_value=9, name="x")

    def test_parse_sort_and_order(self) -> None:
        self.assertEqual(fs_api._parse_sort("name", default="mtime"), "name")
        self.assertEqual(fs_api._parse_order("desc", default="asc"), "desc")
        with self.assertRaises(HTTPException):
            fs_api._parse_sort("size", default="name")
        with self.assertRaises(HTTPException):
            fs_api._parse_order("down", default="asc")


class FsListRouteTests(unittest.TestCase):
    def setUp(self) -> None:
        with fs_api._CACHE_LOCK:
            fs_api._CACHE.clear()

    def test_list_default_filters_hidden_and_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            (root / "adir").mkdir()
            (root / "bdir").mkdir()
            (root / ".hidden-dir").mkdir()
            (root / "note.txt").write_text("x", encoding="utf-8")

            with patch.dict(os.environ, {"FASTFIB_FS_ROOTS": str(root)}, clear=False):
                body = fs_api.fs_list(path=str(root))

        names = [item["name"] for item in body["items"]]
        self.assertEqual(names, ["adir", "bdir"])
        self.assertTrue(all(item["isDir"] for item in body["items"]))

    def test_list_includes_hidden_and_files_and_supports_desc(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            for name in ["a", "b", "c"]:
                (root / name).mkdir()
            (root / ".hidden").mkdir()
            (root / "f.txt").write_text("x", encoding="utf-8")

            with patch.dict(os.environ, {"FASTFIB_FS_ROOTS": str(root)}, clear=False):
                body = fs_api.fs_list(
                    path=str(root),
                    includeHidden="true",
                    dirsOnly="false",
                    sort="name",
                    order="desc",
                    page="1",
                    pageSize="2",
                )

        names = [item["name"] for item in body["items"]]
        self.assertEqual(names, ["f.txt", "c"])
        self.assertEqual(body["total"], 5)

    def test_list_returns_400_for_page_out_of_range(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            (root / "a").mkdir()
            with patch.dict(os.environ, {"FASTFIB_FS_ROOTS": str(root)}, clear=False):
                with self.assertRaises(HTTPException) as cm:
                    fs_api.fs_list(path=str(root), page="2", pageSize="50")

        self.assertEqual(cm.exception.status_code, 400)
        self.assertIn("Page out of range", str(cm.exception.detail))

    def test_list_rejects_relative_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            with patch.dict(os.environ, {"FASTFIB_FS_ROOTS": str(root)}, clear=False):
                with self.assertRaises(HTTPException) as cm:
                    fs_api.fs_list(path="relative/path")
        self.assertEqual(cm.exception.status_code, 400)

    def test_list_skips_symlink_to_outside_root(self) -> None:
        if not hasattr(os, "symlink"):
            self.skipTest("symlink not supported")

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp).resolve()
            root = base / "root"
            outside = base / "outside"
            root.mkdir()
            outside.mkdir()
            (outside / "inner").mkdir()
            (root / "inside").mkdir()
            os.symlink(outside / "inner", root / "link_outside")
            os.symlink(root / "inside", root / "link_inside")

            with patch.dict(os.environ, {"FASTFIB_FS_ROOTS": str(root)}, clear=False):
                body = fs_api.fs_list(path=str(root), dirsOnly="true")

        names = [item["name"] for item in body["items"]]
        self.assertIn("link_inside", names)
        self.assertNotIn("link_outside", names)

    def test_list_says_why_when_no_configured_root_is_usable(self) -> None:
        with patch.dict(os.environ, {"FASTFIB_FS_ROOTS": "relative-root"}, clear=False):
            with self.assertRaises(HTTPException) as cm:
                fs_api.fs_list(path="/")
        self.assertEqual(cm.exception.status_code, 503)
        self.assertIn("None of the configured filesystem roots", str(cm.exception.detail))
        self.assertIn("'relative-root'", str(cm.exception.detail))

    def test_unreadable_modification_time_is_null(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            (root / "a").mkdir()
            real_stat = os.stat

            def stat(path, *args, **kwargs):
                if str(path) == str(root / "a"):
                    raise OSError("gone")
                return real_stat(path, *args, **kwargs)

            with (
                patch.dict(os.environ, {"FASTFIB_FS_ROOTS": str(root)}, clear=False),
                patch("fastfib_server.fs_api.os.stat", side_effect=stat),
            ):
                body = fs_api.fs_list(path=str(root))
        self.assertIsNone(body["items"][0]["mtimeMs"])


if __name__ == "__main__":
    unittest.main()
