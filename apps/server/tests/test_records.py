"""The record folder of each output, and the hand-over of shared files when a record is replaced."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

from fastfib.outputs import OutputNotReplaceable, marked_kind
from fastfib_server import records


class RecordTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.save = Path(self.tmp.name)
        self.root = self.save / "fastfib"

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def batch(self, names: list[str], *, overwrite: bool = False, model: str = "first run") -> list[Path]:
        """A job writing ``names``: shared files in the first record, linked from the others."""
        made = records.replace_records(self.save, names, overwrite=overwrite)
        shared = made[0] / "denoise"
        shared.mkdir()
        (shared / "model.pt").write_text(model)
        records.share(made[0], "denoise", made)
        for record in made:
            (record / "own.txt").write_text(f"{record.name} of {model}")
        return made

    def test_records_are_marked_and_share_through_relative_links(self) -> None:
        a, b, c = self.batch(["A", "B", "C"])
        for record in (a, b, c):
            self.assertEqual(marked_kind(record), "record")
        self.assertTrue((a / "denoise").is_dir() and not (a / "denoise").is_symlink())
        self.assertEqual(os.readlink(b / "denoise"), "../A/denoise")
        self.assertEqual((c / "denoise" / "model.pt").read_text(), "first run")

    def test_replacing_the_record_holding_shared_files_hands_them_to_the_next_record(self) -> None:
        _, b, c = self.batch(["A", "B", "C"])
        (new_a,) = self.batch(["A"], overwrite=True, model="second run")
        # A has the new run only; B received the first run's files and C links to them there.
        self.assertEqual((new_a / "denoise" / "model.pt").read_text(), "second run")
        self.assertEqual((new_a / "own.txt").read_text(), "A of second run")
        self.assertFalse((b / "denoise").is_symlink())
        self.assertEqual((b / "denoise" / "model.pt").read_text(), "first run")
        self.assertEqual(os.readlink(c / "denoise"), "../B/denoise")
        self.assertEqual((c / "denoise" / "model.pt").read_text(), "first run")
        self.assertEqual((b / "own.txt").read_text(), "B of first run")
        note = (b / records.MOVED_NOTE).read_text()
        self.assertIn(f"moved here from {self.root / 'A' / 'denoise'}", note)
        self.assertFalse((c / records.MOVED_NOTE).exists())

    def test_records_replaced_together_hand_over_only_to_records_that_stay(self) -> None:
        _, _, c = self.batch(["A", "B", "C"])
        self.batch(["A", "B"], overwrite=True, model="second run")
        self.assertEqual((c / "denoise" / "model.pt").read_text(), "first run")
        self.assertFalse((c / "denoise").is_symlink())
        self.assertEqual(os.readlink(self.root / "B" / "denoise"), "../A/denoise")
        self.assertEqual((self.root / "B" / "denoise" / "model.pt").read_text(), "second run")

    def test_replacing_a_record_that_only_links_leaves_the_shared_files(self) -> None:
        a, _ = self.batch(["A", "B"])
        self.batch(["B"], overwrite=True, model="second run")
        self.assertEqual((a / "denoise" / "model.pt").read_text(), "first run")
        self.assertFalse((a / records.MOVED_NOTE).exists())

    def test_nothing_is_changed_unless_every_record_may_be_replaced(self) -> None:
        a, _ = self.batch(["A", "B"])
        with self.assertRaises(FileExistsError):
            records.replace_records(self.save, ["A"], overwrite=False)
        foreign = self.root / "X"
        foreign.mkdir()
        (foreign / "mine.txt").write_text("not FastFIB's")
        with self.assertRaisesRegex(OutputNotReplaceable, "not written by FastFIB"):
            records.replace_records(self.save, ["A", "X"], overwrite=True)
        self.assertEqual((a / "own.txt").read_text(), "A of first run")
        self.assertTrue((foreign / "mine.txt").is_file())

    def test_a_folder_that_is_not_a_record_never_receives_files(self) -> None:
        self.batch(["A", "B"])
        # A look-alike of B without the record marker.
        stranger = self.root / "S"
        stranger.mkdir()
        os.symlink("../A/denoise", stranger / "denoise")
        self.batch(["A"], overwrite=True, model="second run")
        self.assertTrue((stranger / "denoise").is_symlink())
        self.assertFalse((self.root / "B" / "denoise").is_symlink())

    def test_the_records_folder_must_be_a_real_folder(self) -> None:
        elsewhere = tempfile.TemporaryDirectory()
        self.addCleanup(elsewhere.cleanup)
        self.root.symlink_to(elsewhere.name, target_is_directory=True)
        self.assertIn("symbolic link", records.root_problem(self.save))
        with self.assertRaises(OutputNotReplaceable):
            records.replace_records(self.save, ["A"], overwrite=True)
        self.assertEqual(list(Path(elsewhere.name).iterdir()), [])


if __name__ == "__main__":
    unittest.main()
