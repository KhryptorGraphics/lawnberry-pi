"""Atomic file replacement and reads that tell a missing file from an unreadable one."""

import os
import stat
import tempfile
import unittest

from fakes import read

from pi5panel.files import read_optional, read_text, write_atomic


class FilesTests(unittest.TestCase):
    def setUp(self):
        self._dir = tempfile.TemporaryDirectory()
        self.addCleanup(self._dir.cleanup)
        self.dir = self._dir.name

    def test_write_atomic_sets_mode_and_content(self):
        path = os.path.join(self.dir, "a")
        write_atomic(path, b"one", 0o600)
        self.assertEqual(read(path, "rb"), b"one")
        self.assertEqual(stat.S_IMODE(os.stat(path).st_mode), 0o600)

    def test_write_atomic_replaces_and_leaves_no_temporary(self):
        path = os.path.join(self.dir, "a")
        write_atomic(path, b"one", 0o600)
        write_atomic(path, b"two", 0o644)
        self.assertEqual(read(path, "rb"), b"two")
        self.assertEqual(stat.S_IMODE(os.stat(path).st_mode), 0o644)
        self.assertEqual(os.listdir(self.dir), ["a"])

    def test_a_failed_write_keeps_the_old_file_and_cleans_up(self):
        path = os.path.join(self.dir, "a")
        write_atomic(path, b"old", 0o600)
        with self.assertRaises(TypeError):
            write_atomic(path, "not bytes", 0o600)  # type: ignore[arg-type]
        self.assertEqual(read(path, "rb"), b"old")
        self.assertEqual(os.listdir(self.dir), ["a"])

    def test_read_optional_missing_is_none(self):
        self.assertIsNone(read_optional(os.path.join(self.dir, "missing")))

    def test_read_optional_unreadable_raises(self):
        with self.assertRaises(OSError):
            read_optional(self.dir)  # a directory is not a missing file

    def test_read_text_is_empty_for_anything_unreadable(self):
        self.assertEqual(read_text(os.path.join(self.dir, "missing")), "")
        self.assertEqual(read_text(self.dir), "")

    def test_read_text_replaces_bad_bytes(self):
        path = os.path.join(self.dir, "a")
        with open(path, "wb") as handle:
            handle.write(b"a\xffb")
        self.assertEqual(read_text(path), "a\ufffdb")


if __name__ == "__main__":
    unittest.main()
