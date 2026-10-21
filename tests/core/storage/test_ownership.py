"""Real native coordination locks in disposable roots."""
from contextlib import ExitStack
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from core.storage import ownership, StorageError


class PassiveOwnershipTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="ctl-passive-lock-")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.lock = self.root / ".storage.lock"
        self.lock.write_bytes(b"\0")
        self.outside = self.root / "sentinel"
        self.outside.write_bytes(b"preserve")

    def test_real_lock_no_writes_and_writer_still_initializes(self):
        before = self.lock.stat()
        with ExitStack() as stack:
            for name in ("write", "fsync", "mkdir", "replace", "truncate", "unlink"):
                stack.enter_context(patch.object(os, name, side_effect=AssertionError(name)))
            with ownership.initialization_lock(self.root, passive=True):
                pass
        after = self.lock.stat()
        self.assertEqual((before.st_ino, before.st_size, before.st_mtime_ns),
                         (after.st_ino, after.st_size, after.st_mtime_ns))
        self.assertEqual(self.lock.read_bytes(), b"\0")
        self.lock.write_bytes(b"")
        with ownership.initialization_lock(self.root):
            pass
        self.assertEqual(self.lock.read_bytes(), b"\0")
        self.assertEqual(self.outside.read_bytes(), b"preserve")

    def test_missing_zero_short_foreign_and_wrong_type_fail_closed(self):
        for content in (b"", b"x", b"xx"):
            self.lock.write_bytes(content)
            with self.subTest(content=content), self.assertRaises(StorageError):
                with ownership.initialization_lock(self.root, passive=True):
                    self.fail("unsafe lock acquired")
            self.assertEqual(self.lock.read_bytes(), content)
        self.lock.unlink()
        with self.assertRaises(StorageError):
            with ownership.initialization_lock(self.root, passive=True):
                self.fail("missing lock acquired")
        self.assertFalse(self.lock.exists())
        self.lock.mkdir()
        with self.assertRaises(StorageError):
            with ownership.initialization_lock(self.root, passive=True):
                self.fail("directory acquired")
        self.assertEqual(self.outside.read_bytes(), b"preserve")

    def test_truncate_between_inspection_and_open_never_repairs(self):
        original = os.open
        def race(path, flags, *args, **kwargs):
            if path == self.lock:
                self.lock.write_bytes(b"")
            return original(path, flags, *args, **kwargs)
        with patch.object(os, "open", race), patch.object(os, "write", side_effect=AssertionError("repair")), \
                patch.object(os, "fsync", side_effect=AssertionError("sync")):
            with self.assertRaises(StorageError):
                with ownership.initialization_lock(self.root, passive=True):
                    self.fail("raced lock acquired")
        self.assertEqual(self.lock.read_bytes(), b"")

    def test_replaced_between_inspection_and_open_rejected(self):
        original = os.open
        moved = self.root / "prior-lock"
        def race(path, flags, *args, **kwargs):
            if path == self.lock:
                self.lock.rename(moved)
                self.lock.write_bytes(b"\0")
            return original(path, flags, *args, **kwargs)
        with patch.object(os, "open", race), self.assertRaises(StorageError):
            with ownership.initialization_lock(self.root, passive=True):
                self.fail("replacement acquired")
        self.assertEqual(moved.read_bytes(), b"\0")
        self.assertEqual(self.lock.read_bytes(), b"\0")

    def test_hardlinked_lock_rejected(self):
        alias = self.root / "alias"
        os.link(self.lock, alias)
        with self.assertRaises(StorageError):
            with ownership.initialization_lock(self.root, passive=True):
                self.fail("hardlink acquired")
        self.assertEqual(alias.read_bytes(), b"\0")
