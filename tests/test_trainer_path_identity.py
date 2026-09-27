"""Windows path-identity and output-containment regression tests."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile
import unittest

from core.trainer.path_identity import (
    PathContainmentError,
    assert_canonical_containment,
    canonical_containment,
    canonicalize_path,
)


class TrainerPathIdentityTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory(prefix="trainer-path-identity-")
        self.root = Path(self.temp.name) / "training_output"
        self.root.mkdir()
        (self.root / "training").mkdir()

    def tearDown(self) -> None:
        self.temp.cleanup()

    def test_exact_root_and_real_child_are_contained(self):
        self.assertTrue(canonical_containment(self.root, self.root, candidate_must_exist=True).contained)
        self.assertTrue(
            canonical_containment(self.root, self.root / "training", candidate_must_exist=True).contained
        )

    def test_common_prefix_sibling_and_parent_escape_are_rejected(self):
        sibling = self.root.with_name(self.root.name + "_backup")
        sibling.mkdir()
        self.assertFalse(canonical_containment(self.root, sibling, candidate_must_exist=True).contained)
        self.assertFalse(
            canonical_containment(self.root, self.root / ".." / sibling.name, candidate_must_exist=True).contained
        )

    def test_nonexistent_child_is_validated_under_existing_parent(self):
        candidate = self.root / "future" / "nested"
        result = canonical_containment(self.root, candidate)
        self.assertTrue(result.contained)
        with self.assertRaises(PathContainmentError):
            assert_canonical_containment(self.root, self.root / ".." / "outside")

    def test_other_drive_and_unc_escape_are_rejected(self):
        other_drive = Path("D:/outside/training")
        self.assertFalse(canonical_containment(self.root, other_drive).contained)
        unc = Path(r"\\server\share\outside")
        self.assertFalse(canonical_containment(self.root, unc).contained)

    @unittest.skipUnless(os.name == "nt", "Windows filesystem identity test")
    def test_short_and_long_profile_aliases_are_same_identity(self):
        long_temp = Path.home() / "AppData" / "Local" / "Temp"
        short_temp = Path(r"C:\Users\ASUSTU~1\AppData\Local\Temp")
        if not long_temp.is_dir() or not short_temp.is_dir():
            self.skipTest("Observed 8.3 profile alias is unavailable on this machine")
        self.assertTrue(
            canonical_containment(short_temp, long_temp, candidate_must_exist=True).contained
        )
        child = long_temp / "gate-a-path-identity-existing"
        child.mkdir(exist_ok=True)
        try:
            self.assertTrue(
                canonical_containment(short_temp, child, candidate_must_exist=True).contained
            )
            slash_form = Path(str(long_temp).replace("\\", "/").upper())
            self.assertTrue(
                canonical_containment(short_temp, slash_form, candidate_must_exist=True).contained
            )
            extended = "\\\\?\\" + str(long_temp)
            self.assertTrue(
                canonical_containment(short_temp, extended, candidate_must_exist=True).contained
            )
            self.assertEqual(
                canonicalize_path(short_temp, must_exist=True),
                canonicalize_path(long_temp, must_exist=True),
            )
        finally:
            child.rmdir()

    @unittest.skipUnless(os.name == "nt", "Windows reparse-point test")
    def test_symlink_escape_is_rejected_when_supported(self):
        outside = Path(self.temp.name) / "outside"
        outside.mkdir()
        link = self.root / "linked"
        try:
            link.symlink_to(outside, target_is_directory=True)
        except (OSError, NotImplementedError) as exc:
            self.skipTest(f"symlink creation unavailable: {exc}")
        self.assertFalse(canonical_containment(self.root, link / "file.txt").contained)


if __name__ == "__main__":
    unittest.main()
