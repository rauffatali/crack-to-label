"""Non-destructive, explicit migration from legacy installation caches."""

import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


class WeightMigrationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="ctl-weight-migration-")
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name).resolve()
        self.root = self.base / "app"
        self.repo = self.base / "installation"
        self.repo.mkdir()
        self.weights = self.repo / "weights"
        self.weights.mkdir()
        self.managed = self.repo / ".crack_to_label_uploads" / "weights"
        self.managed.mkdir(parents=True)
        self.enterContext(patch.dict(os.environ, {"CRACK_TO_LABEL_APP_ROOT": str(self.root)}))
        self.name = "a" * 32 + ".pt"
        (self.weights / "yolov8n.pt").write_bytes(b"native")
        (self.managed / self.name).write_bytes(b"managed")
        (self.weights / "runs").mkdir()
        (self.weights / "runs" / "best.pt").write_bytes(b"research sentinel")
        (self.weights / ".checkpoint-provenance").mkdir()
        (self.weights / ".checkpoint-provenance" / "proof.json").write_bytes(b"proof sentinel")

    def test_copy_preserves_sources_and_is_idempotent(self):
        from core.storage.weight_migration import migrate
        first = migrate(self.repo)
        self.assertEqual(first.copied, 2)
        self.assertEqual(first.verified, 0)
        self.assertFalse(first.conflicts)
        self.assertEqual((self.root / "weights" / "pretrained" / "yolov8n.pt").read_bytes(), b"native")
        self.assertEqual((self.root / "weights" / "managed" / self.name).read_bytes(), b"managed")
        self.assertEqual((self.weights / "yolov8n.pt").read_bytes(), b"native")
        self.assertEqual((self.managed / self.name).read_bytes(), b"managed")
        second = migrate(self.repo)
        self.assertEqual(second.copied, 0)
        self.assertEqual(second.verified, 2)
        self.assertEqual(second.removed, 0)

    def test_only_verified_equal_sources_can_be_removed(self):
        from core.storage.weight_migration import migrate
        migrate(self.repo)
        (self.weights / "yolov8n.pt").write_bytes(b"different")
        result = migrate(self.repo, remove_source=True)
        self.assertEqual(result.conflicts, ("weights/yolov8n.pt",))
        self.assertEqual(result.removed, 1)
        self.assertEqual((self.weights / "yolov8n.pt").read_bytes(), b"different")
        self.assertEqual((self.root / "weights" / "pretrained" / "yolov8n.pt").read_bytes(), b"native")
        self.assertFalse((self.managed / self.name).exists())
        self.assertEqual((self.weights / "runs" / "best.pt").read_bytes(), b"research sentinel")
        self.assertEqual((self.weights / ".checkpoint-provenance" / "proof.json").read_bytes(), b"proof sentinel")

    def test_regular_hf_files_are_copied_but_unknown_files_are_not(self):
        from core.storage.weight_migration import migrate
        hub = self.weights / "huggingface" / "hub"
        hub.mkdir(parents=True)
        (hub / "cache.bin").write_bytes(b"hf")
        (self.weights / "unknown.txt").write_bytes(b"not a weight")
        result = migrate(self.repo, remove_source=True)
        self.assertEqual(result.copied, 3)
        self.assertEqual(result.removed, 3)
        self.assertEqual((self.root / "weights" / "huggingface" / "hub" / "cache.bin").read_bytes(), b"hf")
        self.assertTrue((self.weights / "unknown.txt").is_file())

    def test_hardlinked_legacy_checkpoint_is_not_copied_or_removed(self):
        from core.storage.weight_migration import migrate
        outside = self.base / "outside.pt"
        outside.write_bytes(b"outside")
        try:
            os.link(outside, self.weights / "alias.pt")
        except OSError:
            self.skipTest("hardlinks unavailable")
        result = migrate(self.repo, remove_source=True)
        self.assertIn("weights/alias.pt", result.skipped)
        self.assertEqual(outside.read_bytes(), b"outside")
        self.assertTrue((self.weights / "alias.pt").exists())
        self.assertFalse((self.root / "weights" / "pretrained" / "alias.pt").exists())
