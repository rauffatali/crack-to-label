"""Application resource layout; all checks use disposable roots."""

import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from core.storage import ApplicationStorage, StorageError


class ResourceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="ctl-resources-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve() / "app"
        self.enterContext(patch.dict(os.environ, {"CRACK_TO_LABEL_APP_ROOT": str(self.root)}))

    def test_resource_reads_do_not_initialize_and_writes_share_application_marker(self):
        from core.models.weights import get_weights_dir, ensure_weights_dir, get_huggingface_cache_dir
        from core.storage.resources import resource_directory
        from gui.web.backend.services.custom_model_uploads import managed_weights_root
        self.assertEqual(get_weights_dir(), self.root / "weights" / "pretrained")
        self.assertEqual(managed_weights_root(), self.root / "weights" / "managed")
        self.assertFalse(self.root.exists())
        self.assertEqual(ensure_weights_dir(), self.root / "weights" / "pretrained")
        marker = (self.root / "application.json").read_bytes()
        self.assertEqual(managed_weights_root(create=True), self.root / "weights" / "managed")
        self.assertEqual(get_huggingface_cache_dir(create=True), self.root / "weights" / "huggingface" / "hub")
        self.assertEqual(resource_directory("mask_orientation", create=True), self.root / "cache" / "mask_orientation")
        self.assertEqual(resource_directory("config"), self.root / "config")
        self.assertEqual(resource_directory("logs"), self.root / "logs")
        self.assertEqual((self.root / "application.json").read_bytes(), marker)
        self.assertEqual(ApplicationStorage.open().root, self.root)

    def test_override_is_isolated_and_unowned_content_is_not_adopted(self):
        from core.storage.resources import resource_directory
        resource_directory("pretrained", create=True)
        other = self.root.parent / "other"
        with patch.dict(os.environ, {"CRACK_TO_LABEL_APP_ROOT": str(other)}):
            self.assertEqual(resource_directory("managed"), other / "weights" / "managed")
            self.assertFalse(other.exists())
            other.mkdir()
            (other / "sentinel").write_bytes(b"private")
            with self.assertRaises(StorageError):
                resource_directory("managed", create=True)
            with self.assertRaises(StorageError):
                resource_directory("managed")
            self.assertEqual((other / "sentinel").read_bytes(), b"private")
            self.assertFalse((other / "application.json").exists())

    def test_alias_is_not_adopted_as_managed_directory(self):
        from core.storage.resources import resource_directory
        app = ApplicationStorage.initialize()
        (app.root / "weights").mkdir()
        outside = self.root.parent / "outside"
        outside.mkdir()
        try:
            (app.root / "weights" / "managed").symlink_to(outside, target_is_directory=True)
        except OSError:
            self.skipTest("directory symlinks unavailable")
        with self.assertRaises(StorageError):
            resource_directory("managed", create=True)
        self.assertEqual(list(outside.iterdir()), [])
