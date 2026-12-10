import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from models.ultralytics.train.checkpoint_catalog import CheckpointAsset


class AcquisitionTests(unittest.TestCase):
    def setUp(self):
        from gui.web.backend.services import training_checkpoint_acquisition as service
        self.service = service
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()
        self.weights = self.root / "weights"
        self.managed = self.root / "managed"
        self.model = "yolov8n.pt"
        self.data = b"pinned fixture bytes"
        self.pin = CheckpointAsset(1, len(self.data), hashlib.sha256(self.data).hexdigest())
        self.patch = patch.object(service, "CHECKPOINTS", {self.model: self.pin})
        self.patch.start()
        self.addCleanup(self.patch.stop)

    def acquire(self):
        return self.service.acquire(self.model, weights_root=self.weights, managed_root=self.managed)

    def test_existing_weights_are_reused_without_network_and_reference_is_stable(self):
        self.weights.mkdir()
        (self.weights / self.model).write_bytes(self.data)
        with patch.object(self.service, "_download", side_effect=AssertionError("network not needed")):
            first = self.acquire()
            second = self.acquire()
        self.assertEqual(first, second)
        self.assertEqual((self.managed / first.removeprefix("managed:")).read_bytes(), self.data)

    def test_missing_weights_download_and_verify_then_reuse(self):
        with patch.object(self.service, "_download", return_value=self.data) as download:
            first = self.acquire()
            self.assertEqual(first, self.acquire())
        download.assert_called_once_with(self.model, self.pin)
        self.assertEqual((self.weights / self.model).read_bytes(), self.data)

    def test_wrong_cached_bytes_are_not_overwritten(self):
        self.weights.mkdir()
        (self.weights / self.model).write_bytes(b"other inference release")
        with patch.object(self.service, "_download", return_value=self.data):
            reference = self.acquire()
        self.assertEqual((self.weights / self.model).read_bytes(), b"other inference release")
        self.assertEqual((self.managed / reference.removeprefix("managed:")).read_bytes(), self.data)

    def test_invalid_download_and_unknown_model_never_publish(self):
        with patch.object(self.service, "_download", return_value=b"x" * len(self.data)):
            with self.assertRaises(self.service.AcquisitionError):
                self.acquire()
        self.assertFalse((self.weights / self.model).exists())
        self.assertFalse(self.managed.exists())
        with patch.object(self.service, "_download") as download:
            with self.assertRaises(self.service.AcquisitionError):
                self.service.acquire("../wrong.pt", weights_root=self.weights, managed_root=self.managed)
            download.assert_not_called()
