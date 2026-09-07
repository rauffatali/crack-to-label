"""Regression tests for short atomic worker paths and path-length diagnostics."""

from __future__ import annotations

import errno
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from models.train.ultralytics import ultralytics_training_worker as worker


class WorkerAtomicPathTests(unittest.TestCase):
    def test_atomic_json_uses_short_target_independent_staging_name(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            deep = root
            for index in range(5):
                deep = deep / (f"nested-{index}-" + "x" * 18)
            deep.mkdir(parents=True)
            target = deep / "artifact_manifest.json"
            observed: list[Path] = []
            real_replace = worker.os.replace

            def capture_replace(source, destination):
                observed.append(Path(source))
                return real_replace(source, destination)

            with mock.patch.object(worker.os, "replace", side_effect=capture_replace):
                worker._atomic_json(target, {"schema_version": 1, "ok": True})

            self.assertTrue(target.is_file())
            self.assertEqual(json.loads(target.read_text(encoding="utf-8"))["ok"], True)
            self.assertEqual(len(observed), 1)
            staging = observed[0]
            self.assertEqual(staging.parent, target.parent)
            self.assertTrue(staging.name.startswith(".ctt-"))
            self.assertTrue(staging.name.endswith(".tmp"))
            self.assertNotIn("artifact_manifest", staging.name)
            self.assertLessEqual(len(staging.name), 40)
            self.assertFalse(staging.exists())

    def test_path_too_long_classifier_recognizes_posix_enametoolong(self) -> None:
        exc = OSError(errno.ENAMETOOLONG, "File name too long")
        self.assertTrue(worker._is_path_too_long(exc))

    def test_path_too_long_classifier_recognizes_windows_206(self) -> None:
        exc = OSError("The filename or extension is too long")
        exc.winerror = 206
        self.assertTrue(worker._is_path_too_long(exc))

    def test_path_too_long_classifier_does_not_mask_unrelated_io_error(self) -> None:
        self.assertFalse(worker._is_path_too_long(PermissionError("sharing violation")))
        self.assertFalse(worker._is_path_too_long(RuntimeError("File name too long")))


if __name__ == "__main__":
    unittest.main()
