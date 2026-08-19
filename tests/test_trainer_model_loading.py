"""Phase 1F-R3 worker-only model-load diagnostics."""

from __future__ import annotations

import hashlib
from pathlib import Path
import tempfile
import unittest

from core.models.train.ultralytics.model_loading import (
    ModelLoadFailure,
    checkpoint_metadata,
    classify_model_load_exception,
    private_failure_record,
    public_failure,
)


class ModelLoadingDiagnosticsTests(unittest.TestCase):
    def test_retained_checkpoint_metadata_and_hash_revalidation(self):
        # Keep this test reproducible on a fresh clone/CI runner. Real model
        # weights are intentionally gitignored and must not be required for a
        # metadata/hash contract test.
        with tempfile.TemporaryDirectory(prefix="trainer-checkpoint-metadata-") as temp_dir:
            checkpoint = Path(temp_dir) / "checkpoint.pt"
            payload = b"crack-to-label-trainer-checkpoint-fixture\n" * 32
            checkpoint.write_bytes(payload)
            expected = "sha256:" + hashlib.sha256(payload).hexdigest()

            metadata = checkpoint_metadata(checkpoint, expected)
            self.assertEqual(metadata["file_size_bytes"], len(payload))
            self.assertEqual(metadata["sha256"], expected)

            with self.assertRaises(ModelLoadFailure) as caught:
                checkpoint_metadata(checkpoint, "sha256:" + "0" * 64)
            self.assertEqual(caught.exception.code, "CHECKPOINT_HASH_MISMATCH")

    def test_known_and_unknown_failures_are_categorized(self):
        known = classify_model_load_exception(
            RuntimeError("PytorchStreamReader failed reading zip archive"),
            stage="MODEL_CONSTRUCTION",
        )
        self.assertEqual(known.code, "CHECKPOINT_DESERIALIZATION_FAILED")
        self.assertEqual(known.stage, "CHECKPOINT_DESERIALIZATION")
        unknown = classify_model_load_exception(RuntimeError("opaque failure"), stage="MODEL_CONSTRUCTION")
        self.assertEqual(unknown.code, "UNEXPECTED_MODEL_LOAD_FAILURE")
        self.assertEqual(unknown.stage, "UNEXPECTED_MODEL_LOAD_FAILURE")
        deserialization = classify_model_load_exception(
            RuntimeError("invalid load key, 'n'."),
            stage="MODEL_CONSTRUCTION",
        )
        self.assertEqual(deserialization.code, "CHECKPOINT_DESERIALIZATION_FAILED")
        self.assertEqual(deserialization.stage, "CHECKPOINT_DESERIALIZATION")

    def test_public_failure_redacts_paths_and_private_record_keeps_traceback(self):
        try:
            raise ValueError(r"could not open C:\Users\ASUS TUF\weights\yolo11n.pt")
        except ValueError as exc:
            failure = classify_model_load_exception(exc, stage="MODEL_CONSTRUCTION")
        public = public_failure(failure, diagnostic_id="diagnostic-test")
        self.assertNotIn("C:\\Users", public["message"])
        self.assertNotIn("yolo11n.pt", public["message"])
        self.assertNotIn("traceback", public)
        private = private_failure_record(
            failure,
            diagnostic_id="diagnostic-test",
            checkpoint={"file_size_bytes": 1, "sha256": "sha256:test"},
            process_identity={"pid": 12},
        )
        self.assertIn("traceback", private)
        self.assertLessEqual(len(private["traceback"]), 24 * 1024)
        self.assertEqual(private["diagnostic_id"], "diagnostic-test")

        path_private = private_failure_record(
            ModelLoadFailure(
                "TRAINING_OUTPUT_CONTAINMENT_FAILED",
                "TRAINING_OUTPUT_CONTAINMENT",
                "The framework-selected output directory was rejected.",
                exception=ValueError("alias mismatch"),
            ),
            diagnostic_id="diagnostic-path",
            checkpoint={},
            process_identity={},
            diagnostic_context={"contained": False, "root_identity": "<private>"},
        )
        self.assertEqual(path_private["code"], "TRAINING_OUTPUT_CONTAINMENT_FAILED")
        self.assertFalse(public_failure(
            ModelLoadFailure(
                "TRAINING_OUTPUT_CONTAINMENT_FAILED",
                "TRAINING_OUTPUT_CONTAINMENT",
                "The framework-selected output directory was rejected.",
            ),
            diagnostic_id="diagnostic-path",
        ).get("root_identity"))

    def test_diagnostic_record_is_bounded(self):
        exc = RuntimeError("x" * 100_000)
        failure = classify_model_load_exception(exc, stage="MODEL_CONSTRUCTION")
        private = private_failure_record(
            failure,
            diagnostic_id="diagnostic-bounded",
            checkpoint={},
            process_identity={},
        )
        self.assertLessEqual(len(private["traceback"]), 24 * 1024)

    def test_load_only_worker_has_no_training_or_acquisition_path(self):
        source = Path("models/train/ultralytics/ultralytics_model_load_worker.py").read_text(encoding="utf-8")
        self.assertNotIn(".train(", source)
        self.assertNotIn(".predict(", source)
        self.assertNotIn("CheckpointAcquisitionService", source)


if __name__ == "__main__":
    unittest.main()
