from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from core.trainer.snapshot_execution import load_snapshot_execution_configuration


class SnapshotExecutionBindingTests(unittest.TestCase):
    def test_reads_only_sealed_snapshot_execution_values(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            snapshot_dir = Path(temporary)
            (snapshot_dir / "parameters.json").write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "parameters": {
                            "model_size": "nano",
                            "image_size": 320,
                            "epochs": 2,
                            "device": "cpu",
                            "batch_size": 2,
                            "workers": 0,
                            "amp": False,
                            "seed": 42,
                        },
                    }
                ),
                encoding="utf-8",
            )
            (snapshot_dir / "checkpoint_reference.json").write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "registry_id": "yolo11n-seg-local",
                        "display_name": "YOLO11 Nano Segmentation — local",
                        "family_id": "yolo11-segmentation",
                        "model_size": "nano",
                        "sha256": "sha256:" + "a" * 64,
                        "trust_category": "USER PROVIDED AND LOCALLY HASHED",
                        "availability_status": "available",
                        "compatibility_status": "compatible",
                        "checksum_status": "local_hash_cached",
                    }
                ),
                encoding="utf-8",
            )
            record = {
                "snapshot_id": "snapshot-" + "b" * 64,
                "specification_digest": "sha256:" + "c" * 64,
                "model_family_id": "yolo11-segmentation",
                "training_adapter_id": "ultralytics-yolo-segmentation",
            }

            result = load_snapshot_execution_configuration(
                snapshot_dir=snapshot_dir,
                snapshot_record=record,
            )

            self.assertEqual(result["parameters"]["image_size"], 320)
            self.assertEqual(result["parameters"]["epochs"], 2)
            self.assertEqual(result["parameters"]["batch_size"], 2)
            self.assertEqual(result["parameters"]["workers"], 0)
            self.assertEqual(result["checkpoint_reference_id"], "yolo11n-seg-local")
            self.assertEqual(result["model_family_id"], "yolo11-segmentation")

    def test_missing_sealed_config_is_rejected(self) -> None:
        from core.trainer.local_execution import LocalExecutionError

        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaises(LocalExecutionError) as context:
                load_snapshot_execution_configuration(
                    snapshot_dir=Path(temporary),
                    snapshot_record={"snapshot_id": "snapshot-" + "d" * 64},
                )
            self.assertEqual(
                context.exception.code,
                "SNAPSHOT_EXECUTION_CONFIG_UNAVAILABLE",
            )


if __name__ == "__main__":
    unittest.main()
