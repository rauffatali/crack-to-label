"""Execution regressions for standalone YOLO11 segmentation Trainer support."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import time
import types
import unittest

import numpy as np
from PIL import Image

from core.trainer.local_execution import FAILED, REAL_EXECUTION_MODE, TERMINAL_RUN_STATES
from core.trainer.planning import validate_training_draft
from core.trainer.readiness import stable_image_id
from core.trainer.segmentation_checkpoints import segmentation_checkpoint_registry_id
from core.trainer.segmentation_snapshot_specification import plan_segmentation_snapshot_specification
from core.trainer.task_local_execution import TaskAwareLocalRunService
from core.trainer.task_snapshot_materialization import TaskAwareSnapshotMaterializationService
from models.train.ultralytics import SEGMENTATION_ADAPTER_ID, SEGMENTATION_FAMILY_ID
from models.train.ultralytics.ultralytics_segmentation_training import (
    SEGMENTATION_REAL_WORKER_ENTRYPOINT_ID,
    build_segmentation_execution_bundle,
    prepare_ultralytics_segmentation_dataset,
    validate_segmentation_execution_bundle,
)
from models.train.ultralytics.ultralytics_segmentation_training_worker import segmentation_metrics


class SegmentationExecutionFixture(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="trainer-seg-exec-")
        self.root = Path(self.temp.name)
        self.dataset = self.root / "dataset"
        (self.dataset / "images").mkdir(parents=True)
        (self.dataset / "masks").mkdir(parents=True)
        self.images: list[str] = []
        for index in range(5):
            rel = f"images/{index}.png"
            Image.new("RGB", (48, 32), (index * 20, 10, 30)).save(self.dataset / rel)
            mask = np.zeros((32, 48), dtype=np.uint8)
            mask[5:14, 5 + index:27 + index] = 255
            if index == 0:
                mask[20:28, 32:43] = 255
            Image.fromarray(mask).save(self.dataset / "masks" / f"{index}.png")
            self.images.append(rel)
        self.labels = ["crack"]
        self.selected = [stable_image_id(rel) for rel in self.images]
        self.training_root = self.root / "training"
        self.snapshots = self.training_root / "snapshots"
        self.weights = self.root / "weights"
        self.weights.mkdir()
        self.materializer = TaskAwareSnapshotMaterializationService(self.snapshots)
        self.snapshot_record = self._materialize_snapshot()

    def tearDown(self):
        try:
            if hasattr(self, "run_service"):
                self.run_service.close()
        finally:
            self.materializer.close()
            for path in self.root.rglob("*"):
                try:
                    path.chmod(0o700 if path.is_dir() else 0o600)
                except OSError:
                    pass
            self.temp.cleanup()

    def _planning_request(self):
        draft = validate_training_draft(
            dataset_root=self.dataset,
            images=self.images,
            class_labels=self.labels,
            family_id=SEGMENTATION_FAMILY_ID,
            annotation_source="source_dataset",
            selected_candidate_ids=self.selected,
            parameters={"pretrained": False, "epochs": 1},
        )
        return {
            "family_id": SEGMENTATION_FAMILY_ID,
            "adapter_id": SEGMENTATION_ADAPTER_ID,
            "annotation_source": "source_dataset",
            "selected_candidate_ids": self.selected,
            "parameters": {"pretrained": False, "epochs": 1},
            "split_policy": "generated_deterministic",
            "base_checkpoint_registry_id": None,
            "draft_digest": draft["draft_digest"],
        }

    def _plan(self, request):
        return plan_segmentation_snapshot_specification(
            dataset_root=self.dataset,
            images=self.images,
            class_labels=self.labels,
            family_id=SEGMENTATION_FAMILY_ID,
            adapter_id=SEGMENTATION_ADAPTER_ID,
            annotation_source="source_dataset",
            selected_candidate_ids=self.selected,
            parameters=request["parameters"],
            split_policy=request["split_policy"],
            base_checkpoint_registry_id=None,
            weights_root=self.weights,
            snapshot_root=self.snapshots,
            expected_draft_digest=request["draft_digest"],
        )

    def _materialize_snapshot(self):
        request = self._planning_request()
        plan = self._plan(request)
        request["expected_specification_digest"] = plan["specification"]["integrity"]["specification_digest"]

        def revalidate():
            return self._plan(request)

        submitted = self.materializer.submit(
            finalized_specification=plan["specification"],
            planning_request=request,
            context_provider=lambda: {
                "dataset_root": self.dataset,
                "images": self.images,
                "class_labels": self.labels,
            },
            revalidate=revalidate,
        )
        deadline = time.monotonic() + 12
        while time.monotonic() < deadline:
            record = self.materializer.registry.get_internal(submitted["snapshot_id"])
            if record and record["state"] == "READY":
                return record
            if record and record["state"] in {"FAILED", "CANCELLED", "CORRUPT"}:
                self.fail(record.get("failure_message") or record["state"])
            time.sleep(0.02)
        self.fail("segmentation snapshot did not materialize")

    def test_ultralytics_export_contains_polygon_rows_not_detection_rows(self):
        snapshot_dir = self.snapshots / self.snapshot_record["snapshot_id"]
        workspace = self.root / "derived"
        workspace.mkdir()
        report = prepare_ultralytics_segmentation_dataset(
            snapshot_dir=snapshot_dir,
            workspace_dir=workspace,
            expected_snapshot_digest=self.snapshot_record["content_digest"],
        )
        labels = sorted((workspace / "ultralytics_dataset" / "labels").glob("*/*.txt"))
        rows = [line for path in labels for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        self.assertEqual(report["task"], "instance_segmentation")
        self.assertTrue(rows)
        self.assertTrue(all(len(row.split()) >= 7 for row in rows))
        self.assertFalse(any(len(row.split()) == 5 for row in rows))
        self.assertGreater(report["object_count"], report["image_count"])

    def test_mask_metrics_are_primary_and_box_metrics_remain_auxiliary(self):
        trainer = types.SimpleNamespace(
            metrics={
                "metrics/precision(B)": 0.11,
                "metrics/recall(B)": 0.22,
                "metrics/mAP50(B)": 0.33,
                "metrics/mAP50-95(B)": 0.44,
                "metrics/precision(M)": 0.61,
                "metrics/recall(M)": 0.62,
                "metrics/mAP50(M)": 0.63,
                "metrics/mAP50-95(M)": 0.64,
            },
            validator=None,
            loss_names=("box_loss", "seg_loss", "cls_loss", "dfl_loss"),
            loss_items=[1.0, 2.0, 3.0, 4.0],
        )
        values = segmentation_metrics(trainer)
        self.assertEqual(values["precision"], 0.61)
        self.assertEqual(values["recall"], 0.62)
        self.assertEqual(values["map50"], 0.63)
        self.assertEqual(values["map50_95"], 0.64)
        self.assertEqual(values["box_precision"], 0.11)
        self.assertEqual(values["seg_loss"], 2.0)

    def test_segmentation_bundle_is_task_sealed_and_rejects_tampering(self):
        run = {
            "run_id": "train-run-123",
            "snapshot_id": self.snapshot_record["snapshot_id"],
            "snapshot_content_digest": self.snapshot_record["content_digest"],
            "snapshot_specification_digest": self.snapshot_record["specification_digest"],
            "model_family_id": SEGMENTATION_FAMILY_ID,
            "training_adapter_id": SEGMENTATION_ADAPTER_ID,
        }
        checkpoint = {
            "registry_id": segmentation_checkpoint_registry_id("nano"),
            "display_name": "YOLO11 Nano Segmentation — local",
            "framework": "ultralytics",
            "task": "instance_segmentation",
            "family_id": SEGMENTATION_FAMILY_ID,
            "model_size": "nano",
            "file_size_bytes": 100,
            "sha256": "a" * 64,
            "trust_category": "USER_PROVIDED_AND_LOCALLY_HASHED",
            "availability_status": "available",
            "compatibility_status": "compatible",
            "checksum_status": "local_hash_calculated",
        }
        bundle = build_segmentation_execution_bundle(
            run=run,
            attempt_id="attempt-123",
            parameters={"pretrained": True, "model_size": "nano", "epochs": 1},
            checkpoint=checkpoint,
            environment={"python": {}, "platform": "test", "framework_metadata": {}},
            resources={"device": "cpu", "exclusive_lease_acquired": True, "inference_unloaded": False},
            dataset_report={"class_map_digest": "sha256:test", "dataset_digest": "sha256:data"},
        )
        validate_segmentation_execution_bundle(bundle)
        self.assertEqual(bundle["training_task"], "instance_segmentation")
        self.assertEqual(bundle["worker_entrypoint_id"], SEGMENTATION_REAL_WORKER_ENTRYPOINT_ID)
        tampered = dict(bundle)
        tampered["training_task"] = "object_detection"
        with self.assertRaises(Exception):
            validate_segmentation_execution_bundle(tampered)

    def test_invalid_local_segmentation_checkpoint_fails_inside_authenticated_worker_and_releases_lease(self):
        # Passing preflight requires a locally hashed file; invalid bytes then
        # exercise the isolated model-loading failure path without downloads.
        (self.weights / "yolo11n-seg.pt").write_bytes(b"not-a-real-ultralytics-checkpoint")
        self.run_service = TaskAwareLocalRunService(
            self.training_root,
            self.materializer.registry,
            weights_root=self.weights,
        )
        run = self.run_service.create_run(
            snapshot_id=self.snapshot_record["snapshot_id"],
            model_family_id=SEGMENTATION_FAMILY_ID,
            training_adapter_id=SEGMENTATION_ADAPTER_ID,
            executor_id="local",
            execution_mode=REAL_EXECUTION_MODE,
            parameters={
                "base_model_family": "YOLO11",
                "model_size": "nano",
                "image_size": 640,
                "epochs": 1,
                "validation_percent": 20,
                "seed": 42,
                "pretrained": True,
                "batch_size": 1,
                "workers": 0,
                "device": "cpu",
                "amp": False,
                "patience": 1,
            },
            checkpoint_reference_id=segmentation_checkpoint_registry_id("nano"),
        )
        self.run_service.start(run["run_id"])
        deadline = time.monotonic() + 20
        terminal = None
        while time.monotonic() < deadline:
            terminal = self.run_service.registry.get_run(run["run_id"])
            if terminal["status"] in TERMINAL_RUN_STATES:
                break
            time.sleep(0.05)
        self.assertIsNotNone(terminal)
        self.assertEqual(terminal["status"], FAILED)
        attempt = terminal["attempts"][-1]
        self.assertEqual(attempt["worker_authenticated"], 1)
        self.assertTrue(attempt["failure_code"])
        lease = self.run_service.registry.training_lease()
        self.assertIsNotNone(lease)
        self.assertNotEqual(lease["release_state"], "acquired")
        manifest = json.loads(
            (self.training_root / "runs" / run["run_id"] / "run_manifest.json").read_text(encoding="utf-8")
        )
        self.assertFalse(manifest["model_registered"])
        self.assertFalse(manifest["model_activated"])


if __name__ == "__main__":
    unittest.main()
