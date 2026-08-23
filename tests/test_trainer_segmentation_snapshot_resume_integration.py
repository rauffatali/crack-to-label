"""End-to-end durable resume regression for segmentation snapshots."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import threading
import time
import unittest

import numpy as np
from PIL import Image

from core.trainer.planning import validate_training_draft
from core.trainer.readiness import stable_image_id
from core.trainer.resumable_task_snapshot_materialization import (
    ResumableTaskAwareSnapshotMaterializationService,
    _read_candidate_journal,
    resumable_snapshot_metadata,
)
from core.trainer.segmentation_snapshot_specification import (
    plan_segmentation_snapshot_specification,
)
from core.trainer.snapshot_materialization import ACTIVE_STATES, INTERRUPTED, READY, verify_snapshot_directory
from models.train.ultralytics import SEGMENTATION_ADAPTER_ID, SEGMENTATION_FAMILY_ID


class SegmentationSnapshotResumeIntegrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory(prefix="trainer-seg-resume-")
        self.workspace = Path(self.temp.name)
        self.dataset = self.workspace / "dataset"
        (self.dataset / "images").mkdir(parents=True)
        (self.dataset / "masks").mkdir(parents=True)
        self.images: list[str] = []
        for index in range(6):
            rel = f"images/{index}.png"
            Image.new(
                "RGB",
                (96, 72),
                ((index * 31) % 255, (index * 47) % 255, 90),
            ).save(self.dataset / rel)
            mask = np.zeros((72, 96), dtype=np.uint8)
            mask[8:34, 10 + index:55 + index] = 255
            if index % 2 == 0:
                mask[45:60, 65:85] = 255
            Image.fromarray(mask).save(self.dataset / "masks" / f"{index}.png")
            self.images.append(rel)

        self.labels = ["crack"]
        self.selected = [stable_image_id(rel) for rel in self.images]
        self.weights = self.workspace / "weights"
        self.weights.mkdir()
        self.snapshots = self.workspace / "managed" / "snapshots"

        draft = validate_training_draft(
            dataset_root=self.dataset,
            images=self.images,
            class_labels=self.labels,
            family_id=SEGMENTATION_FAMILY_ID,
            annotation_source="source_dataset",
            selected_candidate_ids=self.selected,
            parameters={"pretrained": False, "epochs": 2},
        )
        self.request = {
            "family_id": SEGMENTATION_FAMILY_ID,
            "adapter_id": SEGMENTATION_ADAPTER_ID,
            "annotation_source": "source_dataset",
            "selected_candidate_ids": self.selected,
            "parameters": {"pretrained": False, "epochs": 2},
            "split_policy": "generated_deterministic",
            "base_checkpoint_registry_id": None,
            "draft_digest": draft["draft_digest"],
            "membership_page": 1,
            "membership_page_size": 100,
        }
        self.plan = self.make_plan()
        self.request["expected_specification_digest"] = self.plan["specification"][
            "integrity"
        ]["specification_digest"]
        self.services: list[ResumableTaskAwareSnapshotMaterializationService] = []

    def tearDown(self) -> None:
        for service in self.services:
            service.close()
        if self.workspace.exists():
            for path in self.workspace.rglob("*"):
                try:
                    path.chmod(0o700 if path.is_dir() else 0o600)
                except OSError:
                    pass
        self.temp.cleanup()

    def make_plan(self):
        return plan_segmentation_snapshot_specification(
            dataset_root=self.dataset,
            images=self.images,
            class_labels=self.labels,
            family_id=SEGMENTATION_FAMILY_ID,
            adapter_id=SEGMENTATION_ADAPTER_ID,
            annotation_source="source_dataset",
            selected_candidate_ids=self.selected,
            parameters=self.request["parameters"],
            split_policy=self.request["split_policy"],
            base_checkpoint_registry_id=None,
            weights_root=self.weights,
            snapshot_root=self.snapshots,
            expected_draft_digest=self.request["draft_digest"],
            expected_specification_digest=self.request.get(
                "expected_specification_digest"
            ),
            membership_page_size=100,
        )

    def context(self):
        return {
            "dataset_root": self.dataset,
            "images": self.images,
            "class_labels": self.labels,
        }

    @staticmethod
    def wait_terminal(
        service: ResumableTaskAwareSnapshotMaterializationService,
        snapshot_id: str,
        timeout: float = 20.0,
    ) -> dict:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            record = service.registry.get_internal(snapshot_id)
            if record and record["state"] not in ACTIVE_STATES:
                return record
            time.sleep(0.02)
        raise AssertionError("segmentation snapshot worker did not reach a terminal state")

    def service(self, **kwargs) -> ResumableTaskAwareSnapshotMaterializationService:
        value = ResumableTaskAwareSnapshotMaterializationService(
            self.snapshots,
            **kwargs,
        )
        self.services.append(value)
        return value

    def test_pause_restart_resume_skips_durably_committed_candidates(self) -> None:
        holder: dict[str, str] = {}
        observed_sources: list[str] = []
        pause_once = threading.Event()
        first_service: ResumableTaskAwareSnapshotMaterializationService

        def pause_during_third_source(path: Path, _copied: int) -> None:
            source = path.name
            if not observed_sources or observed_sources[-1] != source:
                observed_sources.append(source)
            if len(set(observed_sources)) < 3 or pause_once.is_set():
                return
            # submit() persists the record before returning, but the worker can
            # reach this hook quickly on tiny fixtures. Wait only for the caller
            # to publish the known deterministic id before requesting pause.
            deadline = time.monotonic() + 2.0
            while "snapshot_id" not in holder and time.monotonic() < deadline:
                time.sleep(0.001)
            if "snapshot_id" in holder:
                pause_once.set()
                first_service.pause(holder["snapshot_id"])

        first_service = self.service(
            max_workers=1,
            chunk_bytes=32,
            chunk_hook=pause_during_third_source,
        )
        submitted = first_service.submit(
            finalized_specification=self.plan["specification"],
            planning_request=self.request,
            context_provider=self.context,
            revalidate=self.make_plan,
        )
        snapshot_id = submitted["snapshot_id"]
        holder["snapshot_id"] = snapshot_id
        paused = self.wait_terminal(first_service, snapshot_id)
        self.assertEqual(paused["state"], INTERRUPTED, paused)
        self.assertEqual(paused["current_stage"], "paused")
        self.assertTrue(paused["residual_staging"])

        journal = _read_candidate_journal(self.snapshots, snapshot_id)
        committed_before_restart = len(journal)
        self.assertGreater(committed_before_restart, 0)
        self.assertLess(committed_before_restart, len(self.images))
        metadata = resumable_snapshot_metadata(self.snapshots, paused)
        self.assertTrue(metadata["resumable"])
        self.assertEqual(metadata["completed_candidates"], committed_before_restart)

        # Simulate a backend/service restart. The new instance must reconcile the
        # persisted registry and journal without changing the committed work.
        first_service.close()
        self.services.remove(first_service)
        resumed_source_names: set[str] = set()

        def record_resume_copy(path: Path, _copied: int) -> None:
            resumed_source_names.add(path.name)

        second_service = self.service(
            max_workers=1,
            chunk_bytes=32,
            chunk_hook=record_resume_copy,
        )
        reconciled = second_service.registry.get_internal(snapshot_id)
        self.assertIsNotNone(reconciled)
        self.assertTrue(
            resumable_snapshot_metadata(self.snapshots, reconciled)["resumable"]
        )

        second_service.resume(
            snapshot_id,
            context_provider=self.context,
            revalidate=self.make_plan,
        )
        ready = self.wait_terminal(second_service, snapshot_id)
        self.assertEqual(ready["state"], READY, ready.get("failure_message"))
        self.assertFalse(ready["residual_staging"])
        self.assertEqual(
            len(resumed_source_names),
            len(self.images) - committed_before_restart,
            "resume copied a candidate that had already crossed a durable boundary",
        )

        final = self.snapshots / snapshot_id
        verification = verify_snapshot_directory(final)
        self.assertTrue(verification["verified"], verification)
        manifest = json.loads((final / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["candidate_count"], len(self.images))
        annotations = sorted((final / "data").glob("*/annotations/*.json"))
        self.assertEqual(len(annotations), len(self.images))
        for annotation_path in annotations:
            payload = json.loads(annotation_path.read_text(encoding="utf-8"))
            self.assertEqual(payload["task"], "instance_segmentation")
            self.assertTrue(payload["objects"])


if __name__ == "__main__":
    unittest.main()
