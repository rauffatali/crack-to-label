"""Trainer Phase 1D-B transactional immutable snapshot tests."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from PIL import Image

from core.io.utils import image_annotation_dir
import core.trainer.snapshot_materialization as snapshot_materialization
from core.trainer.planning import validate_training_draft
from core.trainer.readiness import build_readiness_report
from core.trainer.snapshot_materialization import (
    ACTIVE_STATES,
    CANCELLED,
    CORRUPT,
    FAILED,
    INTERRUPTED,
    READY,
    SnapshotMaterializationError,
    SnapshotMaterializationService,
    SnapshotRegistry,
    _canonical_annotation,
    _content_digest,
    contained_path,
    snapshot_id_for_digest,
    verify_snapshot_directory,
)
from core.trainer.snapshot_specification import (
    CONFIRMED_EMPTY,
    DERIVED_FROM_POLYGON,
    GENERATED_SPLIT,
    canonical_digest,
    plan_snapshot_specification,
)
from gui.web.backend.api import trainer as trainer_api
from gui.web.backend.schemas import TrainingSnapshotMaterializeRequest


class SnapshotMaterializationFixture(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="ctl-phase1d-b-")
        self.workspace = Path(self.temp.name)
        self.dataset = self.workspace / "dataset"
        self.dataset.mkdir()
        self.weights = self.workspace / "weights"
        self.weights.mkdir()
        self.snapshots = self.workspace / "managed" / "snapshots"
        self.labels = ["crack", "spall"]
        self.images = [
            self.source_image(f"images/group-{index % 2}/same.png", index % 2)
            for index in range(6)
        ]
        self.selected = self.selected_ids()
        draft = validate_training_draft(
            dataset_root=self.dataset,
            images=self.images,
            class_labels=self.labels,
            family_id="yolo11-detection",
            annotation_source="source_dataset",
            selected_candidate_ids=self.selected,
            parameters={"pretrained": False, "validation_percent": 33, "seed": 17},
            result_page_size=500,
        )
        self.request = {
            "family_id": "yolo11-detection",
            "adapter_id": "ultralytics-yolo-detection",
            "annotation_source": "source_dataset",
            "selected_candidate_ids": self.selected,
            "parameters": {
                "pretrained": False,
                "validation_percent": 33,
                "seed": 17,
            },
            "split_policy": GENERATED_SPLIT,
            "base_checkpoint_registry_id": None,
            "draft_digest": draft["draft_digest"],
            "membership_page": 1,
            "membership_page_size": 100,
        }
        self.plan = self.make_plan()
        self.request["expected_specification_digest"] = self.plan["specification"][
            "integrity"
        ]["specification_digest"]
        self.services: list[SnapshotMaterializationService] = []

    def tearDown(self):
        for service in self.services:
            service.close()
        # Best-effort read-only flags must not make disposable fixtures sticky.
        if self.workspace.exists():
            for path in self.workspace.rglob("*"):
                try:
                    path.chmod(0o700 if path.is_dir() else 0o600)
                except OSError:
                    pass
        self.temp.cleanup()

    def source_image(self, rel_path: str, class_id: int) -> str:
        # Duplicate basenames are intentionally placed in distinct directories.
        # Give every image distinct bytes so Phase 1D-A content deduplication
        # does not exclude them.
        serial = sum(1 for _ in self.dataset.rglob("*.png"))
        path = self.dataset / rel_path.replace("same.png", f"same-{serial}.png")
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new(
            "RGB",
            (32, 24),
            ((serial * 41) % 255, (serial * 73) % 255, (serial * 97) % 255),
        ).save(path)
        annotation_dir = Path(
            image_annotation_dir(str(self.dataset), path.relative_to(self.dataset).as_posix(), "labels")
        )
        annotation_dir.mkdir(parents=True, exist_ok=True)
        (annotation_dir / f"{path.stem}.txt").write_text(
            f"{class_id} 0.5 0.5 0.25 0.5\n", encoding="utf-8"
        )
        return path.relative_to(self.dataset).as_posix()

    def selected_ids(self) -> list[str]:
        report = build_readiness_report(
            self.dataset,
            self.images,
            self.labels,
            annotation_source="source_dataset",
            page_size=100,
        )
        return [item.stable_id for item in report.items]

    def make_plan(self):
        return plan_snapshot_specification(
            dataset_root=self.dataset,
            images=self.images,
            class_labels=self.labels,
            family_id=self.request["family_id"],
            adapter_id=self.request["adapter_id"],
            annotation_source=self.request["annotation_source"],
            selected_candidate_ids=self.request["selected_candidate_ids"],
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

    def service(self, **kwargs) -> SnapshotMaterializationService:
        service = SnapshotMaterializationService(self.snapshots, **kwargs)
        self.services.append(service)
        return service

    def wait_terminal(
        self, service: SnapshotMaterializationService, snapshot_id: str, timeout: float = 15
    ) -> dict:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            record = service.registry.get_internal(snapshot_id)
            if record and record["state"] not in ACTIVE_STATES:
                return record
            time.sleep(0.02)
        self.fail("snapshot worker did not reach a terminal state")

    def submit(self, service: SnapshotMaterializationService):
        return service.submit(
            finalized_specification=self.plan["specification"],
            planning_request=self.request,
            context_provider=self.context,
            revalidate=self.make_plan,
        )

    def test_snapshot_id_determinism_and_distinct_digest(self):
        digest = self.plan["specification"]["integrity"]["specification_digest"]
        self.assertEqual(snapshot_id_for_digest(digest), snapshot_id_for_digest(digest))
        self.assertNotEqual(
            snapshot_id_for_digest(digest),
            snapshot_id_for_digest("sha256:" + "f" * 64),
        )
        with self.assertRaises(SnapshotMaterializationError):
            snapshot_id_for_digest("../escape")

    def test_complete_transaction_physically_copies_and_is_idempotent(self):
        service = self.service()
        first = self.submit(service)
        record = self.wait_terminal(service, first["snapshot_id"])
        self.assertEqual(record["state"], READY, record.get("failure_message"))
        final = self.snapshots / first["snapshot_id"]
        verification = verify_snapshot_directory(final)
        self.assertTrue(verification["verified"], verification)
        manifest = json.loads((final / "manifest.json").read_text(encoding="utf-8"))
        integrity = json.loads((final / "integrity.json").read_text(encoding="utf-8"))
        split = json.loads((final / "split_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["candidate_count"], len(self.images))
        self.assertEqual(
            integrity["content_digest"], manifest["content_digest"]
        )
        self.assertEqual(
            {row["stable_candidate_id"] for row in split["membership"]},
            set(self.selected),
        )
        names = [row["image_filename"] for row in split["membership"]]
        self.assertEqual(len(names), len(set(names)))
        for row in split["membership"]:
            copied = final / row["image_relative_path"]
            source_rel = row["original_normalized_relative_identity"]
            source = self.dataset / source_rel
            self.assertEqual(copied.read_bytes(), source.read_bytes())
            self.assertFalse(copied.is_symlink())
            source_stat, copied_stat = source.stat(), copied.stat()
            if source_stat.st_ino and copied_stat.st_ino:
                self.assertNotEqual(
                    (source_stat.st_dev, source_stat.st_ino),
                    (copied_stat.st_dev, copied_stat.st_ino),
                )
            annotation = json.loads(
                (final / row["annotation_relative_path"]).read_text(encoding="utf-8")
            )
            self.assertFalse(annotation["negative_example"])
            self.assertEqual(len(annotation["objects"]), 1)
            self.assertGreater(
                annotation["objects"][0]["bbox_xyxy_pixels"][2],
                annotation["objects"][0]["bbox_xyxy_pixels"][0],
            )
        second = self.submit(service)
        self.assertEqual(second["snapshot_id"], first["snapshot_id"])
        self.assertEqual(second["state"], READY)
        self.assertEqual(
            len([path for path in self.snapshots.iterdir() if path.name.startswith("snapshot-")]),
            1,
        )

    def test_concurrent_duplicate_requests_start_one_worker(self):
        gate = threading.Event()

        def hook(_path: Path, _copied: int):
            gate.wait(0.02)

        service = self.service(chunk_bytes=64 * 1024, chunk_hook=hook)
        results: list[dict] = []

        def submit():
            results.append(self.submit(service))

        threads = [threading.Thread(target=submit) for _ in range(2)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        gate.set()
        self.assertEqual({item["snapshot_id"] for item in results}, {results[0]["snapshot_id"]})
        self.assertEqual(len(service._futures), 1)
        self.assertEqual(
            self.wait_terminal(service, results[0]["snapshot_id"])["state"], READY
        )

    def test_cancel_cleans_only_matching_staging(self):
        # Inflate physical sources without image decoding cost; PNG readers
        # ignore bounded trailing fixture bytes while the copy remains large.
        for rel in self.images:
            with (self.dataset / rel).open("ab") as handle:
                handle.write(os.urandom(2 * 1024 * 1024))
        self.plan = self.make_plan()
        self.request["expected_specification_digest"] = self.plan["specification"][
            "integrity"
        ]["specification_digest"]

        def hook(_path: Path, _copied: int):
            time.sleep(0.01)

        service = self.service(chunk_bytes=64 * 1024, chunk_hook=hook)
        started = self.submit(service)
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            record = service.registry.get_internal(started["snapshot_id"])
            if record and record["state"] == "COPYING_IMAGES":
                break
            time.sleep(0.01)
        service.cancel(started["snapshot_id"])
        terminal = self.wait_terminal(service, started["snapshot_id"])
        self.assertEqual(terminal["state"], CANCELLED)
        self.assertFalse((self.snapshots / started["snapshot_id"]).exists())
        staging = self.snapshots / ".staging"
        self.assertFalse(staging.exists() and any(staging.iterdir()))

    def test_source_mutation_aborts_without_final_snapshot(self):
        mutated = threading.Event()

        def hook(path: Path, copied: int):
            if not mutated.is_set() and copied >= 64 * 1024:
                with path.open("ab") as handle:
                    handle.write(b"changed-during-copy")
                mutated.set()

        # Ensure at least two copy chunks.
        for rel in self.images:
            with (self.dataset / rel).open("ab") as handle:
                handle.write(os.urandom(256 * 1024))
        self.plan = self.make_plan()
        self.request["expected_specification_digest"] = self.plan["specification"][
            "integrity"
        ]["specification_digest"]
        service = self.service(chunk_bytes=64 * 1024, chunk_hook=hook)
        started = self.submit(service)
        terminal = self.wait_terminal(service, started["snapshot_id"])
        self.assertEqual(terminal["state"], FAILED)
        self.assertEqual(
            terminal["failure_code"], "SOURCE_MUTATED_OR_DIGEST_MISMATCH"
        )
        self.assertFalse((self.snapshots / started["snapshot_id"]).exists())

    def test_annotation_write_failure_rolls_back_staging(self):
        service = self.service()
        original = snapshot_materialization._atomic_write_json

        def fail_annotation_write(path: Path, value):
            if "annotations" in path.parts:
                raise OSError("injected annotation write failure")
            return original(path, value)

        with patch.object(
            snapshot_materialization,
            "_atomic_write_json",
            side_effect=fail_annotation_write,
        ):
            started = self.submit(service)
            terminal = self.wait_terminal(service, started["snapshot_id"])

        self.assertEqual(terminal["state"], FAILED)
        self.assertEqual(
            terminal["failure_code"], "SNAPSHOT_MATERIALIZATION_FAILED"
        )
        self.assertFalse((self.snapshots / started["snapshot_id"]).exists())
        staging = self.snapshots / ".staging"
        self.assertFalse(staging.exists() and any(staging.iterdir()))

    def test_atomic_promotion_failure_rolls_back_staging(self):
        service = self.service()
        original = snapshot_materialization.os.replace

        def fail_directory_promotion(source, destination):
            source_path = Path(source)
            destination_path = Path(destination)
            if (
                source_path.is_dir()
                and source_path.parent.name == ".staging"
                and destination_path.parent == self.snapshots
            ):
                raise OSError("injected promotion failure")
            return original(source, destination)

        with patch.object(
            snapshot_materialization.os,
            "replace",
            side_effect=fail_directory_promotion,
        ):
            started = self.submit(service)
            terminal = self.wait_terminal(service, started["snapshot_id"])

        self.assertEqual(terminal["state"], FAILED)
        self.assertEqual(
            terminal["failure_code"], "SNAPSHOT_MATERIALIZATION_FAILED"
        )
        self.assertFalse((self.snapshots / started["snapshot_id"]).exists())
        staging = self.snapshots / ".staging"
        self.assertFalse(staging.exists() and any(staging.iterdir()))

    def test_stale_specification_and_insufficient_disk_block_before_staging(self):
        service = self.service()
        stale_plan = self.make_plan()
        stale_plan["specification"]["integrity"]["specification_digest"] = (
            "sha256:" + "0" * 64
        )
        started = service.submit(
            finalized_specification=stale_plan["specification"],
            planning_request=self.request,
            context_provider=self.context,
            revalidate=self.make_plan,
        )
        terminal = self.wait_terminal(service, started["snapshot_id"])
        self.assertEqual(terminal["state"], FAILED)
        self.assertEqual(terminal["failure_code"], "SPECIFICATION_STALE")
        self.assertFalse((self.snapshots / ".staging").exists())

        other_root = self.workspace / "low-space" / "snapshots"
        other_service = SnapshotMaterializationService(other_root)
        self.services.append(other_service)
        low_plan = self.make_plan()
        with patch(
            "core.trainer.snapshot_specification.shutil.disk_usage",
            return_value=type("Usage", (), {"free": 0})(),
        ):
            low_preview = self.make_plan()
        low_spec = low_preview["specification"]
        # Bypass normal submit eligibility intentionally to prove the worker
        # itself blocks before creating staging.
        started = other_service.submit(
            finalized_specification=low_spec,
            planning_request=self.request,
            context_provider=self.context,
            revalidate=lambda: low_preview,
        )
        terminal = self.wait_terminal(other_service, started["snapshot_id"])
        self.assertEqual(terminal["failure_code"], "SPECIFICATION_STALE")
        self.assertFalse((other_root / ".staging").exists())

    def test_containment_reparse_and_unexpected_file_verification(self):
        self.assertEqual(
            contained_path(self.snapshots, "safe/item").name,
            "item",
        )
        with self.assertRaises(SnapshotMaterializationError):
            contained_path(self.snapshots, "../escape")
        self.snapshots.mkdir(parents=True)
        if hasattr(os, "symlink"):
            link = self.snapshots / "linked"
            try:
                os.symlink(self.workspace, link, target_is_directory=True)
            except OSError:
                link = None
            if link is not None:
                with self.assertRaises(SnapshotMaterializationError):
                    contained_path(self.snapshots, "linked/file")

        service = self.service()
        started = self.submit(service)
        record = self.wait_terminal(service, started["snapshot_id"])
        self.assertEqual(record["state"], READY)
        final = self.snapshots / started["snapshot_id"]
        for path in final.rglob("*"):
            try:
                path.chmod(0o700 if path.is_dir() else 0o600)
            except OSError:
                pass
        (final / "unexpected.bin").write_bytes(b"unexpected")
        verification = verify_snapshot_directory(final)
        self.assertFalse(verification["verified"])

    def test_restart_reconciliation_and_retry_are_scoped(self):
        registry = SnapshotRegistry(self.snapshots)
        digest = self.plan["specification"]["integrity"]["specification_digest"]
        snapshot_id = snapshot_id_for_digest(digest)
        record = {
            "snapshot_id": snapshot_id,
            "specification_id": self.plan["specification"]["specification_id"],
            "specification_digest": digest,
            "dataset_id": self.plan["specification"]["dataset_id"],
            "model_family_id": "yolo11-detection",
            "training_adapter_id": "ultralytics-yolo-detection",
            "annotation_source": "source_dataset",
            "state": "COPYING_IMAGES",
            "current_stage": "copying_images",
            "candidate_count": 6,
            "train_count": 4,
            "validation_count": 2,
            "confirmed_empty_count": 0,
            "estimated_bytes": 1,
            "materialized_bytes": 0,
            "total_files": 12,
            "completed_files": 1,
            "total_bytes": 1,
            "completed_bytes": 1,
            "created_at": "2026-01-01T00:00:00+00:00",
            "started_at": "2026-01-01T00:00:00+00:00",
            "updated_at": "2026-01-01T00:00:00+00:00",
            "completed_at": None,
            "elapsed_seconds": 1,
            "estimated_remaining_seconds": None,
            "failure_code": None,
            "failure_message": None,
            "manifest_relative_path": None,
            "integrity_status": "pending",
            "content_digest": None,
            "cancellable": True,
            "attempt_id": "attempt",
            "staging_relative_path": f".staging/{snapshot_id}-attempt",
            "request": self.request,
            "finalized_specification": self.plan["specification"],
        }
        registry.put(record)
        stage = contained_path(self.snapshots, record["staging_relative_path"])
        stage.mkdir(parents=True)
        service = self.service()
        interrupted = service.registry.get_internal(snapshot_id)
        self.assertEqual(interrupted["state"], INTERRUPTED)
        retried = self.submit(service)
        ready = self.wait_terminal(service, retried["snapshot_id"])
        self.assertEqual(ready["state"], READY)
        self.assertFalse(stage.exists())

    def test_content_digest_ignores_timestamps_and_ready_registry_update_is_blocked(self):
        entries = [
            {
                "relative_path": "data/train/images/a.png",
                "byte_size": 3,
                "sha256": canonical_digest("a"),
            }
        ]
        self.assertEqual(_content_digest(entries), _content_digest(list(entries)))
        service = self.service()
        started = self.submit(service)
        record = self.wait_terminal(service, started["snapshot_id"])
        self.assertEqual(record["state"], READY)
        with self.assertRaisesRegex(SnapshotMaterializationError, "cannot be modified"):
            service.registry.update(started["snapshot_id"], state=FAILED)

    def test_backend_lifecycle_endpoints_are_bounded_and_path_free(self):
        service = self.service()
        digest = self.plan["specification"]["integrity"]["specification_digest"]
        body = TrainingSnapshotMaterializeRequest.model_validate(
            {
                **self.request,
                "specification_id": self.plan["specification"]["specification_id"],
                "specification_digest": digest,
                "confirmation": True,
            }
        )
        with (
            patch.object(trainer_api, "_materializer", return_value=service),
            patch.object(
                trainer_api, "_snapshot_plan_payload", return_value=self.plan
            ),
            patch.object(
                trainer_api, "_materialization_context", side_effect=self.context
            ),
        ):
            queued = trainer_api.trainer_materialize_snapshot(body)
            ready = self.wait_terminal(service, queued.snapshot_id)
            self.assertEqual(ready["state"], READY)
            listed = trainer_api.trainer_list_snapshots()
            self.assertEqual(len(listed.snapshots), 1)
            fetched = trainer_api.trainer_get_snapshot(queued.snapshot_id)
            self.assertEqual(fetched.state, READY)
            verified = trainer_api.trainer_verify_snapshot(queued.snapshot_id)
            self.assertTrue(verified.verified)
            reused = trainer_api.trainer_materialize_snapshot(body)
            self.assertEqual(reused.snapshot_id, queued.snapshot_id)
            self.assertEqual(reused.state, READY)
            public = fetched.model_dump()
            rendered = json.dumps(public)
            self.assertNotIn(str(self.dataset), rendered)
            self.assertNotIn(str(self.snapshots), rendered)
            self.assertFalse(public["can_start_training"])
            self.assertFalse(public["run_created"])
            self.assertFalse(public["process_started"])

    def test_polygon_conversion_and_confirmed_empty_are_canonical(self):
        rel_path = self.images[0]
        source = self.dataset / rel_path
        annotation_dir = Path(
            image_annotation_dir(
                str(self.dataset),
                source.relative_to(self.dataset).as_posix(),
                "labels",
            )
        )
        (annotation_dir / f"{source.stem}.txt").write_text(
            "0 0.25 0.25 0.75 0.25 0.75 0.75 0.25 0.75\n",
            encoding="utf-8",
        )
        class_map = [
            {
                "training_index": 0,
                "application_class_id": 0,
                "name": "crack",
            },
            {
                "training_index": 1,
                "application_class_id": 1,
                "name": "spall",
            },
        ]
        polygon, source_format, source_digest = _canonical_annotation(
            snapshot_image_id="train-000001",
            stable_id="polygon-candidate",
            rel_path=rel_path,
            dataset_root=self.dataset,
            annotation_source="source_dataset",
            provenance=DERIVED_FROM_POLYGON,
            class_labels=self.labels,
            class_map=class_map,
            expected_object_count=1,
        )
        self.assertEqual(source_format, "YOLO_SEG")
        self.assertTrue(source_digest.startswith("sha256:"))
        self.assertEqual(
            polygon["objects"][0]["bbox_xyxy_pixels"],
            [8.0, 6.0, 24.0, 18.0],
        )
        self.assertEqual(
            polygon["objects"][0]["provenance"], DERIVED_FROM_POLYGON
        )

        negative, source_format, source_digest = _canonical_annotation(
            snapshot_image_id="validation-000001",
            stable_id="confirmed-empty-candidate",
            rel_path=rel_path,
            dataset_root=self.dataset,
            annotation_source="app_output",
            provenance=CONFIRMED_EMPTY,
            class_labels=self.labels,
            class_map=class_map,
            expected_object_count=0,
        )
        self.assertTrue(negative["negative_example"])
        self.assertEqual(negative["objects"], [])
        self.assertIsNone(source_format)
        self.assertIsNone(source_digest)


if __name__ == "__main__":
    unittest.main()
