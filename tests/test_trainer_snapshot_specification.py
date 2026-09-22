"""Trainer Phase 1D-A deterministic split/specification tests."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

from core.io.utils import image_annotation_dir
from core.trainer.checkpoints import (
    CheckpointReferenceError,
    checkpoint_registry_id,
    list_local_base_checkpoints,
    validate_base_checkpoint_reference,
)
from core.trainer.planning import validate_training_draft
from core.trainer.readiness import build_readiness_report
from core.trainer.snapshot_specification import (
    CONFIRMED_EMPTY,
    GENERATED_SPLIT,
    RESPECT_EXISTING_SPLIT,
    PlanningCandidate,
    SnapshotPlanningError,
    _generated_split,
    canonical_digest,
    detect_original_split,
    freeze_class_map,
    plan_snapshot_specification,
    validate_specification_staleness,
)
from gui.web.backend.api import trainer as trainer_api
from gui.web.backend.schemas import TrainingSnapshotPlanRequest


class SnapshotPlanningFixture(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="ctl-phase1d-a-")
        self.root = Path(self.temp.name)
        self.weights = self.root / "trusted-weights"
        self.weights.mkdir()
        self.snapshot_root = self.root / "managed-training" / "snapshots"
        self.labels = ["crack", "spall", "pothole"]

    def tearDown(self):
        self.temp.cleanup()

    def source_image(
        self,
        rel_path: str,
        class_ids: tuple[int, ...] = (0,),
        *,
        color: tuple[int, int, int] | None = None,
    ) -> str:
        index = sum(1 for _ in self.root.rglob("*.png"))
        image_path = self.root / rel_path
        image_path.parent.mkdir(parents=True, exist_ok=True)
        Image.new(
            "RGB",
            (24, 16),
            color or ((index * 37) % 255, (index * 73) % 255, (index * 109) % 255),
        ).save(image_path)
        annotation_dir = Path(
            image_annotation_dir(str(self.root), rel_path, "labels")
        )
        annotation_dir.mkdir(parents=True, exist_ok=True)
        (annotation_dir / f"{image_path.stem}.txt").write_text(
            "".join(f"{class_id} 0.5 0.5 0.3 0.3\n" for class_id in class_ids),
            encoding="utf-8",
        )
        return rel_path

    def selected(self, images: list[str]) -> list[str]:
        report = build_readiness_report(
            self.root,
            images,
            self.labels,
            annotation_source="source_dataset",
            page_size=max(1, len(images)),
        )
        return [item.stable_id for item in report.items]

    def draft(self, images: list[str], parameters: dict | None = None):
        selected = self.selected(images)
        result = validate_training_draft(
            dataset_root=self.root,
            images=images,
            class_labels=self.labels,
            family_id="yolo11-detection",
            annotation_source="source_dataset",
            selected_candidate_ids=selected,
            parameters={"pretrained": False, **(parameters or {})},
            result_page_size=500,
        )
        return selected, result

    def plan(
        self,
        images: list[str],
        *,
        policy: str = GENERATED_SPLIT,
        parameters: dict | None = None,
        selected: list[str] | None = None,
        draft_digest: str | None = None,
        checkpoint: str | None = None,
        created_at: str | None = "2026-01-01T00:00:00+00:00",
    ):
        normalized = {"pretrained": False, **(parameters or {})}
        current_selected, current_draft = self.draft(images, normalized)
        return plan_snapshot_specification(
            dataset_root=self.root,
            images=images,
            class_labels=self.labels,
            family_id="yolo11-detection",
            adapter_id="ultralytics-yolo-detection",
            annotation_source="source_dataset",
            selected_candidate_ids=selected or current_selected,
            parameters=normalized,
            split_policy=policy,
            base_checkpoint_registry_id=checkpoint,
            weights_root=self.weights,
            snapshot_root=self.snapshot_root,
            expected_draft_digest=draft_digest or current_draft["draft_digest"],
            created_at=created_at,
        )

    def test_split_path_detection_uses_established_layout_only(self):
        self.assertEqual(detect_original_split("images/train/a.png"), "train")
        self.assertEqual(detect_original_split("images/val/a.png"), "validation")
        self.assertEqual(detect_original_split("validation/images/a.png"), "validation")
        self.assertEqual(detect_original_split("test/images/a.png"), "test")
        self.assertIsNone(detect_original_split("project-training/images/a.png"))
        self.assertIsNone(detect_original_split("images/region/train/a.png"))

    def test_existing_split_preserves_train_val_and_excludes_test(self):
        images = [
            self.source_image("train/images/a.png", (0,)),
            self.source_image("train/images/b.png", (1,)),
            self.source_image("val/images/c.png", (0,)),
            self.source_image("test/images/d.png", (2,)),
        ]
        result = self.plan(images, policy=RESPECT_EXISTING_SPLIT)
        self.assertEqual(result["split_summary"]["training_images"], 2)
        self.assertEqual(result["split_summary"]["validation_images"], 1)
        self.assertEqual(result["split_summary"]["excluded_images"], 1)
        excluded = result["specification"]["excluded_candidates"]
        self.assertEqual(excluded[0][1], "TEST_SPLIT_EXCLUDED")
        self.assertFalse(result["snapshot_created"])
        self.assertFalse(result["run_created"])
        self.assertFalse(result["process_started"])

    def test_preserve_existing_blocks_mixed_unsplit_and_one_sided_splits(self):
        mixed = [
            self.source_image("train/images/a.png"),
            self.source_image("val/images/b.png"),
            self.source_image("images/c.png"),
        ]
        with self.assertRaisesRegex(SnapshotPlanningError, "mix unsplit"):
            self.plan(mixed, policy=RESPECT_EXISTING_SPLIT)
        one_sided = [
            self.source_image("train/images/d.png"),
            self.source_image("train/images/e.png"),
        ]
        with self.assertRaisesRegex(SnapshotPlanningError, "requires both"):
            self.plan(one_sided, policy=RESPECT_EXISTING_SPLIT)

    def test_generated_split_is_order_independent_seeded_disjoint_and_class_aware(self):
        images = [
            self.source_image(f"images/item-{index}.png", (0, 1 if index < 4 else 0))
            for index in range(12)
        ]
        first = self.plan(images, parameters={"seed": 7, "validation_percent": 25})
        reordered = self.plan(
            list(reversed(images)), parameters={"seed": 7, "validation_percent": 25}
        )
        other_seed = self.plan(images, parameters={"seed": 91, "validation_percent": 25})
        first_spec = first["specification"]
        self.assertEqual(
            first_spec["train_candidate_ids"], reordered["specification"]["train_candidate_ids"]
        )
        self.assertEqual(
            first_spec["validation_candidate_ids"],
            reordered["specification"]["validation_candidate_ids"],
        )
        self.assertNotEqual(
            first_spec["validation_candidate_ids"],
            other_seed["specification"]["validation_candidate_ids"],
        )
        self.assertFalse(
            set(first_spec["train_candidate_ids"])
            & set(first_spec["validation_candidate_ids"])
        )
        spall = next(row for row in first["class_coverage"] if row["name"] == "spall")
        self.assertGreaterEqual(spall["validation_images"], 1)
        self.assertGreaterEqual(spall["train_images"], 1)

    def test_rare_class_warnings_and_timestamp_independent_semantic_digest(self):
        images = [
            self.source_image("images/common-a.png", (0,)),
            self.source_image("images/common-b.png", (0,)),
            self.source_image("images/rare.png", (2,)),
            self.source_image("images/common-c.png", (0,)),
        ]
        first = self.plan(images, created_at="2026-01-01T00:00:00+00:00")
        second = self.plan(images, created_at="2027-01-01T00:00:00+00:00")
        codes = {warning["code"] for warning in first["warnings"]}
        self.assertIn("RARE_CLASS", codes)
        self.assertIn("INSUFFICIENT_CLASS_IMAGES", codes)
        self.assertEqual(
            first["specification"]["integrity"]["specification_digest"],
            second["specification"]["integrity"]["specification_digest"],
        )
        self.assertEqual(
            first["specification"]["specification_id"],
            second["specification"]["specification_id"],
        )

    def test_duplicate_ids_rejected_and_duplicate_content_reported(self):
        duplicate_a = self.source_image("images/duplicate-a.png", color=(12, 34, 56))
        duplicate_b = self.source_image("images/duplicate-b.png", color=(12, 34, 56))
        distinct = self.source_image("images/distinct.png", color=(10, 20, 30))
        selected, draft = self.draft([duplicate_a, duplicate_b, distinct])
        with self.assertRaisesRegex(SnapshotPlanningError, "Duplicate candidate IDs"):
            plan_snapshot_specification(
                dataset_root=self.root,
                images=[duplicate_a, duplicate_b, distinct],
                class_labels=self.labels,
                family_id="yolo11-detection",
                adapter_id="ultralytics-yolo-detection",
                annotation_source="source_dataset",
                selected_candidate_ids=[selected[0], selected[0], selected[2]],
                parameters={"pretrained": False},
                split_policy=GENERATED_SPLIT,
                base_checkpoint_registry_id=None,
                weights_root=self.weights,
                snapshot_root=self.snapshot_root,
            )
        result = self.plan(
            [duplicate_a, duplicate_b, distinct],
            selected=selected,
            draft_digest=draft["draft_digest"],
        )
        reasons = [value[1] for value in result["specification"]["excluded_candidates"]]
        self.assertIn("DUPLICATE_IMAGE_CONTENT", reasons)

    def test_too_few_usable_images_reports_test_and_duplicate_exclusions(self):
        usable = self.source_image("images/usable.png", color=(11, 22, 33))
        duplicate = self.source_image("images/duplicate.png", color=(11, 22, 33))
        protected = self.source_image("test/images/protected.png", color=(44, 55, 66))
        images = [usable, duplicate, protected]
        selected, draft = self.draft(images)

        with self.assertRaises(SnapshotPlanningError) as raised:
            self.plan(
                images,
                selected=selected,
                draft_digest=draft["draft_digest"],
            )

        summary = raised.exception.preflight
        self.assertEqual(summary["selected_images"], 3)
        self.assertEqual(summary["compatible_images"], 3)
        self.assertEqual(summary["test_split_excluded"], 1)
        self.assertEqual(summary["duplicate_content_excluded"], 1)
        self.assertEqual(summary["usable_images"], 1)
        preview = {
            (item["rel_path"], item["reason_code"])
            for item in summary["exclusion_preview"]
        }
        self.assertIn((protected, "TEST_SPLIT_EXCLUDED"), preview)
        self.assertIn((duplicate, "DUPLICATE_IMAGE_CONTENT"), preview)

    def test_confirmed_empty_distribution_is_deterministic_and_bounded(self):
        def candidate(index: int, empty: bool) -> PlanningCandidate:
            return PlanningCandidate(
                stable_id=f"id-{index}",
                rel_path=f"images/{index}.png",
                original_split=None,
                provenance=CONFIRMED_EMPTY if empty else "EXPLICIT_BOX",
                class_instance_counts=() if empty else (("crack", 1),),
                image_size_bytes=1,
                annotation_size_bytes=0,
                image_content_digest=f"sha256:{index:064x}",
                annotation_digest=canonical_digest({"annotation": index}),
                readiness_digest=canonical_digest({"readiness": index}),
                approval_digest=None,
            )

        candidates = tuple(candidate(index, index >= 6) for index in range(10))
        train, validation = _generated_split(
            candidates, seed=42, validation_percent=30
        )
        train_again, validation_again = _generated_split(
            tuple(reversed(candidates)), seed=42, validation_percent=30
        )
        self.assertEqual((train, validation), (train_again, validation_again))
        validation_empty = sum(int(value.startswith("id-") and int(value[3:]) >= 6) for value in validation)
        self.assertLessEqual(validation_empty, len(validation) // 2)
        self.assertGreater(sum(int(value[3:]) >= 6 for value in train), 0)

    def test_frozen_class_parameter_split_and_spec_digests_are_deterministic(self):
        class_map, class_digest = freeze_class_map(self.labels)
        self.assertEqual(class_map[0].training_index, 0)
        self.assertEqual(class_map[0].application_class_id, 0)
        self.assertEqual(class_digest, freeze_class_map(self.labels)[1])
        images = [
            self.source_image(f"images/digest-{index}.png", (index % 2,))
            for index in range(6)
        ]
        first = self.plan(images)
        second = self.plan(images)
        for key in (
            "class_map_digest",
            "parameter_digest",
            "split_manifest_digest",
            "specification_digest",
        ):
            self.assertEqual(
                first["specification"]["integrity"][key],
                second["specification"]["integrity"][key],
            )

    def test_staleness_reports_content_class_parameter_adapter_and_checkpoint_changes(self):
        images = [
            self.source_image(f"images/stale-{index}.png", (index % 2,))
            for index in range(5)
        ]
        finalized = self.plan(images)["specification"]
        changed = {
            **finalized,
            "included_candidate_ids": [*finalized["included_candidate_ids"], "new"],
            "training_adapter_id": "adapter-v2",
            "conversion_policy": {**finalized["conversion_policy"], "version": 2},
            "integrity": {
                **finalized["integrity"],
                "class_map_digest": "sha256:" + "1" * 64,
                "parameter_digest": "sha256:" + "2" * 64,
                "split_manifest_digest": "sha256:" + "3" * 64,
                "base_checkpoint_checksum": "4" * 64,
                "candidate_integrity": [],
                "specification_digest": "sha256:" + "5" * 64,
            },
        }
        stale, reasons = validate_specification_staleness(finalized, changed)
        self.assertTrue(stale)
        self.assertEqual(
            set(reasons),
            {
                "CLASS_MAP_CHANGED",
                "PARAMETERS_CHANGED",
                "SPLIT_POLICY_CHANGED",
                "BASE_CHECKPOINT_CHANGED",
                "CANDIDATE_SELECTION_OR_COMPATIBILITY_CHANGED",
                "CANDIDATE_CONTENT_OR_APPROVAL_CHANGED",
                "ADAPTER_CHANGED",
                "CONVERSION_POLICY_CHANGED",
            },
        )

    def test_checkpoint_registry_is_contained_offline_and_checksum_cached(self):
        checkpoint = self.weights / "yolo11n.pt"
        checkpoint.write_bytes(b"safe-file-only-fixture")
        registry_id = checkpoint_registry_id("nano")
        first = validate_base_checkpoint_reference(
            weights_root=self.weights,
            registry_id=registry_id,
            family_id="yolo11-detection",
            model_size="nano",
            pretrained=True,
        )
        second = validate_base_checkpoint_reference(
            weights_root=self.weights,
            registry_id=registry_id,
            family_id="yolo11-detection",
            model_size="nano",
            pretrained=True,
        )
        self.assertEqual(first.availability_status, "available")
        self.assertEqual(first.compatibility_status, "compatible")
        self.assertEqual(first.checksum_status, "local_hash_calculated")
        self.assertEqual(second.checksum_status, "local_hash_cached")
        self.assertEqual(
            first.trust_category,
            "USER_PROVIDED_AND_LOCALLY_HASHED",
        )
        self.assertEqual(first.sha256, second.sha256)
        self.assertEqual(len(list_local_base_checkpoints(weights_root=self.weights)), 1)
        missing = validate_base_checkpoint_reference(
            weights_root=self.weights,
            registry_id=checkpoint_registry_id("small"),
            family_id="yolo11-detection",
            model_size="small",
            pretrained=True,
        )
        self.assertIn("BASE_CHECKPOINT_MISSING", missing.blocking_reasons)
        wrong = validate_base_checkpoint_reference(
            weights_root=self.weights,
            registry_id=registry_id,
            family_id="yolo11-detection",
            model_size="small",
            pretrained=True,
        )
        self.assertIn("BASE_CHECKPOINT_MODEL_SIZE_MISMATCH", wrong.blocking_reasons)
        wrong_framework = validate_base_checkpoint_reference(
            weights_root=self.weights,
            registry_id=registry_id,
            family_id="yolo11-detection",
            model_size="nano",
            pretrained=True,
            expected_framework="pytorch",
        )
        self.assertIn(
            "BASE_CHECKPOINT_FRAMEWORK_MISMATCH",
            wrong_framework.blocking_reasons,
        )
        wrong_task = validate_base_checkpoint_reference(
            weights_root=self.weights,
            registry_id=registry_id,
            family_id="yolo11-detection",
            model_size="nano",
            pretrained=True,
            expected_task="instance_segmentation",
        )
        self.assertIn("BASE_CHECKPOINT_TASK_MISMATCH", wrong_task.blocking_reasons)
        with self.assertRaisesRegex(CheckpointReferenceError, "unknown"):
            validate_base_checkpoint_reference(
                weights_root=self.weights,
                registry_id="managed:arbitrary.pt",
                family_id="yolo11-detection",
                model_size="nano",
                pretrained=True,
            )

    def test_storage_preflight_has_staging_margin_and_no_directory_creation(self):
        images = [
            self.source_image(f"images/storage-{index}.png")
            for index in range(4)
        ]
        self.assertFalse(self.snapshot_root.exists())
        result = self.plan(images)
        storage = result["specification"]["estimated_storage"]
        self.assertGreater(storage["temporary_staging_bytes"], 0)
        self.assertGreater(storage["safety_margin_bytes"], 0)
        self.assertGreater(
            storage["recommended_free_bytes"], storage["expected_copied_image_bytes"]
        )
        self.assertTrue(storage["volume_inspectable"])
        self.assertFalse(self.snapshot_root.exists())

        with patch(
            "core.trainer.snapshot_specification.shutil.disk_usage",
            return_value=SimpleNamespace(total=1, used=1, free=0),
        ):
            insufficient = self.plan(images)
        self.assertFalse(insufficient["ready_for_materialization"])
        self.assertIn(
            "INSUFFICIENT_DISK_SPACE",
            {reason["code"] for reason in insufficient["blocking_reasons"]},
        )

    def test_api_planning_and_finalization_are_inert(self):
        images = [
            self.source_image(f"images/api-{index}.png", (index % 2,))
            for index in range(5)
        ]
        selected, draft = self.draft(images)
        request = TrainingSnapshotPlanRequest(
            family_id="yolo11-detection",
            adapter_id="ultralytics-yolo-detection",
            annotation_source="source_dataset",
            selected_candidate_ids=selected,
            parameters={"pretrained": False},
            draft_digest=draft["draft_digest"],
            split_policy=GENERATED_SPLIT,
        )
        session = SimpleNamespace(
            is_loaded=lambda: True,
            dataset_path=self.root,
            images=images,
            labels=self.labels,
        )
        before = sorted(path.relative_to(self.root).as_posix() for path in self.root.rglob("*"))
        with (
            patch.object(trainer_api, "get_session", return_value=session),
            patch.object(trainer_api, "get_weights_dir", return_value=self.weights),
            patch.object(trainer_api, "_snapshot_root", return_value=self.snapshot_root),
            patch("subprocess.Popen") as popen,
        ):
            preview = trainer_api.trainer_split_plan(request)
            finalized = trainer_api.trainer_validate_snapshot_specification(
                request.model_copy(
                    update={
                        "expected_specification_digest": preview.specification["integrity"][
                            "specification_digest"
                        ]
                    }
                )
            )
        after = sorted(path.relative_to(self.root).as_posix() for path in self.root.rglob("*"))
        self.assertEqual(before, after)
        self.assertEqual(finalized.specification_state, "valid")
        self.assertFalse(finalized.snapshot_created)
        self.assertFalse(finalized.run_created)
        self.assertFalse(finalized.process_started)
        self.assertFalse(finalized.can_start_training)
        popen.assert_not_called()


if __name__ == "__main__":
    unittest.main()
