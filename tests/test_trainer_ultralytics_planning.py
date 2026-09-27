"""Trainer Phase 1C planning-only Ultralytics detection tests."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import time
import unittest
from unittest.mock import patch

from PIL import Image

from core.state.app import ImageAnnotation
from core.trainer.capabilities import build_trainer_capability_response
from core.trainer.families import build_model_family_registry
from core.trainer.planning import analyze_compatibility, validate_training_draft
from core.trainer.readiness import (
    APPROVED_FOR_TRAINING,
    CONFIRMED_EMPTY,
    build_readiness_report,
    set_approval,
    write_content_record,
)
from core.trainer.registries import RegistryValidationError, TrainingAdapterRegistry
from models.train.ultralytics import (
    ADAPTER_ID,
    SEGMENTATION_ADAPTER_ID,
    DeferredTrainingOperation,
    ParameterValidationError,
    UltralyticsYoloDetectionAdapter,
)
from gui.web.backend.api import trainer as trainer_api
from gui.web.backend.schemas import TrainingPlanningRequest


class UltralyticsAdapterTests(unittest.TestCase):
    def test_adapter_registration_and_local_executor_contract(self):
        response = build_trainer_capability_response()
        family = next(
            item for item in response.model_families
            if item.family_id == "yolo11-detection"
        )
        self.assertEqual(
            response.registered_training_adapters,
            (ADAPTER_ID, SEGMENTATION_ADAPTER_ID),
        )
        self.assertEqual(family.training_status, "planning_available")
        self.assertEqual(family.training_adapter_id, ADAPTER_ID)
        self.assertTrue(family.local_training_supported)
        self.assertFalse(family.remote_training_supported)
        self.assertTrue(response.can_start_training)

    def test_duplicate_registration_is_rejected(self):
        registry = TrainingAdapterRegistry(build_model_family_registry())
        registry.register(UltralyticsYoloDetectionAdapter())
        with self.assertRaisesRegex(RegistryValidationError, "Duplicate"):
            registry.register(UltralyticsYoloDetectionAdapter())

    def test_parameter_schema_defaults_and_validation_are_deterministic(self):
        adapter = UltralyticsYoloDetectionAdapter()
        self.assertEqual(adapter.parameter_schema(), adapter.parameter_schema())
        self.assertEqual(
            adapter.validate_parameters({}),
            {
                "base_model_family": "YOLO11",
                "model_size": "nano",
                "image_size": 640,
                "epochs": 100,
                "validation_percent": 20,
                "seed": 42,
                "pretrained": True,
                "batch_size": 4,
                "workers": 0,
                "device": "cpu",
                "amp": False,
                "patience": 50,
            },
        )
        with self.assertRaises(ParameterValidationError):
            adapter.validate_parameters({"command": "yolo train"})
        with self.assertRaises(ParameterValidationError):
            adapter.validate_parameters({"image_size": 641})

    def test_execution_methods_are_explicitly_deferred(self):
        adapter = UltralyticsYoloDetectionAdapter()
        with self.assertRaises(DeferredTrainingOperation):
            adapter.materialize_native_snapshot({})
        with self.assertRaises(DeferredTrainingOperation):
            adapter.build_execution_bundle({})


class CompatibilityFixture(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="ctl-phase1c-")
        self.root = Path(self.temp.name)
        self.labels = ["crack", "spall"]

    def tearDown(self):
        self.temp.cleanup()

    def image(self, name: str) -> str:
        rel = f"images/{name}.png"
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (32, 24), "white").save(path)
        return rel

    def source_text(self, name: str, value: str) -> str:
        rel = self.image(name)
        target = self.root / "labels" / f"{name}.txt"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(value, encoding="utf-8")
        return rel

    def selected_ids(self, images: list[str], source: str = "source_dataset") -> list[str]:
        report = build_readiness_report(
            self.root,
            images,
            self.labels,
            annotation_source=source,
            page_size=max(1, len(images)),
        )
        return [item.stable_id for item in report.items]

    def test_boxes_polygons_masks_and_invalid_geometry(self):
        box = self.source_text("box", "0 0.5 0.5 0.4 0.4\n")
        polygon = self.source_text(
            "polygon", "1 0.1 0.1 0.8 0.1 0.8 0.8 0.1 0.8\n"
        )
        invalid = self.source_text("invalid", "0 0.5 0.5 0 0.4\n")
        mask = self.image("mask")
        mask_path = self.root / "masks" / "mask.png"
        mask_path.parent.mkdir(parents=True)
        Image.new("L", (32, 24), 255).save(mask_path)
        images = [mask, invalid, polygon, box]
        result = analyze_compatibility(
            dataset_root=self.root,
            images=images,
            class_labels=self.labels,
            family_id="yolo11-detection",
            annotation_source="source_dataset",
            selected_candidate_ids=self.selected_ids(images),
        )
        by_path = {item["rel_path"]: item for item in result["items"]}
        self.assertEqual(by_path[box]["provenance"], "EXPLICIT_BOX")
        self.assertEqual(by_path[box]["status"], "compatible")
        self.assertEqual(by_path[polygon]["provenance"], "DERIVED_FROM_POLYGON")
        self.assertEqual(by_path[polygon]["status"], "compatible_with_warning")
        self.assertIn("BOXES_DERIVED_FROM_POLYGON", by_path[polygon]["reason_codes"])
        self.assertEqual(by_path[mask]["status"], "incompatible")
        self.assertIn("AMBIGUOUS_SEMANTIC_MASK", by_path[mask]["reason_codes"])
        self.assertEqual(by_path[invalid]["status"], "incompatible")
        self.assertIn("INVALID_GEOMETRY", by_path[invalid]["reason_codes"])
        self.assertEqual(
            result["instance_counts"],
            {"explicit_boxes": 1, "derived_boxes": 1, "total_proposed_boxes": 2},
        )

    def test_confirmed_empty_and_stale_app_approval(self):
        empty = self.image("empty")
        stale = self.image("stale")
        write_content_record(self.root, empty, ImageAnnotation(), self.labels)
        set_approval(
            self.root, empty, state=CONFIRMED_EMPTY,
            class_labels=self.labels, reviewer="test",
        )
        annotation = ImageAnnotation(
            boxes=[[1, 1, 10, 10]],
            labels=["crack"],
            box_needs_review=[False],
            box_review_status=["reviewed"],
        )
        write_content_record(self.root, stale, annotation, self.labels)
        set_approval(
            self.root, stale, state=APPROVED_FOR_TRAINING,
            class_labels=self.labels, reviewer="test",
        )
        annotation.boxes = [[2, 2, 11, 11]]
        write_content_record(self.root, stale, annotation, self.labels)
        images = [stale, empty]
        result = analyze_compatibility(
            dataset_root=self.root,
            images=images,
            class_labels=self.labels,
            family_id="yolo11-detection",
            annotation_source="app_output",
            selected_candidate_ids=self.selected_ids(images, "app_output"),
        )
        by_path = {item["rel_path"]: item for item in result["items"]}
        self.assertEqual(by_path[empty]["provenance"], "CONFIRMED_EMPTY")
        self.assertEqual(by_path[stale]["status"], "incompatible")
        self.assertIn("STALE_APP_APPROVAL", by_path[stale]["reason_codes"])

    def test_class_map_draft_and_no_side_effects(self):
        rel = self.source_text("box", "0 0.5 0.5 0.4 0.4\n")
        selected = self.selected_ids([rel])
        before = sorted(
            (path.relative_to(self.root).as_posix(), path.stat().st_mtime_ns)
            for path in self.root.rglob("*") if path.is_file()
        )
        draft = validate_training_draft(
            dataset_root=self.root,
            images=[rel],
            class_labels=self.labels,
            family_id="yolo11-detection",
            annotation_source="source_dataset",
            selected_candidate_ids=selected,
            parameters={},
        )
        after = sorted(
            (path.relative_to(self.root).as_posix(), path.stat().st_mtime_ns)
            for path in self.root.rglob("*") if path.is_file()
        )
        self.assertEqual(before, after)
        self.assertEqual(
            draft["class_map"],
            [{"class_id": 0, "name": "crack"}, {"class_id": 1, "name": "spall"}],
        )
        self.assertEqual(draft["draft_state"], "valid")
        self.assertFalse(draft["can_start_training"])
        self.assertFalse(draft["base_checkpoint_local"])
        self.assertIn("local YOLO11", draft["warnings"][0])
        self.assertFalse(any(path.name in {"data.yaml", "runs"} for path in self.root.rglob("*")))

    def test_deterministic_order_and_representative_performance(self):
        images = [
            self.source_text(f"item-{index:04d}", "0 0.5 0.5 0.2 0.2\n")
            for index in range(1000)
        ]
        selected = self.selected_ids(list(reversed(images)))
        timings = {}
        for count in (10, 100, 1000):
            started = time.perf_counter()
            result = analyze_compatibility(
                dataset_root=self.root,
                images=list(reversed(images)),
                class_labels=self.labels,
                family_id="yolo11-detection",
                annotation_source="source_dataset",
                selected_candidate_ids=selected[:count],
                result_page_size=500,
            )
            timings[count] = time.perf_counter() - started
            self.assertEqual(result["selected_candidates"], count)
        print(
            "Phase 1C compatibility timings: "
            + ", ".join(f"{count}={timings[count] * 1000:.3f}ms" for count in timings)
        )
        self.assertLess(timings[1000], 10.0)

    def test_api_uses_current_session_and_does_not_write(self):
        rel = self.source_text("box", "0 0.5 0.5 0.4 0.4\n")
        selected = self.selected_ids([rel])
        session = SimpleNamespace(
            is_loaded=lambda: True,
            dataset_path=self.root,
            images=[rel],
            labels=self.labels,
        )
        request = TrainingPlanningRequest(
            family_id="yolo11-detection",
            annotation_source="source_dataset",
            selected_candidate_ids=selected,
            parameters={},
        )
        with (
            patch.object(trainer_api, "get_session", return_value=session),
            patch.object(Path, "write_text") as write_text,
            patch.object(Path, "write_bytes") as write_bytes,
            patch.object(Path, "mkdir") as mkdir,
        ):
            response = trainer_api.trainer_validate_draft(request)
        self.assertEqual(response.draft_state, "valid")
        write_text.assert_not_called()
        write_bytes.assert_not_called()
        mkdir.assert_not_called()


if __name__ == "__main__":
    unittest.main()
