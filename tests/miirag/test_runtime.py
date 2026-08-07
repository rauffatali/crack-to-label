"""Unit tests for MIIRAG runtime model gating and payload snapshots."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

from core.miirag.adapters import TrainingAdapterRegistry, YOLOSegmentationAdapter
from core.miirag.lifecycle import ModelVersionEntry, ModelVersionRegistry, ModelVersionStatus
from core.miirag.runtime import (
    annotation_snapshot_from_payload,
    annotation_snapshot_from_state,
    resolve_runtime_model_context,
)


class RuntimeModelContextTests(unittest.TestCase):
    """Verify that only registered YOLO segmentation configurations enter MIIRAG."""

    def setUp(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory()
        self.registry = TrainingAdapterRegistry()
        self.registry.register("yolo-segmentation", YOLOSegmentationAdapter(model_factory=lambda _: None))
        self.models = ModelVersionRegistry(Path(self.tempdir.name))
        self.config = {
            "category": "Instance Segmentation",
            "backend": "ultralytics",
            "model": "YOLO11 Segmentation",
            "size": "n",
            "weights": "pretrained",
        }

    def tearDown(self) -> None:
        self.tempdir.cleanup()

    def _register_active(self, checkpoint: Path, version_id: str = "v1") -> None:
        self.models.register(
            ModelVersionEntry(
                version_id=version_id,
                model_family="yolo-segmentation",
                adapter_id="ultralytics-yolo-segmentation",
                checkpoint_path=str(checkpoint),
                parent_version="v0",
                created_at=datetime(2026, 8, 7, 8, 0, tzinfo=timezone.utc),
                status=ModelVersionStatus.ACTIVE,
            )
        )

    def test_yolo11_segmentation_resolves_first_training_family(self) -> None:
        context = resolve_runtime_model_context(self.config, self.registry, self.models)
        self.assertIsNotNone(context)
        self.assertEqual(context.model_family, "yolo-segmentation")
        self.assertEqual(context.model_version, "yolo11-segmentation-n-v0")

    def test_active_registry_version_requires_same_loaded_custom_checkpoint(self) -> None:
        checkpoint = Path(self.tempdir.name) / "models" / "v1.pt"
        self._register_active(checkpoint)
        loaded = dict(self.config, weights="custom", custom_path=str(checkpoint))
        context = resolve_runtime_model_context(loaded, self.registry, self.models)
        self.assertIsNotNone(context)
        self.assertEqual(context.model_version, "v1")

    def test_active_registry_does_not_label_pretrained_weights_as_active_version(self) -> None:
        checkpoint = Path(self.tempdir.name) / "models" / "v1.pt"
        self._register_active(checkpoint)
        self.assertIsNone(resolve_runtime_model_context(self.config, self.registry, self.models))

    def test_active_registry_rejects_different_custom_checkpoint(self) -> None:
        checkpoint = Path(self.tempdir.name) / "models" / "v1.pt"
        self._register_active(checkpoint)
        loaded = dict(
            self.config,
            weights="custom",
            custom_path=str(Path(self.tempdir.name) / "models" / "other.pt"),
        )
        self.assertIsNone(resolve_runtime_model_context(loaded, self.registry, self.models))

    def test_yolo_object_detection_is_not_trainable_segmentation_feedback(self) -> None:
        detection = dict(self.config, category="Object Detection", model="YOLO11")
        self.assertIsNone(resolve_runtime_model_context(detection, self.registry, self.models))

    def test_non_ultralytics_segmentation_is_not_admitted(self) -> None:
        mask_rcnn = dict(
            self.config,
            backend="torchvision",
            model="Mask R-CNN (Torchvision)",
        )
        self.assertIsNone(resolve_runtime_model_context(mask_rcnn, self.registry, self.models))

    def test_yolo_e_is_excluded_from_first_adapter(self) -> None:
        yolo_e = dict(self.config, model="YOLO26-E Segmentation")
        self.assertIsNone(resolve_runtime_model_context(yolo_e, self.registry, self.models))


class AnnotationSnapshotHelpersTests(unittest.TestCase):
    def test_prediction_labels_are_split_between_boxes_and_polygons(self) -> None:
        snapshot = annotation_snapshot_from_payload(
            {
                "boxes": [[0, 0, 10, 10]],
                "polygons": [[[20, 20], [30, 20], [30, 30]]],
                "labels": ["box-label", "polygon-label"],
            }
        )
        self.assertEqual(snapshot.box_labels, ("box-label",))
        self.assertEqual(snapshot.polygon_labels, ("polygon-label",))

    def test_save_payload_uses_separate_label_arrays(self) -> None:
        snapshot = annotation_snapshot_from_payload(
            {
                "boxes": [[0, 0, 10, 10]],
                "box_labels": ["pothole"],
                "polygons": [],
                "polygon_labels": [],
            }
        )
        self.assertEqual(snapshot.box_labels, ("pothole",))

    def test_annotation_like_state_converts_without_core_state_dependency(self) -> None:
        state = SimpleNamespace(
            boxes=[[0, 0, 10, 10]],
            labels=["crack"],
            polygons=[],
            polygon_labels=[],
        )
        snapshot = annotation_snapshot_from_state(state)
        self.assertEqual(len(snapshot.boxes), 1)
        self.assertEqual(snapshot.box_labels, ("crack",))


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
