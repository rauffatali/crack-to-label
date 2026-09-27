from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from core.trainer.frozen_split import source_digest
from core.trainer.planning import CONFIRMED_EMPTY, evaluate_candidate
from core.trainer.readiness import (
    APP_OUTPUT,
    SOURCE_DATASET,
    build_readiness_report,
    stable_image_id,
)
from models.train.ultralytics import SEGMENTATION_FAMILY_ID
from gui.web.backend.api import trainer_task_dispatch as dispatch


class TrainerSourceDatasetSemanticsTests(unittest.TestCase):
    def test_source_dataset_uses_profile_class_names_not_annotator_catalogue(self) -> None:
        with (
            patch.object(
                dispatch.legacy,
                "_planning_session",
                return_value=(Path("dataset"), ["images/1.png"], ["crack.fatigue", "pothole"]),
            ),
            patch.object(
                dispatch,
                "resolve_project_config",
                return_value={
                    "dataset_profile": {
                        "id": "generic-binary-masks",
                        "class_names": ["target"],
                    }
                },
            ),
        ):
            root, images, labels = dispatch._planning_session(SOURCE_DATASET)

        self.assertEqual(root, Path("dataset"))
        self.assertEqual(images, ["images/1.png"])
        self.assertEqual(labels, ["target"])

    def test_app_output_keeps_annotator_catalogue(self) -> None:
        annotator_labels = ["crack.fatigue", "pothole"]
        with (
            patch.object(
                dispatch.legacy,
                "_planning_session",
                return_value=(Path("dataset"), ["images/1.png"], annotator_labels),
            ),
            patch.object(
                dispatch,
                "resolve_project_config",
                return_value={
                    "dataset_profile": {
                        "class_names": ["target"],
                    }
                },
            ),
        ):
            _root, _images, labels = dispatch._planning_session(APP_OUTPUT)

        self.assertEqual(labels, annotator_labels)

    def test_source_dataset_falls_back_when_profile_has_no_classes(self) -> None:
        session_labels = ["class-a", "class-b"]
        with (
            patch.object(
                dispatch.legacy,
                "_planning_session",
                return_value=(Path("dataset"), ["images/1.png"], session_labels),
            ),
            patch.object(
                dispatch,
                "resolve_project_config",
                return_value={"dataset_profile": {"class_names": []}},
            ),
        ):
            _root, _images, labels = dispatch._planning_session(SOURCE_DATASET)

        self.assertEqual(labels, session_labels)

    def test_human_loop_empty_label_is_a_selectable_segmentation_negative(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for role in ("train", "val"):
                (root / "images" / role).mkdir(parents=True, exist_ok=True)
                (root / "labels" / role).mkdir(parents=True, exist_ok=True)

            negative_rel = "images/train/negative.png"
            positive_rel = "images/val/positive.png"
            Image.new("RGB", (64, 64), "black").save(root / negative_rel)
            Image.new("RGB", (64, 64), "black").save(root / positive_rel)
            (root / "labels" / "train" / "negative.txt").write_text("", encoding="utf-8")
            (root / "labels" / "val" / "positive.txt").write_text(
                "0 0.10 0.10 0.80 0.10 0.80 0.80 0.10 0.80\n",
                encoding="utf-8",
            )

            image_ids = [negative_rel, positive_rel]
            frozen = {
                "schema_version": 1,
                "source_count": 2,
                "source_digest": source_digest(image_ids),
                "train": [negative_rel],
                "validation": [positive_rel],
                "test": [],
                "confirmed_empty": [negative_rel],
                "human_loop": {
                    "batch_id": "batch-negative",
                    "feedback_split_digest": "feedback-split",
                    "model_version": "v0",
                },
            }
            frozen_path = root / ".crack_to_label_training" / "frozen_split.json"
            frozen_path.parent.mkdir(parents=True)
            frozen_path.write_text(json.dumps(frozen), encoding="utf-8")

            report = build_readiness_report(
                root,
                image_ids,
                ["crack"],
                annotation_source=SOURCE_DATASET,
                page_size=20,
            )
            negative = next(item for item in report.items if item.rel_path == negative_rel)
            self.assertTrue(negative.selectable)
            self.assertTrue(negative.confirmed_empty)
            self.assertIn("confirmed_empty", negative.representations)

            compatibility = evaluate_candidate(
                root,
                negative,
                stable_image_id(negative_rel),
                family_id=SEGMENTATION_FAMILY_ID,
                class_labels=["crack"],
            )
            self.assertEqual(compatibility.provenance, CONFIRMED_EMPTY)
            self.assertEqual(compatibility.status, "compatible")

            # Safety regression: the same empty label is not training data when
            # the authoritative Human Loop contract does not certify it.
            frozen["confirmed_empty"] = []
            frozen_path.write_text(json.dumps(frozen), encoding="utf-8")
            ordinary = build_readiness_report(
                root,
                image_ids,
                ["crack"],
                annotation_source=SOURCE_DATASET,
                page_size=20,
            )
            self.assertNotIn(
                stable_image_id(negative_rel),
                {item.stable_id for item in ordinary.items},
            )

    def test_source_dataset_falls_back_if_project_config_cannot_resolve(self) -> None:
        session_labels = ["class-a"]
        with (
            patch.object(
                dispatch.legacy,
                "_planning_session",
                return_value=(Path("dataset"), ["images/1.png"], session_labels),
            ),
            patch.object(
                dispatch,
                "resolve_project_config",
                side_effect=ValueError("invalid local config"),
            ),
        ):
            _root, _images, labels = dispatch._planning_session(SOURCE_DATASET)

        self.assertEqual(labels, session_labels)


if __name__ == "__main__":
    unittest.main()
