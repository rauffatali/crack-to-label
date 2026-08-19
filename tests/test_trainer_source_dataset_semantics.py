from __future__ import annotations

import unittest
from pathlib import Path
from unittest.mock import patch

from core.trainer.readiness import APP_OUTPUT, SOURCE_DATASET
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
