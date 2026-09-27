from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from core.miirag.project_workflow import _select_split, prepare_configured_dataset
from core.miirag.splits import DatasetSplitConfig


class ProjectWorkflowTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory()
        self.dataset = Path(self.tempdir.name) / "dataset"
        (self.dataset / "images").mkdir(parents=True)
        (self.dataset / "masks").mkdir(parents=True)
        self.workspace = self.dataset / "output" / "miirag"
        self.ids = [f"images/{index}.png" for index in range(10)]
        self.profile = {
            "id": "generic-binary-masks",
            "task": "binary-mask-segmentation",
            "class_names": ["crack"],
            "images": {"directory": "images"},
            "masks": {"directory": "masks"},
        }
        self.config = {
            "dataset": {"profile": "generic-binary-masks", "path": str(self.dataset)},
            "dataset_profile": self.profile,
            "baseline_split": {
                "train_fraction": 0.7,
                "validation_fraction": 0.2,
                "test_fraction": 0.1,
                "seed": 42,
            },
        }

    def tearDown(self) -> None:
        self.tempdir.cleanup()

    def test_local_split_is_reused_only_with_same_settings(self) -> None:
        desired = DatasetSplitConfig(0.7, 0.2, 0.1, 42)
        first, path = _select_split(
            self.dataset,
            self.workspace,
            self.profile,
            self.ids,
            desired,
            replace_local_split=False,
        )
        second, second_path = _select_split(
            self.dataset,
            self.workspace,
            self.profile,
            self.ids,
            desired,
            replace_local_split=False,
        )
        self.assertEqual(path, second_path)
        self.assertEqual(first.source_digest, second.source_digest)
        self.assertEqual(len(first.train), 7)
        self.assertEqual(len(first.validation), 2)
        self.assertEqual(len(first.test), 1)

        with self.assertRaisesRegex(ValueError, "already frozen"):
            _select_split(
                self.dataset,
                self.workspace,
                self.profile,
                self.ids,
                DatasetSplitConfig(0.6, 0.2, 0.2, 42),
                replace_local_split=False,
            )

    def test_split_cannot_be_replaced_after_registry_exists(self) -> None:
        desired = DatasetSplitConfig(0.7, 0.2, 0.1, 42)
        _select_split(
            self.dataset,
            self.workspace,
            self.profile,
            self.ids,
            desired,
            replace_local_split=False,
        )
        registry = self.workspace / "models" / "model_registry.json"
        registry.parent.mkdir(parents=True)
        registry.write_text("{}", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "model registry"):
            _select_split(
                self.dataset,
                self.workspace,
                self.profile,
                self.ids,
                desired,
                replace_local_split=True,
            )

    def test_prepare_combines_audit_split_semantics_and_yolo_view(self) -> None:
        audit = {
            "summary": {"ready_for_split": True, "paired_count": 10},
            "pairs": [
                {"image": image_id, "mask": f"masks/{Path(image_id).name}"}
                for image_id in self.ids
            ],
        }
        semantics = {
            "summary": {
                "ready_for_conversion": True,
                "mask_count": 10,
                "profiled_count": 10,
            },
            "profiles": [],
        }

        def fake_prepare(dataset_path, split, semantics_report, output, **kwargs):
            output = Path(output)
            output.mkdir(parents=True)
            (output / "data.yaml").write_text("train: images/train\n", encoding="utf-8")
            (output / "preparation_report.json").write_text(
                json.dumps({"source_split_digest": split.source_digest}),
                encoding="utf-8",
            )
            return {"source_split_digest": split.source_digest}

        with (
            patch("core.miirag.project_workflow.audit_dataset", return_value=audit),
            patch(
                "core.miirag.project_workflow.write_audit_report",
                side_effect=lambda report, path: Path(path),
            ),
            patch("core.miirag.project_workflow.inspect_mask_semantics", return_value=semantics),
            patch(
                "core.miirag.project_workflow.write_mask_semantics_report",
                side_effect=lambda report, path: Path(path),
            ),
            patch(
                "core.miirag.project_workflow.prepare_yolo_segmentation_dataset",
                side_effect=fake_prepare,
            ),
        ):
            result = prepare_configured_dataset(self.config)

        self.assertEqual(result.profile_id, "generic-binary-masks")
        self.assertEqual(result.train_count, 7)
        self.assertEqual(result.validation_count, 2)
        self.assertEqual(result.test_count, 1)
        self.assertTrue(result.data_config.is_file())
        self.assertFalse(result.reused_yolo_view)


if __name__ == "__main__":
    unittest.main()
