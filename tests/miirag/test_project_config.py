from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import yaml

from core.miirag.project_config import (
    available_dataset_profiles,
    human_loop_defaults,
    resolve_project_config,
    update_local_config,
)


class ProjectConfigTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory()
        self.root = Path(self.tempdir.name)
        self.project = self.root / "project.yaml"
        self.local = self.root / "local.yaml"
        self.profiles = self.root / "profiles"
        self.profiles.mkdir()
        (self.profiles / "demo.yaml").write_text(
            yaml.safe_dump(
                {
                    "id": "demo",
                    "display_name": "Demo",
                    "task": "binary-mask-segmentation",
                    "class_names": ["crack"],
                    "images": {"directory": "images", "extensions": [".png"]},
                    "masks": {"directory": "masks", "extensions": [".png"]},
                }
            ),
            encoding="utf-8",
        )
        training = {
            "epochs": 10,
            "image_size": 640,
            "batch_size": 2,
            "device": "cpu",
            "workers": 0,
            "seed": 42,
        }
        self.project.write_text(
            yaml.safe_dump(
                {
                    "dataset": {"profile": "demo", "path": ""},
                    "model": {"family": "yolo-segmentation", "pretrained": "yolo11n-seg.pt"},
                    "baseline_split": {
                        "train_fraction": 0.7,
                        "validation_fraction": 0.15,
                        "test_fraction": 0.15,
                        "seed": 42,
                    },
                    "baseline_training": {**training, "epochs": 50},
                    "human_loop": {
                        "enabled": True,
                        "threshold": 50,
                        "minimum_corrected": 1,
                        "eligible_outcomes": ["accepted", "corrected", "redrawn"],
                        "manual_promotion": True,
                    },
                    "adaptation": training,
                    "promotion": {
                        "manual": True,
                        "rules": [
                            {
                                "metric": "mean_iou",
                                "direction": "maximize",
                                "minimum_improvement": 0.0,
                                "required": True,
                            }
                        ],
                    },
                }
            ),
            encoding="utf-8",
        )

    def tearDown(self) -> None:
        self.tempdir.cleanup()

    def test_local_overrides_shared_values(self) -> None:
        update_local_config(
            {"dataset": {"path": "D:/dataset"}, "human_loop": {"threshold": 75}},
            path=self.local,
        )
        resolved = resolve_project_config(
            project_path=self.project,
            local_path=self.local,
            environ={},
            profile_dir=self.profiles,
        )
        self.assertEqual(resolved["dataset"]["path"], "D:/dataset")
        self.assertEqual(resolved["human_loop"]["threshold"], 75)
        self.assertEqual(resolved["dataset_profile"]["id"], "demo")

    def test_environment_dataset_path_has_highest_precedence(self) -> None:
        update_local_config({"dataset": {"path": "D:/local"}}, path=self.local)
        resolved = resolve_project_config(
            project_path=self.project,
            local_path=self.local,
            environ={"MIIRAG_DATASET": "E:/env"},
            profile_dir=self.profiles,
        )
        self.assertEqual(resolved["dataset"]["path"], "E:/env")

    def test_human_loop_defaults_are_normalized(self) -> None:
        resolved = resolve_project_config(
            project_path=self.project,
            local_path=self.local,
            environ={},
            profile_dir=self.profiles,
        )
        defaults = human_loop_defaults(resolved)
        self.assertTrue(defaults["enabled"])
        self.assertEqual(defaults["threshold"], 50)
        self.assertIn("corrected", defaults["eligible_outcomes"])
        self.assertIn("rejected", defaults["eligible_outcomes"])

    def test_profile_listing_is_sorted(self) -> None:
        (self.profiles / "another.yaml").write_text("id: another\n", encoding="utf-8")
        self.assertEqual(available_dataset_profiles(self.profiles), ["another", "demo"])

    def test_invalid_split_is_rejected(self) -> None:
        payload = yaml.safe_load(self.project.read_text(encoding="utf-8"))
        payload["baseline_split"]["train_fraction"] = 0.8
        self.project.write_text(yaml.safe_dump(payload), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "sum to 1.0"):
            resolve_project_config(
                project_path=self.project,
                local_path=self.local,
                environ={},
                profile_dir=self.profiles,
            )

    def test_missing_promotion_rules_are_rejected(self) -> None:
        payload = yaml.safe_load(self.project.read_text(encoding="utf-8"))
        payload["promotion"]["rules"] = []
        self.project.write_text(yaml.safe_dump(payload), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "promotion.rules"):
            resolve_project_config(
                project_path=self.project,
                local_path=self.local,
                environ={},
                profile_dir=self.profiles,
            )


if __name__ == "__main__":
    unittest.main()
