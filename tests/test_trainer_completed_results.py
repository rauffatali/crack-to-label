"""Regression tests for the lightweight completed-training results workspace."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fastapi import HTTPException

from gui.web.backend.api import trainer_results


class _ResultsService:
    def __init__(self, status: str) -> None:
        self.status = status
        self.verified = False

    def reconcile(self, run_id: str) -> dict:
        return {
            "run_id": run_id,
            "status": self.status,
            "execution_mode": "ultralytics-detection-training-v1",
            "current_attempt_id": "attempt-" + "a" * 32,
        }

    def verify_artifacts(self, run_id: str, attempt_id: str) -> dict:
        self.verified = True
        return {"verified": True}

    def _attempt_dir(self, run_id: str, attempt_id: str) -> Path:
        return Path("/tmp") / run_id / attempt_id


class TrainerCompletedResultsTests(unittest.TestCase):
    def test_results_are_completed_real_training_only(self) -> None:
        service = _ResultsService("RUNNING")
        with patch.object(trainer_results.trainer_task_dispatch, "_task_run_service", return_value=service):
            with self.assertRaises(HTTPException) as caught:
                trainer_results._context("train-run-" + "a" * 32)
        self.assertEqual(caught.exception.status_code, 409)
        self.assertEqual(caught.exception.detail["code"], "TRAINING_RESULTS_NOT_AVAILABLE")
        self.assertFalse(service.verified)

    def test_completed_results_verify_existing_artifacts(self) -> None:
        service = _ResultsService("COMPLETED")
        with patch.object(trainer_results.trainer_task_dispatch, "_task_run_service", return_value=service):
            _service, run, attempt_id, _path = trainer_results._context("train-run-" + "b" * 32)
        self.assertEqual(run["status"], "COMPLETED")
        self.assertTrue(attempt_id.startswith("attempt-"))
        self.assertTrue(service.verified)

    def test_plot_path_allowlist_rejects_traversal_and_unknown_names(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            attempt = Path(directory)
            (attempt / "artifacts").mkdir()
            (attempt / "training_output").mkdir()
            self.assertIsNone(trainer_results._resolve_plot(attempt, "../best.pt"))
            self.assertIsNone(trainer_results._resolve_plot(attempt, "nested/results.png"))
            self.assertIsNone(trainer_results._resolve_plot(attempt, "secret.png"))

    def test_exact_allowlisted_plot_can_be_resolved_from_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            attempt = Path(directory)
            artifacts = attempt / "artifacts"
            artifacts.mkdir()
            (attempt / "training_output").mkdir()
            plot = artifacts / "results.png"
            plot.write_bytes(b"png")
            self.assertEqual(trainer_results._resolve_plot(attempt, "results.png"), plot)

    def test_malformed_optional_artifacts_degrade_to_empty(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            bad_json = root / "bad.json"
            bad_yaml = root / "bad.yaml"
            bad_csv = root / "bad.csv"
            bad_json.write_text("{broken", encoding="utf-8")
            bad_yaml.write_text("[broken", encoding="utf-8")
            bad_csv.write_bytes(b"\xff\xfe\x00")
            self.assertEqual(trainer_results._bounded_json(bad_json), {})
            self.assertEqual(trainer_results._bounded_yaml(bad_yaml), {})
            self.assertEqual(trainer_results._parse_results_csv(bad_csv), [])

    def test_results_csv_maps_box_mask_losses_lr_and_epoch_duration(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "results.csv"
            path.write_text(
                "epoch,time,train/box_loss,train/seg_loss,metrics/mAP50-95(B),metrics/mAP50-95(M),lr/pg0\n"
                "0,2.5,1.0,2.0,0.1,0.2,0.01\n"
                "1,5.5,0.8,1.5,0.15,0.25,0.005\n",
                encoding="utf-8",
            )
            rows = trainer_results._parse_results_csv(path)
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["epoch"], 1)
            self.assertEqual(rows[1]["epoch_duration_seconds"], 3.0)
            self.assertEqual(rows[1]["train_seg_loss"], 1.5)
            self.assertEqual(rows[1]["box_map50_95"], 0.15)
            self.assertEqual(rows[1]["mask_map50_95"], 0.25)
            self.assertEqual(rows[1]["lr_pg0"], 0.005)

    def test_results_workspace_keeps_one_vertical_scroll_owner(self) -> None:
        root = Path(__file__).resolve().parents[1]
        workspace = (
            root / "gui" / "web" / "frontend" / "src" / "components" / "TrainingResultsWorkspace.tsx"
        ).read_text(encoding="utf-8")
        trainer_page = (
            root / "gui" / "web" / "frontend" / "src" / "pages" / "TrainerPageV2.tsx"
        ).read_text(encoding="utf-8")
        self.assertNotIn("overflow-y-auto", workspace)
        self.assertNotIn("overflow-y-scroll", workspace)
        self.assertIn("Training results →", trainer_page)
        for tab in ("Overview", "Training trends", "Evaluation", "Checkpoints", "Configuration"):
            self.assertIn(tab, workspace)
        self.assertIn('loading="lazy"', workspace)
        self.assertIn("not registered", workspace)
        self.assertIn("not activated", workspace)


if __name__ == "__main__":
    unittest.main()
