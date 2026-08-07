"""Unit tests for MIIRAG candidate evaluation gates."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import tempfile
import unittest

from core.miirag.evaluation import (
    MetricDirection,
    MetricRule,
    evaluate_candidate,
    load_evaluation_report,
    save_evaluation_report,
)


class CandidateEvaluationTests(unittest.TestCase):
    """Verify higher/lower-is-better rules, missing metrics, and report persistence."""

    def setUp(self) -> None:
        self.evaluated_at = datetime(2026, 8, 7, 8, 0, tzinfo=timezone.utc)

    def test_mixed_quality_and_efficiency_metrics_can_pass(self) -> None:
        rules = [
            MetricRule("dice", MetricDirection.MAXIMIZE, minimum_improvement=0.01),
            MetricRule("correction_time_seconds", MetricDirection.MINIMIZE, minimum_improvement=2.0),
            MetricRule("redraw_rate", MetricDirection.MINIMIZE, minimum_improvement=0.0),
        ]
        report = evaluate_candidate(
            "v0",
            "v1",
            baseline_metrics={"dice": 0.70, "correction_time_seconds": 18.0, "redraw_rate": 0.12},
            candidate_metrics={"dice": 0.73, "correction_time_seconds": 15.0, "redraw_rate": 0.10},
            rules=rules,
            evaluated_at=self.evaluated_at,
        )
        self.assertTrue(report.passed)
        self.assertAlmostEqual(report.results[0].improvement, 0.03)
        self.assertAlmostEqual(report.results[1].improvement, 3.0)

    def test_required_metric_regression_fails_gate(self) -> None:
        report = evaluate_candidate(
            "v0",
            "v1",
            baseline_metrics={"iou": 0.60},
            candidate_metrics={"iou": 0.58},
            rules=[MetricRule("iou", MetricDirection.MAXIMIZE, minimum_improvement=0.0)],
            evaluated_at=self.evaluated_at,
        )
        self.assertFalse(report.passed)
        self.assertFalse(report.results[0].passed)

    def test_negative_tolerance_can_allow_small_regression(self) -> None:
        report = evaluate_candidate(
            "v0",
            "v1",
            baseline_metrics={"precision": 0.80},
            candidate_metrics={"precision": 0.795},
            rules=[MetricRule("precision", MetricDirection.MAXIMIZE, minimum_improvement=-0.01)],
            evaluated_at=self.evaluated_at,
        )
        self.assertTrue(report.passed)

    def test_missing_required_metric_fails_safely(self) -> None:
        report = evaluate_candidate(
            "v0",
            "v1",
            baseline_metrics={"dice": 0.7},
            candidate_metrics={},
            rules=[MetricRule("dice", MetricDirection.MAXIMIZE)],
            evaluated_at=self.evaluated_at,
        )
        self.assertFalse(report.passed)
        self.assertIn("Missing candidate", report.results[0].reason)

    def test_missing_optional_metric_is_skipped(self) -> None:
        report = evaluate_candidate(
            "v0",
            "v1",
            baseline_metrics={"dice": 0.7},
            candidate_metrics={"dice": 0.72},
            rules=[
                MetricRule("dice", MetricDirection.MAXIMIZE),
                MetricRule("acceptance_rate", MetricDirection.MAXIMIZE, required=False),
            ],
            evaluated_at=self.evaluated_at,
        )
        self.assertTrue(report.passed)
        self.assertTrue(report.results[1].passed)
        self.assertIn("Optional metric skipped", report.results[1].reason)

    def test_report_round_trip_and_overwrite_protection(self) -> None:
        report = evaluate_candidate(
            "v0",
            "v1",
            baseline_metrics={"dice": 0.7},
            candidate_metrics={"dice": 0.72},
            rules=[MetricRule("dice", MetricDirection.MAXIMIZE)],
            evaluated_at=self.evaluated_at,
        )
        with tempfile.TemporaryDirectory() as tempdir:
            path = Path(tempdir) / "evaluation.json"
            save_evaluation_report(path, report)
            restored = load_evaluation_report(path)
            self.assertEqual(restored, report)
            with self.assertRaises(FileExistsError):
                save_evaluation_report(path, report)

    def test_empty_rule_set_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            evaluate_candidate("v0", "v1", {}, {}, [], evaluated_at=self.evaluated_at)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
