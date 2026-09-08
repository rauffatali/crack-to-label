from __future__ import annotations

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from core.miirag import FeedbackOutcome
from gui.web.backend.api import miirag as miirag_api


class _Record:
    def __init__(self, image_id: str, outcome: FeedbackOutcome, completed_at: datetime, duration: float) -> None:
        self.image_id = image_id
        self.outcome = outcome
        self.completed_at = completed_at
        self.review_duration_seconds = duration

    def to_dict(self) -> dict[str, object]:
        return {
            "image_id": self.image_id,
            "outcome": self.outcome.value,
            "completed_at": self.completed_at.isoformat(),
            "review_duration_seconds": self.review_duration_seconds,
        }


class _FeedbackStore:
    def __init__(self, records: list[_Record]) -> None:
        self._records = records
        self.requested_model: str | None = None

    def records(self, model_version: str) -> list[_Record]:
        self.requested_model = model_version
        return list(self._records)


class MiiragFeedbackAnalyticsRegressionTests(unittest.TestCase):
    def test_lifetime_history_includes_current_and_previous_cycle_records(self) -> None:
        now = datetime(2026, 9, 9, 1, 0, tzinfo=timezone.utc)
        store = _FeedbackStore([
            _Record("old-cycle.png", FeedbackOutcome.REDRAWN, now, 8.0),
            _Record("current-cycle.png", FeedbackOutcome.ACCEPTED, now + timedelta(minutes=1), 4.0),
        ])
        service = SimpleNamespace(feedback_store=store)

        with patch.object(miirag_api, "_service_for_current_dataset", return_value=service):
            payload = miirag_api.get_feedback_analytics("trainer-v0")

        self.assertEqual(store.requested_model, "trainer-v0")
        self.assertEqual(
            payload["counts"],
            {"accepted": 1, "corrected": 0, "rejected": 0, "redrawn": 1},
        )
        self.assertEqual(payload["acceptance_rate"], 0.5)
        self.assertEqual(payload["correction_rate"], 0.0)
        self.assertEqual(payload["redraw_rate"], 0.5)
        self.assertEqual(payload["median_review_seconds"], 6.0)
        self.assertEqual(
            [record["image_id"] for record in payload["recent"]],
            ["current-cycle.png", "old-cycle.png"],
        )

    def test_empty_history_has_stable_zero_shape(self) -> None:
        store = _FeedbackStore([])
        service = SimpleNamespace(feedback_store=store)

        with patch.object(miirag_api, "_service_for_current_dataset", return_value=service):
            payload = miirag_api.get_feedback_analytics("trainer-v0")

        self.assertEqual(
            payload["counts"],
            {"accepted": 0, "corrected": 0, "rejected": 0, "redrawn": 0},
        )
        self.assertEqual(payload["acceptance_rate"], 0.0)
        self.assertEqual(payload["correction_rate"], 0.0)
        self.assertEqual(payload["redraw_rate"], 0.0)
        self.assertIsNone(payload["median_review_seconds"])
        self.assertEqual(payload["recent"], [])


if __name__ == "__main__":
    unittest.main()
