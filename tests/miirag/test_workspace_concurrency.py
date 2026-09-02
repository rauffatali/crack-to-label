"""Concurrency regressions for Human Loop JSON/JSONL persistence."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
import tempfile
import unittest

from core.miirag import FeedbackOutcome, FeedbackRecord, FeedbackStore
from core.miirag.campaigns import ReviewCampaignStore
from core.miirag.lifecycle import ModelVersionEntry, ModelVersionRegistry, ModelVersionStatus
from core.miirag.service import HumanLoopService
from core.miirag.workspace_lock import _clear_workspace_locks_for_tests


class HumanLoopWorkspaceConcurrencyTests(unittest.TestCase):
    def setUp(self) -> None:
        _clear_workspace_locks_for_tests()
        self.tempdir = tempfile.TemporaryDirectory()
        self.workspace = Path(self.tempdir.name) / "output" / "miirag"
        self.started = datetime(2026, 9, 2, 8, 0, tzinfo=timezone.utc)

    def tearDown(self) -> None:
        self.tempdir.cleanup()
        _clear_workspace_locks_for_tests()

    def _entry(
        self,
        version_id: str,
        *,
        status: ModelVersionStatus = ModelVersionStatus.CANDIDATE,
        offset: int = 0,
    ) -> ModelVersionEntry:
        return ModelVersionEntry(
            version_id=version_id,
            model_family="yolo-segmentation",
            adapter_id="ultralytics-yolo-segmentation",
            checkpoint_path=str(self.workspace / "models" / f"{version_id}.pt"),
            parent_version=None if version_id == "v0" else "v0",
            created_at=self.started + timedelta(minutes=offset),
            status=status,
        )

    def _feedback(self, index: int) -> FeedbackRecord:
        return FeedbackRecord(
            feedback_session_id=f"session-{index:03d}",
            proposal_id=f"proposal-{index:03d}",
            image_id=f"images/road-{index:03d}.jpg",
            model_version="v0",
            outcome=FeedbackOutcome.ACCEPTED,
            initial_proposal={"polygons": [[[index, 0], [index + 1, 1], [index + 2, 0]]]},
            final_annotation={"polygons": [[[index, 0], [index + 1, 1], [index + 2, 0]]]},
            started_at=self.started + timedelta(seconds=index),
            completed_at=self.started + timedelta(seconds=index + 1),
            edit_count=0,
        )

    def test_independent_components_share_one_workspace_lock(self) -> None:
        service_a = HumanLoopService(self.workspace)
        service_b = HumanLoopService(self.workspace)
        registry_a = ModelVersionRegistry(self.workspace / "models")
        registry_b = ModelVersionRegistry(self.workspace / "models")
        feedback_a = FeedbackStore(self.workspace / "feedback")
        feedback_b = FeedbackStore(self.workspace / "feedback")
        campaign_a = ReviewCampaignStore(self.workspace)
        campaign_b = ReviewCampaignStore(self.workspace)

        locks = {
            id(service_a._lock),
            id(service_b._lock),
            id(registry_a._lock),
            id(registry_b._lock),
            id(feedback_a._lock),
            id(feedback_b._lock),
            id(campaign_a._lock),
            id(campaign_b._lock),
        }
        self.assertEqual(len(locks), 1)

    def test_concurrent_promote_and_reject_preserve_both_mutations(self) -> None:
        seed = ModelVersionRegistry(self.workspace / "models")
        seed.register(self._entry("v0", status=ModelVersionStatus.ACTIVE))
        seed.register(self._entry("v1", offset=1))
        seed.register(self._entry("v2", offset=2))

        promote_registry = ModelVersionRegistry(self.workspace / "models")
        reject_registry = ModelVersionRegistry(self.workspace / "models")
        with ThreadPoolExecutor(max_workers=2) as pool:
            promote = pool.submit(promote_registry.promote, "v1", reason="passed gate")
            reject = pool.submit(reject_registry.reject, "v2", reason="failed gate")
            promote.result(timeout=5)
            reject.result(timeout=5)

        final = ModelVersionRegistry(self.workspace / "models")
        self.assertEqual(final.active("yolo-segmentation").version_id, "v1")
        self.assertEqual(final.get("v0").status, ModelVersionStatus.SUPERSEDED)
        self.assertEqual(final.get("v2").status, ModelVersionStatus.REJECTED)
        self.assertEqual({event.action for event in final.history()}, {"promote", "reject"})

    def test_concurrent_feedback_appends_keep_every_unique_record(self) -> None:
        records = [self._feedback(index) for index in range(24)]

        def append(record: FeedbackRecord) -> None:
            # Reconstructing the store mirrors independent backend requests.
            FeedbackStore(self.workspace / "feedback").append(record)

        with ThreadPoolExecutor(max_workers=8) as pool:
            futures = [pool.submit(append, record) for record in records]
            for future in futures:
                future.result(timeout=5)

        loaded = FeedbackStore(self.workspace / "feedback").records("v0")
        self.assertEqual(len(loaded), len(records))
        self.assertEqual(
            {record.feedback_session_id for record in loaded},
            {record.feedback_session_id for record in records},
        )

    def test_duplicate_feedback_session_is_rejected_across_instances(self) -> None:
        record = self._feedback(1)

        def append_once() -> str:
            try:
                FeedbackStore(self.workspace / "feedback").append(record)
                return "saved"
            except ValueError:
                return "duplicate"

        with ThreadPoolExecutor(max_workers=2) as pool:
            results = [future.result(timeout=5) for future in [pool.submit(append_once), pool.submit(append_once)]]

        self.assertCountEqual(results, ["saved", "duplicate"])
        self.assertEqual(len(FeedbackStore(self.workspace / "feedback").records("v0")), 1)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
