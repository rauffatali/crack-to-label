from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
import tempfile

from core.miirag import FeedbackOutcome, FeedbackRecord, FeedbackStore, HumanLoopConfig


MODEL = "trainer-v0"
CAMPAIGN = "campaign-authoritative"
DATASET = "dataset-authoritative"
STARTED = datetime(2026, 9, 8, 12, 0, tzinfo=timezone.utc)


def _polygon(seed: int = 0) -> list[list[int]]:
    """
    Create a rectangular polygon shifted horizontally by the given seed.
    
    Parameters:
    	seed (int): Horizontal offset applied to the polygon coordinates.
    
    Returns:
    	list[list[int]]: The polygon's four corner coordinates.
    """
    return [[seed, 0], [seed + 6, 0], [seed + 6, 5], [seed, 5]]


def _record(
    session: int,
    image: str,
    outcome: FeedbackOutcome,
    *,
    polygon: bool = True,
    box_only: bool = False,
) -> FeedbackRecord:
    """
    Create a deterministic feedback record for an image and review session.
    
    Parameters:
        session (int): Session number used to derive the record identifiers and timestamps.
        image (str): Image identifier.
        outcome (FeedbackOutcome): Feedback result for the record.
        polygon (bool): Whether accepted feedback includes a polygon annotation.
        box_only (bool): Whether accepted feedback includes only a bounding-box annotation.
    
    Returns:
        FeedbackRecord: A populated feedback record with synthetic identifiers, timestamps, and annotations.
    """
    final = None
    if outcome is not FeedbackOutcome.REJECTED:
        if box_only:
            final = {
                "boxes": [[0, 0, 8, 8]],
                "box_labels": ["crack"],
                "polygons": [],
                "polygon_labels": [],
            }
        elif polygon:
            final = {
                "boxes": [],
                "box_labels": [],
                "polygons": [_polygon(session)],
                "polygon_labels": ["crack"],
            }
        else:
            final = {"boxes": [], "box_labels": [], "polygons": [], "polygon_labels": []}
    return FeedbackRecord(
        feedback_session_id=f"session-{session:03d}",
        proposal_id=f"proposal-{session:03d}",
        image_id=image,
        model_version=MODEL,
        campaign_id=CAMPAIGN,
        dataset_id=DATASET,
        outcome=outcome,
        initial_proposal={"boxes": [], "polygons": []},
        final_annotation=final,
        started_at=STARTED + timedelta(seconds=session * 2),
        completed_at=STARTED + timedelta(seconds=session * 2 + 1),
    )


def _store() -> tuple[tempfile.TemporaryDirectory, FeedbackStore]:
    """
    Create a temporary directory and feedback store for testing.
    
    Returns:
    	tuple[tempfile.TemporaryDirectory, FeedbackStore]: The temporary directory and feedback store initialized within it.
    """
    tempdir = tempfile.TemporaryDirectory()
    return tempdir, FeedbackStore(Path(tempdir.name))


def test_latest_outcome_is_authoritative_but_raw_history_is_append_only() -> None:
    tempdir, store = _store()
    try:
        config = HumanLoopConfig(enabled=True, threshold=1, minimum_corrected=0)
        store.append(_record(1, "images/001.png", FeedbackOutcome.CORRECTED))
        store.append(_record(2, "images/001.png", FeedbackOutcome.REJECTED))

        raw = store.records(MODEL)
        authoritative = store.authoritative_records(MODEL, campaign_id=CAMPAIGN)
        status = store.status(MODEL, config, campaign_id=CAMPAIGN)

        assert len(raw) == 2
        assert len(authoritative) == 1
        assert authoritative[0].feedback_session_id == "session-002"
        assert authoritative[0].outcome is FeedbackOutcome.REJECTED
        assert status.available_records == 1
        assert status.eligible_records == 0
        assert status.corrected_records == 0
        assert not status.ready
    finally:
        tempdir.cleanup()


def test_authoritative_identity_normalises_paths_without_collapsing_datasets() -> None:
    tempdir, store = _store()
    try:
        first = _record(1, r"\images\shared.png", FeedbackOutcome.ACCEPTED)
        latest = _record(2, "/images/shared.png", FeedbackOutcome.CORRECTED)
        other_dataset = replace(
            _record(3, "images/shared.png", FeedbackOutcome.REDRAWN),
            dataset_id="dataset-other",
        )
        store.append(first)
        store.append(latest)
        store.append(other_dataset)

        authoritative = store.authoritative_records(MODEL, campaign_id=CAMPAIGN)

        assert [record.feedback_session_id for record in authoritative] == [
            "session-002",
            "session-003",
        ]
        assert {record.dataset_id for record in authoritative} == {
            DATASET,
            "dataset-other",
        }
    finally:
        tempdir.cleanup()


def test_same_dataset_image_remains_distinct_across_campaigns() -> None:
    tempdir, store = _store()
    try:
        current = _record(1, "images/shared.png", FeedbackOutcome.ACCEPTED)
        other = replace(
            _record(2, "images/shared.png", FeedbackOutcome.CORRECTED),
            campaign_id="campaign-other",
        )
        store.append(current)
        store.append(other)

        all_authoritative = store.authoritative_records(MODEL)
        current_campaign = store.authoritative_records(MODEL, campaign_id=CAMPAIGN)

        assert [record.feedback_session_id for record in all_authoritative] == [
            "session-001",
            "session-002",
        ]
        assert [record.feedback_session_id for record in current_campaign] == [
            "session-001"
        ]
    finally:
        tempdir.cleanup()


def test_legacy_records_with_the_same_image_remain_session_distinct() -> None:
    tempdir, store = _store()
    try:
        first = replace(
            _record(1, "images/legacy.png", FeedbackOutcome.ACCEPTED),
            campaign_id=None,
            dataset_id=None,
        )
        second = replace(
            _record(2, "images/legacy.png", FeedbackOutcome.CORRECTED),
            campaign_id=None,
            dataset_id=None,
        )
        store.append(first)
        store.append(second)

        authoritative = store.authoritative_records(MODEL)

        assert [record.feedback_session_id for record in authoritative] == [
            "session-001",
            "session-002",
        ]
    finally:
        tempdir.cleanup()


def test_latest_rejection_removes_previously_eligible_image_from_gate() -> None:
    tempdir, store = _store()
    try:
        config = HumanLoopConfig(enabled=True, threshold=1, minimum_corrected=0)
        store.append(_record(1, "images/001.png", FeedbackOutcome.ACCEPTED))
        assert store.status(MODEL, config, campaign_id=CAMPAIGN).ready

        store.append(_record(2, "images/001.png", FeedbackOutcome.REJECTED))
        status = store.status(MODEL, config, campaign_id=CAMPAIGN)
        authoritative = store.authoritative_records(MODEL, campaign_id=CAMPAIGN)

        assert len(store.records(MODEL)) == 2
        assert len(authoritative) == 1
        assert authoritative[0].outcome is FeedbackOutcome.REJECTED
        assert status.available_records == 1
        assert status.eligible_records == 0
        assert not status.ready
    finally:
        tempdir.cleanup()


def test_rejected_then_redrawn_polygon_becomes_single_supervised_record() -> None:
    tempdir, store = _store()
    try:
        config = HumanLoopConfig(enabled=True, threshold=1, minimum_corrected=1)
        store.append(_record(1, "images/001.png", FeedbackOutcome.REJECTED))
        store.append(_record(2, "images/001.png", FeedbackOutcome.REDRAWN))

        authoritative = store.authoritative_records(MODEL, campaign_id=CAMPAIGN)
        status = store.status(MODEL, config, campaign_id=CAMPAIGN)

        assert len(store.records(MODEL)) == 2
        assert len(authoritative) == 1
        assert authoritative[0].outcome is FeedbackOutcome.REDRAWN
        assert authoritative[0].is_training_eligible(config)
        assert status.eligible_records == 1
        assert status.corrected_records == 1
        assert status.ready
    finally:
        tempdir.cleanup()


def test_missed_detection_redrawn_polygon_is_supervised_but_box_only_is_not() -> None:
    config = HumanLoopConfig(enabled=True, threshold=1, minimum_corrected=0)
    redrawn_polygon = _record(1, "images/polygon.png", FeedbackOutcome.REDRAWN)
    redrawn_box = _record(2, "images/box.png", FeedbackOutcome.REDRAWN, polygon=False, box_only=True)

    assert redrawn_polygon.initial_proposal == {"boxes": [], "polygons": []}
    assert redrawn_polygon.is_training_eligible(config)
    assert not redrawn_box.is_training_eligible(config)


def test_historical_overrun_keeps_audit_evidence_but_caps_lifecycle_progress() -> None:
    tempdir, store = _store()
    try:
        config = HumanLoopConfig(enabled=True, threshold=2, minimum_corrected=0)
        # Simulate a pre-fix workspace that already accumulated more unique
        # eligible reviews than the configured gate before append_if_open existed.
        store.append(_record(1, "images/a.png", FeedbackOutcome.ACCEPTED))
        store.append(_record(2, "images/b.png", FeedbackOutcome.ACCEPTED))
        store.append(_record(3, "images/c.png", FeedbackOutcome.ACCEPTED))

        status = store.status(MODEL, config, campaign_id=CAMPAIGN)
        assert status.total_records == 3
        assert status.available_records == 3
        assert status.eligible_records == 2
        assert status.threshold == 2
        assert status.ready

        batch = store.freeze_batch(
            MODEL,
            config,
            batch_id="historical-overrun",
            campaign_id=CAMPAIGN,
            created_at=STARTED,
        )
        assert len(batch.feedback_session_ids) == 2
    finally:
        tempdir.cleanup()


def test_freeze_selects_latest_record_once_per_image() -> None:
    tempdir, store = _store()
    try:
        config = HumanLoopConfig(enabled=True, threshold=2, minimum_corrected=1)
        store.append(_record(1, "images/a.png", FeedbackOutcome.ACCEPTED))
        store.append(_record(2, "images/a.png", FeedbackOutcome.CORRECTED))
        store.append(_record(3, "images/b.png", FeedbackOutcome.REDRAWN))

        batch = store.freeze_batch(
            MODEL,
            config,
            batch_id="batch-authoritative",
            campaign_id=CAMPAIGN,
            created_at=STARTED,
        )

        assert len(batch.feedback_session_ids) == 2
        assert "session-001" not in batch.feedback_session_ids
        assert set(batch.feedback_session_ids) == {"session-002", "session-003"}
        selected = [
            record
            for record in store.records(MODEL)
            if record.feedback_session_id in batch.feedback_session_ids
        ]
        assert len({record.image_id for record in selected}) == 2
    finally:
        tempdir.cleanup()


def test_freeze_uses_exact_threshold_even_with_extra_raw_history() -> None:
    tempdir, store = _store()
    try:
        config = HumanLoopConfig(enabled=True, threshold=2, minimum_corrected=0)
        store.append(_record(1, "images/a.png", FeedbackOutcome.ACCEPTED))
        store.append(_record(2, "images/a.png", FeedbackOutcome.CORRECTED))
        store.append(_record(3, "images/b.png", FeedbackOutcome.REDRAWN))
        store.append(_record(4, "images/c.png", FeedbackOutcome.ACCEPTED))

        batch = store.freeze_batch(
            MODEL,
            config,
            batch_id="batch-exact-threshold",
            campaign_id=CAMPAIGN,
            created_at=STARTED,
        )
        selected = [
            record
            for record in store.records(MODEL)
            if record.feedback_session_id in batch.feedback_session_ids
        ]

        assert len(store.records(MODEL)) == 4
        assert len(batch.feedback_session_ids) == 2
        assert len({record.image_id for record in selected}) == 2
        assert "session-001" not in batch.feedback_session_ids
    finally:
        tempdir.cleanup()


def test_frozen_image_cannot_reenter_a_later_batch() -> None:
    tempdir, store = _store()
    try:
        config = HumanLoopConfig(enabled=True, threshold=1, minimum_corrected=0)
        store.append(_record(1, "images/a.png", FeedbackOutcome.ACCEPTED))
        store.freeze_batch(
            MODEL,
            config,
            batch_id="first",
            campaign_id=CAMPAIGN,
            created_at=STARTED,
        )

        store.append(_record(2, "images/a.png", FeedbackOutcome.CORRECTED))
        assert store.available_records(MODEL, campaign_id=CAMPAIGN) == []
        assert not store.status(MODEL, config, campaign_id=CAMPAIGN).ready
    finally:
        tempdir.cleanup()


def test_include_assigned_projects_latest_review_for_a_frozen_image() -> None:
    tempdir, store = _store()
    try:
        config = HumanLoopConfig(enabled=True, threshold=1, minimum_corrected=0)
        store.append(_record(1, "images/a.png", FeedbackOutcome.ACCEPTED))
        store.freeze_batch(
            MODEL,
            config,
            batch_id="first",
            campaign_id=CAMPAIGN,
            created_at=STARTED,
        )
        store.append(_record(2, "images/a.png", FeedbackOutcome.CORRECTED))

        available = store.authoritative_records(MODEL, campaign_id=CAMPAIGN)
        audit_projection = store.authoritative_records(
            MODEL,
            campaign_id=CAMPAIGN,
            include_assigned=True,
        )

        assert available == []
        assert [record.feedback_session_id for record in audit_projection] == [
            "session-002"
        ]
        assert audit_projection[0].outcome is FeedbackOutcome.CORRECTED
    finally:
        tempdir.cleanup()


def test_append_if_open_stops_accepting_feedback_after_target_is_ready() -> None:
    tempdir, store = _store()
    try:
        config = HumanLoopConfig(enabled=True, threshold=1, minimum_corrected=0)
        first_status, first_appended = store.append_if_open(
            _record(1, "images/a.png", FeedbackOutcome.ACCEPTED),
            config,
            campaign_id=CAMPAIGN,
        )
        second_status, second_appended = store.append_if_open(
            _record(2, "images/b.png", FeedbackOutcome.ACCEPTED),
            config,
            campaign_id=CAMPAIGN,
        )

        assert first_appended
        assert first_status.ready
        assert not second_appended
        assert second_status.ready
        assert second_status.eligible_records == 1
        assert len(store.records(MODEL)) == 1
    finally:
        tempdir.cleanup()


def test_append_if_open_never_exceeds_threshold_under_concurrency() -> None:
    tempdir, store = _store()
    try:
        config = HumanLoopConfig(enabled=True, threshold=3, minimum_corrected=0)
        records = [
            _record(index, f"images/{index:03d}.png", FeedbackOutcome.ACCEPTED)
            for index in range(1, 11)
        ]

        def submit(record: FeedbackRecord) -> bool:
            """
            Submit feedback while the campaign remains open.
            
            Returns:
                `true` if the record was appended, `false` if submission was rejected because the campaign is closed.
            """
            _status, appended = store.append_if_open(record, config, campaign_id=CAMPAIGN)
            return appended

        with ThreadPoolExecutor(max_workers=8) as executor:
            appended = list(executor.map(submit, records))

        status = store.status(MODEL, config, campaign_id=CAMPAIGN)
        assert sum(appended) == 3
        assert len(store.records(MODEL)) == 3
        assert status.eligible_records == 3
        assert status.threshold == 3
        assert status.ready
    finally:
        tempdir.cleanup()
