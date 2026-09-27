from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
import tempfile

from PIL import Image
import pytest

from core.miirag.domain import FeedbackOutcome, FeedbackRecord
from core.miirag.feedback_dataset import prepare_feedback_yolo_dataset
from core.miirag.feedback_split import build_feedback_split_manifest
from core.miirag.store import FeedbackStore, FrozenFeedbackBatch


NOW = datetime(2026, 9, 9, 8, 0, tzinfo=timezone.utc)
POLYGON = [[10, 5], [30, 5], [30, 20], [10, 20]]


def _record(*, session_id: str, image_id: str, final_label: str, proposal_label: str, box_label: str = "") -> FeedbackRecord:
    return FeedbackRecord(
        feedback_session_id=session_id,
        proposal_id=f"proposal-{session_id}",
        image_id=image_id,
        model_version="v0",
        outcome=FeedbackOutcome.CORRECTED,
        initial_proposal={
            "boxes": [[10, 5, 30, 20]],
            "box_labels": [proposal_label],
            "polygons": [POLYGON],
            "polygon_labels": [proposal_label],
        },
        final_annotation={
            "boxes": [[10, 5, 30, 20]],
            "box_labels": [box_label],
            "polygons": [POLYGON],
            "polygon_labels": [final_label],
        },
        started_at=NOW,
        completed_at=NOW + timedelta(seconds=1),
    )


def _materialize(records: list[FeedbackRecord], class_names: list[str]):
    tempdir = tempfile.TemporaryDirectory()
    root = Path(tempdir.name)
    (root / "images").mkdir()
    store = FeedbackStore(root / "output" / "miirag" / "feedback")
    for record in records:
        Image.new("RGB", (100, 50), "black").save(root / record.image_id)
        store.append(record)
    batch = FrozenFeedbackBatch(
        batch_id="blank-label-regression",
        model_version="v0",
        created_at=NOW,
        feedback_session_ids=tuple(record.feedback_session_id for record in records),
        threshold=len(records),
        corrected_records=len(records),
    )
    split = build_feedback_split_manifest(batch, created_at=NOW)
    output = root / "output" / "materialized"
    return tempdir, output, lambda: prepare_feedback_yolo_dataset(
        root, store, batch, split, output, class_names=class_names
    )


def test_blank_polygon_label_recovers_from_same_index_proposal_class() -> None:
    record = _record(
        session_id="recover-proposal",
        image_id="images/a.png",
        final_label="",
        proposal_label="crack.fatigue",
    )
    tempdir, output, run = _materialize([record], ["crack.fatigue", "pothole"])
    try:
        run()
        label_text = next((output / "labels").rglob("*.txt")).read_text(encoding="utf-8")
        assert label_text.startswith("0 ")
    finally:
        tempdir.cleanup()


def test_blank_polygon_label_recovers_from_companion_box_class() -> None:
    record = _record(
        session_id="recover-box",
        image_id="images/b.png",
        final_label="",
        proposal_label="",
        box_label="pothole",
    )
    tempdir, output, run = _materialize([record], ["crack.fatigue", "pothole"])
    try:
        run()
        label_text = next((output / "labels").rglob("*.txt")).read_text(encoding="utf-8")
        assert label_text.startswith("1 ")
    finally:
        tempdir.cleanup()


def test_ambiguous_multiclass_blank_label_is_not_guessed() -> None:
    record = FeedbackRecord(
        feedback_session_id="ambiguous",
        proposal_id="proposal-ambiguous",
        image_id="images/c.png",
        model_version="v0",
        outcome=FeedbackOutcome.CORRECTED,
        initial_proposal={
            "boxes": [[0, 0, 10, 10], [40, 0, 50, 10]],
            "box_labels": ["crack.fatigue", "pothole"],
            "polygons": [],
            "polygon_labels": [],
        },
        final_annotation={
            "boxes": [[0, 0, 10, 10], [40, 0, 50, 10]],
            "box_labels": ["crack.fatigue", "pothole"],
            "polygons": [POLYGON],
            "polygon_labels": [""],
        },
        started_at=NOW,
        completed_at=NOW + timedelta(seconds=1),
    )
    tempdir, _output, run = _materialize([record], ["crack.fatigue", "pothole"])
    try:
        with pytest.raises(ValueError, match="cannot be materialized.*polygon label ''"):
            run()
    finally:
        tempdir.cleanup()
