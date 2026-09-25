from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path

from PIL import Image

from core.io.data_loader import load_images
from core.miirag.domain import FeedbackOutcome, FeedbackRecord
from core.miirag.feedback_dataset_multisource import (
    prepare_multisource_feedback_yolo_dataset,
)
from core.miirag.feedback_split import build_feedback_split_manifest
from core.miirag.store import FeedbackStore, FrozenFeedbackBatch
from core.trainer.readiness import SOURCE_DATASET, build_readiness_report


def test_rejected_feedback_survives_materialization_and_trainer_readiness(tmp_path) -> None:
    dataset = tmp_path / "dataset"
    (dataset / "images").mkdir(parents=True)
    Image.new("RGB", (100, 50), "black").save(dataset / "images" / "negative.png")
    Image.new("RGB", (100, 50), "black").save(dataset / "images" / "positive.png")

    store = FeedbackStore(dataset / "output" / "miirag" / "feedback")
    now = datetime(2026, 9, 25, 12, 0, tzinfo=timezone.utc)
    store.append(
        FeedbackRecord(
            feedback_session_id="negative-1",
            proposal_id="false-positive",
            image_id="images/negative.png",
            model_version="v0",
            outcome=FeedbackOutcome.REJECTED,
            initial_proposal={
                "boxes": [],
                "polygons": [[[10, 5], [30, 5], [30, 20], [10, 20]]],
                "polygon_labels": ["crack"],
            },
            final_annotation=None,
            started_at=now,
            completed_at=now + timedelta(seconds=1),
        )
    )
    store.append(
        FeedbackRecord(
            feedback_session_id="positive-1",
            proposal_id="corrected",
            image_id="images/positive.png",
            model_version="v0",
            outcome=FeedbackOutcome.CORRECTED,
            initial_proposal={
                "boxes": [],
                "polygons": [[[10, 5], [20, 5], [20, 15], [10, 15]]],
                "polygon_labels": ["crack"],
            },
            final_annotation={
                "boxes": [],
                "polygons": [[[10, 5], [30, 5], [30, 20], [10, 20]]],
                "polygon_labels": ["crack"],
            },
            started_at=now,
            completed_at=now + timedelta(seconds=1),
        )
    )

    batch = FrozenFeedbackBatch(
        batch_id="batch-1",
        model_version="v0",
        created_at=now,
        feedback_session_ids=("negative-1", "positive-1"),
        threshold=2,
        corrected_records=1,
    )
    split = build_feedback_split_manifest(batch, created_at=now)
    output = dataset / "output" / "miirag" / "feedback_datasets" / "batch-1"

    report = prepare_multisource_feedback_yolo_dataset(
        dataset,
        store,
        batch,
        split,
        output,
        class_names=("crack",),
    )

    contract_path = output / ".crack_to_label_training" / "frozen_split.json"
    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    assert contract["human_loop"]["batch_id"] == "batch-1"
    assert len(contract["confirmed_empty"]) == 1
    assert report["trainer_frozen_split"]["confirmed_empty_count"] == 1

    images = list(load_images(str(output)))
    readiness = build_readiness_report(
        output,
        images,
        ["crack"],
        annotation_source=SOURCE_DATASET,
        page_size=20,
    )

    assert readiness.candidate_images == 2
    assert readiness.eligible_images == 2
    negatives = [item for item in readiness.items if item.confirmed_empty]
    assert len(negatives) == 1
    assert negatives[0].annotation_count == 0
    assert negatives[0].selectable is True
    assert "confirmed_empty" in negatives[0].representations
