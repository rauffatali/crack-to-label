from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import time

from PIL import Image

from core.io.data_loader import load_images
from core.miirag.domain import FeedbackOutcome, FeedbackRecord, HumanLoopConfig
from core.miirag.feedback_dataset_multisource import (
    prepare_multisource_feedback_yolo_dataset,
)
from core.miirag.feedback_split import (
    FeedbackSplitManifest,
    build_feedback_split_manifest,
)
from core.miirag.store import FeedbackStore, FrozenFeedbackBatch
from core.trainer.planning import validate_training_draft
from core.trainer.readiness import SOURCE_DATASET, build_readiness_report, stable_image_id
from core.trainer.segmentation_snapshot_specification import (
    plan_segmentation_snapshot_specification,
)
from core.trainer.snapshot_materialization import ACTIVE_STATES, READY
from core.trainer.task_snapshot_materialization import (
    TaskAwareSnapshotMaterializationService,
)
from models.train.ultralytics import SEGMENTATION_ADAPTER_ID, SEGMENTATION_FAMILY_ID
from models.train.ultralytics.ultralytics_segmentation_training import (
    prepare_ultralytics_segmentation_dataset,
)


def _empty_annotation() -> dict:
    return {
        "boxes": [],
        "box_labels": [],
        "polygons": [],
        "polygon_labels": [],
    }


def _polygon_annotation(*, x1: int = 10, x2: int = 30) -> dict:
    return {
        "boxes": [],
        "box_labels": [],
        "polygons": [[[x1, 5], [x2, 5], [x2, 20], [x1, 20]]],
        "polygon_labels": ["crack"],
    }


def _wait_terminal(
    service: TaskAwareSnapshotMaterializationService,
    snapshot_id: str,
    *,
    timeout: float = 15.0,
) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        record = service.registry.get_internal(snapshot_id)
        if record and record["state"] not in ACTIVE_STATES:
            return record
        time.sleep(0.02)
    raise AssertionError("segmentation snapshot worker did not reach a terminal state")


def test_rejected_and_no_crack_feedback_reach_ultralytics_training_dataset(tmp_path) -> None:
    dataset = tmp_path / "dataset"
    (dataset / "images").mkdir(parents=True)
    for name in ("rejected", "no-crack", "corrected", "accepted"):
        Image.new("RGB", (100, 50), "black").save(dataset / "images" / f"{name}.png")

    store = FeedbackStore(dataset / "output" / "miirag" / "feedback")
    now = datetime(2026, 9, 25, 12, 0, tzinfo=timezone.utc)
    records = [
        FeedbackRecord(
            feedback_session_id="rejected-1",
            proposal_id="false-positive",
            image_id="images/rejected.png",
            model_version="v0",
            outcome=FeedbackOutcome.REJECTED,
            initial_proposal=_polygon_annotation(),
            final_annotation=None,
            started_at=now,
            completed_at=now + timedelta(seconds=1),
        ),
        FeedbackRecord(
            feedback_session_id="no-crack-1",
            proposal_id="true-negative",
            image_id="images/no-crack.png",
            model_version="v0",
            outcome=FeedbackOutcome.ACCEPTED,
            initial_proposal=_empty_annotation(),
            final_annotation=_empty_annotation(),
            started_at=now,
            completed_at=now + timedelta(seconds=1),
        ),
        FeedbackRecord(
            feedback_session_id="corrected-1",
            proposal_id="corrected",
            image_id="images/corrected.png",
            model_version="v0",
            outcome=FeedbackOutcome.CORRECTED,
            initial_proposal=_polygon_annotation(x1=10, x2=20),
            final_annotation=_polygon_annotation(x1=10, x2=30),
            started_at=now,
            completed_at=now + timedelta(seconds=1),
        ),
        FeedbackRecord(
            feedback_session_id="accepted-1",
            proposal_id="accepted",
            image_id="images/accepted.png",
            model_version="v0",
            outcome=FeedbackOutcome.ACCEPTED,
            initial_proposal=_polygon_annotation(x1=35, x2=55),
            final_annotation=_polygon_annotation(x1=35, x2=55),
            started_at=now,
            completed_at=now + timedelta(seconds=1),
        ),
    ]
    for record in records:
        store.append(record)

    no_crack = next(record for record in records if record.feedback_session_id == "no-crack-1")
    assert no_crack.is_training_eligible(HumanLoopConfig())

    batch = FrozenFeedbackBatch(
        batch_id="batch-1",
        model_version="v0",
        created_at=now,
        feedback_session_ids=tuple(record.feedback_session_id for record in records),
        threshold=4,
        corrected_records=1,
    )
    generated = build_feedback_split_manifest(batch, created_at=now)
    split = FeedbackSplitManifest(
        batch_id=generated.batch_id,
        model_version=generated.model_version,
        created_at=generated.created_at,
        source_digest=generated.source_digest,
        source_count=generated.source_count,
        config=generated.config,
        train_session_ids=("rejected-1", "corrected-1"),
        validation_session_ids=("no-crack-1", "accepted-1"),
    )
    split.verify_batch(batch)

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
    assert len(contract["confirmed_empty"]) == 2
    assert report["trainer_frozen_split"]["confirmed_empty_count"] == 2

    images = list(load_images(str(output)))
    readiness = build_readiness_report(
        output,
        images,
        ["crack"],
        annotation_source=SOURCE_DATASET,
        page_size=20,
    )
    assert readiness.candidate_images == 4
    assert readiness.eligible_images == 4
    negatives = [item for item in readiness.items if item.confirmed_empty]
    assert len(negatives) == 2
    assert all(item.annotation_count == 0 for item in negatives)
    assert all(item.selectable for item in negatives)

    selected = [stable_image_id(image_id) for image_id in images]
    parameters = {"pretrained": False, "epochs": 2}
    draft = validate_training_draft(
        dataset_root=output,
        images=images,
        class_labels=["crack"],
        family_id=SEGMENTATION_FAMILY_ID,
        annotation_source=SOURCE_DATASET,
        selected_candidate_ids=selected,
        parameters=parameters,
    )
    snapshots = tmp_path / "snapshots"
    weights = tmp_path / "weights"
    weights.mkdir()
    plan = plan_segmentation_snapshot_specification(
        dataset_root=output,
        images=images,
        class_labels=["crack"],
        family_id=SEGMENTATION_FAMILY_ID,
        adapter_id=SEGMENTATION_ADAPTER_ID,
        annotation_source=SOURCE_DATASET,
        selected_candidate_ids=selected,
        parameters=parameters,
        split_policy="generated_deterministic",
        base_checkpoint_registry_id=None,
        weights_root=weights,
        snapshot_root=snapshots,
        expected_draft_digest=draft["draft_digest"],
        membership_page_size=100,
    )
    assert plan["specification"]["split_policy"]["policy"] == "respect_frozen_manifest"

    request = {
        "family_id": SEGMENTATION_FAMILY_ID,
        "adapter_id": SEGMENTATION_ADAPTER_ID,
        "annotation_source": SOURCE_DATASET,
        "selected_candidate_ids": selected,
        "parameters": parameters,
        "split_policy": "generated_deterministic",
        "base_checkpoint_registry_id": None,
        "draft_digest": draft["draft_digest"],
        "membership_page": 1,
        "membership_page_size": 100,
    }

    def revalidate():
        return plan_segmentation_snapshot_specification(
            dataset_root=output,
            images=images,
            class_labels=["crack"],
            family_id=SEGMENTATION_FAMILY_ID,
            adapter_id=SEGMENTATION_ADAPTER_ID,
            annotation_source=SOURCE_DATASET,
            selected_candidate_ids=selected,
            parameters=parameters,
            split_policy="generated_deterministic",
            base_checkpoint_registry_id=None,
            weights_root=weights,
            snapshot_root=snapshots,
            expected_draft_digest=draft["draft_digest"],
            expected_specification_digest=plan["specification"]["integrity"]["specification_digest"],
            membership_page_size=100,
        )

    service = TaskAwareSnapshotMaterializationService(snapshots)
    try:
        submitted = service.submit(
            finalized_specification=plan["specification"],
            planning_request=request,
            context_provider=lambda: {
                "dataset_root": output,
                "images": images,
                "class_labels": ["crack"],
            },
            revalidate=revalidate,
        )
        snapshot = _wait_terminal(service, submitted["snapshot_id"])
        assert snapshot["state"] == READY, snapshot.get("failure_message")
        snapshot_dir = snapshots / submitted["snapshot_id"]
        split_doc = json.loads((snapshot_dir / "split_manifest.json").read_text(encoding="utf-8"))
        assert {row["membership_source"] for row in split_doc["membership"]} == {"frozen_manifest"}

        execution_workspace = tmp_path / "execution"
        derived = prepare_ultralytics_segmentation_dataset(
            snapshot_dir=snapshot_dir,
            workspace_dir=execution_workspace,
            expected_snapshot_digest=snapshot["content_digest"],
        )
        assert derived["image_count"] == 4
        assert derived["confirmed_empty_count"] == 2
        labels = sorted((execution_workspace / "ultralytics_dataset" / "labels").glob("*/*.txt"))
        assert len(labels) == 4
        assert len([path for path in labels if not path.read_text(encoding="utf-8").strip()]) == 2
    finally:
        service.close()
