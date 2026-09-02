"""Tests for frozen-feedback YOLO segmentation materialization."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import tempfile
import unittest

from PIL import Image

from core.miirag.domain import FeedbackOutcome, FeedbackRecord, HumanLoopConfig
from core.miirag.feedback_dataset import prepare_feedback_yolo_dataset
from core.miirag.feedback_split import build_feedback_split_manifest
from core.miirag.store import FeedbackStore, FrozenFeedbackBatch


class FeedbackYoloDatasetTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory()
        self.root = Path(self.tempdir.name)
        (self.root / "images").mkdir(parents=True)
        self.miirag = self.root / "output" / "miirag"
        self.store = FeedbackStore(self.miirag / "feedback")
        self.now = datetime(2026, 8, 8, 17, 0, tzinfo=timezone.utc)

        self.session_ids: list[str] = []
        for index in range(5):
            image_id = f"images/{index + 1}.png"
            Image.new("RGB", (100, 50), "black").save(self.root / image_id)
            session_id = f"feedback-{index + 1}"
            self.session_ids.append(session_id)
            record = FeedbackRecord(
                feedback_session_id=session_id,
                proposal_id=f"proposal-{index + 1}",
                image_id=image_id,
                model_version="v0",
                outcome=(
                    FeedbackOutcome.REDRAWN
                    if index == 1
                    else FeedbackOutcome.ACCEPTED
                ),
                initial_proposal={
                    "boxes": [],
                    "box_labels": [],
                    "polygons": [[[10, 5], [30, 5], [30, 20], [10, 20]]],
                    "polygon_labels": ["crack"],
                },
                final_annotation={
                    "boxes": [],
                    "box_labels": [],
                    "polygons": [[[10, 5], [30, 5], [30, 20], [10, 20]]],
                    "polygon_labels": ["crack"],
                },
                started_at=self.now + timedelta(seconds=index),
                completed_at=self.now + timedelta(seconds=index + 1),
            )
            self.store.append(record)

        self.batch = FrozenFeedbackBatch(
            batch_id="integration-001",
            model_version="v0",
            created_at=self.now,
            feedback_session_ids=tuple(self.session_ids),
            threshold=5,
            corrected_records=1,
        )
        self.split = build_feedback_split_manifest(
            self.batch,
            created_at=self.now,
        )

    def tearDown(self) -> None:
        self.tempdir.cleanup()

    def test_materializes_four_train_one_validation(self) -> None:
        output = self.miirag / "feedback_datasets" / self.batch.batch_id
        report = prepare_feedback_yolo_dataset(
            self.root,
            self.store,
            self.batch,
            self.split,
            output,
        )

        self.assertEqual(report["source_count"], 5)
        self.assertEqual(report["roles"]["train"]["record_count"], 4)
        self.assertEqual(report["roles"]["validation"]["record_count"], 1)
        self.assertEqual(report["negative_record_count"], 0)
        self.assertEqual(
            len(list((output / "images" / "train").glob("*.png"))),
            4,
        )
        self.assertEqual(
            len(list((output / "images" / "val").glob("*.png"))),
            1,
        )
        self.assertEqual(
            len(list((output / "labels" / "train").glob("*.txt"))),
            4,
        )
        self.assertEqual(
            len(list((output / "labels" / "val").glob("*.txt"))),
            1,
        )
        label = next((output / "labels" / "train").glob("*.txt")).read_text(
            encoding="utf-8"
        )
        self.assertIn("0 0.10000000 0.10000000", label)
        yaml_text = (output / "data.yaml").read_text(encoding="utf-8")
        self.assertIn("train: images/train", yaml_text)
        self.assertIn("val: images/val", yaml_text)
        persisted = json.loads(
            (output / "preparation_report.json").read_text(encoding="utf-8")
        )
        self.assertEqual(persisted["feedback_split_digest"], self.split.source_digest)

    def test_rejected_empty_preproposal_state_becomes_true_negative(self) -> None:
        negative_store = FeedbackStore(self.miirag / "negative_feedback")
        Image.new("RGB", (100, 50), "black").save(self.root / "images" / "negative.png")
        Image.new("RGB", (100, 50), "black").save(self.root / "images" / "positive.png")
        empty = {"boxes": [], "box_labels": [], "polygons": [], "polygon_labels": []}
        predicted_false_positive = {
            "boxes": [],
            "box_labels": [],
            "polygons": [[[40, 10], [60, 10], [60, 20], [40, 20]]],
            "polygon_labels": ["crack"],
        }
        negative_store.append(FeedbackRecord(
            feedback_session_id="rejected-empty",
            proposal_id="proposal-rejected-empty",
            image_id="images/negative.png",
            model_version="v-negative",
            outcome=FeedbackOutcome.REJECTED,
            initial_proposal=predicted_false_positive,
            final_annotation=None,
            started_at=self.now,
            completed_at=self.now + timedelta(seconds=1),
            metadata={"before_annotation": empty},
        ))
        negative_store.append(FeedbackRecord(
            feedback_session_id="accepted-positive",
            proposal_id="proposal-positive",
            image_id="images/positive.png",
            model_version="v-negative",
            outcome=FeedbackOutcome.ACCEPTED,
            initial_proposal=predicted_false_positive,
            final_annotation=predicted_false_positive,
            started_at=self.now,
            completed_at=self.now + timedelta(seconds=1),
        ))
        batch = FrozenFeedbackBatch(
            batch_id="negative-batch",
            model_version="v-negative",
            created_at=self.now,
            feedback_session_ids=("rejected-empty", "accepted-positive"),
            threshold=2,
            corrected_records=0,
        )
        split = build_feedback_split_manifest(batch, created_at=self.now)
        output = self.miirag / "negative_output"

        report = prepare_feedback_yolo_dataset(
            self.root,
            negative_store,
            batch,
            split,
            output,
        )

        rejected_row = next(
            row for row in report["records"]
            if row["feedback_session_id"] == "rejected-empty"
        )
        label_role = "train" if rejected_row["role"] == "train" else "val"
        label_path = output / "labels" / label_role / "negative.txt"
        self.assertTrue(label_path.is_file())
        self.assertEqual(label_path.read_text(encoding="utf-8"), "")
        self.assertTrue(rejected_row["negative_target"])
        self.assertEqual(report["negative_record_count"], 1)
        self.assertEqual(report["outcomes"]["rejected"], 1)

    def test_rejected_proposal_restores_preexisting_human_polygon(self) -> None:
        rejected_store = FeedbackStore(self.miirag / "rejected_with_context")
        Image.new("RGB", (100, 50), "black").save(self.root / "images" / "context.png")
        Image.new("RGB", (100, 50), "black").save(self.root / "images" / "companion.png")
        before = {
            "boxes": [],
            "box_labels": [],
            "polygons": [[[10, 5], [30, 5], [30, 20], [10, 20]]],
            "polygon_labels": ["crack"],
        }
        model_proposal = {
            "boxes": [],
            "box_labels": [],
            "polygons": [
                [[10, 5], [30, 5], [30, 20], [10, 20]],
                [[60, 5], [80, 5], [80, 20], [60, 20]],
            ],
            "polygon_labels": ["crack", "crack"],
        }
        rejected_store.append(FeedbackRecord(
            feedback_session_id="rejected-context",
            proposal_id="proposal-rejected-context",
            image_id="images/context.png",
            model_version="v-context",
            outcome=FeedbackOutcome.REJECTED,
            initial_proposal=model_proposal,
            final_annotation=None,
            started_at=self.now,
            completed_at=self.now + timedelta(seconds=1),
            metadata={"before_annotation": before},
        ))
        rejected_store.append(FeedbackRecord(
            feedback_session_id="accepted-companion",
            proposal_id="proposal-companion",
            image_id="images/companion.png",
            model_version="v-context",
            outcome=FeedbackOutcome.ACCEPTED,
            initial_proposal=before,
            final_annotation=before,
            started_at=self.now,
            completed_at=self.now + timedelta(seconds=1),
        ))
        batch = FrozenFeedbackBatch(
            batch_id="context-batch",
            model_version="v-context",
            created_at=self.now,
            feedback_session_ids=("rejected-context", "accepted-companion"),
            threshold=2,
            corrected_records=0,
        )
        split = build_feedback_split_manifest(batch, created_at=self.now)
        output = self.miirag / "context_output"

        report = prepare_feedback_yolo_dataset(
            self.root,
            rejected_store,
            batch,
            split,
            output,
        )

        row = next(
            item for item in report["records"]
            if item["feedback_session_id"] == "rejected-context"
        )
        label_role = "train" if row["role"] == "train" else "val"
        label = (output / "labels" / label_role / "context.txt").read_text(encoding="utf-8")
        self.assertEqual(row["polygon_count"], 1)
        self.assertFalse(row["negative_target"])
        self.assertIn("0 0.10000000 0.10000000", label)
        self.assertNotIn("0.60000000", label)

    def test_rejected_feedback_without_preproposal_state_fails_closed(self) -> None:
        rejected_store = FeedbackStore(self.miirag / "rejected_missing_context")
        rejected_store.append(FeedbackRecord(
            feedback_session_id="rejected-missing",
            proposal_id="proposal-rejected-missing",
            image_id="images/1.png",
            model_version="v-missing",
            outcome=FeedbackOutcome.REJECTED,
            initial_proposal={
                "boxes": [], "box_labels": [],
                "polygons": [[[10, 5], [30, 5], [30, 20], [10, 20]]],
                "polygon_labels": ["crack"],
            },
            final_annotation=None,
            started_at=self.now,
            completed_at=self.now + timedelta(seconds=1),
        ))
        rejected_store.append(FeedbackRecord(
            feedback_session_id="accepted-missing-companion",
            proposal_id="proposal-accepted-missing-companion",
            image_id="images/2.png",
            model_version="v-missing",
            outcome=FeedbackOutcome.ACCEPTED,
            initial_proposal={
                "boxes": [], "box_labels": [],
                "polygons": [[[10, 5], [30, 5], [30, 20], [10, 20]]],
                "polygon_labels": ["crack"],
            },
            final_annotation={
                "boxes": [], "box_labels": [],
                "polygons": [[[10, 5], [30, 5], [30, 20], [10, 20]]],
                "polygon_labels": ["crack"],
            },
            started_at=self.now,
            completed_at=self.now + timedelta(seconds=1),
        ))
        batch = FrozenFeedbackBatch(
            batch_id="missing-context-batch",
            model_version="v-missing",
            created_at=self.now,
            feedback_session_ids=("rejected-missing", "accepted-missing-companion"),
            threshold=2,
            corrected_records=0,
        )
        split = build_feedback_split_manifest(batch, created_at=self.now)
        with self.assertRaisesRegex(ValueError, "pre-proposal annotation state"):
            prepare_feedback_yolo_dataset(
                self.root,
                rejected_store,
                batch,
                split,
                self.miirag / "missing-context-output",
            )

    def test_default_policy_counts_rejected_feedback(self) -> None:
        config = HumanLoopConfig(enabled=True, threshold=4, minimum_corrected=0)
        self.assertTrue(config.is_outcome_eligible(FeedbackOutcome.REJECTED))
        self.assertEqual(
            {item.value for item in config.eligible_outcomes},
            {"accepted", "corrected", "redrawn", "rejected"},
        )

    def test_zero_area_final_polygon_is_rejected(self) -> None:
        bad_store = FeedbackStore(self.miirag / "bad_feedback")
        bad = FeedbackRecord(
            feedback_session_id="bad-1",
            proposal_id="proposal-bad",
            image_id="images/1.png",
            model_version="bad-v0",
            outcome=FeedbackOutcome.CORRECTED,
            initial_proposal={
                "boxes": [],
                "box_labels": [],
                "polygons": [[[10, 5], [30, 5], [30, 20]]],
                "polygon_labels": ["crack"],
            },
            final_annotation={
                "boxes": [],
                "box_labels": [],
                "polygons": [[[10, 5], [20, 5], [30, 5]]],
                "polygon_labels": ["crack"],
            },
            started_at=self.now,
            completed_at=self.now + timedelta(seconds=1),
        )
        bad_store.append(bad)
        batch = FrozenFeedbackBatch(
            batch_id="bad-batch",
            model_version="bad-v0",
            created_at=self.now,
            feedback_session_ids=("bad-1", "bad-2"),
            threshold=2,
            corrected_records=1,
        )
        second = FeedbackRecord(
            feedback_session_id="bad-2",
            proposal_id="proposal-bad-2",
            image_id="images/2.png",
            model_version="bad-v0",
            outcome=FeedbackOutcome.ACCEPTED,
            initial_proposal={
                "boxes": [],
                "box_labels": [],
                "polygons": [[[10, 5], [30, 5], [30, 20]]],
                "polygon_labels": ["crack"],
            },
            final_annotation={
                "boxes": [],
                "box_labels": [],
                "polygons": [[[10, 5], [30, 5], [30, 20]]],
                "polygon_labels": ["crack"],
            },
            started_at=self.now,
            completed_at=self.now + timedelta(seconds=1),
        )
        bad_store.append(second)
        split = build_feedback_split_manifest(batch, created_at=self.now)

        with self.assertRaisesRegex(ValueError, "zero area"):
            prepare_feedback_yolo_dataset(
                self.root,
                bad_store,
                batch,
                split,
                self.miirag / "bad_output",
            )


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
