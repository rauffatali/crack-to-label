"""Tests for frozen-feedback YOLO segmentation materialization."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import tempfile
import unittest

from PIL import Image

from core.miirag.domain import FeedbackOutcome, FeedbackRecord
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

    def test_correct_no_detection_materializes_as_empty_yolo_negative_label(self) -> None:
        store = FeedbackStore(self.miirag / "negative_feedback")
        Image.new("RGB", (100, 50), "black").save(self.root / "images" / "negative.png")
        negative = FeedbackRecord(
            feedback_session_id="negative-1",
            proposal_id="empty-proposal",
            image_id="images/negative.png",
            model_version="negative-v0",
            outcome=FeedbackOutcome.ACCEPTED,
            initial_proposal={"boxes": [], "box_labels": [], "polygons": [], "polygon_labels": []},
            final_annotation={"boxes": [], "box_labels": [], "polygons": [], "polygon_labels": []},
            started_at=self.now,
            completed_at=self.now + timedelta(seconds=1),
        )
        positive = FeedbackRecord(
            feedback_session_id="positive-1",
            proposal_id="positive-proposal",
            image_id="images/1.png",
            model_version="negative-v0",
            outcome=FeedbackOutcome.CORRECTED,
            initial_proposal={"boxes": [], "polygons": [[[10, 5], [20, 5], [20, 15], [10, 15]]], "polygon_labels": ["crack"]},
            final_annotation={"boxes": [], "polygons": [[[10, 5], [30, 5], [30, 20], [10, 20]]], "polygon_labels": ["crack"]},
            started_at=self.now,
            completed_at=self.now + timedelta(seconds=1),
        )
        store.append(negative)
        store.append(positive)
        batch = FrozenFeedbackBatch(
            batch_id="negative-batch",
            model_version="negative-v0",
            created_at=self.now,
            feedback_session_ids=("negative-1", "positive-1"),
            threshold=2,
            corrected_records=1,
        )
        split = build_feedback_split_manifest(batch, created_at=self.now)
        output = self.miirag / "negative_output"

        report = prepare_feedback_yolo_dataset(self.root, store, batch, split, output)

        self.assertEqual(
            report["roles"]["train"]["negative_example_count"]
            + report["roles"]["validation"]["negative_example_count"],
            1,
        )
        negative_row = next(item for item in report["records"] if item["feedback_session_id"] == "negative-1")
        self.assertTrue(negative_row["negative_example"])
        role_dir = "train" if negative_row["role"] == "train" else "val"
        label_path = output / "labels" / role_dir / f"{Path(negative_row['materialized_image']).stem}.txt"
        self.assertTrue(label_path.is_file())
        self.assertEqual(label_path.read_text(encoding="utf-8"), "")

    def test_rejected_proposal_materializes_as_empty_yolo_negative_label(self) -> None:
        store = FeedbackStore(self.miirag / "rejected_feedback")
        Image.new("RGB", (100, 50), "black").save(self.root / "images" / "rejected.png")
        rejected = FeedbackRecord(
            feedback_session_id="rejected-1",
            proposal_id="false-positive-proposal",
            image_id="images/rejected.png",
            model_version="rejected-v0",
            outcome=FeedbackOutcome.REJECTED,
            initial_proposal={
                "boxes": [],
                "box_labels": [],
                "polygons": [[[10, 5], [30, 5], [30, 20], [10, 20]]],
                "polygon_labels": ["crack"],
            },
            final_annotation=None,
            started_at=self.now,
            completed_at=self.now + timedelta(seconds=1),
        )
        store.append(rejected)
        accepted = FeedbackRecord(
            feedback_session_id="accepted-with-rejected-1",
            proposal_id="accepted-proposal",
            image_id="images/1.png",
            model_version="rejected-v0",
            outcome=FeedbackOutcome.ACCEPTED,
            initial_proposal={"boxes": [], "polygons": []},
            final_annotation={"boxes": [], "polygons": []},
            started_at=self.now,
            completed_at=self.now + timedelta(seconds=1),
        )
        store.append(accepted)
        batch = FrozenFeedbackBatch(
            batch_id="rejected-batch",
            model_version="rejected-v0",
            created_at=self.now,
            feedback_session_ids=("rejected-1", "accepted-with-rejected-1"),
            threshold=2,
            corrected_records=0,
        )
        split = build_feedback_split_manifest(batch, created_at=self.now)
        output = self.miirag / "rejected_output"

        report = prepare_feedback_yolo_dataset(self.root, store, batch, split, output)

        self.assertEqual(report["outcomes"], {"accepted": 1, "rejected": 1})
        row = next(item for item in report["records"] if item["outcome"] == "rejected")
        self.assertTrue(row["negative_example"])
        self.assertEqual(row["polygon_count"], 0)
        role_dir = "train" if row["role"] == "train" else "val"
        label_path = output / "labels" / role_dir / f"{Path(row['materialized_image']).stem}.txt"
        self.assertEqual(label_path.read_text(encoding="utf-8"), "")

    def test_rejected_proposal_preserves_preexisting_human_polygon(self) -> None:
        store = FeedbackStore(self.miirag / "rejected_with_existing_feedback")
        Image.new("RGB", (100, 50), "black").save(self.root / "images" / "retained.png")
        retained = {
            "boxes": [],
            "box_labels": [],
            "polygons": [[[60, 5], [80, 5], [80, 20], [60, 20]]],
            "polygon_labels": ["crack"],
        }
        rejected = FeedbackRecord(
            feedback_session_id="rejected-retained",
            proposal_id="false-positive-with-existing",
            image_id="images/retained.png",
            model_version="rejected-retained-v0",
            outcome=FeedbackOutcome.REJECTED,
            initial_proposal={"boxes": [], "polygons": [[[10, 5], [30, 5], [30, 20], [10, 20]]]},
            final_annotation=retained,
            started_at=self.now,
            completed_at=self.now + timedelta(seconds=1),
        )
        store.append(rejected)
        accepted = FeedbackRecord(
            feedback_session_id="accepted-companion",
            proposal_id="accepted-companion-proposal",
            image_id="images/1.png",
            model_version="rejected-retained-v0",
            outcome=FeedbackOutcome.ACCEPTED,
            initial_proposal={"boxes": [], "polygons": []},
            final_annotation={"boxes": [], "polygons": []},
            started_at=self.now,
            completed_at=self.now + timedelta(seconds=1),
        )
        store.append(accepted)
        batch = FrozenFeedbackBatch(
            batch_id="rejected-retained-batch",
            model_version="rejected-retained-v0",
            created_at=self.now,
            feedback_session_ids=("rejected-retained", "accepted-companion"),
            threshold=2,
            corrected_records=0,
        )
        split = build_feedback_split_manifest(batch, created_at=self.now)
        output = self.miirag / "rejected_retained_output"

        report = prepare_feedback_yolo_dataset(self.root, store, batch, split, output)

        row = next(item for item in report["records"] if item["outcome"] == "rejected")
        self.assertFalse(row["negative_example"])
        self.assertEqual(row["polygon_count"], 1)
        role_dir = "train" if row["role"] == "train" else "val"
        label_path = output / "labels" / role_dir / f"{Path(row['materialized_image']).stem}.txt"
        label = label_path.read_text(encoding="utf-8")
        self.assertIn("0 0.60000000 0.10000000", label)
        self.assertNotIn("0 0.10000000 0.10000000", label)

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
