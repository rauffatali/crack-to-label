from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import tempfile
import unittest

from PIL import Image

from core.miirag.adapters import (
    CORRECTION_DELTA,
    REGION_HARD_NEGATIVE,
    SUPERVISED_SEGMENTATION_TARGET,
    WHOLE_IMAGE_HARD_NEGATIVE,
)
from core.miirag.dataset_roles import canonical_dataset_id
from core.miirag.domain import FeedbackOutcome, FeedbackRecord
from core.miirag.feedback_dataset_multisource import (
    FeedbackLabelResolutionRequired,
    feedback_label_resolution_path,
    prepare_multisource_feedback_yolo_dataset,
)
from core.miirag.feedback_split import build_feedback_split_manifest
from core.miirag.store import FeedbackStore, FrozenFeedbackBatch


class MultiSourceFeedbackDatasetTests(unittest.TestCase):
    def test_materializes_multiple_foreground_classes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dataset = root / "dataset"
            (dataset / "images").mkdir(parents=True)
            Image.new("RGB", (80, 60), "black").save(dataset / "images" / "multi.png")
            Image.new("RGB", (80, 60), "black").save(dataset / "images" / "negative.png")

            now = datetime(2026, 9, 8, 12, 0, tzinfo=timezone.utc)
            store = FeedbackStore(root / "experiment" / "feedback")
            record = FeedbackRecord(
                feedback_session_id="session-multi",
                proposal_id="proposal-multi",
                image_id="images/multi.png",
                model_version="v0",
                campaign_id="campaign-v0",
                dataset_id=canonical_dataset_id(dataset),
                outcome=FeedbackOutcome.CORRECTED,
                initial_proposal={"boxes": [], "box_labels": [], "polygons": [], "polygon_labels": []},
                final_annotation={
                    "boxes": [],
                    "box_labels": [],
                    "polygons": [
                        [[5, 5], [20, 5], [20, 20], [5, 20]],
                        [[30, 10], [45, 10], [45, 25], [30, 25]],
                    ],
                    "polygon_labels": ["linear", "alligator"],
                },
                started_at=now,
                completed_at=now + timedelta(seconds=1),
                metadata={"source_dataset_path": str(dataset)},
            )
            store.append(record)
            negative = FeedbackRecord(
                feedback_session_id="session-negative",
                proposal_id="proposal-negative",
                image_id="images/negative.png",
                model_version="v0",
                campaign_id="campaign-v0",
                dataset_id=canonical_dataset_id(dataset),
                outcome=FeedbackOutcome.REJECTED,
                initial_proposal={"boxes": [], "box_labels": [], "polygons": [], "polygon_labels": []},
                final_annotation={"boxes": [], "box_labels": [], "polygons": [], "polygon_labels": []},
                started_at=now + timedelta(seconds=2),
                completed_at=now + timedelta(seconds=3),
                metadata={"source_dataset_path": str(dataset)},
            )
            store.append(negative)
            batch = FrozenFeedbackBatch(
                batch_id="multi-class-batch",
                model_version="v0",
                campaign_id="campaign-v0",
                created_at=now,
                feedback_session_ids=(record.feedback_session_id, negative.feedback_session_id),
                threshold=2,
                corrected_records=1,
            )
            split = build_feedback_split_manifest(batch, created_at=now)
            output = root / "prepared"

            report = prepare_multisource_feedback_yolo_dataset(
                dataset,
                store,
                batch,
                split,
                output,
                class_names=("linear", "alligator"),
            )

            self.assertEqual(report["class_names"], ["linear", "alligator"])
            self.assertIn(CORRECTION_DELTA, report["feedback_signal_counts"])
            self.assertIn(SUPERVISED_SEGMENTATION_TARGET, report["feedback_signal_counts"])
            self.assertIn(WHOLE_IMAGE_HARD_NEGATIVE, report["feedback_signal_counts"])
            data_yaml = (output / "data.yaml").read_text(encoding="utf-8")
            self.assertIn("  0: linear", data_yaml)
            self.assertIn("  1: alligator", data_yaml)
            multi_row = next(row for row in report["records"] if row["image_id"] == "images/multi.png")
            role = multi_row["role"]
            role_dir = "train" if role == "train" else "val"
            labels = (output / "labels" / role_dir / "multi.txt").read_text(encoding="utf-8").splitlines()
            self.assertEqual([line.split()[0] for line in labels], ["0", "1"])


    def test_recovers_blank_polygon_label_from_unambiguous_frozen_evidence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dataset = root / "dataset"
            (dataset / "images").mkdir(parents=True)
            Image.new("RGB", (80, 60), "black").save(dataset / "images" / "recover.png")
            Image.new("RGB", (80, 60), "black").save(dataset / "images" / "negative.png")

            now = datetime(2026, 9, 27, 12, 0, tzinfo=timezone.utc)
            store = FeedbackStore(root / "experiment" / "feedback")
            recover = FeedbackRecord(
                feedback_session_id="session-recover",
                proposal_id="proposal-recover",
                image_id="images/recover.png",
                model_version="v0",
                campaign_id="campaign-v0",
                dataset_id=canonical_dataset_id(dataset),
                outcome=FeedbackOutcome.ACCEPTED,
                initial_proposal={
                    "boxes": [],
                    "box_labels": [],
                    "polygons": [[[5, 5], [20, 5], [20, 20], [5, 20]]],
                    "polygon_labels": ["linear"],
                },
                final_annotation={
                    "boxes": [],
                    "box_labels": [],
                    "polygons": [[[5, 5], [20, 5], [20, 20], [5, 20]]],
                    "polygon_labels": [""],
                },
                started_at=now,
                completed_at=now + timedelta(seconds=1),
                metadata={"source_dataset_path": str(dataset)},
            )
            negative = FeedbackRecord(
                feedback_session_id="session-negative-recover",
                proposal_id="proposal-negative-recover",
                image_id="images/negative.png",
                model_version="v0",
                campaign_id="campaign-v0",
                dataset_id=canonical_dataset_id(dataset),
                outcome=FeedbackOutcome.REJECTED,
                initial_proposal={"boxes": [], "box_labels": [], "polygons": [], "polygon_labels": []},
                final_annotation={"boxes": [], "box_labels": [], "polygons": [], "polygon_labels": []},
                started_at=now + timedelta(seconds=2),
                completed_at=now + timedelta(seconds=3),
                metadata={"source_dataset_path": str(dataset)},
            )
            store.append(recover)
            store.append(negative)

            batch = FrozenFeedbackBatch(
                batch_id="recover-blank-label",
                model_version="v0",
                campaign_id="campaign-v0",
                created_at=now,
                feedback_session_ids=(recover.feedback_session_id, negative.feedback_session_id),
                threshold=2,
                corrected_records=0,
            )
            split = build_feedback_split_manifest(batch, created_at=now)
            output = root / "prepared"

            report = prepare_multisource_feedback_yolo_dataset(
                dataset,
                store,
                batch,
                split,
                output,
                class_names=("linear", "alligator"),
            )

            row = next(item for item in report["records"] if item["image_id"] == "images/recover.png")
            role_dir = "train" if row["role"] == "train" else "val"
            label_text = (output / "labels" / role_dir / "recover.txt").read_text(encoding="utf-8")
            self.assertTrue(label_text.startswith("0 "))


    def test_recovers_blank_polygon_label_from_before_annotation_evidence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dataset = root / "dataset"
            (dataset / "images").mkdir(parents=True)
            Image.new("RGB", (80, 60), "black").save(dataset / "images" / "recover-before.png")
            Image.new("RGB", (80, 60), "black").save(dataset / "images" / "negative-before.png")

            now = datetime(2026, 9, 27, 12, 30, tzinfo=timezone.utc)
            store = FeedbackStore(root / "experiment" / "feedback")
            geometry = [[[5, 5], [20, 5], [20, 20], [5, 20]]]
            recover = FeedbackRecord(
                feedback_session_id="session-recover-before",
                proposal_id="proposal-recover-before",
                image_id="images/recover-before.png",
                model_version="v0",
                campaign_id="campaign-v0",
                dataset_id=canonical_dataset_id(dataset),
                outcome=FeedbackOutcome.CORRECTED,
                initial_proposal={
                    "boxes": [],
                    "box_labels": [],
                    "polygons": geometry,
                    "polygon_labels": [""],
                },
                final_annotation={
                    "boxes": [],
                    "box_labels": [],
                    "polygons": geometry,
                    "polygon_labels": [""],
                },
                started_at=now,
                completed_at=now + timedelta(seconds=1),
                metadata={
                    "source_dataset_path": str(dataset),
                    "before_annotation": {
                        "boxes": [],
                        "box_labels": [],
                        "polygons": geometry,
                        "polygon_labels": ["crack.longitudinal"],
                    },
                },
            )
            negative = FeedbackRecord(
                feedback_session_id="session-negative-before",
                proposal_id="proposal-negative-before",
                image_id="images/negative-before.png",
                model_version="v0",
                campaign_id="campaign-v0",
                dataset_id=canonical_dataset_id(dataset),
                outcome=FeedbackOutcome.REJECTED,
                initial_proposal={"boxes": [], "box_labels": [], "polygons": [], "polygon_labels": []},
                final_annotation={"boxes": [], "box_labels": [], "polygons": [], "polygon_labels": []},
                started_at=now + timedelta(seconds=2),
                completed_at=now + timedelta(seconds=3),
                metadata={"source_dataset_path": str(dataset)},
            )
            store.append(recover)
            store.append(negative)

            batch = FrozenFeedbackBatch(
                batch_id="recover-before-label",
                model_version="v0",
                campaign_id="campaign-v0",
                created_at=now,
                feedback_session_ids=(recover.feedback_session_id, negative.feedback_session_id),
                threshold=2,
                corrected_records=1,
            )
            split = build_feedback_split_manifest(batch, created_at=now)
            output = root / "prepared"

            report = prepare_multisource_feedback_yolo_dataset(
                dataset,
                store,
                batch,
                split,
                output,
                class_names=("crack.longitudinal", "crack.transverse"),
            )

            row = next(item for item in report["records"] if item["image_id"] == "images/recover-before.png")
            role_dir = "train" if row["role"] == "train" else "val"
            label_text = (output / "labels" / role_dir / "recover-before.txt").read_text(encoding="utf-8")
            self.assertTrue(label_text.startswith("0 "))


    def test_recovers_blank_polygon_label_from_exact_source_yolo_geometry(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dataset = root / "dataset"
            (dataset / "images").mkdir(parents=True)
            (dataset / "labels").mkdir(parents=True)
            Image.new("RGB", (80, 60), "black").save(dataset / "images" / "recover-source.png")
            Image.new("RGB", (80, 60), "black").save(dataset / "images" / "negative-source.png")

            # class 1 = crack.transverse; polygon points are
            # (8,6), (24,6), (24,18), (8,18) in 80x60 pixel space.
            (dataset / "labels" / "recover-source.txt").write_text(
                "1 0.10 0.10 0.30 0.10 0.30 0.30 0.10 0.30\n",
                encoding="utf-8",
            )

            now = datetime(2026, 9, 27, 13, 0, tzinfo=timezone.utc)
            geometry = [[[8, 6], [24, 6], [24, 18], [8, 18]]]
            store = FeedbackStore(root / "experiment" / "feedback")
            recover = FeedbackRecord(
                feedback_session_id="session-recover-source",
                proposal_id="proposal-recover-source",
                image_id="images/recover-source.png",
                model_version="v0",
                campaign_id="campaign-v0",
                dataset_id=canonical_dataset_id(dataset),
                outcome=FeedbackOutcome.CORRECTED,
                initial_proposal={
                    "boxes": [],
                    "box_labels": [],
                    "polygons": geometry,
                    "polygon_labels": [""],
                },
                final_annotation={
                    "boxes": [],
                    "box_labels": [],
                    "polygons": geometry,
                    "polygon_labels": [""],
                },
                started_at=now,
                completed_at=now + timedelta(seconds=1),
                metadata={
                    "source_dataset_path": str(dataset),
                    "before_annotation": {
                        "boxes": [],
                        "box_labels": [],
                        "polygons": geometry,
                        "polygon_labels": [""],
                    },
                },
            )
            negative = FeedbackRecord(
                feedback_session_id="session-negative-source",
                proposal_id="proposal-negative-source",
                image_id="images/negative-source.png",
                model_version="v0",
                campaign_id="campaign-v0",
                dataset_id=canonical_dataset_id(dataset),
                outcome=FeedbackOutcome.REJECTED,
                initial_proposal={"boxes": [], "box_labels": [], "polygons": [], "polygon_labels": []},
                final_annotation={"boxes": [], "box_labels": [], "polygons": [], "polygon_labels": []},
                started_at=now + timedelta(seconds=2),
                completed_at=now + timedelta(seconds=3),
                metadata={"source_dataset_path": str(dataset)},
            )
            store.append(recover)
            store.append(negative)

            batch = FrozenFeedbackBatch(
                batch_id="recover-source-label",
                model_version="v0",
                campaign_id="campaign-v0",
                created_at=now,
                feedback_session_ids=(recover.feedback_session_id, negative.feedback_session_id),
                threshold=2,
                corrected_records=1,
            )
            split = build_feedback_split_manifest(batch, created_at=now)
            output = root / "prepared"

            report = prepare_multisource_feedback_yolo_dataset(
                dataset,
                store,
                batch,
                split,
                output,
                class_names=("crack.longitudinal", "crack.transverse"),
            )

            row = next(item for item in report["records"] if item["image_id"] == "images/recover-source.png")
            role_dir = "train" if row["role"] == "train" else "val"
            label_text = (output / "labels" / role_dir / "recover-source.txt").read_text(encoding="utf-8")
            self.assertTrue(label_text.startswith("1 "))


    def test_recovers_blank_label_from_unambiguous_overlapping_source_polygon(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dataset = root / "dataset"
            (dataset / "images").mkdir(parents=True)
            (dataset / "labels").mkdir(parents=True)
            Image.new("RGB", (100, 100), "black").save(dataset / "images" / "edited.png")
            Image.new("RGB", (100, 100), "black").save(dataset / "images" / "negative-edited.png")

            # Source polygon class 0: square from (20,20) to (60,60).
            (dataset / "labels" / "edited.txt").write_text(
                "0 0.20 0.20 0.60 0.20 0.60 0.60 0.20 0.60\n",
                encoding="utf-8",
            )

            now = datetime(2026, 9, 27, 13, 30, tzinfo=timezone.utc)
            store = FeedbackStore(root / "experiment" / "feedback")
            edited = FeedbackRecord(
                feedback_session_id="session-edited",
                proposal_id="proposal-edited",
                image_id="images/edited.png",
                model_version="v0",
                campaign_id="campaign-v0",
                dataset_id=canonical_dataset_id(dataset),
                outcome=FeedbackOutcome.CORRECTED,
                initial_proposal={
                    "boxes": [],
                    "box_labels": [],
                    "polygons": [[[20, 20], [60, 20], [60, 60], [20, 60]]],
                    "polygon_labels": [""],
                },
                final_annotation={
                    "boxes": [],
                    "box_labels": [],
                    # Deliberately edited so exact vertex matching fails while
                    # the source and final geometry still overlap strongly.
                    "polygons": [[[22, 22], [62, 22], [62, 58], [22, 58]]],
                    "polygon_labels": [""],
                },
                started_at=now,
                completed_at=now + timedelta(seconds=1),
                metadata={
                    "source_dataset_path": str(dataset),
                    "before_annotation": {
                        "boxes": [],
                        "box_labels": [],
                        "polygons": [],
                        "polygon_labels": [],
                    },
                },
            )
            negative = FeedbackRecord(
                feedback_session_id="session-negative-edited",
                proposal_id="proposal-negative-edited",
                image_id="images/negative-edited.png",
                model_version="v0",
                campaign_id="campaign-v0",
                dataset_id=canonical_dataset_id(dataset),
                outcome=FeedbackOutcome.REJECTED,
                initial_proposal={"boxes": [], "box_labels": [], "polygons": [], "polygon_labels": []},
                final_annotation={"boxes": [], "box_labels": [], "polygons": [], "polygon_labels": []},
                started_at=now + timedelta(seconds=2),
                completed_at=now + timedelta(seconds=3),
                metadata={"source_dataset_path": str(dataset)},
            )
            store.append(edited)
            store.append(negative)

            batch = FrozenFeedbackBatch(
                batch_id="recover-overlap-label",
                model_version="v0",
                campaign_id="campaign-v0",
                created_at=now,
                feedback_session_ids=(edited.feedback_session_id, negative.feedback_session_id),
                threshold=2,
                corrected_records=1,
            )
            split = build_feedback_split_manifest(batch, created_at=now)
            output = root / "prepared"

            report = prepare_multisource_feedback_yolo_dataset(
                dataset,
                store,
                batch,
                split,
                output,
                class_names=("crack.longitudinal", "crack.transverse"),
            )

            row = next(item for item in report["records"] if item["image_id"] == "images/edited.png")
            role_dir = "train" if row["role"] == "train" else "val"
            label_text = (output / "labels" / role_dir / "edited.txt").read_text(encoding="utf-8")
            self.assertTrue(label_text.startswith("0 "))


    def test_explicit_label_sidecar_resolves_frozen_multiclass_feedback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dataset = root / "dataset"
            (dataset / "images").mkdir(parents=True)
            Image.new("RGB", (80, 60), "black").save(dataset / "images" / "manual-class.png")
            Image.new("RGB", (80, 60), "black").save(dataset / "images" / "negative-manual.png")

            now = datetime(2026, 9, 27, 14, 0, tzinfo=timezone.utc)
            store = FeedbackStore(root / "experiment" / "feedback")
            geometry = [[[8, 8], [28, 8], [28, 28], [8, 28]]]
            manual = FeedbackRecord(
                feedback_session_id="session-manual-class",
                proposal_id="proposal-manual-class",
                image_id="images/manual-class.png",
                model_version="v0",
                campaign_id="campaign-v0",
                dataset_id=canonical_dataset_id(dataset),
                outcome=FeedbackOutcome.CORRECTED,
                initial_proposal={
                    "boxes": [],
                    "box_labels": [],
                    "polygons": geometry,
                    "polygon_labels": [""],
                },
                final_annotation={
                    "boxes": [],
                    "box_labels": [],
                    "polygons": geometry,
                    "polygon_labels": [""],
                },
                started_at=now,
                completed_at=now + timedelta(seconds=1),
                metadata={
                    "source_dataset_path": str(dataset),
                    "before_annotation": {
                        "boxes": [],
                        "box_labels": [],
                        "polygons": [],
                        "polygon_labels": [],
                    },
                },
            )
            negative = FeedbackRecord(
                feedback_session_id="session-negative-manual",
                proposal_id="proposal-negative-manual",
                image_id="images/negative-manual.png",
                model_version="v0",
                campaign_id="campaign-v0",
                dataset_id=canonical_dataset_id(dataset),
                outcome=FeedbackOutcome.REJECTED,
                initial_proposal={"boxes": [], "box_labels": [], "polygons": [], "polygon_labels": []},
                final_annotation={"boxes": [], "box_labels": [], "polygons": [], "polygon_labels": []},
                started_at=now + timedelta(seconds=2),
                completed_at=now + timedelta(seconds=3),
                metadata={"source_dataset_path": str(dataset)},
            )
            store.append(manual)
            store.append(negative)

            batch = FrozenFeedbackBatch(
                batch_id="manual-class-batch",
                model_version="v0",
                campaign_id="campaign-v0",
                created_at=now,
                feedback_session_ids=(manual.feedback_session_id, negative.feedback_session_id),
                threshold=2,
                corrected_records=1,
            )
            split = build_feedback_split_manifest(batch, created_at=now)
            output = root / "prepared"

            with self.assertRaises(FeedbackLabelResolutionRequired):
                prepare_multisource_feedback_yolo_dataset(
                    dataset,
                    store,
                    batch,
                    split,
                    output,
                    class_names=("crack.longitudinal", "crack.transverse"),
                )

            resolution = feedback_label_resolution_path(store, manual.feedback_session_id)
            resolution.parent.mkdir(parents=True, exist_ok=True)
            resolution.write_text(
                json.dumps({
                    "schema_version": 1,
                    "feedback_session_id": manual.feedback_session_id,
                    "model_version": "v0",
                    "image_id": manual.image_id,
                    "polygon_labels": {"0": "crack.transverse"},
                }),
                encoding="utf-8",
            )

            report = prepare_multisource_feedback_yolo_dataset(
                dataset,
                store,
                batch,
                split,
                output,
                class_names=("crack.longitudinal", "crack.transverse"),
            )
            row = next(item for item in report["records"] if item["image_id"] == "images/manual-class.png")
            role_dir = "train" if row["role"] == "train" else "val"
            label_text = (output / "labels" / role_dir / "manual-class.txt").read_text(encoding="utf-8")
            self.assertTrue(label_text.startswith("1 "))

    def test_materializes_exact_campaign_batch_from_two_source_datasets(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            left = root / "dataset-a"
            right = root / "dataset-b"
            for dataset in (left, right):
                (dataset / "images").mkdir(parents=True)
                Image.new("RGB", (80, 60), "black").save(dataset / "images" / "same.png")

            store = FeedbackStore(root / "experiment" / "feedback")
            now = datetime(2026, 8, 25, 12, 0, tzinfo=timezone.utc)
            session_ids = []
            for index, dataset in enumerate((left, right), start=1):
                session_id = f"session-{index}"
                session_ids.append(session_id)
                outcome = FeedbackOutcome.REJECTED if index == 2 else FeedbackOutcome.CORRECTED
                store.append(FeedbackRecord(
                    feedback_session_id=session_id,
                    proposal_id=f"proposal-{index}",
                    image_id="images/same.png",
                    model_version="v0",
                    campaign_id="campaign-v0",
                    dataset_id=canonical_dataset_id(dataset),
                    outcome=outcome,
                    initial_proposal={"boxes": [], "box_labels": [], "polygons": [[[5, 5], [20, 5], [20, 20], [5, 20]]], "polygon_labels": ["crack"]},
                    final_annotation=(
                        None
                        if outcome is FeedbackOutcome.REJECTED
                        else {"boxes": [], "box_labels": [], "polygons": [[[6, 6], [21, 6], [21, 21], [6, 21]]], "polygon_labels": ["crack"]}
                    ),
                    started_at=now + timedelta(seconds=index),
                    completed_at=now + timedelta(seconds=index + 1),
                    metadata={"source_dataset_path": str(dataset)},
                ))

            batch = FrozenFeedbackBatch(
                batch_id="campaign-batch",
                model_version="v0",
                campaign_id="campaign-v0",
                created_at=now,
                feedback_session_ids=tuple(session_ids),
                threshold=2,
                corrected_records=1,
            )
            split = build_feedback_split_manifest(batch, created_at=now)
            output = root / "prepared"
            report = prepare_multisource_feedback_yolo_dataset(left, store, batch, split, output)

            self.assertEqual(report["source_count"], 2)
            self.assertEqual(set(report["datasets"]), {canonical_dataset_id(left), canonical_dataset_id(right)})
            self.assertEqual(sum(report["datasets"].values()), 2)
            rows = report["records"]
            self.assertEqual({row["campaign_id"] for row in rows}, {"campaign-v0"})
            self.assertEqual({Path(row["source_dataset_path"]) for row in rows}, {left.resolve(), right.resolve()})
            # Same original filename from two datasets must never collide in the frozen view.
            self.assertEqual(len({row["materialized_image"] for row in rows}), 2)
            rejected_row = next(row for row in rows if row["outcome"] == "rejected")
            self.assertTrue(rejected_row["negative_example"])
            self.assertIn(WHOLE_IMAGE_HARD_NEGATIVE, rejected_row["feedback_signals"])
            self.assertIn(REGION_HARD_NEGATIVE, rejected_row["feedback_signals"])
            self.assertEqual(rejected_row["polygon_count"], 0)
            role_dir = "train" if rejected_row["role"] == "train" else "val"
            rejected_label = output / "labels" / role_dir / f"{Path(rejected_row['materialized_image']).stem}.txt"
            self.assertEqual(rejected_label.read_text(encoding="utf-8"), "")
            persisted = json.loads((output / "preparation_report.json").read_text(encoding="utf-8"))
            self.assertEqual(persisted["datasets"], report["datasets"])

    def test_authoritative_adaptation_uses_campaign_filter_and_multisource_materializer(self) -> None:
        source = (Path(__file__).resolve().parents[2] / "core" / "miirag" / "project_adaptation.py").read_text(encoding="utf-8")
        self.assertIn("prepare_multisource_feedback_yolo_dataset", source)
        self.assertIn("campaign_id=campaign_id", source)
        self.assertNotIn("prepare_feedback_yolo_dataset(", source)
        self.assertIn("campaign_store.freeze(active_campaign.campaign_id)", source)
        self.assertNotIn("supports one foreground class", source)


if __name__ == "__main__":
    unittest.main()
