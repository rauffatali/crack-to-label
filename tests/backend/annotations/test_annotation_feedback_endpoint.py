import json
import os
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

from fastapi import HTTPException
from PIL import Image

from core.trainer.annotation_feedback import DetectContext, FeedbackShape, journal_path
from gui.web.backend.api import annotations
from gui.web.backend.schemas import SaveAnnotationRequest
from gui.web.backend.services import annotation_feedback as feedback
from tests.backend.annotations.test_annotation_save_endpoint import _Session
from core.state.app import ImageAnnotation


class AnnotationFeedbackEndpointTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.image = "images/sample.png"
        (self.root / self.image).parent.mkdir()
        Image.new("RGB", (16, 16), "white").save(self.root / self.image)
        self.labels = ["crack", "patch"]
        self.session = self.new_session()
        self.binding = patch.object(annotations, "get_session", side_effect=lambda: self.session)
        self.binding.start()
        self.addCleanup(self.binding.stop)

    def new_session(self):
        session = _Session(self.root, ImageAnnotation())
        session.app_state.annotations.clear()
        session._lock = threading.RLock()
        session.review_cleared = set()
        session.labels = self.labels
        session.source_labels = self.labels
        return session

    def state(self):
        return annotations.get_annotation_feedback(0)

    def proposal(self, shape=None, *, preview=False):
        if shape is None:
            shape = FeedbackShape(kind="box", label="crack", geometry=[1, 1, 8, 8])
        return feedback.add_proposals(
            self.root, self.image, self.labels, (self.root / self.image).read_bytes(),
            [(shape, 0.9)], {"runner": {"model": "fixture", "preview": preview, "checkpoint_sha256": "a" * 64}},
            self.state()["revision"],
        )[0]

    def request(self, proposal=None, outcome=None, result=None, *, empty=False, **fields):
        return SaveAnnotationRequest(
            export_formats=["yolo_bbox", "yolo_seg", "metadata_json"],
            feedback=dict(
                request_id=uuid4().hex, expected_revision=self.state()["revision"],
                proposal_id=proposal,
                decision=dict(outcome=outcome, result=result) if outcome else None,
                reviewed_empty=empty,
            ),
            **fields,
        )

    def detection(self, shapes=(), before=None):
        return feedback.add_detection(
            self.root, self.image, self.labels, (self.root / self.image).read_bytes(),
            [(shape, 0.8) for shape in shapes],
            {"runner": {"model": "fixture", "task": "detect", "checkpoint_sha256": "b" * 64}, "prompt": None},
            self.state()["revision"], DetectContext(before=before or {}, complete_search=True),
        )

    def auto_request(self, batch, ids, canvas, drawn, **fields):
        return SaveAnnotationRequest(
            export_formats=["yolo_bbox", "metadata_json"], **fields,
            automatic_feedback={"batch_id": batch, "displayed_ids": ids, "canvas_ids": canvas, "drawn_ids": drawn},
        )

    def test_fractional_segmentation_feedback_round_trips_to_strict_training_geometry(self):
        self.assert_fractional_segmentation_geometry(["yolo_bbox", "yolo_seg", "metadata_json"])

    def test_polygon_only_feedback_round_trips_to_strict_training_geometry(self):
        self.assert_fractional_segmentation_geometry(["yolo_seg"])

    def assert_fractional_segmentation_geometry(self, formats):
        from types import SimpleNamespace

        from core.trainer.output_identity import capture_app_output
        from models.ultralytics.train import dataset_preparation as adapter

        prediction = FeedbackShape(kind="polygon", label="crack",
                                   geometry=[[2, 3], [8, 3], [8, 10], [2, 10]])
        ids, batch = self.detection([prediction])
        corrected = [[2.375, 3.625], [8.75, 3.625], [8.75, 10.125], [2.375, 10.125]]
        plan = SimpleNamespace(
            model_identity=SimpleNamespace(architecture_head="instance_segment"),
            geometry_policy=adapter.geometry_policy.create_training_geometry_policy(
                policy_kind="instance_polygons_only"),
        )
        annotations.put_annotations(0, SaveAnnotationRequest(
            polygons=[corrected], polygon_labels=["crack"], polygon_instance_ids=[7],
            export_formats=formats,
            automatic_feedback={"batch_id": batch, "displayed_ids": ids,
                                "canvas_ids": ids, "drawn_ids": []},
        ))
        saved = capture_app_output(self.root, self.image, self.labels)
        image = {"encoded_format": "PNG", "exif_orientation": 1, "width": 16, "height": 16}
        wire = {"image": image, "coordinate_frame": "exif_transposed_pixels",
                "semantics": saved.semantics}
        box, = saved.semantics["boxes"]
        polygon, = saved.semantics["polygons"]
        self.assertEqual(box["instance_id"], polygon["instance_id"])
        xs, ys = zip(*polygon["geometry"], strict=True)
        self.assertEqual(box["geometry"], [min(xs), min(ys), max(xs), max(ys)])
        self.assertTrue(adapter.serialize_labels(plan, wire, {"crack": 0, "patch": 1}))
        self.assertEqual(self.state()["observations"][0]["decision"]["outcome"], "corrected")
        for invalid in ({**box, "instance_id": 0},
                        {**box, "geometry": [min(xs), min(ys), max(xs) + .25, max(ys)]}):
            wire["semantics"]["boxes"] = [invalid]
            with self.assertRaises(adapter.publication.PublicationError) as failure:
                adapter.serialize_labels(plan, wire, {"crack": 0, "patch": 1})
            self.assertIn("redundant segmentation box", failure.exception.preparation_geometry_detail)

        if "yolo_bbox" in formats:
            annotations.put_annotations(0, SaveAnnotationRequest(
                boxes=[[2.375, 3.625, 9.0, 10.125]], box_labels=["crack"], box_instance_ids=[7],
                polygons=[corrected], polygon_labels=["crack"], polygon_instance_ids=[7],
                export_formats=formats,
            ))
            wire["semantics"] = capture_app_output(self.root, self.image, self.labels).semantics
            with self.assertRaises(adapter.publication.PublicationError) as failure:
                adapter.serialize_labels(plan, wire, {"crack": 0, "patch": 1})
            self.assertIn("does not match its polygon envelope", failure.exception.preparation_geometry_detail)

    def test_class_change_and_lost_response_preserve_ordinary_save(self):
        prediction = FeedbackShape(kind="box", label="crack", geometry=[1, 1, 8, 8])
        ids, batch = self.detection([prediction])
        self.session.labels = [*self.labels, "spall"]
        draft = self.auto_request(batch, ids, ids, [], boxes=[prediction.geometry], box_labels=["spall"])
        self.assertIn("feedback", annotations.put_annotations(0, draft).feedback_warning)
        self.assertEqual(annotations.get_annotations(0).box_labels, ["spall"])
        self.assertEqual(self.state()["observations"], [])

        self.labels = self.session.labels
        ids, batch = self.detection([prediction])
        draft = self.auto_request(batch, ids, ids, [], boxes=[prediction.geometry], box_labels=["crack"])
        annotations.put_annotations(0, draft)
        self.assertIn("already saved", annotations.put_annotations(0, draft).message.lower())
        edited = draft.model_copy(update={"boxes": [[1, 1, 9, 9]]})
        with self.assertRaises(HTTPException):
            annotations.put_annotations(0, edited)
        edited.automatic_feedback.retry_after_network_failure = True
        self.assertIn("feedback", annotations.put_annotations(0, edited).feedback_warning)
        self.assertEqual(annotations.get_annotations(0).boxes, [[1, 1, 9, 9]])
        self.assertFalse(self.state()["observations"][0]["current"])

    def test_external_save_requests_explicit_recovery_without_reloading_draft(self):
        prediction = FeedbackShape(kind="box", label="crack", geometry=[1, 1, 8, 8])
        ids, batch = self.detection([prediction])
        draft = self.auto_request(batch, ids, ids, [], boxes=[prediction.geometry], box_labels=["crack"])
        external = SaveAnnotationRequest(boxes=[[2, 2, 10, 10]], box_labels=["patch"], export_formats=["yolo_bbox"])
        annotations.put_annotations(0, external)
        with self.assertRaises(HTTPException) as stale:
            annotations.put_annotations(0, draft)
        self.assertEqual(stale.exception.detail["code"], "FEEDBACK_SAVE_RETRY")
        draft.automatic_feedback.skip_capture = True
        self.assertIn("without AI feedback", annotations.put_annotations(0, draft).feedback_warning)
        self.assertEqual(annotations.get_annotations(0).box_labels, ["crack"])
        self.assertEqual(self.state()["observations"], [])

    def test_blank_label_does_not_create_partial_success(self):
        boxes = [[1, 1, 8, 8], [9, 9, 15, 15]]
        draft = SaveAnnotationRequest(boxes=boxes, box_labels=["", "crack"], export_formats=["yolo_bbox"])
        with self.assertRaises(HTTPException) as failure:
            annotations.put_annotations(0, draft)
        self.assertEqual(failure.exception.detail["code"], "ANNOTATION_CLASS_REQUIRED")
        self.assertFalse(list(self.root.rglob("sample.txt")))
        unclassified_polygon = SaveAnnotationRequest(
            polygons=[[[1, 1], [1, 8], [8, 8]]], polygon_labels=[""],
            polygon_provenance=[{"origin": "ai", "ai_assisted": True}],
            export_formats=["yolo_seg"],
        )
        with self.assertRaises(HTTPException) as failure:
            annotations.put_annotations(0, unclassified_polygon)
        self.assertEqual(failure.exception.detail["code"], "ANNOTATION_CLASS_REQUIRED")
        draft.box_labels[0] = "patch"
        annotations.put_annotations(0, draft)
        self.assertEqual(annotations.get_annotations(0).box_labels, ["patch", "crack"])

    def test_companion_box_correction_and_polygon_deletion_are_separate(self):
        box = FeedbackShape(kind="box", label="crack", geometry=[1, 1, 8, 8])
        polygon = FeedbackShape(kind="polygon", label="crack", geometry=[[1, 1], [8, 1], [8, 8], [1, 8]])
        ids, batch = self.detection([box, polygon])
        draft = self.auto_request(batch, ids, ids[:1], [], boxes=[[1, 1, 9, 9]], box_labels=["patch"])
        annotations.put_annotations(0, draft)
        records = {record["proposal_id"]: record for record in self.state()["observations"]}
        self.assertEqual(records[ids[0]]["decision"]["outcome"], "corrected")
        self.assertEqual(records[ids[1]]["evidence_status"], "unresolved")
        self.assertFalse(records[ids[1]]["eligible"])

    def test_compact_batch_round_trips_provenance(self):
        box = FeedbackShape(kind="box", label="crack", geometry=[1, 1, 8, 8])
        ids, batch = self.detection([box, box])
        on_disk = json.loads(journal_path(self.root, self.image).read_bytes())["journal"]
        self.assertEqual(on_disk["schema_version"], 3)
        self.assertNotIn("inference", on_disk["proposals"][ids[0]])
        state = self.state()
        self.assertEqual(state["proposals"][0]["inference"], state["batches"][batch]["inference"])

    def test_classless_predictions_need_evidence_of_a_human_class_assignment(self):
        blank = FeedbackShape(kind="box", label="", geometry=[1, 1, 8, 8])
        ids, batch = self.detection([blank])
        draft = self.auto_request(batch, ids, ids, [], boxes=[blank.geometry], box_labels=["crack"])
        annotations.put_annotations(0, draft)
        lifecycle = feedback.AppOutputLifecycle(self.root, self.labels)
        lifecycle.approve(self.image, expected_raw_identity=lifecycle.current_identity(self.image).raw_identity_digest,
                          state="approved_for_training")
        record, = self.state()["observations"]
        self.assertEqual(record["decision"]["outcome"], "unresolved")
        self.assertFalse(record["eligible"])
        self.assertEqual(self.state()["proposals"][0]["shape"]["label"], "")

    def test_explicit_and_default_classes_are_distinct_for_classless_proposals(self):
        blank = [
            FeedbackShape(kind="box", label="", geometry=[1, 1, 8, 8]),
            FeedbackShape(kind="box", label="", geometry=[9, 9, 15, 15]),
        ]
        ids, batch = self.detection(blank)
        draft = self.auto_request(batch, ids, ids, [], boxes=[p.geometry for p in blank], box_labels=["crack", "patch"])
        draft.automatic_feedback.class_assignments = dict(zip(ids, ["default", "human"], strict=True))
        annotations.put_annotations(0, draft)
        default, human = self.state()["observations"]
        self.assertEqual((default["decision"]["outcome"], default["class_assignment"]), ("unresolved", "default"))
        self.assertEqual((human["decision"]["outcome"], human["class_assignment"]), ("corrected", "human"))

    def test_stale_empty_confirmation_cannot_fall_back_to_ordinary_save(self):
        _, batch = self.detection()
        draft = self.auto_request(batch, [], [], [])
        draft.automatic_feedback.reviewed_empty = True
        self.session.labels = [*self.labels, "spall"]
        with self.assertRaises(HTTPException) as stale:
            annotations.put_annotations(0, draft)
        self.assertEqual(stale.exception.detail["code"], "EMPTY_CONFIRMATION_STALE")
        self.assertEqual(self.state()["observations"], [])

    def test_stale_empty_skip_requests_refuse_and_renewed_confirmation_commits(self):
        _, batch = self.detection()
        draft = self.auto_request(batch, [], [], [])
        draft.automatic_feedback.reviewed_empty = True
        draft.automatic_feedback.empty_revision = self.state()["revision"]
        Image.new("RGB", (16, 16), "black").save(self.root / self.image)
        for skip in (False, True):
            draft.automatic_feedback.skip_capture = skip
            with self.assertRaises(HTTPException) as stale:
                annotations.put_annotations(0, draft)
            self.assertEqual(stale.exception.detail["code"], "EMPTY_CONFIRMATION_STALE")
            self.assertFalse(list(self.root.rglob("sample.txt")))
        current = self.request(empty=True)
        self.assertTrue(annotations.put_annotations(0, current).success)
        self.assertTrue(self.state()["observations"][0]["reviewed_empty"])

    def test_empty_box_prompt_payload_cannot_remove_saved_annotation(self):
        shape = FeedbackShape(kind="box", label="crack", geometry=[1, 1, 8, 8])
        annotations.put_annotations(0, SaveAnnotationRequest(
            boxes=[shape.geometry], box_labels=["crack"], export_formats=["yolo_bbox"],
        ))
        ids, batch = feedback.add_detection(
            self.root, self.image, self.labels, (self.root / self.image).read_bytes(), [],
            {"runner": {"model": "SAM", "task": "segmentation"}, "prompt": {"boxes": [shape.geometry]}},
            self.state()["revision"], DetectContext(before={"1" * 32: shape}, complete_search=False),
        )
        with self.assertRaises(HTTPException) as refused:
            annotations.put_annotations(0, self.auto_request(batch, ids, [], []))
        self.assertEqual(refused.exception.detail["code"], "EMPTY_PROMPT_REPLACEMENT")
        self.session = self.new_session()
        self.assertEqual(annotations.get_annotations(0).boxes, [shape.geometry])

    def test_polygon_overlap_excludes_raw_box_rejection(self):
        box = FeedbackShape(kind="box", label="crack", geometry=[1, 1, 8, 8])
        ids, batch = self.detection([box])
        polygon = [[1, 1], [1, 8], [8, 8], [8, 1]]
        draft = self.auto_request(batch, ids, ["1" * 32], [], polygons=[polygon], polygon_labels=["crack"])
        draft.export_formats.append("yolo_seg")
        annotations.put_annotations(0, draft)
        record, = self.state()["observations"]
        self.assertEqual(record["decision"]["outcome"], "unresolved")

    def test_export_without_canonical_geometry_keeps_unresolved_observations(self):
        box = FeedbackShape(kind="box", label="crack", geometry=[1, 1, 8, 8])
        ids, batch = self.detection([box])
        draft = self.auto_request(batch, ids, ids, [], boxes=[box.geometry], box_labels=["crack"])
        draft.export_formats = ["coco_json"]
        self.assertIn("selected export formats", annotations.put_annotations(0, draft).feedback_warning)
        record, = self.state()["observations"]
        self.assertEqual(record["evidence_status"], "unresolved")
        self.assertFalse(record["eligible"])

    def test_journal_publication_failure_retries_ordinary_save_after_rollback(self):
        box = FeedbackShape(kind="box", label="crack", geometry=[1, 1, 8, 8])
        ids, batch = self.detection([box])
        path = journal_path(self.root, self.image)
        original_bytes = path.read_bytes()
        replace = os.replace

        def prevent_publication(source, destination):
            if Path(destination).resolve() == path.resolve():
                raise PermissionError("Feedback target unavailable")
            return replace(source, destination)

        draft = self.auto_request(batch, ids, ids, [], boxes=[box.geometry], box_labels=["crack"])
        with patch.object(os, "replace", side_effect=prevent_publication):
            result = annotations.put_annotations(0, draft)
        self.assertIn("could not be published", result.feedback_warning)
        self.assertEqual(path.read_bytes(), original_bytes)
        self.assertEqual(annotations.get_annotations(0).box_labels, ["crack"])
        self.assertEqual(self.state()["observations"], [])

    def test_unrelated_geometries_still_review_when_one_shape_is_ambiguous(self):
        first = FeedbackShape(kind="box", label="crack", geometry=[1, 1, 8, 8])
        second = FeedbackShape(kind="box", label="patch", geometry=[9, 9, 15, 15])
        ids, batch = self.detection([first, second])
        draft = self.auto_request(batch, ids, ids, [], boxes=[first.geometry, second.geometry],
                                  box_labels=["crack", "patch"])
        draft.automatic_feedback.unresolved_ids = ids[:1]
        draft = SaveAnnotationRequest.model_validate(
            draft.model_dump() | {"box_provenance": [{"origin": "ai", "human_confirmed": False}] * 2}
        )
        response = annotations.put_annotations(0, draft)
        self.assertEqual(response.confirmed_ids, ids[1:])
        self.assertEqual([row["decision"]["outcome"] for row in self.state()["observations"]],
                         ["unresolved", "accepted"])

    def test_automatic_detect_save_is_idempotent_and_recovers_multiple_outcomes(self):
        human = "1" * 32
        box = FeedbackShape(kind="box", label="patch", geometry=[9, 9, 15, 15])
        original = FeedbackShape(kind="box", label="crack", geometry=[1, 1, 5, 5])
        incorrect = FeedbackShape(kind="box", label="crack", geometry=[9, 1, 15, 5])
        ids, capture = self.detection([original, incorrect], {human: box})
        body = self.auto_request(capture, ids, [human, ids[0]], [],
                                 boxes=[box.geometry, original.geometry], box_labels=["patch", "crack"],
                                 box_needs_review=[False, True], box_review_status=["reviewed", "not_reviewed"])
        self.assertEqual(self.state()["observations"], [])
        self.assertTrue(annotations.put_annotations(0, body).success)
        self.session = self.new_session()
        self.assertIn("already saved", annotations.put_annotations(0, body).message.lower())
        self.assertEqual(annotations.get_annotations(0).box_review_status, ["reviewed", "not_reviewed"])
        state = self.state()
        self.assertEqual({row["proposal_id"]: row["decision"]["outcome"] for row in state["observations"]},
                         {ids[0]: "accepted", ids[1]: "rejected"})
        self.assertTrue(all(row["current"] and not row["eligible"] and not row["reviewed_empty"]
                            for row in state["observations"]))
        self.assertEqual(state["batches"][capture]["proposal_ids"], ids)
        self.assertTrue(annotations.put_annotations(
            0, body.model_copy(update={"automatic_feedback": None}),
        ).success)
        self.assertEqual(self.state()["observations"], state["observations"])

    def test_zero_result_and_abandoned_batches_do_not_attribute_manual_saves(self):
        _, abandoned = self.detection()
        ids, capture = self.detection()
        human = "2" * 32
        geometry = [[1, 2, 7, 8]]
        body = self.auto_request(capture, ids, [human], [human], boxes=geometry, box_labels=["patch"])
        annotations.put_annotations(0, body)
        observations = self.state()["observations"]
        self.assertEqual(len(observations), 1)
        record, = observations
        self.assertEqual(record["batch_id"], capture)
        self.assertEqual(record["decision"]["outcome"], "missed_instance")
        self.assertIn(abandoned, self.state()["batches"])
        annotations.put_annotations(0, SaveAnnotationRequest(
            boxes=[[1, 2, 8, 9]], box_labels=["patch"], export_formats=["yolo_bbox"],
        ))
        self.assertEqual(len(self.state()["observations"]), 1)
        with self.assertRaises(HTTPException) as failure:
            annotations.put_annotations(0, body)
        self.assertEqual(failure.exception.status_code, 409)

    def test_rejection_without_explicit_empty_does_not_export_a_negative(self):
        ids, capture = self.detection([FeedbackShape(kind="box", label="crack", geometry=[1, 1, 5, 5])])
        annotations.put_annotations(0, self.auto_request(capture, ids, [], []))
        record, = self.state()["observations"]
        self.assertEqual(record["decision"]["outcome"], "rejected")
        self.assertFalse(record["reviewed_empty"])
        self.assertIsNone(record["saved_identity"])

    def test_segmentation_feedback_ignores_synthesized_box_slots(self):
        ring = [[1, 1], [1, 8], [8, 8], [8, 1]]
        original = FeedbackShape(kind="polygon", label="crack", geometry=ring)
        ids, capture = self.detection([original])
        body = self.auto_request(capture, ids, [None, ids[0]], [],
                                 boxes=[[1, 1, 8, 8]], box_labels=["patch"],
                                 polygons=[list(reversed(ring))], polygon_labels=["patch"])
        body.export_formats = ["yolo_seg", "metadata_json"]
        self.assertTrue(annotations.put_annotations(0, body).success)
        record, = self.state()["observations"]
        self.assertEqual(record["decision"]["result"]["label"], "patch")
        self.assertEqual(record["decision"]["outcome"], "corrected")
        self.assertEqual(record["proposal_id"], ids[0])
        self.assertTrue(record["current"])

    def test_automatic_rejection_with_explicit_empty_requires_trainer_approval(self):
        from core.trainer.readiness import AppOutputLifecycle

        ids, capture = self.detection([FeedbackShape(kind="box", label="crack", geometry=[1, 1, 5, 5])])
        body = self.auto_request(capture, ids, [], [])
        body.automatic_feedback.reviewed_empty = True
        self.assertTrue(annotations.put_annotations(0, body).success)
        records = self.state()["observations"]
        self.assertEqual(len(records), 2)
        self.assertTrue(any(row["reviewed_empty"] and row["current"] for row in records))
        self.assertTrue(all(row["current"] and not row["eligible"] for row in records))
        self.assertFalse(AppOutputLifecycle(self.root, self.labels).status(self.image).eligible)

    def test_accept_and_reject_multiple_proposals_without_dropping_manual_geometry(self):
        accepted = self.proposal()
        rejected = self.proposal(FeedbackShape(kind="box", label="patch", geometry=[9, 9, 14, 14]))
        first = self.request(accepted, "accepted", self.state()["proposals"][0]["shape"],
                             boxes=[[1, 1, 8, 8], [2, 9, 6, 14]], box_labels=self.labels)
        annotations.put_annotations(0, first)
        self.assertIn("already saved", annotations.put_annotations(0, first).message.lower())
        second = self.request(rejected, "rejected", boxes=first.boxes, box_labels=self.labels)
        annotations.put_annotations(0, second)
        self.session = self.new_session()
        self.assertEqual(annotations.get_annotations(0).box_labels, self.labels)
        state = self.state()
        observations = {item["proposal_id"]: item for item in state["observations"]}
        self.assertEqual(observations[accepted]["decision"]["outcome"], "accepted")
        self.assertFalse(observations[rejected]["reviewed_empty"])
        self.assertTrue(observations[rejected]["current"])
        self.assertFalse(observations[rejected]["eligible"])
        self.assertEqual(len(state["observations"]), 2)

    def test_quality_review_and_proposal_feedback_remain_independent_after_reopening(self):
        from core.trainer.readiness import AppOutputLifecycle

        accepted = self.proposal()
        corrected = self.proposal(FeedbackShape(kind="box", label="crack", geometry=[8, 8, 13, 13]))
        rejected = self.proposal(FeedbackShape(kind="box", label="patch", geometry=[9, 1, 14, 6]))
        first = self.request(
            accepted, "accepted", self.state()["proposals"][0]["shape"],
            boxes=[[1, 1, 8, 8]], box_labels=["crack"],
            box_needs_review=[True], box_review_status=["not_reviewed"],
        )
        annotations.put_annotations(0, first)
        quality = annotations.get_annotations(0)
        self.assertEqual(quality.box_review_status, ["not_reviewed"])
        self.assertEqual(quality.box_needs_review, [True])
        self.assertFalse(AppOutputLifecycle(self.root, self.labels).status(self.image).eligible)

        annotations.put_annotations(0, SaveAnnotationRequest(
            **quality.model_copy(update={"box_needs_review": [False], "box_review_status": ["reviewed"]}).model_dump(),
            export_formats=["yolo_bbox", "metadata_json"],
        ))
        observations = self.state()["observations"]
        self.assertEqual([row["decision"]["outcome"] for row in observations], ["accepted"])
        self.assertFalse(observations[0]["current"])
        retained = FeedbackShape(kind="box", label="patch", geometry=[8, 8, 13, 13])
        annotations.put_annotations(0, self.request(
            corrected, "corrected", retained, boxes=[[1, 1, 8, 8], retained.geometry],
            box_labels=self.labels, box_review_status=["reviewed", "not_reviewed"],
            box_needs_review=[False, True],
        ))
        current = annotations.get_annotations(0)
        self.assertEqual(current.box_review_status, ["reviewed", "not_reviewed"])
        self.assertEqual(current.box_needs_review, [False, True])
        annotations.put_annotations(0, self.request(rejected, "rejected", **current.model_dump()))

        self.session = self.new_session()
        reopened = annotations.get_annotations(0)
        self.assertEqual(reopened.boxes, [[1, 1, 8, 8], [8, 8, 13, 13]])
        self.assertEqual(reopened.box_labels, self.labels)
        self.assertEqual(reopened.box_review_status, ["reviewed", "not_reviewed"])
        self.assertEqual(reopened.box_needs_review, [False, True])
        observations = {row["proposal_id"]: row for row in self.state()["observations"]}
        self.assertEqual(set(observations), {accepted, corrected, rejected})
        self.assertTrue(observations[rejected]["current"])
        self.assertFalse(observations[rejected]["reviewed_empty"])
        self.assertFalse(AppOutputLifecycle(self.root, self.labels).status(self.image).eligible)

    def test_explicit_empty_is_distinct_from_rejection_and_missing(self):
        proposal = self.proposal()
        self.assertFalse(self.state()["observations"])
        annotations.put_annotations(0, self.request(proposal, "rejected"))
        self.assertFalse(self.state()["observations"][0]["reviewed_empty"])
        annotations.put_annotations(0, self.request(empty=True))
        self.session = self.new_session()
        self.assertEqual(annotations.get_annotations(0).boxes, [])
        self.assertTrue(any(row["reviewed_empty"] and row["current"] for row in self.state()["observations"]))

    def test_segmentation_correction_and_redraw_keep_multiclass_association(self):
        geometry = [[1, 1], [1, 6], [6, 1]]
        changed = [[1, 1], [1, 7], [7, 1]]
        other = [[9, 9], [9, 14], [14, 9]]
        first = self.proposal(FeedbackShape(kind="polygon", label="patch", geometry=geometry))
        second = self.proposal(FeedbackShape(kind="polygon", label="crack", geometry=other))
        body = self.request(first, "corrected", FeedbackShape(kind="polygon", label="patch", geometry=changed),
                            polygons=[other, changed], polygon_labels=["crack", "patch"])
        annotations.put_annotations(0, body)
        replacement = [[8, 8], [8, 13], [14, 8]]
        redraw = self.request(second, "redrawn", FeedbackShape(kind="polygon", label="crack", geometry=replacement),
                              polygons=[changed, replacement], polygon_labels=["patch", "crack"])
        annotations.put_annotations(0, redraw)
        self.session = self.new_session()
        self.assertCountEqual(annotations.get_annotations(0).polygon_labels, self.labels)
        observations = {row["proposal_id"]: row for row in self.state()["observations"]}
        self.assertEqual(observations[first]["decision"]["result"]["label"], "patch")
        self.assertEqual(observations[second]["decision"]["result"]["geometry"], replacement)

    def test_stale_failed_and_concurrent_save(self):
        proposal = self.proposal()
        body = self.request(proposal, "rejected", empty=True)
        invalid = body.model_copy(update={"export_formats": ["metadata_json"]})
        with self.assertRaises(HTTPException):
            annotations.put_annotations(0, invalid)
        self.assertEqual(self.state()["observations"], [])
        stale = body.model_copy(deep=True)
        stale.feedback.expected_revision = "0" * 64
        with self.assertRaises(HTTPException) as captured:
            annotations.put_annotations(0, stale)
        self.assertEqual(captured.exception.status_code, 409)
        with ThreadPoolExecutor(max_workers=2) as workers:
            responses = list(workers.map(lambda _: annotations.put_annotations(0, body), range(2)))
        self.assertTrue(all(item.success for item in responses))
        self.assertEqual(len(self.state()["observations"]), 1)

    def test_wrong_project_and_corrupt_provenance(self):
        self.proposal()
        path = journal_path(self.root, self.image)
        data = path.read_text(encoding="utf-8")
        path.write_text(data.replace("fixture", "wrong-model"), encoding="utf-8")
        self.assertEqual(self.state()["status"], "unavailable")
        path.write_text(data, encoding="utf-8")
        other = self.root / "other-project"
        (other / self.image).parent.mkdir(parents=True)
        (other / self.image).write_bytes((self.root / self.image).read_bytes())
        target = journal_path(other, self.image)
        target.parent.mkdir(parents=True)
        target.write_text(data, encoding="utf-8")
        self.session.dataset_path = Path(other)
        self.assertEqual(self.state()["status"], "unavailable")

    def test_accept_cannot_discard_prior_manual_annotation(self):
        manual = SaveAnnotationRequest(
            boxes=[[2, 9, 6, 14]], box_labels=["patch"], export_formats=["yolo_bbox"],
        )
        annotations.put_annotations(0, manual)
        proposal = self.proposal()
        shape = self.state()["proposals"][0]["shape"]
        with self.assertRaises(HTTPException) as captured:
            annotations.put_annotations(0, self.request(
                proposal, "accepted", shape, boxes=[[1, 1, 8, 8]], box_labels=["crack"],
            ))
        self.assertEqual(captured.exception.status_code, 422)
        self.assertEqual(annotations.get_annotations(0).box_labels, ["patch"])

    def test_preview_remains_preview_even_with_current_trainer_approval(self):
        from core.trainer.readiness import AppOutputLifecycle

        proposal = self.proposal(preview=True)
        shape = self.state()["proposals"][0]["shape"]
        annotations.put_annotations(0, self.request(
            proposal, "accepted", shape, boxes=[[1, 1, 8, 8]], box_labels=["crack"],
        ))
        lifecycle = AppOutputLifecycle(self.root, self.labels)
        lifecycle.approve(
            self.image, expected_raw_identity=lifecycle.current_identity(self.image).raw_identity_digest,
            state="approved_for_training",
        )
        observed = self.state()["observations"][0]
        self.assertEqual(observed["evidence_status"], "preview")
        self.assertTrue(observed["training_approval_current"])
        self.assertFalse(observed["eligible"])

    def test_verified_checkpoint_and_training_approval_are_both_required(self):
        from core.trainer.readiness import AppOutputLifecycle

        proposal = self.proposal()
        shape = self.state()["proposals"][0]["shape"]
        annotations.put_annotations(0, self.request(
            proposal, "accepted", shape, boxes=[[1, 1, 8, 8]], box_labels=["crack"],
        ))
        original = self.state()["observations"][0]
        self.assertEqual(original["evidence_status"], "approval_required")
        lifecycle = AppOutputLifecycle(self.root, self.labels)
        lifecycle.approve(self.image, expected_raw_identity=original["saved_identity"], state="approved_for_training")
        self.assertEqual(self.state()["observations"][0]["evidence_status"], "verified")
        annotations.put_annotations(0, SaveAnnotationRequest(
            boxes=[[2, 2, 9, 9]], box_labels=["patch"], export_formats=["yolo_bbox"],
        ))
        stale = self.state()["observations"][0]
        self.assertEqual(stale["evidence_status"], "stale")
        self.assertEqual(stale["decision"], original["decision"])
        self.assertEqual(stale["saved_identity"], original["saved_identity"])
        self.assertEqual(stale["final_annotation"], original["final_annotation"])

    def test_raster_export_cannot_make_proposal_rejection_a_negative_image(self):
        proposal = self.proposal()
        body = self.request(proposal, "rejected").model_copy(update={"export_formats": ["mask_binary"]})
        annotations.put_annotations(0, body)
        self.assertIsNone(self.state()["observations"][0]["saved_identity"])
        self.assertEqual(self.state()["observations"][0]["evidence_status"], "unlabelled")

    def test_feedback_requires_same_class_map_and_image_bytes(self):
        proposal = self.proposal()
        body = self.request(proposal, "rejected")
        self.session.labels = list(reversed(self.labels))
        with self.assertRaises(HTTPException) as changed:
            annotations.put_annotations(0, body)
        self.assertEqual(changed.exception.status_code, 409)
        self.session.labels = self.labels
        Image.new("RGB", (16, 16), "black").save(self.root / self.image)
        self.assertFalse(self.state()["proposals"][0]["available"])
        changed_body = self.request(proposal, "rejected")
        with self.assertRaises(HTTPException) as changed:
            annotations.put_annotations(0, changed_body)
        self.assertEqual(changed.exception.status_code, 409)

    def test_colliding_export_stem_is_refused(self):
        proposal = self.proposal()
        self.session.images.append("images/sample.jpg")
        with self.assertRaises(HTTPException) as captured:
            annotations.put_annotations(0, self.request(proposal, "rejected"))
        self.assertEqual(captured.exception.status_code, 409)
        self.assertEqual(self.state()["observations"], [])

    def test_linked_journal_is_refused_and_does_not_modify_its_other_name(self):
        self.proposal()
        path = journal_path(self.root, self.image)
        authority = self.root / "shared.json"
        os.link(path, authority)
        content = authority.read_bytes()
        self.assertEqual(self.state()["status"], "unavailable")
        self.assertEqual(authority.read_bytes(), content)
