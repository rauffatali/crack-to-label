"""Bind annotation feedback to app-output save transactions."""

from contextlib import contextmanager
from collections import Counter
import hashlib
from pathlib import Path
from uuid import uuid4

from fastapi import HTTPException

from core.state.annotation_provenance import AnnotationProvenance
from core.storage import paths
from core.storage.ownership import initialization_lock
from core.trainer import annotation_feedback as feedback
from core.trainer.class_map_identity import _digest_json
from core.trainer.output_identity import RawOutputValidationError, _canonical_ring, capture_app_output
from core.trainer.readiness import AppOutputLifecycle, canonical_output_root, content_record_path, synchronize_produced_app_output


def project_scope(root):
    platform = paths.platform_name()
    canonical = paths.canonical_directory(root)
    return paths.project_scope_id(paths.canonical_path_text(str(canonical), platform), platform)


@contextmanager
def journal_lock(root, rel_path):
    directory = feedback.journal_path(root, rel_path).parent
    feedback._assert_safe_path(root, directory)
    directory.mkdir(parents=True, exist_ok=True)
    with initialization_lock(directory, create=True):
        yield


def conflict(message):
    return HTTPException(409, detail={"code": "FEEDBACK_CONFLICT", "message": message})


def invalid(message):
    return HTTPException(422, detail={"code": "FEEDBACK_INVALID", "message": message})

def retry_without_feedback():
    return HTTPException(409, detail={
        "code": "FEEDBACK_SAVE_RETRY",
        "message": "The source image or saved annotations changed. Your edits are still on the canvas. Check them, then save again without AI feedback.",
    })


def empty_confirmation_stale():
    return HTTPException(409, detail={
        "code": "EMPTY_CONFIRMATION_STALE",
        "message": "The empty-image confirmation is no longer valid. Check the image and confirm it again before recording an empty review.",
    })


def require_distinct_output(root, rel_path, images):
    # Vector exports address a target by output root and file stem.
    stem = Path(rel_path).stem.casefold()
    output = canonical_output_root(root, rel_path)
    for other in images:
        if other != rel_path and Path(other).stem.casefold() == stem and canonical_output_root(root, other) == output:
            raise conflict("Two project images share an annotation export target. Rename one image before reviewing.")


def load(root, rel_path, labels):
    try:
        journal = feedback.read_journal(root, rel_path, project_scope(root))
        image_sha = feedback.file_digest(root, rel_path)
        raw_identity = feedback.current_identity(root, rel_path, labels)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        raise conflict("Feedback provenance is unavailable. Reopen the image or check the project files.") from exc
    return journal, image_sha, raw_identity


def save_payload(root, rel_path, labels, annotation, body):
    """Prepare a pending observation without publishing any successful record."""
    request = body.feedback
    try:
        journal, image_sha, raw_identity = load(root, rel_path, labels)
    except HTTPException as error:
        if request.reviewed_empty:
            raise empty_confirmation_stale() from error
        raise
    journal_revision = feedback.revision(journal, image_sha, raw_identity, labels)
    digest = _digest_json(body.model_dump(mode="json"))
    previous = journal.observations.get(request.request_id)
    if previous:
        if previous.request_hash == digest and previous.save_id == journal.save_id and raw_identity == previous.saved_identity:
            return None
        if request.reviewed_empty:
            raise empty_confirmation_stale()
        raise conflict("That review request was already saved or its annotation changed. Refresh the image.")
    if request.expected_revision != journal_revision:
        if request.reviewed_empty:
            raise empty_confirmation_stale()
        raise conflict("The image, annotations or class map changed. Reload the image before reviewing.")
    if bool(request.proposal_id) != bool(request.decision) or (not request.decision and not request.reviewed_empty):
        raise invalid("Select a proposal and outcome or explicitly confirm an empty image.")

    if len(body.box_labels) != len(body.boxes) or len(body.polygon_labels) != len(body.polygons):
        raise invalid("Provide one explicit project class for every retained shape.")
    shapes = feedback.annotation_shapes(annotation)
    if request.reviewed_empty and shapes:
        raise invalid("A reviewed empty image cannot contain retained annotations.")
    if any(not shape.label or labels.count(shape.label) != 1 for shape in shapes):
        raise invalid("Assign all retained geometry an unambiguous project class.")
    if request.proposal_id:
        proposal = journal.proposals.get(request.proposal_id)
        if proposal is None or proposal.image_sha256 != image_sha or proposal.assignment_labels != labels:
            raise conflict("The proposal is unavailable for this image and class map.")
        if any(record.proposal_id == proposal.id for record in journal.observations.values()):
            raise conflict("This proposal already has a saved outcome.")
        try:
            feedback.validate_decision(proposal.shape, request.decision, shapes, labels)
            if request.decision.outcome == "accepted" and raw_identity:
                baseline = capture_app_output(root, rel_path, labels)
                submitted = shapes_by_kind(shapes)
                if not retained_geometry(baseline.semantics, submitted, max(baseline.size) * 2e-6):
                    raise invalid("Accepting a proposal must preserve the saved annotations. Save other edits first.")
            if request.decision.result is not None:
                confirm_shape(annotation, proposal, request.decision, shapes)
        except (ValueError, TypeError, IndexError) as exc:
            raise invalid(str(exc)) from exc

    journal.save_id = uuid4().hex
    journal.observations[request.request_id] = feedback.Observation(
        request_hash=digest, proposal_id=request.proposal_id, decision=request.decision,
        reviewed_empty=request.reviewed_empty, saved_identity=None, image_sha256=image_sha, save_id=journal.save_id,
    )
    return journal, image_sha, [request.request_id], None


def prepare_automatic(root, rel_path, labels, annotation, body):
    journal, image_sha, raw_identity = load(root, rel_path, labels)
    request = body.automatic_feedback
    payload = body.model_dump(mode="json")
    context = payload["automatic_feedback"]
    context.pop("retry_after_network_failure")
    context.pop("skip_capture")
    for field in ("unresolved_ids", "empty_revision", "class_assignments"):
        if not context[field]:
            context.pop(field)
    digest = _digest_json(payload)
    previous = journal.batch_receipts.get(request.batch_id)
    if previous is not None:
        if previous.request_hash == digest and previous.save_id == journal.save_id and raw_identity == previous.saved_identity:
            return previous
        if (previous.save_id != journal.save_id or raw_identity != previous.saved_identity
                or not request.retry_after_network_failure):
            raise retry_without_feedback()
        raise conflict("The detection was already saved. Further edits have no new AI feedback.")
    batch = journal.batches.get(request.batch_id)
    if request.reviewed_empty and (
        batch is None or (request.empty_revision or batch.annotation_revision)
        != feedback.revision(journal, image_sha, raw_identity, labels)
    ):
        raise empty_confirmation_stale()
    if batch is not None and batch.assignment_labels == labels and (
        batch.image_sha256 != image_sha
        or batch.annotation_revision != feedback.revision(journal, image_sha, raw_identity, labels)
    ):
        raise retry_without_feedback()
    if batch is None or batch.assignment_labels != labels:
        raise conflict("The annotations or image changed since Detect. Reload before saving.")
    displayed = set(request.displayed_ids)
    if not displayed <= set(batch.proposal_ids) or not (set(request.unresolved_ids) | set(request.class_assignments)) <= displayed:
        raise invalid("The displayed proposals do not belong to this detection.")
    shapes = feedback.annotation_shapes(annotation)
    if (not shapes and not request.reviewed_empty and not batch.proposal_ids and batch.before
            and (batch.inference.get("prompt") or {}).get("boxes")):
        raise HTTPException(409, detail={
            "code": "EMPTY_PROMPT_REPLACEMENT",
            "message": "Detect did not return replacement geometry. The saved prompt annotations were kept.",
        })
    # The saved annotation may gain companion boxes or collapse duplicate rows.
    # Editor identities index the submitted payload, before those transformations.
    canvas_ids = [key for key in request.canvas_ids if key is not None]
    if (len(request.canvas_ids) != len(body.boxes) + len(body.polygons)
            or len(set(canvas_ids)) != len(canvas_ids)
            or len(body.box_labels) != len(body.boxes) or len(body.polygon_labels) != len(body.polygons)):
        raise invalid("The annotation identities are out of sync.")
    if request.reviewed_empty and shapes:
        raise invalid("An empty review requires an empty annotation.")
    submitted = [
        feedback.FeedbackShape(kind=kind, label=label, geometry=geometry)
        for kind, geometries, classes in (
            ("box", body.boxes, body.box_labels), ("polygon", body.polygons, body.polygon_labels),
        )
        for geometry, label in zip(geometries, classes, strict=True)
    ]
    final = {key: shape for key, shape in zip(request.canvas_ids, submitted, strict=True) if key is not None}
    originals = {key: journal.proposals[key].shape for key in batch.proposal_ids if key in displayed}
    if any(key in final and final[key].kind != original.kind for key, original in originals.items()):
        raise invalid("A proposal identity cannot change geometry type.")
    unresolved = set(request.unresolved_ids)
    if batch.kind == "polygon":
        retained_boxes = [shape for key, shape in originals.items() if shape.kind == "box" and key in final]
        unresolved.update(
            key for key, shape in originals.items() if shape.kind == "polygon" and key not in final
            and any(box.label == shape.label and feedback._overlap(box, shape) for box in retained_boxes)
        )
    inferred = feedback.infer_outcomes(
        originals, batch.before, final, set(request.drawn_ids), labels, batch.kind,
        batch.complete_search and displayed == set(batch.proposal_ids), unresolved,
    )
    if batch.kind == "polygon":
        inferred.extend(
            (key, key, feedback.FeedbackDecision(outcome="corrected", result=final[key]))
            for key, original in originals.items()
            if original.kind == "box" and key in final and key not in request.unresolved_ids
            and final[key].key() != original.key() and labels.count(final[key].label) == 1
        )
    journal.save_id = uuid4().hex
    journal.batch_receipts[request.batch_id] = feedback.BatchReceipt(request_hash=digest, save_id=journal.save_id)
    records = []
    if request.reviewed_empty:
        inferred.append((None, None, None))
    submitted_keys = Counter(shape.key() for shape in final.values())
    saved_keys = Counter(shape.key() for shape in shapes)
    for proposal_id, target, decision in inferred:
        original = originals.get(proposal_id)
        class_assignment = None
        if original is not None and not original.label and decision.result is not None:
            class_assignment = request.class_assignments.get(proposal_id, "unknown")
            if (decision.outcome == "corrected" and class_assignment != "human"
                    and original.model_copy(update={"label": decision.result.label}).key() == decision.result.key()):
                decision = feedback.FeedbackDecision(outcome="unresolved", result=decision.result)
        if target is not None:
            key = final[target].key()
            if submitted_keys[key] != 1 or saved_keys[key] != 1:
                if proposal_id is None and decision.outcome == "missed_instance":
                    continue
                decision = feedback.FeedbackDecision(outcome="unresolved", result=decision.result)
            elif proposal_id is not None and decision.outcome in ("accepted", "corrected", "redrawn"):
                index = next(index for index, shape in enumerate(shapes) if shape.key() == key)
                existing = (annotation.box_provenance[index] if final[target].kind == "box" and body.box_provenance
                            else annotation.polygon_provenance[index - len(annotation.boxes)]
                            if final[target].kind == "polygon" and body.polygon_provenance else None)
                if existing is not None and not existing.human_confirmed:
                    existing.human_confirmed = True
                    journal.batch_receipts[request.batch_id].confirmed_ids.append(target)
        record_id = uuid4().hex
        journal.observations[record_id] = feedback.Observation(
            batch_id=request.batch_id, request_hash=digest, proposal_id=proposal_id,
            decision=decision, reviewed_empty=decision is None, saved_identity=None,
            class_assignment=class_assignment,
            image_sha256=image_sha, save_id=journal.save_id,
        )
        records.append(record_id)
    return journal, image_sha, records, request.batch_id


def confirm_shape(annotation, proposal, decision, shapes):
    matches = [index for index, shape in enumerate(shapes) if shape.key() == decision.result.key()]
    if len(matches) != 1:
        raise invalid("The retained geometry matches more than one shape. Resolve duplicate annotations first.")
    stamp_shape(annotation, proposal, decision, matches[0])


def stamp_shape(annotation, proposal, decision, index):
    runtime = proposal.inference["runner"]
    provenance = AnnotationProvenance(
        origin="manual" if decision.outcome == "redrawn" else "ai",
        ai_assisted=True, model_id=runtime["model"], model_version=runtime.get("version_id"),
        initial_score=proposal.score, human_modified=decision.outcome != "accepted", human_confirmed=True,
    )
    if decision.result.kind == "box":
        annotation.box_provenance[index] = provenance
    else:
        annotation.polygon_provenance[index - len(annotation.boxes)] = provenance


def shapes_by_kind(shapes):
    grouped = {"boxes": [], "polygons": []}
    for shape in shapes:
        grouped["boxes" if shape.kind == "box" else "polygons"].append(shape.model_dump(mode="json"))
    return grouped


def retained_geometry(expected, actual, tolerance):
    def flatten(kind, row):
        if kind == "boxes":
            x1, y1, x2, y2 = row["geometry"]
            return min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)
        return tuple(value for point in _canonical_ring(row["geometry"]) for value in point)

    for kind in ("boxes", "polygons"):
        # Existing app-output readers quantize detection coordinates to integer pixels.
        coordinate_tolerance = (1.0 if kind == "boxes" else 0.0) + tolerance
        candidates = [(row["label"], flatten(kind, row)) for row in actual[kind]]
        for row in expected[kind]:
            original = flatten(kind, row)
            for index, (label, coordinates) in enumerate(candidates):
                if (label == row["label"] and len(coordinates) == len(original)
                        and all(abs(left - right) <= coordinate_tolerance for left, right in zip(original, coordinates))):
                    del candidates[index]
                    break
            else:
                return False
    return True


def stage_review(staged, rel_path, labels, prepared, annotation, flags, clear_outputs):
    journal, image_sha, request_ids, batch_id = prepared
    records = [journal.observations[key] for key in request_ids]
    reviewed_empty = any(record.reviewed_empty for record in records)
    if feedback.file_digest(staged, rel_path) != image_sha:
        raise conflict("The source image changed during save. Reload before reviewing.")
    if not reviewed_empty and not annotation.boxes and not annotation.polygons:
        # A proposal-only rejection must not publish an image-level negative.
        clear_outputs(staged)
        content_record_path(staged, rel_path).unlink(missing_ok=True)
        feedback.write_journal(feedback.journal_path(staged, rel_path), journal)
        return None
    if reviewed_empty:
        selected_yolo = []
        if flags["export_yolo_bbox"]:
            selected_yolo.append("bbox")
        if flags["export_yolo_seg"]:
            selected_yolo.append("mask")
        if not selected_yolo:
            raise invalid("Select a YOLO annotation format to persist an explicitly reviewed empty image.")
        for kind in selected_yolo:
            target = canonical_output_root(staged, rel_path) / kind / "yolo" / (Path(rel_path).stem + ".txt")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(b"")
        synchronize_produced_app_output(staged, rel_path, labels)
    try:
        captured = capture_app_output(staged, rel_path, labels)
        submitted = shapes_by_kind(feedback.annotation_shapes(annotation))
        if (captured.identity.invalid_labels
                or not retained_geometry(submitted, captured.semantics, max(captured.size) * 2e-6)
                or (reviewed_empty and captured.identity.annotation_count)):
            raise ValueError("Selected export formats changed or dropped reviewed geometry.")
    except ValueError as exc:
        if batch_id is None or reviewed_empty:
            raise invalid("Select annotation formats that preserve the full reviewed result.") from exc
        for record in records:
            record.decision = feedback.FeedbackDecision(
                outcome="unresolved", result=record.decision.result if record.decision else None,
            )
    else:
        if batch_id is not None:
            journal.batch_receipts[batch_id].saved_identity = captured.identity.raw_identity_digest
            journal.batch_receipts[batch_id].final_annotation = captured.semantics
        for record in records:
            record.saved_identity = captured.identity.raw_identity_digest
            if batch_id is None:
                record.final_annotation = captured.semantics
    feedback.write_journal(feedback.journal_path(staged, rel_path), journal)
    if records and all(record.saved_identity is None for record in records):
        return "Annotations saved. AI feedback could not be verified in the selected export formats."


def add_proposals(root, rel_path, labels, encoded, shapes, runtime, expected_revision):
    journal, image_sha, raw_identity = load(root, rel_path, labels)
    if image_sha != hashlib.sha256(encoded).hexdigest():
        raise conflict("The image changed during inference. Generate new proposals.")
    predicted_revision = feedback.revision(journal, image_sha, raw_identity, labels)
    if predicted_revision != expected_revision:
        raise conflict("The annotation changed during inference. Generate new proposals.")
    ids = []
    for shape, score in shapes:
        proposal = feedback.Proposal(
            image_sha256=image_sha, annotation_revision=predicted_revision, shape=shape,
            inference=runtime, assignment_labels=labels, score=score,
        )
        journal.proposals[proposal.id] = proposal
        ids.append(proposal.id)
    if ids:
        feedback.write_journal(feedback.journal_path(root, rel_path), journal)
    return ids


def add_detection(root, rel_path, labels, encoded, shapes, runtime, expected_revision, context):
    journal, image_sha, raw_identity = load(root, rel_path, labels)
    if (image_sha != hashlib.sha256(encoded).hexdigest()
            or expected_revision != feedback.revision(journal, image_sha, raw_identity, labels)):
        raise conflict("The image or annotations changed during Detect.")
    ids = []
    for shape, score in shapes:
        proposal = feedback.Proposal(
            image_sha256=image_sha, annotation_revision=expected_revision, shape=shape,
            inference=runtime, assignment_labels=labels, score=score,
        )
        journal.proposals[proposal.id] = proposal
        ids.append(proposal.id)
    batch_id = uuid4().hex
    kind = "polygon" if (any(shape.kind == "polygon" for shape, _ in shapes)
                         or "seg" in (runtime["runner"].get("task") or "").casefold()) else "box"
    journal.schema_version = 3
    journal.batches[batch_id] = feedback.InferenceBatch(
        image_sha256=image_sha, annotation_revision=expected_revision, proposal_ids=ids,
        before=context.before, inference=runtime, assignment_labels=labels, kind=kind,
        complete_search=context.complete_search and runtime.get("prompt") is None,
    )
    feedback.write_journal(feedback.journal_path(root, rel_path), journal)
    return ids, batch_id


def read_state(root, rel_path, labels):
    try:
        journal, image_sha, raw_identity = load(root, rel_path, labels)
    except HTTPException:
        return {"revision": None, "status": "unavailable", "proposals": [], "observations": []}
    state = feedback.feedback_state(journal, image_sha, raw_identity, labels)
    lifecycle = AppOutputLifecycle(root, labels).status(rel_path) if state["observations"] else None
    for observation in state["observations"]:
        proposal = journal.proposals.get(observation["proposal_id"])
        batch = journal.batches.get(observation["batch_id"])
        inference = proposal.inference if proposal else batch.inference if batch and observation["decision"] else None
        runtime = inference.get("runner", {}) if inference else {}
        approved = bool(observation["current"] and lifecycle and lifecycle.eligible
                        and (observation["reviewed_empty"] or lifecycle.annotation_count))
        observation["training_approval_current"] = approved
        outcome = (observation["decision"] or {}).get("outcome")
        class_unverified = (
            proposal is not None and not proposal.shape.label and outcome == "corrected"
            and observation["class_assignment"] != "human"
        )
        # Older journals can contain a rejected duplicate next to its retained instance.
        retained = observation["final_annotation"] if outcome == "rejected" and proposal else None
        retained_duplicate = bool(retained and any(
            row["label"] == proposal.shape.label and feedback._overlap(
                proposal.shape, feedback.FeedbackShape(kind=kind, label=row["label"], geometry=row["geometry"]),
            )
            for kind, field in (("box", "boxes"), ("polygon", "polygons"))
            for row in retained.get(field, [])
        ))
        if outcome == "unresolved" or retained_duplicate or class_unverified:
            state_code = "unresolved"
        elif not observation["saved_identity"]:
            state_code = "unlabelled"
        elif not observation["current"]:
            state_code = "stale"
        elif inference and runtime.get("preview"):
            state_code = "preview"
        elif inference and not runtime.get("checkpoint_sha256"):
            state_code = "checkpoint_unverified"
        elif not approved:
            state_code = "approval_required"
        else:
            state_code = "verified"
        observation["evidence_status"] = state_code
        observation["eligible"] = state_code == "verified"
    return state
