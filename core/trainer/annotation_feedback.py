"""Versioned observations attached to canonical annotation output."""

from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import stat
from typing import Annotated, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .class_map_identity import RawOutputValidationError, _digest_json
from .output_identity import _assert_safe_path, _canonical_ring, normalize_rel_path
from .readiness import AppOutputLifecycle, canonical_output_root, content_record_key

Digest = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]
RecordId = Annotated[str, Field(pattern=r"^[a-f0-9]{32}$")]
CanvasId = Annotated[str, Field(pattern=r"^[a-f0-9-]{32,36}$")]


class FeedbackShape(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    kind: Literal["box", "polygon"]
    label: str
    geometry: list[float] | list[list[float]]

    @model_validator(mode="after")
    def validate_geometry(self):
        if self.kind == "polygon":
            if any(not isinstance(point, list) or len(point) != 2 for point in self.geometry):
                raise ValueError("A proposal polygon requires coordinate pairs.")
            points = _canonical_ring(self.geometry)
            if not math.fsum(
                x1 * y2 - y1 * x2
                for (x1, y1), (x2, y2) in zip(points, points[1:] + points[:1], strict=True)
            ):
                raise ValueError("A proposal polygon requires nonzero area.")
        else:
            if len(self.geometry) != 4 or any(isinstance(value, list) for value in self.geometry):
                raise ValueError("A proposal box requires four coordinates.")
            x1, y1, x2, y2 = self.geometry
            if x1 == x2 or y1 == y2:
                raise ValueError("A proposal box requires nonzero area.")
        return self

    def key(self):
        if self.kind == "polygon":
            geometry = _canonical_ring(self.geometry)
        else:
            x1, y1, x2, y2 = self.geometry
            geometry = [min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)]
        return _digest_json([self.kind, self.label, geometry])


class FeedbackDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")
    outcome: Literal["accepted", "corrected", "redrawn", "rejected", "missed_instance", "unresolved"]
    result: FeedbackShape | None = None


class FeedbackSave(BaseModel):
    model_config = ConfigDict(extra="forbid")
    request_id: RecordId
    expected_revision: Digest
    proposal_id: RecordId | None = None
    decision: FeedbackDecision | None = None
    reviewed_empty: bool = False


class DetectContext(BaseModel):
    model_config = ConfigDict(extra="forbid")
    before: dict[CanvasId, FeedbackShape] = Field(max_length=5000)
    complete_search: bool


class AutomaticFeedbackSave(BaseModel):
    model_config = ConfigDict(extra="forbid")
    batch_id: RecordId
    displayed_ids: list[RecordId] = Field(max_length=5000)
    canvas_ids: list[CanvasId | None] = Field(max_length=5000)
    drawn_ids: list[CanvasId] = Field(max_length=5000)
    reviewed_empty: bool = False
    unresolved_ids: list[RecordId] = Field(default_factory=list, max_length=5000)
    skip_capture: bool = False
    retry_after_network_failure: bool = False
    empty_revision: Digest | None = None
    class_assignments: dict[RecordId, Literal["default", "human"]] = Field(default_factory=dict, max_length=5000)


class InferenceBatch(BaseModel):
    model_config = ConfigDict(extra="forbid")
    image_sha256: Digest
    annotation_revision: Digest
    proposal_ids: list[RecordId]
    before: dict[CanvasId, FeedbackShape]
    inference: dict
    assignment_labels: list[str]
    kind: Literal["box", "polygon"]
    complete_search: bool


class BatchReceipt(BaseModel):
    model_config = ConfigDict(extra="forbid")
    request_hash: Digest
    save_id: RecordId
    saved_identity: Digest | None = None
    final_annotation: dict | None = None
    confirmed_ids: list[CanvasId] = Field(default_factory=list)


class Proposal(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: RecordId = Field(default_factory=lambda: uuid4().hex)
    image_sha256: Digest
    annotation_revision: Digest
    shape: FeedbackShape
    inference: dict
    assignment_labels: list[str]
    score: float | None = None


class Observation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    request_hash: Digest
    proposal_id: RecordId | None
    decision: FeedbackDecision | None
    reviewed_empty: bool
    saved_identity: Digest | None
    image_sha256: Digest
    final_annotation: dict | None = None
    save_id: RecordId
    batch_id: RecordId | None = None
    class_assignment: Literal["default", "human", "unknown"] | None = None


class FeedbackJournal(BaseModel):
    model_config = ConfigDict(extra="forbid")
    schema_version: Literal[1, 2, 3] = 1
    project_scope: Digest
    image: str
    save_id: RecordId | None = None
    proposals: dict[RecordId, Proposal] = Field(default_factory=dict)
    observations: dict[RecordId, Observation] = Field(default_factory=dict)
    batches: dict[RecordId, InferenceBatch] = Field(default_factory=dict)
    batch_receipts: dict[RecordId, BatchReceipt] = Field(default_factory=dict)


def validate_decision(original, decision, final_shapes, class_labels):
    shapes = Counter(shape.key() for shape in final_shapes)
    original_key = original.key()
    result = decision.result
    if decision.outcome == "rejected":
        if result is not None or any(
            shape.label == original.label and _overlap(original, shape)
            for shape in final_shapes
        ):
            raise ValueError("Remove the proposal geometry or choose a retained outcome.")
        return
    if result is None or result.kind != original.kind or not shapes[result.key()]:
        raise ValueError("Select exactly one retained shape of the proposal's geometry type.")
    if not result.label or list(class_labels).count(result.label) != 1:
        raise ValueError("Assign the retained shape an unambiguous project class.")
    if decision.outcome in ("missed_instance", "unresolved"):
        raise ValueError("This outcome requires automatic inference evidence.")
    unchanged = original_key == result.key()
    if decision.outcome == "accepted" and not unchanged:
        raise ValueError("Acceptance requires the original geometry and class. Use Corrected for edits.")
    if decision.outcome == "redrawn" and original.model_copy(update={"label": result.label}).key() == result.key():
        raise ValueError("A redraw requires replacement geometry. Use Corrected for a class change.")
    if decision.outcome != "accepted" and (unchanged or shapes[original_key]):
        raise ValueError("Replace the proposal geometry or class before recording an edit.")


def annotation_shapes(annotation):
    return [
        FeedbackShape(kind=kind, label=label, geometry=geometry)
        for kind, geometries, labels in (
            ("box", annotation.boxes, annotation.labels),
            ("polygon", annotation.polygons, annotation.polygon_labels),
        )
        for geometry, label in zip(geometries, labels, strict=True)
    ]


def _bounds(shape):
    if shape.kind == "box":
        x1, y1, x2, y2 = shape.geometry
        return min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)
    x, y = zip(*shape.geometry)
    return min(x), min(y), max(x), max(y)


def _overlap(left, right):
    a, b = _bounds(left), _bounds(right)
    width = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    intersection = width * height
    if not intersection:
        return 0.0
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersection
    return intersection / union


def _replacement_overlap(left, right):
    overlap = _overlap(left, right)
    if left.kind == "box" or overlap < 0.45:
        return overlap

    import cv2
    import numpy as np

    a, b = _bounds(left), _bounds(right)
    origin = np.array([min(a[0], b[0]), min(a[1], b[1])])
    extent = np.array([max(a[2], b[2]), max(a[3], b[3])]) - origin
    masks = []
    for shape in (left, right):
        points = np.rint((np.array(shape.geometry) - origin) * (255 / extent)).astype(np.int32)
        mask = np.zeros((256, 256), dtype=np.uint8)
        cv2.fillPoly(mask, [points], 1)
        masks.append(mask)
    return np.count_nonzero(masks[0] & masks[1]) / np.count_nonzero(masks[0] | masks[1])


def infer_outcomes(originals, before, final, drawn_ids, labels, kind, complete_search, unresolved_ids=()):
    """Infer outcomes from editor identities and independently recorded draw operations."""
    originals = {key: shape for key, shape in originals.items() if shape.kind == kind}
    before = {key: shape for key, shape in before.items() if shape.kind == kind}
    original_keys = {key: shape.key() for key, shape in originals.items()}
    counts = Counter(original_keys.values())
    baseline_keys = {shape.key() for shape in before.values()}
    redundant = {key for key, digest in original_keys.items() if digest in baseline_keys or counts[digest] > 1}
    removed = {key: shape for key, shape in originals.items() if key not in final and key not in unresolved_ids}
    additions = {
        key: shape for key, shape in final.items()
        if key in drawn_ids and key not in before and key not in originals and shape.kind == kind
    }
    original_context = list(before.values()) + list(originals.values())
    nearby = {key: [other for other, candidate in removed.items() if _overlap(shape, candidate)]
              for key, shape in additions.items()}
    competition = Counter(other for candidates in nearby.values() for other in candidates)
    outcomes = []
    handled = set()
    def unresolved(proposal_id):
        outcomes.append((proposal_id, None, FeedbackDecision(outcome="unresolved")))

    for key, shape in originals.items():
        if key in unresolved_ids:
            unresolved(key)
            continue
        retained = final.get(key)
        if (key not in redundant and retained is not None and retained.kind == kind
                and retained.label and labels.count(retained.label) == 1):
            outcome = "accepted" if retained.key() == original_keys[key] else "corrected"
            outcomes.append((key, key, FeedbackDecision(outcome=outcome, result=retained)))
    for key, shape in additions.items():
        candidates = nearby[key]
        if not shape.label or labels.count(shape.label) != 1:
            continue
        if len(candidates) == 1:
            other = candidates[0]
            original = removed[other]
            if (other not in redundant and competition[other] == 1 and original.label == shape.label
                    and original.key() != shape.key() and _replacement_overlap(original, shape) >= 0.45
                    and not any(_overlap(shape, baseline) for baseline in before.values())
                    and not any(_overlap(shape, value) for identity, value in originals.items() if identity != other)):
                outcomes.append((other, key, FeedbackDecision(outcome="redrawn", result=shape)))
                handled.add(other)
        elif complete_search and not candidates and not any(_overlap(shape, value) for value in original_context):
            duplicates = any(
                other != key and value.kind == kind and value.label == shape.label and _overlap(shape, value)
                for other, value in final.items()
            )
            outcome = "unresolved" if duplicates else "missed_instance"
            outcomes.append((None, key, FeedbackDecision(outcome=outcome, result=shape)))
    for key, shape in removed.items():
        if key in handled:
            continue
        retained_overlap = any(
            candidate.label == shape.label and _overlap(shape, candidate)
            for candidate in final.values()
        )
        if key in redundant or competition[key] or retained_overlap or not shape.label or labels.count(shape.label) != 1:
            unresolved(key)
        else:
            outcomes.append((key, None, FeedbackDecision(outcome="rejected")))
    return outcomes


def journal_relative_path(rel_path):
    return Path("trainer", "feedback", content_record_key(rel_path) + ".json")


def journal_path(root, rel_path):
    return canonical_output_root(root, rel_path) / journal_relative_path(rel_path)


def _file_info(root, path):
    info = _assert_safe_path(root, path)
    if info is not None and (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1):
        raise ValueError("Feedback requires an ordinary, unlinked file.")
    return info


def _file_state(info):
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_nlink


def _read_file(root, path, *, limit=None):
    before = _file_info(root, path)
    if before is None:
        return None
    if limit is not None and before.st_size > limit:
        raise ValueError("Feedback data exceeds the supported size.")
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0))
    with os.fdopen(fd, "rb") as handle:
        if _file_state(os.fstat(fd)) != _file_state(before):
            raise ValueError("Feedback input was replaced before reading.")
        encoded = handle.read() if limit is None else handle.read(limit + 1)
        after = _file_info(root, path)
        if (after is None or _file_state(after) != _file_state(before)
                or _file_state(os.fstat(fd)) != _file_state(before) or len(encoded) != before.st_size):
            raise ValueError("Feedback input changed during reading.")
    return encoded


def image_bytes(root, rel_path):
    encoded = _read_file(root, root / normalize_rel_path(rel_path))
    if encoded is None:
        raise ValueError("Image is unavailable.")
    return encoded


def file_digest(root, rel_path):
    return hashlib.sha256(image_bytes(root, rel_path)).hexdigest()


def read_journal(root, rel_path, scope):
    path = journal_path(root, rel_path)
    rel_path = normalize_rel_path(rel_path)
    encoded = _read_file(root, path, limit=32 * 1024 * 1024)
    if encoded is None:
        return FeedbackJournal(project_scope=scope, image=rel_path)
    envelope = json.loads(encoded)
    payload = envelope["journal"]
    if _digest_json(payload) != envelope["sha256"]:
        raise ValueError("Feedback data failed its integrity check.")
    for batch in payload.get("batches", {}).values():
        shared = ("assignment_labels", "inference", "image_sha256", "annotation_revision")
        for key in batch["proposal_ids"]:
            proposal = payload["proposals"][key]
            for field in shared:
                if proposal.setdefault(field, batch[field]) != batch[field]:
                    raise ValueError("Proposal provenance differs from its inference batch.")
    journal = FeedbackJournal.model_validate(payload)
    if journal.project_scope != scope or journal.image != rel_path:
        raise ValueError("Feedback belongs to a different project or image.")
    if any(key != proposal.id for key, proposal in journal.proposals.items()):
        raise ValueError("Feedback proposal identifiers are inconsistent.")
    if any(item.proposal_id is not None and item.proposal_id not in journal.proposals
           for item in journal.observations.values()):
        raise ValueError("Feedback references a missing proposal.")
    if (any(item.batch_id is not None and item.batch_id not in journal.batches for item in journal.observations.values())
            or not journal.batch_receipts.keys() <= journal.batches.keys()
            or any(not set(batch.proposal_ids) <= journal.proposals.keys() for batch in journal.batches.values())):
        raise ValueError("Feedback references a missing inference batch or proposal.")
    return journal


def write_journal(path, journal):
    from tempfile import NamedTemporaryFile

    path.parent.mkdir(parents=True, exist_ok=True)
    data = journal.model_dump(mode="json")
    for batch in data["batches"].values() if journal.schema_version == 3 else ():
        for key in batch["proposal_ids"]:
            proposal = data["proposals"][key]
            for field in ("assignment_labels", "inference", "image_sha256", "annotation_revision"):
                if proposal[field] != batch[field]:
                    raise ValueError("Proposal provenance differs from its inference batch.")
                del proposal[field]
    serialized = json.dumps({"journal": data, "sha256": _digest_json(data)}, allow_nan=False, separators=(",", ":"))
    if len(serialized.encode("utf-8")) > 32 * 1024 * 1024:
        raise ValueError("Feedback data exceeds the supported size.")
    with NamedTemporaryFile(dir=path.parent, delete=False) as pending:
        temporary = Path(pending.name)
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            handle.write(serialized)
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def current_identity(root, rel_path, labels):
    try:
        return AppOutputLifecycle(root, labels).current_identity(rel_path).raw_identity_digest
    except RawOutputValidationError as exc:
        if exc.code != "missing_output":
            raise
        return None


def revision(journal, image_sha, raw_identity, labels):
    return _digest_json([
        journal.project_scope, journal.image, journal.save_id, image_sha, raw_identity, labels,
    ])


def feedback_state(journal, image_sha, raw_identity, labels):
    reviewed = {record.proposal_id for record in journal.observations.values()}
    observations = []
    for request_id, record in journal.observations.items():
        current = bool(raw_identity and record.saved_identity == raw_identity
                       and record.image_sha256 == image_sha and record.save_id == journal.save_id)
        payload = record.model_dump(mode="json")
        receipt = journal.batch_receipts.get(record.batch_id)
        if receipt is not None:
            payload["final_annotation"] = receipt.final_annotation
        observations.append({"request_id": request_id, **payload, "current": current})
    return {
        "revision": revision(journal, image_sha, raw_identity, labels),
        "status": "available" if journal.proposals or journal.batches or observations else "unknown",
        "batches": {key: item.model_dump(mode="json", exclude={"before"}) for key, item in journal.batches.items()},
        "proposals": [
            {
                **item.model_dump(mode="json"),
                "reviewed": item.id in reviewed,
                "available": item.image_sha256 == image_sha and item.assignment_labels == labels,
            }
            for item in journal.proposals.values()
        ],
        "observations": observations,
    }


def read_state(root, rel_path, labels, scope):
    try:
        journal = read_journal(root, rel_path, scope)
        image_sha = file_digest(root, rel_path)
        raw_identity = current_identity(root, rel_path, labels)
    except (OSError, ValueError, TypeError, KeyError):
        return {"revision": None, "status": "unavailable", "proposals": [], "observations": []}
    state = feedback_state(journal, image_sha, raw_identity, labels)
    lifecycle = AppOutputLifecycle(root, labels).status(rel_path) if state["observations"] else None
    _apply_eligibility(state, journal, lifecycle)
    return state


def state_for_verified_output(journal, image_sha, lifecycle, labels):
    """Use current approved identity captured by the caller under the dataset lock."""
    state = feedback_state(journal, image_sha, lifecycle.current_raw_identity, labels)
    _apply_eligibility(state, journal, lifecycle)
    return state


def _apply_eligibility(state, journal, lifecycle):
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
            row["label"] == proposal.shape.label and _overlap(
                proposal.shape, FeedbackShape(kind=kind, label=row["label"], geometry=row["geometry"]),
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
