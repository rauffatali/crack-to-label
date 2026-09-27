"""Pending AI proposal snapshots and conservative feedback-state inference.

The existing Crack-to-Label frontend does not need to carry MIIRAG identifiers.
Instead, the backend records the latest AI proposal for an image together with
its pre-prediction annotation state. After a successful annotation save, the
saved state can be compared with these snapshots to infer a feedback outcome.

The inference deliberately returns ``None`` when the edit cannot be classified
safely. Ambiguous sessions must not become training examples automatically.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence
from uuid import uuid4

from .domain import FeedbackOutcome
from .workspace_lock import shared_workspace_lock


@dataclass(frozen=True)
class AnnotationSnapshot:
    """Model/UI-independent geometry snapshot used by MIIRAG comparisons."""

    boxes: tuple[tuple[float, float, float, float], ...] = ()
    box_labels: tuple[str, ...] = ()
    polygons: tuple[tuple[tuple[float, float], ...], ...] = ()
    polygon_labels: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if len(self.box_labels) != len(self.boxes):
            raise ValueError("box_labels length must match boxes length.")
        if len(self.polygon_labels) != len(self.polygons):
            raise ValueError("polygon_labels length must match polygons length.")

    @property
    def is_empty(self) -> bool:
        """Return whether the snapshot contains no annotation geometry."""

        return not self.boxes and not self.polygons

    def to_dict(self) -> dict[str, Any]:
        return {
            "boxes": [list(box) for box in self.boxes],
            "box_labels": list(self.box_labels),
            "polygons": [[list(point) for point in polygon] for polygon in self.polygons],
            "polygon_labels": list(self.polygon_labels),
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "AnnotationSnapshot":
        """Build a validated snapshot from JSON-compatible geometry."""

        boxes = []
        for raw in value.get("boxes", []) or []:
            if not isinstance(raw, (list, tuple)) or len(raw) < 4:
                raise ValueError("Each box must contain at least four coordinates.")
            boxes.append(tuple(float(raw[index]) for index in range(4)))

        polygons = []
        for raw_polygon in value.get("polygons", []) or []:
            points = []
            for raw_point in raw_polygon or []:
                if not isinstance(raw_point, (list, tuple)) or len(raw_point) < 2:
                    raise ValueError("Each polygon point must contain x and y coordinates.")
                points.append((float(raw_point[0]), float(raw_point[1])))
            if len(points) < 3:
                raise ValueError("Each polygon must contain at least three points.")
            polygons.append(tuple(points))

        box_labels = _normalise_labels(value.get("box_labels", []), len(boxes))
        polygon_labels = _normalise_labels(value.get("polygon_labels", []), len(polygons))
        return cls(
            boxes=tuple(boxes),
            box_labels=box_labels,
            polygons=tuple(polygons),
            polygon_labels=polygon_labels,
        )

    @classmethod
    def from_geometry(
        cls,
        *,
        boxes: Sequence[Sequence[float]] | None = None,
        box_labels: Sequence[str] | None = None,
        polygons: Sequence[Sequence[Sequence[float]]] | None = None,
        polygon_labels: Sequence[str] | None = None,
    ) -> "AnnotationSnapshot":
        """Convenience constructor for prediction or annotation API data."""

        return cls.from_dict(
            {
                "boxes": list(boxes or []),
                "box_labels": list(box_labels or []),
                "polygons": list(polygons or []),
                "polygon_labels": list(polygon_labels or []),
            }
        )


@dataclass(frozen=True)
class PendingProposal:
    """Latest unresolved AI proposal for one image annotation session.

    Empty proposals are valid. In Human Loop review, an empty proposal means the
    active model predicted no crack. Saving no geometry can therefore validate a
    correct negative, while drawing missed geometry becomes Redrawn feedback.
    """

    feedback_session_id: str
    proposal_id: str
    image_id: str
    model_version: str
    created_at: datetime
    before_annotation: AnnotationSnapshot
    initial_proposal: AnnotationSnapshot
    metadata: Mapping[str, Any]

    def __post_init__(self) -> None:
        for field_name in ("feedback_session_id", "proposal_id", "image_id", "model_version"):
            if not str(getattr(self, field_name) or "").strip():
                raise ValueError(f"{field_name} must not be empty.")

    @classmethod
    def create(
        cls,
        *,
        image_id: str,
        model_version: str,
        created_at: datetime,
        before_annotation: AnnotationSnapshot,
        initial_proposal: AnnotationSnapshot,
        metadata: Mapping[str, Any] | None = None,
        feedback_session_id: str | None = None,
        proposal_id: str | None = None,
    ) -> "PendingProposal":
        """Create a proposal with generated stable identifiers when omitted."""

        return cls(
            feedback_session_id=feedback_session_id or f"feedback-{uuid4().hex}",
            proposal_id=proposal_id or f"proposal-{uuid4().hex}",
            image_id=image_id,
            model_version=model_version,
            created_at=created_at,
            before_annotation=before_annotation,
            initial_proposal=initial_proposal,
            metadata=dict(metadata or {}),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "feedback_session_id": self.feedback_session_id,
            "proposal_id": self.proposal_id,
            "image_id": self.image_id,
            "model_version": self.model_version,
            "created_at": self.created_at.isoformat(),
            "before_annotation": self.before_annotation.to_dict(),
            "initial_proposal": self.initial_proposal.to_dict(),
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "PendingProposal":
        return cls(
            feedback_session_id=str(value["feedback_session_id"]),
            proposal_id=str(value["proposal_id"]),
            image_id=str(value["image_id"]),
            model_version=str(value["model_version"]),
            created_at=datetime.fromisoformat(str(value["created_at"])),
            before_annotation=AnnotationSnapshot.from_dict(dict(value["before_annotation"])),
            initial_proposal=AnnotationSnapshot.from_dict(dict(value["initial_proposal"])),
            metadata=dict(value.get("metadata") or {}),
        )


@dataclass(frozen=True)
class OutcomeInference:
    """Result of comparing a pending proposal with the final saved annotation."""

    outcome: FeedbackOutcome | None
    reason: str


class PendingProposalStore:
    """Persist at most one unresolved proposal per image.

    Re-running prediction for the same image replaces the unresolved proposal.
    Independently reconstructed capture middleware instances share the same
    workspace lock so one request cannot overwrite another request's proposal.
    """

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.path = self.root / "pending_proposals.json"
        self._lock = shared_workspace_lock(self.root, component="proposals")

    def _load(self) -> dict[str, PendingProposal]:
        if not self.path.exists():
            return {}
        with self.path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        if not isinstance(payload, dict):
            raise ValueError("Pending proposal store must be a JSON object.")
        return {
            str(image_id): PendingProposal.from_dict(dict(value))
            for image_id, value in payload.items()
        }

    def _save(self, proposals: Mapping[str, PendingProposal]) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(".json.tmp")
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(
                {image_id: proposal.to_dict() for image_id, proposal in proposals.items()},
                handle,
                indent=2,
                sort_keys=True,
            )
            handle.write("\n")
        temporary.replace(self.path)

    def put(self, proposal: PendingProposal) -> PendingProposal | None:
        """Store a proposal and return the previous unresolved proposal, if any."""

        with self._lock:
            proposals = self._load()
            previous = proposals.get(proposal.image_id)
            proposals[proposal.image_id] = proposal
            self._save(proposals)
            return previous

    def get(self, image_id: str) -> PendingProposal | None:
        """Return the unresolved proposal for an image without consuming it."""

        with self._lock:
            return self._load().get(str(image_id))

    def pop(self, image_id: str) -> PendingProposal | None:
        """Consume and remove the unresolved proposal for an image."""

        with self._lock:
            proposals = self._load()
            proposal = proposals.pop(str(image_id), None)
            if proposal is not None:
                self._save(proposals)
            return proposal

    def clear(self) -> int:
        """Remove all unresolved proposals while preserving completed feedback."""

        with self._lock:
            proposals = self._load()
            count = len(proposals)
            self.path.unlink(missing_ok=True)
            return count


def infer_feedback_outcome(
    pending: PendingProposal,
    final_annotation: AnnotationSnapshot,
    *,
    coordinate_tolerance: float = 1.0,
    overlap_threshold: float = 0.20,
) -> OutcomeInference:
    """Infer Accepted/Corrected/Rejected/Redrawn from before/proposal/final states.

    For segmentation predictions that expose both polygons and boxes, both
    representations are considered. This prevents a visible box edit from being
    silently classified as Accepted merely because the polygon was unchanged.
    """

    if coordinate_tolerance < 0:
        raise ValueError("coordinate_tolerance cannot be negative.")
    if not 0 <= overlap_threshold <= 1:
        raise ValueError("overlap_threshold must be between 0 and 1.")

    if pending.initial_proposal.is_empty:
        if _snapshots_equal(pending.before_annotation, final_annotation, coordinate_tolerance):
            return OutcomeInference(
                FeedbackOutcome.ACCEPTED,
                "The model predicted no new geometry and the reviewer kept the annotation unchanged.",
            )
        added = any(
            _subtract_items(
                _items(final_annotation, kind),
                _items(pending.before_annotation, kind),
                coordinate_tolerance,
            )
            for kind in ("polygon", "box")
        )
        if added:
            return OutcomeInference(
                FeedbackOutcome.REDRAWN,
                "The model predicted no geometry and the reviewer supplied missed annotation geometry.",
            )
        return OutcomeInference(
            None,
            "The model predicted no geometry, but the saved change only removed pre-existing annotation and cannot be attributed safely.",
        )

    kinds = [
        kind
        for kind, present in (
            ("polygon", bool(pending.initial_proposal.polygons)),
            ("box", bool(pending.initial_proposal.boxes)),
        )
        if present
    ]
    outcomes = [
        _infer_geometry_kind(
            pending,
            final_annotation,
            kind=kind,
            coordinate_tolerance=coordinate_tolerance,
            overlap_threshold=overlap_threshold,
        )
        for kind in kinds
    ]

    values = [item.outcome for item in outcomes]
    if all(value is FeedbackOutcome.ACCEPTED for value in values):
        return OutcomeInference(
            FeedbackOutcome.ACCEPTED,
            "Saved geometry matches every AI proposal representation after removing pre-existing annotations.",
        )
    if all(value is FeedbackOutcome.REJECTED for value in values):
        return OutcomeInference(
            FeedbackOutcome.REJECTED,
            "Final annotation contains none of the proposed geometry beyond the pre-prediction state.",
        )
    if len(values) == 1:
        return outcomes[0]
    if FeedbackOutcome.CORRECTED in values:
        return OutcomeInference(
            FeedbackOutcome.CORRECTED,
            "At least one proposal representation was edited while the overall prediction was retained.",
        )
    if FeedbackOutcome.ACCEPTED in values:
        return OutcomeInference(
            FeedbackOutcome.CORRECTED,
            "One proposal representation was retained while another was changed or removed.",
        )
    if FeedbackOutcome.REDRAWN in values:
        return OutcomeInference(
            FeedbackOutcome.REDRAWN,
            "The saved annotation substantially replaces the proposed geometry across the available representations.",
        )
    return OutcomeInference(
        FeedbackOutcome.CORRECTED,
        "The saved annotation differs from the proposal across multiple representations.",
    )


def _infer_geometry_kind(
    pending: PendingProposal,
    final_annotation: AnnotationSnapshot,
    *,
    kind: str,
    coordinate_tolerance: float,
    overlap_threshold: float,
) -> OutcomeInference:
    before_items = _items(pending.before_annotation, kind)
    proposal_items = _items(pending.initial_proposal, kind)
    final_items = _items(final_annotation, kind)
    residual = _subtract_items(final_items, before_items, coordinate_tolerance)

    if not residual:
        return OutcomeInference(
            FeedbackOutcome.REJECTED,
            f"Final {kind} annotation contains no proposed geometry beyond the pre-prediction state.",
        )
    if _collections_equal(residual, proposal_items, coordinate_tolerance):
        return OutcomeInference(
            FeedbackOutcome.ACCEPTED,
            f"Saved {kind} geometry matches the AI proposal.",
        )

    best_overlap = 0.0
    for final_item in residual:
        for proposal_item in proposal_items:
            if final_item[0] != proposal_item[0]:
                continue
            best_overlap = max(best_overlap, _item_overlap(final_item, proposal_item, kind))

    if best_overlap >= overlap_threshold:
        return OutcomeInference(
            FeedbackOutcome.CORRECTED,
            f"Saved {kind} geometry differs from the proposal but overlaps it ({best_overlap:.3f}).",
        )
    return OutcomeInference(
        FeedbackOutcome.REDRAWN,
        f"Saved {kind} geometry replaces the proposal with substantially different annotation geometry.",
    )


def _snapshots_equal(left: AnnotationSnapshot, right: AnnotationSnapshot, tolerance: float) -> bool:
    return all(
        _collections_equal(_items(left, kind), _items(right, kind), tolerance)
        for kind in ("polygon", "box")
    )


def _normalise_labels(values: Sequence[Any] | None, count: int) -> tuple[str, ...]:
    labels = [str(value or "").strip() for value in list(values or [])]
    if len(labels) < count:
        labels.extend([""] * (count - len(labels)))
    return tuple(labels[:count])


def _items(snapshot: AnnotationSnapshot, kind: str) -> list[tuple[str, Any]]:
    if kind == "polygon":
        return list(zip(snapshot.polygon_labels, snapshot.polygons))
    return list(zip(snapshot.box_labels, snapshot.boxes))


def _subtract_items(
    final_items: list[tuple[str, Any]],
    before_items: list[tuple[str, Any]],
    tolerance: float,
) -> list[tuple[str, Any]]:
    unmatched = list(final_items)
    for before in before_items:
        index = next(
            (idx for idx, candidate in enumerate(unmatched) if _item_equal(candidate, before, tolerance)),
            None,
        )
        if index is not None:
            unmatched.pop(index)
    return unmatched


def _collections_equal(
    left: list[tuple[str, Any]],
    right: list[tuple[str, Any]],
    tolerance: float,
) -> bool:
    if len(left) != len(right):
        return False
    unmatched = list(left)
    for item in right:
        index = next(
            (idx for idx, candidate in enumerate(unmatched) if _item_equal(candidate, item, tolerance)),
            None,
        )
        if index is None:
            return False
        unmatched.pop(index)
    return not unmatched


def _item_equal(left: tuple[str, Any], right: tuple[str, Any], tolerance: float) -> bool:
    if left[0] != right[0]:
        return False
    left_geometry = left[1]
    right_geometry = right[1]
    if len(left_geometry) != len(right_geometry):
        return False
    if left_geometry and isinstance(left_geometry[0], tuple):
        return all(
            math.isclose(float(lp[0]), float(rp[0]), abs_tol=tolerance, rel_tol=0.0)
            and math.isclose(float(lp[1]), float(rp[1]), abs_tol=tolerance, rel_tol=0.0)
            for lp, rp in zip(left_geometry, right_geometry)
        )
    return all(
        math.isclose(float(lv), float(rv), abs_tol=tolerance, rel_tol=0.0)
        for lv, rv in zip(left_geometry, right_geometry)
    )


def _item_overlap(left: tuple[str, Any], right: tuple[str, Any], kind: str) -> float:
    if kind == "box":
        return _bbox_iou(left[1], right[1])
    return _bbox_iou(_polygon_bounds(left[1]), _polygon_bounds(right[1]))


def _polygon_bounds(points: Sequence[Sequence[float]]) -> tuple[float, float, float, float]:
    xs = [float(point[0]) for point in points]
    ys = [float(point[1]) for point in points]
    return min(xs), min(ys), max(xs), max(ys)


def _bbox_iou(left: Sequence[float], right: Sequence[float]) -> float:
    lx1, ly1, lx2, ly2 = (float(value) for value in left[:4])
    rx1, ry1, rx2, ry2 = (float(value) for value in right[:4])
    lx1, lx2 = min(lx1, lx2), max(lx1, lx2)
    ly1, ly2 = min(ly1, ly2), max(ly1, ly2)
    rx1, rx2 = min(rx1, rx2), max(rx1, rx2)
    ry1, ry2 = min(ry1, ry2), max(ry1, ry2)
    ix1, iy1 = max(lx1, rx1), max(ly1, ry1)
    ix2, iy2 = min(lx2, rx2), min(ly2, ry2)
    intersection = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    left_area = max(0.0, lx2 - lx1) * max(0.0, ly2 - ly1)
    right_area = max(0.0, rx2 - rx1) * max(0.0, ry2 - ry1)
    union = left_area + right_area - intersection
    return 0.0 if union <= 0 else intersection / union
