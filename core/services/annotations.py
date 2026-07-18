from __future__ import annotations

from typing import Dict, List, Tuple, Sequence

from core.state.app import ImageAnnotation
from core.services.polygon import serialize_polygons, deserialize_polygons, normalize_polygons
from core.state.annotation_provenance import AnnotationProvenance, provenance_list

Box = List[float] # [x1, y1, x2, y2] in image coords
Label = str
Polygon = List[Tuple[int, int]]
PolygonLabel = str

def set_boxes(entry: ImageAnnotation, boxes: List[Box], labels: List[Label] | None = None) -> None:
    previous_provenance = list(getattr(entry, "box_provenance", []) or [])
    entry.boxes = boxes or []
    if labels is None:
        entry.labels = ["" for _ in entry.boxes]
    else:
        # clamp/extend labels to match boxes length
        labels = list(labels)
        if len(labels) < len(entry.boxes):
            labels.extend(["" for _ in range(len(entry.boxes) - len(labels))])
        elif len(labels) > len(entry.boxes):
            labels = labels[: len(entry.boxes)]
        entry.labels = labels
    entry.box_instance_ids = [0 for _ in entry.boxes]
    entry.box_severity = ["unknown" for _ in entry.boxes]
    entry.box_visibility = ["unknown" for _ in entry.boxes]
    entry.box_confidence = ["unknown" for _ in entry.boxes]
    entry.box_repair_condition = ["unknown" for _ in entry.boxes]
    entry.box_crack_type = ["unknown" for _ in entry.boxes]
    entry.box_needs_review = [False for _ in entry.boxes]
    entry.box_candidate_classes = [[] for _ in entry.boxes]
    entry.box_review_status = ["not_reviewed" for _ in entry.boxes]
    entry.box_provenance = provenance_list(previous_provenance, len(entry.boxes), default_origin="manual")


def set_polygons(entry: ImageAnnotation, polygons: List[Polygon], labels: Sequence[PolygonLabel] | None = None) -> None:
    previous_provenance = list(getattr(entry, "polygon_provenance", []) or [])
    entry.polygons = serialize_polygons(polygons)
    desired_len = len(polygons)
    if labels is None:
        entry.polygon_labels = ["" for _ in range(desired_len)]
    else:
        labels = list(labels)
        if len(labels) < desired_len:
            labels.extend(["" for _ in range(desired_len - len(labels))])
        elif len(labels) > desired_len:
            labels = labels[:desired_len]
        entry.polygon_labels = labels
    entry.polygon_instance_ids = [0 for _ in range(desired_len)]
    entry.polygon_severity = ["unknown" for _ in range(desired_len)]
    entry.polygon_visibility = ["unknown" for _ in range(desired_len)]
    entry.polygon_confidence = ["unknown" for _ in range(desired_len)]
    entry.polygon_repair_condition = ["unknown" for _ in range(desired_len)]
    entry.polygon_crack_type = ["unknown" for _ in range(desired_len)]
    entry.polygon_needs_review = [False for _ in range(desired_len)]
    entry.polygon_candidate_classes = [[] for _ in range(desired_len)]
    entry.polygon_review_status = ["not_reviewed" for _ in range(desired_len)]
    entry.polygon_provenance = provenance_list(previous_provenance, desired_len, default_origin="manual")


def sync_polygons_with_labels(entry: ImageAnnotation) -> Tuple[List[Polygon], List[PolygonLabel]]:
    """
    Normalize polygons and labels and persist the normalized values back to the entry.
    """
    polygons = normalize_polygons(deserialize_polygons(entry.polygons))
    labels = list(entry.polygon_labels)
    if len(labels) < len(polygons):
        labels.extend(["" for _ in range(len(polygons) - len(labels))])
    elif len(labels) > len(polygons):
        labels = labels[: len(polygons)]
    instance_ids = list(entry.polygon_instance_ids or [])
    if len(instance_ids) < len(polygons):
        instance_ids.extend([0 for _ in range(len(polygons) - len(instance_ids))])
    elif len(instance_ids) > len(polygons):
        instance_ids = instance_ids[: len(polygons)]
    entry.polygon_labels = labels
    entry.polygon_instance_ids = instance_ids
    severity = list(getattr(entry, "polygon_severity", []) or [])
    if len(severity) < len(polygons):
        severity.extend(["unknown" for _ in range(len(polygons) - len(severity))])
    elif len(severity) > len(polygons):
        severity = severity[: len(polygons)]
    visibility = list(getattr(entry, "polygon_visibility", []) or [])
    if len(visibility) < len(polygons):
        visibility.extend(["unknown" for _ in range(len(polygons) - len(visibility))])
    elif len(visibility) > len(polygons):
        visibility = visibility[: len(polygons)]
    confidence = list(getattr(entry, "polygon_confidence", []) or [])
    if len(confidence) < len(polygons):
        confidence.extend(["unknown" for _ in range(len(polygons) - len(confidence))])
    elif len(confidence) > len(polygons):
        confidence = confidence[: len(polygons)]
    entry.polygon_severity = severity
    entry.polygon_visibility = visibility
    entry.polygon_confidence = confidence
    repair_condition = list(getattr(entry, "polygon_repair_condition", []) or [])
    if len(repair_condition) < len(polygons):
        repair_condition.extend(["unknown" for _ in range(len(polygons) - len(repair_condition))])
    elif len(repair_condition) > len(polygons):
        repair_condition = repair_condition[: len(polygons)]
    crack_type = list(getattr(entry, "polygon_crack_type", []) or [])
    if len(crack_type) < len(polygons):
        crack_type.extend(["unknown" for _ in range(len(polygons) - len(crack_type))])
    elif len(crack_type) > len(polygons):
        crack_type = crack_type[: len(polygons)]
    entry.polygon_repair_condition = repair_condition
    entry.polygon_crack_type = crack_type
    needs_review = [bool(v) for v in list(getattr(entry, "polygon_needs_review", []) or [])]
    if len(needs_review) < len(polygons):
        needs_review.extend([False for _ in range(len(polygons) - len(needs_review))])
    elif len(needs_review) > len(polygons):
        needs_review = needs_review[: len(polygons)]
    candidate_classes = list(getattr(entry, "polygon_candidate_classes", []) or [])
    normalized_candidates = []
    for raw in candidate_classes:
        if isinstance(raw, (list, tuple)):
            normalized_candidates.append([str(v).strip() for v in raw if str(v).strip()])
        else:
            normalized_candidates.append([])
    if len(normalized_candidates) < len(polygons):
        normalized_candidates.extend([[] for _ in range(len(polygons) - len(normalized_candidates))])
    elif len(normalized_candidates) > len(polygons):
        normalized_candidates = normalized_candidates[: len(polygons)]
    review_status = [str(v or "").strip().lower() for v in list(getattr(entry, "polygon_review_status", []) or [])]
    review_status = ["reviewed" if v == "reviewed" else "not_reviewed" for v in review_status]
    if len(review_status) < len(polygons):
        review_status.extend(["not_reviewed" for _ in range(len(polygons) - len(review_status))])
    elif len(review_status) > len(polygons):
        review_status = review_status[: len(polygons)]
    entry.polygon_needs_review = needs_review
    entry.polygon_candidate_classes = normalized_candidates
    entry.polygon_review_status = review_status
    entry.polygon_provenance = provenance_list(getattr(entry, "polygon_provenance", []), len(polygons))
    entry.polygons = serialize_polygons(polygons)
    return polygons, labels


def get_polygons(entry: ImageAnnotation) -> List[Polygon]:
    polygons, _ = sync_polygons_with_labels(entry)
    return polygons


def non_empty(store: Dict[str, ImageAnnotation]) -> Dict[str, ImageAnnotation]:
    """Return only entries that have boxes or polygons."""
    return {
        path: entry
        for path, entry in store.items()
        if (entry.boxes or []) or (entry.polygons or [])
    }
