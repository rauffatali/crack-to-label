from __future__ import annotations

from typing import Dict, List, Tuple, Sequence

from core.state.app import ImageAnnotation
from core.services.polygon import serialize_polygons, deserialize_polygons, normalize_polygons

Box = List[float] # [x1, y1, x2, y2] in image coords
Label = str
Polygon = List[Tuple[int, int]]
PolygonLabel = str

def set_boxes(entry: ImageAnnotation, boxes: List[Box], labels: List[Label] | None = None) -> None:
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


def set_polygons(entry: ImageAnnotation, polygons: List[Polygon], labels: Sequence[PolygonLabel] | None = None) -> None:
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
