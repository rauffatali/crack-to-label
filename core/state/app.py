from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple
from core.state.annotation_provenance import AnnotationProvenance, provenance_list


Box = List[float]  # [x1, y1, x2, y2] in image coords
Polygons = List[Tuple[float, float]]  # normalized polygon in image coords
SerializedPolygon = List[List[float]]  # [[x, y], ...] stored in state


@dataclass
class ImageAnnotation:
    boxes: List[Box] = field(default_factory=list)
    labels: List[str] = field(default_factory=list)
    box_instance_ids: List[int] = field(default_factory=list)
    box_severity: List[str] = field(default_factory=list)
    box_visibility: List[str] = field(default_factory=list)
    box_confidence: List[str] = field(default_factory=list)
    box_repair_condition: List[str] = field(default_factory=list)
    box_crack_type: List[str] = field(default_factory=list)
    box_needs_review: List[bool] = field(default_factory=list)
    box_candidate_classes: List[List[str]] = field(default_factory=list)
    box_review_status: List[str] = field(default_factory=list)
    box_provenance: List[AnnotationProvenance] = field(default_factory=list)
    polygons: List[SerializedPolygon] = field(default_factory=list)
    polygon_labels: List[str] = field(default_factory=list)
    polygon_instance_ids: List[int] = field(default_factory=list)
    polygon_severity: List[str] = field(default_factory=list)
    polygon_visibility: List[str] = field(default_factory=list)
    polygon_confidence: List[str] = field(default_factory=list)
    polygon_repair_condition: List[str] = field(default_factory=list)
    polygon_crack_type: List[str] = field(default_factory=list)
    polygon_needs_review: List[bool] = field(default_factory=list)
    polygon_candidate_classes: List[List[str]] = field(default_factory=list)
    polygon_review_status: List[str] = field(default_factory=list)
    polygon_provenance: List[AnnotationProvenance] = field(default_factory=list)

    def ensure_label_lengths(self):
        def _resize(values: List[str], target: int, default: str = "unknown") -> List[str]:
            out = list(values or [])
            if len(out) < target:
                out.extend([default for _ in range(target - len(out))])
            elif len(out) > target:
                out = out[:target]
            return out
        def _resize_bool(values: List[bool], target: int, default: bool = False) -> List[bool]:
            out = [bool(v) for v in list(values or [])]
            if len(out) < target:
                out.extend([default for _ in range(target - len(out))])
            elif len(out) > target:
                out = out[:target]
            return out
        def _resize_nested(values: List[List[str]], target: int) -> List[List[str]]:
            out = []
            for raw in list(values or []):
                if isinstance(raw, (list, tuple)):
                    out.append([str(v).strip() for v in raw if str(v).strip()])
                else:
                    out.append([])
            if len(out) < target:
                out.extend([[] for _ in range(target - len(out))])
            elif len(out) > target:
                out = out[:target]
            return out
        def _resize_review_status(values: List[str], target: int) -> List[str]:
            out = []
            for raw in list(values or []):
                status = str(raw or "").strip().lower()
                out.append("reviewed" if status == "reviewed" else "not_reviewed")
            if len(out) < target:
                out.extend(["not_reviewed" for _ in range(target - len(out))])
            elif len(out) > target:
                out = out[:target]
            return out

        if len(self.labels) < len(self.boxes):
            self.labels.extend(["" for _ in range(len(self.boxes) - len(self.labels))])
        elif len(self.labels) > len(self.boxes):
            self.labels = self.labels[: len(self.boxes)]
        if len(self.box_instance_ids) < len(self.boxes):
            self.box_instance_ids.extend([0 for _ in range(len(self.boxes) - len(self.box_instance_ids))])
        elif len(self.box_instance_ids) > len(self.boxes):
            self.box_instance_ids = self.box_instance_ids[: len(self.boxes)]
        self.box_severity = _resize(self.box_severity, len(self.boxes), default="unknown")
        self.box_visibility = _resize(self.box_visibility, len(self.boxes), default="unknown")
        self.box_confidence = _resize(self.box_confidence, len(self.boxes), default="unknown")
        self.box_repair_condition = _resize(self.box_repair_condition, len(self.boxes), default="unknown")
        self.box_crack_type = _resize(self.box_crack_type, len(self.boxes), default="unknown")
        self.box_needs_review = _resize_bool(self.box_needs_review, len(self.boxes), default=False)
        self.box_candidate_classes = _resize_nested(self.box_candidate_classes, len(self.boxes))
        self.box_review_status = _resize_review_status(self.box_review_status, len(self.boxes))
        self.box_provenance = provenance_list(self.box_provenance, len(self.boxes))
        if len(self.polygon_labels) < len(self.polygons):
            self.polygon_labels.extend(["" for _ in range(len(self.polygons) - len(self.polygon_labels))])
        elif len(self.polygon_labels) > len(self.polygons):
            self.polygon_labels = self.polygon_labels[: len(self.polygons)]
        if len(self.polygon_instance_ids) < len(self.polygons):
            self.polygon_instance_ids.extend([0 for _ in range(len(self.polygons) - len(self.polygon_instance_ids))])
        elif len(self.polygon_instance_ids) > len(self.polygons):
            self.polygon_instance_ids = self.polygon_instance_ids[: len(self.polygons)]
        self.polygon_severity = _resize(self.polygon_severity, len(self.polygons), default="unknown")
        self.polygon_visibility = _resize(self.polygon_visibility, len(self.polygons), default="unknown")
        self.polygon_confidence = _resize(self.polygon_confidence, len(self.polygons), default="unknown")
        self.polygon_repair_condition = _resize(self.polygon_repair_condition, len(self.polygons), default="unknown")
        self.polygon_crack_type = _resize(self.polygon_crack_type, len(self.polygons), default="unknown")
        self.polygon_needs_review = _resize_bool(self.polygon_needs_review, len(self.polygons), default=False)
        self.polygon_candidate_classes = _resize_nested(self.polygon_candidate_classes, len(self.polygons))
        self.polygon_review_status = _resize_review_status(self.polygon_review_status, len(self.polygons))
        self.polygon_provenance = provenance_list(self.polygon_provenance, len(self.polygons))


@dataclass
class AppState:
    dataset_path: Path = Path()
    images: List[str] = field(default_factory=list)
    current_index: int = 0
    class_labels: List[str] = field(default_factory=list)
    annotations: Dict[str, ImageAnnotation] = field(default_factory=dict)

    def current_image_path(self) -> Path | None:
        if 0 <= self.current_index < len(self.images):
            return self.dataset_path / self.images[self.current_index]
        return None

    def get_entry(self, image_path: Path) -> ImageAnnotation:
        key = str(image_path)
        entry = self.annotations.get(key)
        if entry is None:
            entry = ImageAnnotation()
            self.annotations[key] = entry
        entry.ensure_label_lengths()
        return entry
    
    def reset(self, dataset_path: Path | str = "", images: list[str] | None = None, class_labels: list[str] | None = None):
        """Reset state for a new dataset."""
        self.dataset_path = Path(dataset_path) if dataset_path else Path()
        self.images = list(images) if images is not None else []
        self.current_index = 0
        self.class_labels = list(class_labels) if class_labels is not None else []
        self.annotations.clear()
