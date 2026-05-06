from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple


Box = List[float]  # [x1, y1, x2, y2] in image coords
Polygons = List[Tuple[int, int]]  # normalized polygon in image coords
SerializedPolygon = List[List[int]]  # [[x, y], ...] stored in state


@dataclass
class ImageAnnotation:
    boxes: List[Box] = field(default_factory=list)
    labels: List[str] = field(default_factory=list)
    box_instance_ids: List[int] = field(default_factory=list)
    polygons: List[SerializedPolygon] = field(default_factory=list)
    polygon_labels: List[str] = field(default_factory=list)
    polygon_instance_ids: List[int] = field(default_factory=list)

    def ensure_label_lengths(self):
        if len(self.labels) < len(self.boxes):
            self.labels.extend(["" for _ in range(len(self.boxes) - len(self.labels))])
        elif len(self.labels) > len(self.boxes):
            self.labels = self.labels[: len(self.boxes)]
        if len(self.box_instance_ids) < len(self.boxes):
            self.box_instance_ids.extend([0 for _ in range(len(self.boxes) - len(self.box_instance_ids))])
        elif len(self.box_instance_ids) > len(self.boxes):
            self.box_instance_ids = self.box_instance_ids[: len(self.boxes)]
        if len(self.polygon_labels) < len(self.polygons):
            self.polygon_labels.extend(["" for _ in range(len(self.polygons) - len(self.polygon_labels))])
        elif len(self.polygon_labels) > len(self.polygons):
            self.polygon_labels = self.polygon_labels[: len(self.polygons)]
        if len(self.polygon_instance_ids) < len(self.polygons):
            self.polygon_instance_ids.extend([0 for _ in range(len(self.polygons) - len(self.polygon_instance_ids))])
        elif len(self.polygon_instance_ids) > len(self.polygons):
            self.polygon_instance_ids = self.polygon_instance_ids[: len(self.polygons)]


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
