from __future__ import annotations

from typing import List, Sequence
from pathlib import Path

from core.state.app import AppState, ImageAnnotation
from core.services.annotations import (
    set_boxes,
    set_polygons,
    sync_polygons_with_labels,
    non_empty,
)


class AnnotationController:
    """
    Thin orchestrator around AppState and shared helpers.
    """

    def __init__(self, state: AppState):
        self.state = state

    # State accessors
    def current_image_path(self) -> Path | None:
        return self.state.current_image_path()

    def current_entry(self) -> ImageAnnotation | None:
        path = self.current_image_path()
        return self.state.get_entry(path) if path else None

    # Boxes
    def set_boxes_for_current(self, boxes: List[List[int]], labels: Sequence[str] | None = None):
        entry = self.current_entry()
        if not entry:
            return
        set_boxes(entry, boxes, labels)

    def get_boxes_for_current(self) -> tuple[List[List[int]], List[str]]:
        entry = self.current_entry()
        if not entry:
            return [], []
        return entry.boxes, entry.labels

    # Polygons
    def set_polygons_for_current(self, polygons: List[List[tuple[int, int]]], labels: Sequence[str] | None = None):
        entry = self.current_entry()
        if not entry:
            return
        set_polygons(entry, polygons, labels)

    def get_polygons_for_current(self) -> tuple[List[List[tuple[int, int]]], List[str]]:
        entry = self.current_entry()
        if not entry:
            return [], []
        return sync_polygons_with_labels(entry)

    # Non-empty export helper
    def non_empty_annotations(self) -> dict[str, ImageAnnotation]:
        return non_empty(self.state.annotations)