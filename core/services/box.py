from __future__ import annotations

from typing import Any, List

Box = List[float]  # [x1, y1, x2, y2]

def xywh_to_xyxy(box: Box):
    """Convert [x, y, w, h] to [x1, y1, x2, y2] using rounded ints."""
    if not box or len(box) < 4:
        return None
    x, y, w, h = box[:4]
    try:
        x1 = int(round(x))
        y1 = int(round(y))
        x2 = int(round(x + w))
        y2 = int(round(y + h))
    except (TypeError, ValueError):
        return None
    return [x1, y1, x2, y2]


def normalize_box_cxcywh(box: Box, width: float, height: float):
    if width <= 0 or height <= 0:
        return None
    x1, y1, x2, y2 = map(float, box)
    w = max(x2 - x1, 0.0)
    h = max(y2 - y1, 0.0)
    if w == 0 or h == 0:
        return None
    cx = (x1 + x2) / 2.0 / width
    cy = (y1 + y2) / 2.0 / height
    return [cx, cy, w / width, h / height]


def filter_boxes_by_min_area(box_editor: Any, min_area_px: int, scale_factor: float) -> bool:
    if not box_editor or not getattr(box_editor, "boxes", None):
        return False

    try:
        scale = float(scale_factor) if scale_factor else 1.0
    except (TypeError, ValueError):
        scale = 1.0

    display_threshold = max(0, int(min_area_px * (scale ** 2)))
    before = len(box_editor.boxes)
    box_editor.filter_boxes_by_size(display_threshold)
    return len(box_editor.boxes) != before


def _box_area(box: Box) -> int:
    x1, y1, x2, y2 = box
    return max(0, x2 - x1) * max(0, y2 - y1)


def box_iou(a: Box, b: Box) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    inter = _box_area([ix1, iy1, ix2, iy2])
    if inter <= 0:
        return 0.0

    union = _box_area(a) + _box_area(b) - inter
    return float(inter) / float(union) if union > 0 else 0.0


def box_matches_any(
    box: Box,
    candidates: List[Box],
    tol: int = 2,
    iou_thresh: float = 0.90,
) -> bool:
    for c in candidates:
        # Fast path: nearly identical coordinates
        if all(abs(box[i] - c[i]) <= tol for i in range(4)):
            return True
        # Robust path: high IoU
        if iou_thresh > 0 and box_iou(box, c) >= iou_thresh:
            return True
    return False