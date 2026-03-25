from __future__ import annotations

from typing import List, Tuple

Box = List[float]
Point = Tuple[int, int]


def scale_boxes_to_display(
    boxes: List[Box],
    image_origin: Tuple[int, int],
    scale: float,
) -> List[Box]:
    """
    Scale image-space boxes to display-space using the top-left image origin on canvas
    and the current scale factor.
    """
    ox, oy = image_origin
    return [
        [
            ox + int(round(x1 * scale)),
            oy + int(round(y1 * scale)),
            ox + int(round(x2 * scale)),
            oy + int(round(y2 * scale)),
        ]
        for (x1, y1, x2, y2) in boxes
    ]


def scale_boxes_to_image(
    boxes: List[Box],
    image_origin: Tuple[int, int],
    scale: float,
) -> List[Box]:
    """
    Scale display-space boxes back to image-space using the top-left image origin on canvas
    and the current scale factor.
    """
    ox, oy = image_origin
    return [
        [
            (x1 - ox) / scale,
            (y1 - oy) / scale,
            (x2 - ox) / scale,
            (y2 - oy) / scale,
        ]
        for (x1, y1, x2, y2) in boxes
    ]