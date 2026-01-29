from __future__ import annotations

from typing import List, Tuple

Box = List[int]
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
            ox + int(x1 * scale),
            oy + int(y1 * scale),
            ox + int(x2 * scale),
            oy + int(y2 * scale),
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
            int((x1 - ox) / scale),
            int((y1 - oy) / scale),
            int((x2 - ox) / scale),
            int((y2 - oy) / scale),
        ]
        for (x1, y1, x2, y2) in boxes
    ]