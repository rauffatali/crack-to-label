from __future__ import annotations

from typing import List, Optional, Sequence, Tuple


def image_bbox(canvas, canvas_image) -> Tuple[int, int, int, int]:
    """
    Safe bbox getter for the canvas image item.
    """
    if not canvas_image:
        return (0, 0, 0, 0)
    return canvas.bbox(canvas_image) or (0, 0, 0, 0)


def image_to_display_coords(
    x: int,
    y: int,
    bbox: Tuple[int, int, int, int],
    scale: float,
) -> Tuple[int, int]:
    ix, iy, _, _ = bbox
    scale = scale if scale > 0 else 1.0
    return (ix + int(round(x * scale)), iy + int(round(y * scale)))


def event_to_image_coords(
    event,
    canvas,
    bbox: Tuple[int, int, int, int],
    display_size: Tuple[int, int],
    image_size: Tuple[int, int],
    scale: float,
) -> Tuple[int, int]:
    ix, iy, _, _ = bbox
    disp_w, disp_h = display_size
    img_w, img_h = image_size
    scale = scale if scale > 0 else 1.0

    display_x = min(max(canvas.canvasx(event.x) - ix, 0), disp_w)
    display_y = min(max(canvas.canvasy(event.y) - iy, 0), disp_h)
    img_x = int(round(display_x / scale))
    img_y = int(round(display_y / scale))
    return max(0, min(img_w - 1, img_x)), max(0, min(img_h - 1, img_y))


def event_to_image_coords_float(
    event,
    canvas,
    bbox: Tuple[int, int, int, int],
    image_size: Tuple[int, int],
    scale: float,
) -> Tuple[float, float]:
    ix, iy, _, _ = bbox
    img_w, img_h = image_size
    scale = scale if scale > 0 else 1.0

    display_x = canvas.canvasx(event.x) - ix
    display_y = canvas.canvasy(event.y) - iy
    img_x = max(0.0, min(img_w - 1.0, display_x / scale))
    img_y = max(0.0, min(img_h - 1.0, display_y / scale))
    return img_x, img_y


def display_box_to_image(
    box: Sequence[int],
    bbox: Tuple[int, int, int, int],
    scale: float,
    image_size: Tuple[int, int],
) -> Optional[List[int]]:
    ix, iy = bbox[0], bbox[1]
    img_w, img_h = image_size
    scale = scale if scale > 0 else 1.0

    x1 = int(round((box[0] - ix) / scale))
    y1 = int(round((box[1] - iy) / scale))
    x2 = int(round((box[2] - ix) / scale))
    y2 = int(round((box[3] - iy) / scale))

    x1 = max(0, min(img_w - 1, x1))
    y1 = max(0, min(img_h - 1, y1))
    x2 = max(0, min(img_w, x2))
    y2 = max(0, min(img_h, y2))

    if x2 <= x1 or y2 <= y1:
        return None
    return [x1, y1, x2, y2]


def display_boxes_to_image(
    boxes: Sequence[Sequence[int]],
    bbox: Tuple[int, int, int, int],
    scale: float,
    image_size: Tuple[int, int],
) -> List[List[int]]:
    result: List[List[int]] = []
    for box in boxes:
        converted = display_box_to_image(box, bbox, scale, image_size)
        if converted:
            result.append(converted)
    return result
