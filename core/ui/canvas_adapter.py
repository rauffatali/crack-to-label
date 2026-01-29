from __future__ import annotations

import tkinter as tk
from typing import Optional, Sequence, Tuple

from PIL import ImageTk

from core.view.canvas import DisplayImage, DisplayMask, DisplayBoxes
from core.services.canvas_bounds import scale_boxes_to_display


class CanvasAdapter:
    """
    Thin wrapper around a Tk canvas to:
    - keep image/mask items together
    - handle scaling boxes to display space
    - expose simple setters for future refactors
    """

    def __init__(self, canvas: tk.Canvas):
        self.canvas = canvas
        self.image_item = None
        self.mask_item = None

    def set_image(self, photo: ImageTk.PhotoImage, origin: Tuple[int, int]) -> DisplayImage:
        x, y = origin
        if self.image_item is None:
            self.image_item = self.canvas.create_image(x, y, anchor="nw", image=photo, tags=("img",))
        else:
            self.canvas.itemconfigure(self.image_item, image=photo)
            self.canvas.itemconfig(self.image_item, tags=("img",))
            self.canvas.coords(self.image_item, x, y)
        bbox = (x, y, x + photo.width(), y + photo.height())
        return DisplayImage(photo_image=photo, bbox=bbox, scale=1.0)

    def set_mask(self, photo: Optional[ImageTk.PhotoImage], image_bbox: Tuple[int, int, int, int]) -> Optional[DisplayMask]:
        if photo is None:
            if self.mask_item:
                self.canvas.delete(self.mask_item)
                self.mask_item = None
            return None

        x1, y1, _, _ = image_bbox
        if self.mask_item is None:
            self.mask_item = self.canvas.create_image(x1, y1, anchor="nw", image=photo, tags=("mask",))
        else:
            self.canvas.itemconfigure(self.mask_item, image=photo)
            self.canvas.itemconfig(self.mask_item, tags=("mask",))
            self.canvas.coords(self.mask_item, x1, y1)

        try:
            self.canvas.tag_lower(self.mask_item, "box_editor_item")
        except tk.TclError:
            pass

        bbox = (x1, y1, x1 + photo.width(), y1 + photo.height())
        return DisplayMask(photo_image=photo, bbox=bbox)

    def set_boxes(
        self,
        boxes_image_coords: Sequence[Sequence[int]],
        labels: Sequence[str],
        image_bbox: Tuple[int, int, int, int],
        scale: float,
    ) -> DisplayBoxes:
        x1, y1, _, _ = image_bbox
        boxes_disp = scale_boxes_to_display(list(boxes_image_coords), (x1, y1), scale)
        # The actual BoxEditor drawing stays managed by existing BoxEditor; we just return a view model.
        return DisplayBoxes(boxes=boxes_disp, labels=list(labels))

    def clear(self):
        if self.image_item:
            self.canvas.delete(self.image_item)
            self.image_item = None
        if self.mask_item:
            self.canvas.delete(self.mask_item)
            self.mask_item = None