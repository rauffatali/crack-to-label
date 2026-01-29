from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

from PIL import Image

from core.services.mask import prepare_mask_overlay


@dataclass
class SessionDisplayState:
    current_mask: Optional[Image.Image] = None
    displayed_mask: Optional[object] = None
    canvas_image_bbox: Optional[Tuple[int, int, int, int]] = None
    scale_factor: float = 1.0
    display_width: int = 0
    display_height: int = 0

    def set_display_geometry(
        self,
        canvas_image_bbox: Tuple[int, int, int, int],
        scale_factor: float,
        display_w: int,
        display_h: int,
    ) -> None:
        self.canvas_image_bbox = canvas_image_bbox
        self.scale_factor = scale_factor
        self.display_width = display_w
        self.display_height = display_h

    def prepare_mask_overlay(
        self,
        color_map: Optional[Dict[int, Tuple[int, int, int, int]]] = None,
    ):
        if not self.current_mask or self.display_width <= 0 or self.display_height <= 0:
            return None
        self.displayed_mask = prepare_mask_overlay(
            self.current_mask,
            (self.display_width, self.display_height),
            color_map=color_map,
        )
        return self.displayed_mask
