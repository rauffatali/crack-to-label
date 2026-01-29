from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

from PIL import Image


@dataclass
class ViewportLayout:
    """Pure layout data (no UI objects)."""
    origin: Tuple[int, int]
    display_size: Tuple[int, int]
    bbox: Tuple[int, int, int, int]
    scale: float


@dataclass
class ViewportState:
    """
    Tracks canvas size and zoom factor and computes layout.
    No UI objects or caching here.
    """
    source_image: Image.Image
    scale: float = 1.0
    canvas_size: Tuple[int, int] = (0, 0)
    padding: int = 20

    def update_scale(self, new_scale: float) -> None:
        clamped = max(0.05, min(6.0, float(new_scale)))
        if abs(clamped - self.scale) > 1e-3:
            self.scale = clamped

    def update_canvas_size(self, width: int, height: int) -> None:
        self.canvas_size = (max(1, width), max(1, height))

    def render_layout(self) -> ViewportLayout:
        if self.canvas_size == (0, 0):
            raise RuntimeError("Canvas size not initialized before render_layout().")

        dw = max(1, int(self.source_image.width * self.scale))
        dh = max(1, int(self.source_image.height * self.scale))
        cw, ch = self.canvas_size
        extra_x = cw - dw
        extra_y = ch - dh
        pad_x = max(0, extra_x // 2)
        pad_y = max(0, extra_y // 2)
        origin = (pad_x, pad_y)
        bbox = (pad_x, pad_y, pad_x + dw, pad_y + dh)
        return ViewportLayout(
            origin=origin,
            display_size=(dw, dh),
            bbox=bbox,
            scale=self.scale,
        )
