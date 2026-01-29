from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

from PIL import Image, ImageTk

from core.state.viewport import ViewportLayout, ViewportState


@dataclass
class ViewportRender:
    photo: ImageTk.PhotoImage
    origin: Tuple[int, int]
    display_size: Tuple[int, int]
    bbox: Tuple[int, int, int, int]
    scale: float


class ViewportRenderer:
    """
    UI-layer renderer that turns ViewportState into PhotoImage + layout.
    Caches PhotoImages by scale.
    """

    def __init__(self, state: ViewportState, max_cache_entries: int = 6):
        self.state = state
        self.max_cache_entries = max_cache_entries
        self._cache: Dict[float, ImageTk.PhotoImage] = {}

    def invalidate(self) -> None:
        self._cache.clear()

    def _get_cached_photo(self, layout: ViewportLayout) -> ImageTk.PhotoImage:
        key = round(layout.scale, 3)
        cached = self._cache.get(key)
        if cached:
            return cached

        dw, dh = layout.display_size
        resized = self.state.source_image.resize((dw, dh), Image.Resampling.BILINEAR)
        photo = ImageTk.PhotoImage(resized)
        self._cache[key] = photo

        while len(self._cache) > self.max_cache_entries:
            victim_key = next(iter(self._cache))
            del self._cache[victim_key]

        return photo

    def render(self) -> ViewportRender:
        layout = self.state.render_layout()
        photo = self._get_cached_photo(layout)
        return ViewportRender(
            photo=photo,
            origin=layout.origin,
            display_size=layout.display_size,
            bbox=layout.bbox,
            scale=layout.scale,
        )
