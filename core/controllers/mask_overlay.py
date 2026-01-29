from __future__ import annotations

from typing import Callable, Dict, Optional, Tuple

from PIL import ImageTk

OverlayBuilder = Callable[[Tuple[int, int]], Optional[ImageTk.PhotoImage]]


class MaskOverlayController:
    def __init__(self, canvas, max_cache_entries: int = 6):
        self.canvas = canvas
        self.max_cache_entries = max_cache_entries
        self.overlay_id: Optional[int] = None
        self.overlay_photo: Optional[ImageTk.PhotoImage] = None
        self._cache: Dict[Tuple[int, int], ImageTk.PhotoImage] = {}
        self._current_size: Optional[Tuple[int, int]] = None

    def clear_cache(self) -> None:
        self._cache.clear()
        self._current_size = None
        self.overlay_photo = None

    def is_current(self, size: Tuple[int, int]) -> bool:
        return self._current_size == size and self.overlay_photo is not None

    def get_or_build(self, size: Tuple[int, int], builder: OverlayBuilder) -> Optional[ImageTk.PhotoImage]:
        if size[0] <= 0 or size[1] <= 0:
            self._current_size = None
            self.overlay_photo = None
            return None

        cached = self._cache.get(size)
        if cached is None:
            cached = builder(size)
            if cached is None:
                self._current_size = None
                self.overlay_photo = None
                return None
            self._cache[size] = cached
            while len(self._cache) > self.max_cache_entries:
                victim_key = next(iter(self._cache))
                del self._cache[victim_key]

        self.overlay_photo = cached
        self._current_size = size
        return cached

    def show(self, bbox: Tuple[int, int, int, int], lower_tag: Optional[str] = None) -> Optional[int]:
        if not self.overlay_photo:
            return None
        x1, y1, _, _ = bbox
        if self.overlay_id is None:
            self.overlay_id = self.canvas.create_image(x1, y1, anchor="nw", image=self.overlay_photo, tags=("mask",))
        else:
            self.canvas.itemconfig(self.overlay_id, image=self.overlay_photo)
            self.canvas.itemconfig(self.overlay_id, tags=("mask",))
            self.canvas.coords(self.overlay_id, x1, y1)
        if lower_tag:
            try:
                self.canvas.tag_lower(self.overlay_id, lower_tag)
            except Exception:
                pass
        return self.overlay_id

    def hide(self, clear_cache: bool = False) -> None:
        if self.overlay_id is not None:
            self.canvas.delete(self.overlay_id)
            self.overlay_id = None
        if clear_cache:
            self.clear_cache()
