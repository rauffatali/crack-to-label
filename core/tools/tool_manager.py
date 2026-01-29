from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Optional, Protocol, Tuple, cast

Bounds = Tuple[int, int, int, int]
ClampFn = Callable[[Tuple[int, int]], Tuple[int, int]]


class SupportsViewport(Protocol):
    def request_redraw(self) -> None: ...
    def set_enabled(self, enabled: bool) -> None: ...


class SupportsBounds(SupportsViewport, Protocol):
    def set_image_bounds(self, bounds: Bounds) -> None: ...


class SupportsClamp(SupportsViewport, Protocol):
    def set_clamp_fn(self, fn: Optional[ClampFn]) -> None: ...


@dataclass
class ToolViewportContext:
    image_bounds: Bounds
    scale: float
    clamp_fn: Optional[ClampFn] = None


class ToolManager:
    """
    Keeps BoxEditor and PolygonEditor wired identically:
    - Both receive viewport/bounds updates
    - Both can be toggled together when manual tools run
    """

    def __init__(self):
        self._tools: Dict[str, SupportsViewport] = {}
        self._bounds_tools: Dict[str, SupportsBounds] = {}
        self._clamp_tools: Dict[str, SupportsClamp] = {}
        self._viewport: Optional[ToolViewportContext] = None

    def register(
        self,
        name: str,
        tool: SupportsViewport,
        *,
        supports_bounds: bool = False,
        supports_clamp: bool = False,
    ) -> None:
        self._tools[name] = tool

        if supports_bounds:
            self._bounds_tools[name] = cast(SupportsBounds, tool)
        else:
            self._bounds_tools.pop(name, None)

        if supports_clamp:
            self._clamp_tools[name] = cast(SupportsClamp, tool)
        else:
            self._clamp_tools.pop(name, None)

        if self._viewport:
            self._apply_viewport(name, tool)
    
    def unregister(self, name: str) -> None:
        self._tools.pop(name, None)
        self._bounds_tools.pop(name, None)
        self._clamp_tools.pop(name, None)
    
    def clear(self) -> None:
        self._tools.clear()
        self._bounds_tools.clear()
        self._clamp_tools.clear()

    def set_viewport(self, bounds: Bounds, scale: float, clamp: Optional[ClampFn] = None) -> None:
        self._viewport = ToolViewportContext(bounds, scale, clamp)
        for name, tool in self._tools.items():
            self._apply_viewport(name, tool)

    def set_enabled(self, enabled: bool) -> None:
        for tool in self._tools.values():
            tool.set_enabled(enabled)

    def _apply_viewport(self, name: str, tool: SupportsViewport) -> None:
        if not self._viewport:
            return
        if name in self._bounds_tools:
            self._bounds_tools[name].set_image_bounds(self._viewport.image_bounds)
        if name in self._clamp_tools:
            self._clamp_tools[name].set_clamp_fn(self._viewport.clamp_fn)
        tool.request_redraw()

