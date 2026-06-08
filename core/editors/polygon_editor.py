"""
Lightweight polygon editing helpers for canvas-based annotation tools.

Provides state management, preview drawing, and completed polygon rendering
without directly depending on the broader annotation context.
"""
from __future__ import annotations

from typing import Callable, List, Optional, Sequence, Tuple
from enum import Enum, auto
from dataclasses import dataclass

import tkinter as tk

from core.editors.base import BaseEditor, SelectionState, CanvasItemGroup
from core.ui.platform import shortcut_state_mask
from core.services.polygon import polygon_area, polygon_nearest_vertex, polygon_vertex_distance, \
                                polygon_distance_to_point, polygon_contains_point, \
                                insert_vertex_on_edge, find_closest_edge, find_closest_vertex, \
                                dedupe_vertices, stitch_closed_polygons, merge_polylines

Point = Tuple[int, int]
CoordsConverter = Callable[[int, int], Point]
ClampFunction = Callable[[Point], Point]
EventToPoint = Callable[[tk.Event], Point]

class EditMode(Enum):
    """States for the polygon editor state machine."""
    IDLE = auto()
    ADDING = auto()
    DRAG_VERTEX = auto()
    DRAG_POLYGON = auto()

@dataclass
class Polygon:
    vertices: List[Point]
    label: str = ""
    closed: bool = True

    @property
    def area(self) -> float:
        return polygon_area(self.vertices)
    
    def nearest_vertex(self, point: Point) -> Optional[int]:
        return polygon_nearest_vertex(self.vertices, point)
    
    def vertex_distance(self, idx: int, point: Point) -> float:
        return polygon_vertex_distance(self.vertices, idx, point)
    
    def contains_point(self, point: Point) -> bool:
        return polygon_contains_point(self.vertices, point)

    def distance_to_point(self, point: Point) -> float:
        return polygon_distance_to_point(self.vertices, point)
    
    def find_closest_edge(self, point: Point, max_distance: float = float("inf")) -> Optional[Tuple[int, float]]:
        return find_closest_edge(self.vertices, point, max_distance)
    
    def insert_vertex_on_edge(self, edge_idx: int, point: Point) -> int:
        return insert_vertex_on_edge(self.vertices, edge_idx, point)
    
    def move_by(self, dx: int, dy: int, clamp: Optional[ClampFunction]) -> bool:
        if not self.vertices:
            return False
        moved = []
        for x, y in self.vertices:
            nx, ny = x + dx, y + dy
            if clamp:
                nx, ny = clamp((nx, ny))
            moved.append((nx, ny))
        if moved == self.vertices:
            return False
        self.vertices = moved
        return True

    def move_vertex(self, idx: int, dx: int, dy: int, clamp: Optional[ClampFunction]) -> bool:
        if idx is None or idx < 0 or idx >= len(self.vertices):
            return False
        x, y = self.vertices[idx]
        nx, ny = x + dx, y + dy
        if clamp:
            nx, ny = clamp((nx, ny))
        if (nx, ny) == (x, y):
            return False
        self.vertices[idx] = (nx, ny)
        return True


class PolygonEditor(BaseEditor):
    """
    Manage polygon creation state and rendering on a Tkinter canvas.
    """

    def __init__(
        self,
        canvas: tk.Canvas,
        to_display_coords: Optional[CoordsConverter] = None,
        event_to_image: Optional[EventToPoint] = None,
        annotation_tag: str = "manual_annotation",
        polygon_tag: str = "manual_polygon",
        outline_color: str = "#4ade80",
        handle_color: str = "#ff8c00",
        preview_color: str = "#74b9ff",
        bind_shortcuts: bool = True
    ):
        self.canvas = canvas
        super().__init__(canvas, max_history_size=50, bind_shortcuts=bind_shortcuts)

        self.to_display_coords = to_display_coords or (lambda x, y: (x, y))
        self.annotation_tag = annotation_tag
        self.polygon_tag = polygon_tag
        self.outline_color = outline_color
        self.handle_color = handle_color
        self.preview_color = preview_color
        self.selected_outline_color = "#ff6f61"
        self.selected_handle_color = "#ffb347"

        self._clamp_point_fn: Optional[ClampFunction] = None
        self.polygons: List[Polygon] = []
        self._current_points: List[Point] = []
        self._preview_items = CanvasItemGroup()
        self._polygon_items: List[CanvasItemGroup] = []

        # Selection / editing state
        self.selection = SelectionState()
        self.selected_vertex: Optional[int] = None
        self._last_drag_point: Optional[Point] = None
        self.hit_tolerance = 10
        self.snap_radius = 6
        self.vertex_click_radius = 3
        self._pending_merge_target: Optional[Tuple[int, int]] = None
        self._pending_merge_source: Optional[Tuple[int, int]] = None
        self.merge_requires_confirm = True
        self._merge_ready = False

        self.mode = EditMode.IDLE
        self.enabled = True
        self.event_to_image = event_to_image

        # Fractional drag tracking for smooth movement
        self._last_drag_canvas: Optional[Tuple[float, float]] = None
        self._current_drag_point_img: Optional[Point] = None
        self._drag_remainder: Tuple[float, float] = (0.0, 0.0)
        self._scale_factor: float = 1.0

        # Callbacks
        self.on_polygon_selected: Optional[Callable[[Optional[int]], None]] = None
        self.on_polygon_modified: Optional[Callable[[], None]] = None

        self.bind_events()

    def set_clamp_fn(self, fn: Optional[ClampFunction]):
        """Update the function used to constrain polygon points."""
        self._clamp_point_fn = fn
    
    def set_scale_factor(self, scale: float):
        """Set the current display scale factor for smooth dragging."""
        self._scale_factor = scale if scale > 0 else 1.0
    
    def set_enabled(self, enabled: bool):
        self.enabled = enabled

    def _event_to_point(self, event) -> Point:
        if self.event_to_image:
            return self.event_to_image(event)
        return (int(self.canvas.canvasx(event.x)), int(self.canvas.canvasy(event.y)))

    def _notify_selection(self):
        if self.on_polygon_selected:
            self.on_polygon_selected(self.selection.primary)

    def _notify_modified(self):
        if self.on_polygon_modified:
            self.on_polygon_modified()

    def reset(self, 
              polygons: Sequence[Sequence[Point]], 
              labels: Optional[Sequence[str]] = None, 
              closed_flags: Optional[Sequence[bool]] = None):
        """Replace completed polygons and reset the in-progress shape."""
        self.clear_history()
        self.selection.primary = None
        self.selection.items.clear()
        self.selected_vertex = None
        self.mode = EditMode.IDLE
        
        self.polygons = []
        for i, shape in enumerate(polygons):
            if len(shape) >= 3:
                label = labels[i] if labels and i < len(labels) else ""
                is_closed = closed_flags[i] if closed_flags and i < len(closed_flags) else True
                self.polygons.append(Polygon(vertices=self._clamp_polygon(shape), label=label, closed=is_closed))
        
        self._current_points.clear()
        self._delete_preview_items()
        self.redraw()

    def clear(self):
        """Remove all polygons and preview artifacts."""
        self.polygons.clear()
        self._current_points.clear()
        self._polygon_items = []
        self.selection.primary = None
        self.selection.items.clear()
        self.selected_vertex = None
        self.mode = EditMode.IDLE
        self._last_drag_point = None
        self._delete_preview_items()
        self.clear_history()
        self.canvas.delete(self.polygon_tag)

    def get_polygons(self) -> List[List[Point]]:
        """Return copies of the completed polygons."""
        return [list(poly.vertices) for poly in self.polygons]

    def add_vertex(self, point: Point) -> bool:
        """Add a vertex to the current polygon preview."""
        point = self._clamp_point(point)
        if self._current_points and self._current_points[-1] == point:
            return False
        self.record_history() 
        self._current_points.append(point)
        self.mode = EditMode.ADDING
        self._draw_preview()
        return True

    def close_current_polygon(self) -> bool:
        return self._finalize_current(close=True)
    
    def close_current_polyline(self) -> bool:
        return self._finalize_current(close=False)

    def _finalize_current(self, close: bool) -> bool:
        needed = 3 if close else 2
        if len(self._current_points) < needed:
            return False
        self.record_history()
        self.polygons.append(Polygon(vertices=list(self._current_points), closed=close))
        self._current_points.clear()
        self.mode = EditMode.IDLE
        self.selection.primary = len(self.polygons) - 1
        self.selected_vertex = None
        self.redraw()
        return True

    def undo_point(self) -> bool:
        """Remove the last vertex from the current polygon."""
        if not self._current_points:
            return False
        self._current_points.pop()
        self.mode = EditMode.ADDING if self._current_points else EditMode.IDLE
        self._draw_preview()
        return True

    def delete_last_polygon(self) -> bool:
        """Remove the most recently completed polygon."""
        if not self.polygons:
            return False
        self.record_history()
        self.polygons.pop()
        self.selection.primary = None
        self.selected_vertex = None
        self.redraw()
        return True

    def delete_selected_polygon(self) -> bool:
        """Delete the currently selected polygon."""
        targets: List[int] = []
        if self.selection.items:
            targets = self.selection.sorted_items()
        elif self.selection.primary is not None:
            targets = [self.selection.primary]

        if not targets:
            return False
        self.record_history()
        for idx in reversed(targets):
            if 0 <= idx < len(self.polygons):
                self.polygons.pop(idx)
        self.selection.primary = None
        self.selection.items.clear()
        self.selected_vertex = None
        self.redraw()
        return True
    
    def delete_selected_vertex(self) -> bool:
        """Delete the currently selected vertex from the primary polygon."""
        poly_idx = self.selection.primary
        v_idx = self.selected_vertex

        if poly_idx is None or v_idx is None:
            return False
        if not (0 <= poly_idx < len(self.polygons)):
            return False

        poly = self.polygons[poly_idx]
        if not (0 <= v_idx < len(poly.vertices)):
            return False

        min_vertices = 3 if poly.closed else 2
        if len(poly.vertices) <= min_vertices:
            return False

        self.record_history()
        poly.vertices.pop(v_idx)

        if self.selected_vertex >= len(poly.vertices):
            self.selected_vertex = len(poly.vertices) - 1

        self.selection.primary = poly_idx
        self.selection.items = {poly_idx}
        self.mode = EditMode.IDLE
        self._pending_merge_target = None
        self._pending_merge_source = None
        self._merge_ready = False
        self.redraw()
        return True
    
    def split_selected_polygon_with_vertex(self, second_vertex_idx: int) -> bool:
        """Split selected closed polygon into two using selected_vertex and second_vertex_idx."""
        poly_idx = self.selection.primary
        first_vertex_idx = self.selected_vertex

        if poly_idx is None or first_vertex_idx is None:
            return False
        if not (0 <= poly_idx < len(self.polygons)):
            return False

        poly = self.polygons[poly_idx]
        if not poly.closed:
            return False

        n = len(poly.vertices)
        if n < 4:
            return False

        if not (0 <= second_vertex_idx < n):
            return False
        if first_vertex_idx == second_vertex_idx:
            return False

        a, b = sorted((first_vertex_idx, second_vertex_idx))

        # Adjacent vertices cannot define two valid polygons.
        if (b - a) <= 1 or (a == 0 and b == n - 1):
            return False

        chain1 = list(poly.vertices[a:b + 1])
        chain2 = list(poly.vertices[b:]) + list(poly.vertices[:a + 1])

        if len(chain1) < 3 or len(chain2) < 3:
            return False

        self.record_history()

        label = poly.label
        self.polygons[poly_idx] = Polygon(vertices=chain1, label=label, closed=True)
        self.polygons.insert(poly_idx + 1, Polygon(vertices=chain2, label=label, closed=True))

        self.selection.primary = poly_idx
        self.selection.items = {poly_idx}
        self.selected_vertex = None
        self.mode = EditMode.IDLE
        self._pending_merge_target = None
        self._pending_merge_source = None
        self._merge_ready = False
        self.redraw()
        return True

    def split_selected_polygon_at_point(self, point: Point) -> bool:
        """Split selected polygon by clicking a second vertex."""
        poly_idx = self.selection.primary
        if poly_idx is None or self.selected_vertex is None:
            return False

        picked_idx, vertex_idx = self._pick_polygon_at(point, fast_reject=False)
        if picked_idx != poly_idx or vertex_idx is None:
            return False

        return self.split_selected_polygon_with_vertex(vertex_idx)

    def redraw(self):
        """Redraw all completed polygons and the active preview."""
        self.canvas.delete(self.polygon_tag)
        self._preview_items.clear_ids()
        self._polygon_items = [CanvasItemGroup() for _ in self.polygons]
        for idx, polygon in enumerate(self.polygons):
            self._draw_polygon_shape(
                polygon,
                selected=(idx == self.selection.primary) or (idx in self.selection.items),
                item_group=self._polygon_items[idx],
            )
        self._draw_preview()
    
    def bind_events(self):
        self.canvas.tag_bind(self.polygon_tag, "<Button-1>", self._on_mouse_down, add="+")
        self.canvas.tag_bind(self.polygon_tag, "<Double-Button-1>", self._on_double_click, add="+")
        self.canvas.bind("<B1-Motion>", self._on_mouse_move, add="+")
        self.canvas.bind("<ButtonRelease-1>", self._on_mouse_up, add="+")
        self.canvas.bind("<Button-1>", self._on_canvas_click, add="+")
        self.canvas.bind("<Key-m>", lambda e: self.confirm_merge() or "break")

    def _on_canvas_click(self, event):
        if not self.enabled:
            return

        # If the click hits any polygon item, let the tag bindings handle it.
        cx = self.canvas.canvasx(event.x)
        cy = self.canvas.canvasy(event.y)
        hit_items = self.canvas.find_overlapping(cx, cy, cx, cy)
        for item in hit_items:
            tags = set(self.canvas.gettags(item))
            if self.polygon_tag in tags or self.annotation_tag in tags:
                return

        pt = self._event_to_point(event)
        ctrl_down = bool(getattr(event, "state", 0) & shortcut_state_mask())
        picked_idx, _ = self._pick_polygon_at(pt, fast_reject=False)

        if picked_idx is None:
            if ctrl_down:
                return
            if self.selection.primary is not None or self.selection.items:
                self.select_polygon(None)
                self._notify_selection()
            return

        self.select_polygon(picked_idx, additive=ctrl_down)
        self._notify_selection()
        return "break"

    def _on_mouse_down(self, event):
        if not self.enabled:
            return
        state = getattr(event, "state", 0)
        ctrl_down = bool(state & shortcut_state_mask())
        shift_down = bool(state & 0x1)
        pt = self._event_to_point(event)

        if shift_down:
            if self.split_selected_polygon_at_point(pt):
                self._notify_modified()
                self._notify_selection()
                return "break"

            picked_idx, vertex_idx = self._pick_polygon_at(pt, fast_reject=False)
            if (
                picked_idx is not None
                and vertex_idx is not None
                and self.selection.primary is not None
                and picked_idx == self.selection.primary
            ):
                self.selected_vertex = vertex_idx
                self._redraw_polygon(picked_idx)
                self._notify_selection()
                return "break"

        if ctrl_down:
            self.select_polygon_at(pt, additive=True)
            self._notify_selection()
            return "break"

        if self.start_drag(pt):
            self._last_drag_canvas = (self.canvas.canvasx(event.x), self.canvas.canvasy(event.y))
            self._current_drag_point_img = pt
            self._drag_remainder = (0.0, 0.0)
            self._notify_selection()
            return "break"

        self.select_polygon_at(pt)
        self._notify_selection()
        return "break"

    def _on_mouse_move(self, event):
        if not self.enabled:
            return
        if self.mode not in (EditMode.DRAG_VERTEX, EditMode.DRAG_POLYGON):
            return
        if self._last_drag_canvas is None or self._current_drag_point_img is None:
            return

        cur_canvas = (self.canvas.canvasx(event.x), self.canvas.canvasy(event.y))
        dx_canvas = cur_canvas[0] - self._last_drag_canvas[0]
        dy_canvas = cur_canvas[1] - self._last_drag_canvas[1]

        scale = self._scale_factor if self._scale_factor > 0 else 1.0
        dx_img_f = dx_canvas / scale
        dy_img_f = dy_canvas / scale

        accum_x = self._drag_remainder[0] + dx_img_f
        accum_y = self._drag_remainder[1] + dy_img_f

        step_x = int(accum_x) if accum_x >= 0 else int(accum_x) if accum_x == int(accum_x) else int(accum_x) - 1
        step_y = int(accum_y) if accum_y >= 0 else int(accum_y) if accum_y == int(accum_y) else int(accum_y) - 1

        self._drag_remainder = (accum_x - step_x, accum_y - step_y)

        moved = False
        if step_x != 0 or step_y != 0:
            new_point = (self._current_drag_point_img[0] + step_x, self._current_drag_point_img[1] + step_y)
            if self.drag_to(new_point):
                self._current_drag_point_img = new_point
                moved = True

        self._last_drag_canvas = cur_canvas
        if moved:
            return "break"

    def _on_mouse_up(self, event):
        if not self.enabled:
            return
        self.end_drag()
        self._last_drag_canvas = None
        self._current_drag_point_img = None
        self._drag_remainder = (0.0, 0.0)
        self._notify_modified()
        return "break"
    
    def _after_history_operation(self):
        """Called after undo/redo to notify UI."""
        self._notify_modified()
    
    def _on_double_click(self, event):
        """
        Handle double-click on polygon:
        - If very close to a vertex (within snap_radius): teleport that vertex
        - If on an edge (not very close to a vertex): insert a new vertex
        """
        if not self.enabled:
            return
        
        pt = self._event_to_point(event)
        
        vertex_threshold = self.vertex_click_radius
        best_poly_idx: Optional[int] = None
        best_vertex_idx: Optional[int] = None
        best_vertex_dist = float("inf")
        
        for idx, poly in enumerate(self.polygons):
            vertex_idx = poly.nearest_vertex(pt)
            if vertex_idx is not None:
                dist = poly.vertex_distance(vertex_idx, pt)
                if dist <= vertex_threshold and dist < best_vertex_dist:
                    best_vertex_dist = dist
                    best_poly_idx = idx
                    best_vertex_idx = vertex_idx
        
        # Case 1: Double-click directly on a vertex → teleport vertex
        if best_poly_idx is not None and best_vertex_idx is not None:
            self.record_history()
            clamped_pt = self._clamp_point(pt)
            self.polygons[best_poly_idx].vertices[best_vertex_idx] = clamped_pt
            old_selected = self._selected_indices()
            old_primary = self.selection.primary
            self.selection.primary = best_poly_idx
            self.selected_vertex = best_vertex_idx
            self._redraw_selection_change(old_selected, old_primary)
            self._notify_modified()
            return "break"
        
        # Case 2: Double-click on an edge (not on a vertex) → insert new vertex
        best_edge_poly_idx: Optional[int] = None
        best_edge_idx: Optional[int] = None
        best_edge_dist = float("inf")
        
        for idx, poly in enumerate(self.polygons):
            result = poly.find_closest_edge(pt, max_distance=self.hit_tolerance)
            if result is not None:
                edge_idx, dist = result
                if dist < best_edge_dist:
                    best_edge_dist = dist
                    best_edge_poly_idx = idx
                    best_edge_idx = edge_idx
        
        if best_edge_poly_idx is not None and best_edge_idx is not None:
            self.record_history()
            clamped_pt = self._clamp_point(pt)
            poly = self.polygons[best_edge_poly_idx]
            new_vertex_idx = poly.insert_vertex_on_edge(best_edge_idx, clamped_pt)
            old_selected = self._selected_indices()
            old_primary = self.selection.primary
            self.selection.primary = best_edge_poly_idx
            self.selected_vertex = new_vertex_idx
            self._redraw_selection_change(old_selected, old_primary)
            self._notify_modified()
            return "break"
        
        return None

    def select_polygon(self, index: Optional[int], additive: bool = False):
        """Select polygon by index and refresh drawing."""
        if index is not None and (index < 0 or index >= len(self.polygons)):
            index = None
        old_selected = self._selected_indices()
        old_primary = self.selection.primary
        self.selection.select(index, additive=additive)
        self.selected_vertex = None
        self._redraw_selection_change(old_selected, old_primary)
        return self.selection.primary


    def _pick_polygon_at(self, point: Point, fast_reject: bool = True) -> Tuple[Optional[int], Optional[int]]:
        """Return (polygon_idx, vertex_idx) if hit; otherwise (None, None)."""
        if not self.polygons:
            return None, None
        
        # Fast reject: if click doesn't overlap any polygon items, skip O(n) scan
        # if fast_reject:
        try:
            cx, cy = self._canvas_point(point)  # convert image -> canvas coords
            hit_pad = 3
            hit_items = self.canvas.find_overlapping(
                cx - hit_pad, cy - hit_pad, cx + hit_pad, cy + hit_pad
            )
        except tk.TclError:
            hit_items = ()
        if hit_items:
            hit = False
            for item in hit_items:
                tags = set(self.canvas.gettags(item))
                if self.polygon_tag in tags or self.annotation_tag in tags:
                    hit = True
                    break
            if not hit:
                return None, None
        else:
            return None, None

        px, py = point
        nearest: Tuple[Optional[int], Optional[int], float] = (None, None, float("inf"))

        for idx, poly in enumerate(self.polygons):
            vertex_idx = poly.nearest_vertex((px, py))
            if vertex_idx is None:
                continue
            dist = poly.vertex_distance(vertex_idx, (px, py))
            if dist <= self.hit_tolerance and dist < nearest[2]:
                nearest = (idx, vertex_idx, dist)

        if nearest[0] is not None:
            return nearest[0], nearest[1]

        picked_idx = None
        best_distance = float("inf")
        for idx, poly in enumerate(self.polygons):
            if poly.contains_point(point):
                picked_idx = idx
                best_distance = 0.0
                break
            edge_dist = poly.distance_to_point(point)
            if edge_dist < best_distance and edge_dist <= self.hit_tolerance:
                picked_idx = idx
                best_distance = edge_dist

        return picked_idx, None

    def select_polygon_at(self, point: Point, additive: bool = False) -> Optional[int]:
        self.selected_vertex = None

        picked_idx, vertex_idx = self._pick_polygon_at(point, fast_reject=False)

        if picked_idx is None:
            return self.select_polygon(None, additive=additive)

        selected = self.select_polygon(picked_idx, additive=additive)

        if selected is not None and vertex_idx is not None and selected == picked_idx:
            self.selected_vertex = vertex_idx
            self._redraw_polygon(picked_idx)

        return selected

    def start_drag(self, point: Point) -> bool:
        """Begin an interaction at the given point (image coords)."""
        if self.mode == EditMode.ADDING or not self.polygons:
            return False

        picked_idx, picked_vertex = self._pick_polygon_at(point, fast_reject=False)
        if picked_idx is not None:
            if self.selection.primary != picked_idx:
                self.select_polygon(picked_idx, additive=False)
            if picked_vertex is not None:
                self.selected_vertex = picked_vertex
        elif self.selection.primary is None:
            return False

        if self.selection.primary is None or not (0 <= self.selection.primary < len(self.polygons)):
            return False

        poly = self.polygons[self.selection.primary]
        vertex_idx = poly.nearest_vertex(point)

        if vertex_idx is not None and poly.vertex_distance(vertex_idx, point) <= self.hit_tolerance:
            self.record_history()
            self.selected_vertex = vertex_idx
            self.mode = EditMode.DRAG_VERTEX
        elif poly.contains_point(point) or poly.distance_to_point(point) <= self.hit_tolerance:
            self.record_history()
            self.selected_vertex = None
            self.mode = EditMode.DRAG_POLYGON
        else:
            return False

        self._last_drag_point = point
        return True

    def drag_to(self, point: Point) -> bool:
        """Continue an active drag; returns True if a change occurred."""
        if self.mode not in (EditMode.DRAG_VERTEX, EditMode.DRAG_POLYGON) or self._last_drag_point is None:
            return False
        if self.selection.primary is None or not (0 <= self.selection.primary < len(self.polygons)):
            return False
        
        dx = point[0] - self._last_drag_point[0]
        dy = point[1] - self._last_drag_point[1]
        if dx == 0 and dy == 0:
            return False

        changed = False
        poly = self.polygons[self.selection.primary]
        if self.mode == EditMode.DRAG_VERTEX and self.selected_vertex is not None:
            vx, vy = poly.vertices[self.selected_vertex]
            target = (vx + dx, vy + dy)
            snapped, snap_target = self._snap_point(target, ignore_poly=self.selection.primary)
            if snap_target is not None:
                sx, sy = snapped
                prev_dist2 = (vx - sx) * (vx - sx) + (vy - sy) * (vy - sy)
                next_dist2 = (target[0] - sx) * (target[0] - sx) + (target[1] - sy) * (target[1] - sy)
                if next_dist2 > prev_dist2:
                    snapped = target
                    snap_target = None

            dx = snapped[0] - vx
            dy = snapped[1] - vy
            changed = poly.move_vertex(self.selected_vertex, dx, dy, self._clamp_point_fn)

            if snap_target:
                self._pending_merge_target = snap_target
                self._pending_merge_source = (self.selection.primary, self.selected_vertex)
                self._merge_ready = False
            else:
                self._pending_merge_target = None
                self._pending_merge_source = None
                self._merge_ready = False

        elif self.mode == EditMode.DRAG_POLYGON:
            changed = poly.move_by(dx, dy, self._clamp_point_fn)
            self._pending_merge_target = None
            self._pending_merge_source = None
            self._merge_ready = False

        if changed:
            self._last_drag_point = point
            self._redraw_polygon(self.selection.primary)
        return changed

    def end_drag(self):
        """Finish the current drag interaction."""
        self.mode = EditMode.ADDING if self._current_points else EditMode.IDLE
        self._last_drag_point = None
        had_pending = bool(self._pending_merge_target and self._pending_merge_source)
        if had_pending:
            if self.merge_requires_confirm:
                self._merge_ready = True
            else:
                if self._perform_merge():
                    self._notify_modified()
                self._pending_merge_target = None
                self._pending_merge_source = None
                self._merge_ready = False
        else:
            self._merge_ready = False
            self._pending_merge_target = None
            self._pending_merge_source = None

    def clear_selection(self):
        old_selected = self._selected_indices()
        old_primary = self.selection.primary
        self.selection.clear()
        self.selected_vertex = None
        self.mode = EditMode.ADDING if self._current_points else EditMode.IDLE
        self._last_drag_point = None
        self._redraw_selection_change(old_selected, old_primary)

    def select_all(self) -> int:
        """Select all polygons; returns count selected."""
        count = len(self.polygons)
        if count == 0:
            self.clear_selection()
            return 0
        self.selection.select_all(count)
        self.selected_vertex = None
        self.redraw()
        return count

    def selected_count(self) -> int:
        """Return number of selected polygons."""
        return self.selection.count()

    def _clamp_polygon(self, polygon: Sequence[Point]) -> List[Point]:
        if not self._clamp_point_fn:
            return list(polygon)
        return [self._clamp_point_fn(pt) for pt in polygon]

    def _clamp_point(self, point: Point) -> Point:
        if not self._clamp_point_fn:
            return point
        return self._clamp_point_fn(point)

    def _canvas_point(self, point: Point) -> Point:
        x, y = point
        return self.to_display_coords(x, y)

    def _snap_point(self, point: Point, ignore_poly: Optional[int]) -> Tuple[Point, Optional[Tuple[int, int]]]:
        hit = find_closest_vertex(point[0], point[1], [p.vertices for p in self.polygons], ignore_poly_idx=ignore_poly)
        if hit and hit[2] <= self.snap_radius:
            pi, vi, _ = hit
            return self.polygons[pi].vertices[vi], (pi, vi)
        return point, None

    def _perform_merge(self):
        if self.merge_requires_confirm and not self._merge_ready:
            return False
        if not self._pending_merge_target or not self._pending_merge_source:
            return False
        src_idx, src_vtx = self._pending_merge_source
        dst_idx, dst_vtx = self._pending_merge_target
        if dst_idx == src_idx:
            return False
        src_poly = self.polygons[src_idx]
        dst_poly = self.polygons[dst_idx]

        merged_vertices: List[Point] = []
        merged_closed = dst_poly.closed and src_poly.closed

        if src_poly.closed and dst_poly.closed:
            merged_vertices = stitch_closed_polygons(
                src_poly.vertices, dst_poly.vertices, src_vtx, dst_vtx
            )
            if not merged_vertices:
                return False
        else:
            if not src_poly.closed and src_vtx not in (0, len(src_poly.vertices) - 1):
                return False
            if not dst_poly.closed and dst_vtx not in (0, len(dst_poly.vertices) - 1):
                return False
            merged_vertices = merge_polylines(dst_poly.vertices, src_poly.vertices, dst_vtx, src_vtx)
        
        merged_vertices = dedupe_vertices(merged_vertices, merged_closed)
        if merged_closed and len(merged_vertices) < 3:
            return False
        if not merged_closed and len(merged_vertices) < 2:
            return False

        self.record_history()
        merged_label = dst_poly.label or src_poly.label
        keep_idx = min(src_idx, dst_idx)
        drop_idx = max(src_idx, dst_idx)
        self.polygons[keep_idx] = Polygon(vertices=merged_vertices, label=merged_label, closed=merged_closed)
        self.polygons.pop(drop_idx)
        self.selection.primary = keep_idx
        self.selected_vertex = None
        self.selection.items = {keep_idx}
        self.redraw()
        self._pending_merge_target = None
        self._pending_merge_source = None
        self._merge_ready = False
        return True

    def confirm_merge(self) -> bool:
        """User-initiated confirmation to complete a pending merge."""
        if not self._pending_merge_target or not self._pending_merge_source:
            return False
        self._merge_ready = True
        did_merge = self._perform_merge()
        self._merge_ready = False
        if did_merge:
            self._notify_modified()
        else:
            self._pending_merge_target = None
            self._pending_merge_source = None
        return did_merge

    def _draw_polygon_shape(
        self,
        polygon: Polygon,
        selected: bool = False,
        item_group: Optional[CanvasItemGroup] = None
    ):
        points = [self._canvas_point(pt) for pt in polygon.vertices]
        flat = [coord for point in points for coord in point]
        outline = self.selected_outline_color if selected else self.outline_color
        handle_color = self.selected_handle_color if selected else self.handle_color

        if polygon.closed and len(flat) >= 6:
            item_id = self.canvas.create_polygon(
                *flat,
                outline=outline,
                fill="",
                width=3 if selected else 2,
                tags=(self.annotation_tag, self.polygon_tag, "ann"),
            )
            if item_group:
                item_group.add(item_id)
        elif len(points) >= 2:
            item_id = self.canvas.create_line(
                *[coord for pt in points for coord in pt],
                fill=outline,
                width=3 if selected else 2,
                smooth=False,
                splinesteps=12,
                tags=(self.annotation_tag, self.polygon_tag, "ann"),
            )
            if item_group:
                item_group.add(item_id)
        
        if selected and (self.selection.primary is not None):
            if polygon is self.polygons[self.selection.primary]:
                for vidx, (x, y) in enumerate(points):
                    is_active_vertex = (self.selected_vertex == vidx)
                    radius = 6 if is_active_vertex else 5
                    fill = "#ffd166" if is_active_vertex else handle_color
                    outline = "#1f2937" if is_active_vertex else "white"
                    width = 2 if is_active_vertex else 1

                    item_id = self.canvas.create_oval(
                        x - radius,
                        y - radius,
                        x + radius,
                        y + radius,
                        fill=fill,
                        outline=outline,
                        width=width,
                        tags=(self.annotation_tag, self.polygon_tag, "ann", "handles"),
                    )
                    if item_group:
                        item_group.add(item_id)

    def _draw_preview(self):
        self._delete_preview_items()
        if not self._current_points:
            return
        points = [self._canvas_point(pt) for pt in self._current_points]
        for idx in range(len(points) - 1):
            self._preview_items.add(
                self.canvas.create_line(
                    *points[idx],
                    *points[idx + 1],
                    fill=self.preview_color,
                    width=2,
                    dash=(4, 2),
                    tags=(self.annotation_tag, self.polygon_tag, "ann"),
                )
            )
        for x, y in points:
            self._preview_items.add(
                self.canvas.create_oval(
                    x - 4,
                    y - 4,
                    x + 4,
                    y + 4,
                    fill=self.preview_color,
                    outline="white",
                    width=1,
                    tags=(self.annotation_tag, self.polygon_tag, "ann", "handles"),
                )
            )

    def _delete_preview_items(self):
        self._preview_items.clear(self.canvas)

    def _selected_indices(self) -> set[int]:
        indices = set(self.selection.items)
        if self.selection.primary is not None:
            indices.add(self.selection.primary)
        return indices

    def _redraw_polygon(self, idx: Optional[int]) -> None:
        if idx is None or idx < 0 or idx >= len(self.polygons):
            return
        if idx >= len(self._polygon_items):
            self._polygon_items.extend(
                CanvasItemGroup() for _ in range(idx + 1 - len(self._polygon_items))
            )
        group = self._polygon_items[idx]
        group.clear(self.canvas)
        selected = (idx == self.selection.primary) or (idx in self.selection.items)
        self._draw_polygon_shape(self.polygons[idx], selected=selected, item_group=group)

    def _redraw_selection_change(self, old_selected: set[int], old_primary: Optional[int]) -> None:
        new_selected = self._selected_indices()
        indices = old_selected ^ new_selected
        if old_primary is not None:
            indices.add(old_primary)
        if self.selection.primary is not None:
            indices.add(self.selection.primary)
        for idx in indices:
            self._redraw_polygon(idx)
    
    def request_redraw(self) -> None:
        self.redraw()

    def _capture_state(self):
        polygons_copy = [
            Polygon(vertices=list(poly.vertices), label=poly.label, closed=poly.closed)
            for poly in self.polygons
        ]
        return (
            polygons_copy,
            list(self._current_points),
            self.selection.primary,
            self.selection.sorted_items(),
        )

    def _restore_state(self, state):
        polygons_copy, current_points, selected_polygon, selected_polygons = state
        self.polygons = [
            Polygon(vertices=list(poly.vertices), label=poly.label, closed=poly.closed)
            for poly in polygons_copy
        ]
        self._current_points = list(current_points)
        self.selection.primary = (
            selected_polygon if selected_polygon is None or selected_polygon < len(self.polygons) else None
        )
        self.selection.items = set(
            idx for idx in selected_polygons if 0 <= idx < len(self.polygons)
        )
        self.selected_vertex = None
        self.mode = EditMode.ADDING if self._current_points else EditMode.IDLE
        self._last_drag_point = None
        self.redraw()

