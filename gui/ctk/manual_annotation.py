"""
Manual annotation overlay that is embedded directly in the main annotator canvas.
"""

from __future__ import annotations

from typing import Callable, List, Optional, Sequence, Tuple, TYPE_CHECKING

import math
import numpy as np
from PIL import Image, ImageTk
import customtkinter as ctk

from core.editors import PolygonEditor
from core.controllers import MaskOverlayController
from core.ui.platform import IS_MACOS, shortcut_state_mask
from core.services.geometry import (
    image_bbox,
    image_to_display_coords,
    event_to_image_coords,
    event_to_image_coords_float,
)


if TYPE_CHECKING:
    from gui.ctk.annotation_window import SegmentationAnnotator

AnnotationResult = dict


class ManualAnnotationTool:
    """
    Controls manual annotation tools (box, polygon, brush) as an overlay.
    """

    TOOL_BOX = "box"
    TOOL_POLYGON = "polygon"
    TOOL_POINTS = "points"

    def __init__(self, annotator: "SegmentationAnnotator"):
        self.annotator = annotator
        self.canvas = annotator.canvas
        self.box_editor = annotator.box_editor

        self.callback: Optional[Callable[[AnnotationResult], None]] = None

        self.palette = ctk.CTkFrame(
            annotator.center_frame,
            corner_radius=0,
            border_width=1,
            border_color=("gray60", "gray30"),
            fg_color=("gray92", "gray12"),
        )
        self.palette.bind("<Enter>", lambda e: self.palette.lift())

        self.tool_buttons = {}
        self.active_tool = self.TOOL_BOX
        self._edit_mode_active = False
        self._prev_box_editor_enabled = True
        self.state_callback: Optional[Callable[[bool, str], None]] = None

        self.annotation_tag = "manual_annotation"
        self.box_tag = "manual_box"
        self.polygon_tag = "manual_polygon"
        self.point_tag = "manual_point"

        self._pending_boxes: Sequence[Sequence[int]] = []
        self._pending_polygons: Sequence[Sequence[Tuple[int, int]]] = []

        self.box_start: Optional[Tuple[int, int]] = None
        self.box_preview_id: Optional[int] = None

        self.polygon_editor = PolygonEditor(
            canvas=self.canvas,
            to_display_coords=self._display_coords,
            annotation_tag=self.annotation_tag,
            polygon_tag=self.polygon_tag,
        )
        self.polygon_editor.set_clamp_fn(self._clamp_polygon_point)
        self.polygon_editor.set_enabled(False)
        self.polygon_editor.on_polygon_modified = self._after_polygon_history_change

        self.mask_array: Optional[np.ndarray] = None
        self.mask_overlay_controller = MaskOverlayController(self.canvas, max_cache_entries=2)

        self.active = False
        self._mask_was_visible = False

        self._manual_bindtag = f"ManualAnnotation_{id(self)}"
        self._manual_class_bound = False
        self._polygon_dragging = False
        self._sam_points_enabled = False
        self._current_drag_point: Optional[Tuple[int, int]] = None
        self._last_drag_canvas: Optional[Tuple[float, float]] = None
        self._drag_remainder_img: Tuple[float, float] = (0.0, 0.0)
        self._point_radius = 5
        self._prompt_points: List[Tuple[int, int, int]] = []
        self._box_prompt_label: Optional[int] = None

        self._build_ui()
        self.set_prompt_points_enabled(False)
        self.palette_visible = False

    def _build_ui(self):
        ctk.CTkLabel(self.palette, text="Tools", font=("Roboto Medium", 12)).pack(padx=10, pady=(10, 4))
        self._add_tool_button("Box", self.TOOL_BOX)
        self._add_tool_button("Polygon", self.TOOL_POLYGON)
        self._add_tool_button("Points", self.TOOL_POINTS)

        button_row = ctk.CTkFrame(self.palette, fg_color="transparent")
        button_row.pack(fill="x", padx=10, pady=(0, 10))
        ctk.CTkButton(button_row, text="Cancel", width=130, command=self._cancel, fg_color=("gray70", "gray40")).pack(side="left", padx=(0, 5))
        ctk.CTkButton(button_row, text="OK", width=130, command=self._confirm, fg_color=("#4ade80", "#1f913e")).pack(side="right", padx=(5, 0))

        self._set_tool(self.TOOL_BOX)

    def _add_tool_button(self, text: str, tool: str):
        btn = ctk.CTkButton(
            self.palette,
            text=text,
            width=150,
            command=lambda t=tool: self._set_tool(t),
            fg_color=("#22303f", "#1b242e"),
            hover_color=("#2d4056", "#1b242e"),
        )
        btn.pack(padx=10, pady=(0, 4))
        self.tool_buttons[tool] = btn

    def _set_tool(self, tool: str):
        if tool == self.TOOL_POINTS and not self._sam_points_enabled:
            return
        for key, button in self.tool_buttons.items():
            button.configure(fg_color=("#4ade80", "#1f913e") if key == tool else ("#22303f", "#1b242e"), text_color="white")
        self.active_tool = tool
        self._notify_state()

    def set_state_callback(self, callback: Optional[Callable[[bool, str], None]]):
        """Register a callback to notify parent about manual tool state."""
        self.state_callback = callback
    
    def set_prompt_points_enabled(self, enabled: bool):
        """Show/hide the SAM prompt points tool."""
        self._sam_points_enabled = bool(enabled)
        btn = self.tool_buttons.get(self.TOOL_POINTS)
        if not btn:
            return
        if self._sam_points_enabled:
            if not btn.winfo_ismapped():
                btn.pack(padx=10, pady=(0, 4))
        else:
            if btn.winfo_ismapped():
                btn.pack_forget()
            if self.active_tool == self.TOOL_POINTS:
                self._set_tool(self.TOOL_BOX)
            self.clear_prompt_points()

    def clear_prompt_points(self):
        self._prompt_points = []
        self.canvas.delete(self.point_tag)

    def has_prompt_points(self) -> bool:
        return bool(self._prompt_points)

    def get_prompt_points(self) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
        positives = [(x, y) for (x, y, label) in self._prompt_points if label == 1]
        negatives = [(x, y) for (x, y, label) in self._prompt_points if label == 0]
        return positives, negatives

    def prepare_session(
        self,
        initial_boxes: Sequence[Sequence[int]],
        initial_polygons: Sequence[Sequence[Tuple[int, int]]],
        callback: Callable[[AnnotationResult], None],
    ):
        # Store inputs; do NOT activate yet
        self._pending_boxes = initial_boxes
        self._pending_polygons = initial_polygons
        self.callback = callback
        self.clear_prompt_points()

        # Keep BoxEditor in its current state (normal selection still works)
        self.active = False
        self._edit_mode_active = False

        # Just show the palette so user can choose tool
        if not self.palette_visible:
            self.palette.place(in_=self.canvas, x=10, y=10)
            self.palette_visible = True
            self.palette.lift()

        self._notify_state(active_override=False)

    def activate(
        self,
        initial_boxes: Sequence[Sequence[int]],
        initial_polygons: Sequence[Sequence[Tuple[int, int]]],
        callback: Callable[[AnnotationResult], None],
    ):
        if not self.annotator.original_image:
            return
        self.active = True
        self._prev_polygon_editor_enabled = self.polygon_editor.enabled
        self.polygon_editor.set_enabled(False)
        self._edit_mode_active = False
        self._bind_events()
        self._prev_box_editor_enabled = self.box_editor.enabled
        # Disable BoxEditor; enable temporarily via the primary modifier+Click when needed.
        self.box_editor.set_enabled(False)
        self.callback = callback
        self.palette.place(in_=self.canvas, x=10, y=10)
        self.palette_visible = True
        self._mask_was_visible = self.annotator.mask_overlay_visible
        if self._mask_was_visible:
            self.annotator._hide_mask_overlay()
        
        # don't store boxes locally anymore, rely on BoxEditor
        self.polygon_editor.reset(initial_polygons)
        self._redraw_polygons()
        self._update_mask_overlay()
        self._notify_state(active_override=True)
        self.annotator._overlay_dirty = True

    def _reset_mask(self, masks: Sequence[np.ndarray]):
        height, width = self._image_dimensions()
        if height <= 0 or width <= 0:
            self.mask_array = np.zeros((1, 1), dtype=np.uint8)
        else:
            self.mask_array = np.zeros((height, width), dtype=np.uint8)
        if masks:
            last = np.asarray(masks[-1], dtype=np.uint8)
            if last.shape == self.mask_array.shape:
                self.mask_array = np.maximum(self.mask_array, last)
        self._clear_mask_overlay()

    def _image_dimensions(self) -> Tuple[int, int]:
        if not self.annotator.original_image:
            return 0, 0
        return self.annotator.original_image.size[1], self.annotator.original_image.size[0]

    def _ensure_manual_class_bindings(self):
        """Bind manual handlers once under a dedicated bindtag (class binding)."""
        if self._manual_class_bound:
            return

        tag = self._manual_bindtag

        self.canvas.bind_class(tag, "<Button-1>", self._on_button1_down)
        self.canvas.bind_class(tag, "<B1-Motion>", self._on_button1_motion)
        self.canvas.bind_class(tag, "<ButtonRelease-1>", self._on_button1_release)
        self.canvas.bind_class(tag, "<ButtonRelease-3>", self._on_button3_release)

        self.canvas.bind_class(tag, "<Button-3>", self._on_button3_down)
        self.canvas.bind_class(tag, "<B3-Motion>", self._on_button3_motion)

        self.canvas.bind_class(tag, "<Double-Button-1>", self._on_double_click)

        self.canvas.bind_class(tag, "<Delete>", self._on_delete_key)
        self.canvas.bind_class(tag, "<BackSpace>", self._on_delete_key)
        if IS_MACOS:
            self.canvas.bind_class(tag, "<Command-a>", self._on_select_all_shortcut)
            self.canvas.bind_class(tag, "<Command-A>", self._on_select_all_shortcut)
        else:
            self.canvas.bind_class(tag, "<Control-a>", self._on_select_all_shortcut)
            self.canvas.bind_class(tag, "<Control-A>", self._on_select_all_shortcut)
        
        self._manual_class_bound = True
    
    def _enable_manual_bindtag(self):
        """Enable manual input by inserting our bindtag into the canvas bindtags."""
        tags = list(self.canvas.bindtags())
        if self._manual_bindtag not in tags:
            # Put first so manual can intercept and optionally return "break"
            tags.insert(0, self._manual_bindtag)
            self.canvas.bindtags(tuple(tags))
        self.canvas.focus_set()

    def _bind_events(self):
        self._ensure_manual_class_bindings()
        self._enable_manual_bindtag()

    def _is_ctrl_pressed(self, event) -> bool:
        """Check the primary modifier from Tk event state."""
        return bool(getattr(event, "state", 0) & shortcut_state_mask())

    def _is_shift_pressed(self, event) -> bool:
        """Check Shift modifier from Tk event state."""
        return bool(getattr(event, "state", 0) & 0x1)
    
    def _sam3_box_prompts_enabled(self) -> bool:
        model = str(self.annotator.ai_config.get("model", "")).lower()
        return "sam3" in model or "sam 3" in model

    def _notify_state(self, active_override: Optional[bool] = None):
        """Notify parent about active state/tool for UI updates."""
        if not self.state_callback:
            return
        is_active = self.active if active_override is None else active_override
        self.state_callback(is_active, self.active_tool)

    def _disable_manual_bindtag(self):
        """Disable manual input by removing our bindtag from the canvas bindtags."""
        tags = tuple(t for t in self.canvas.bindtags() if t != self._manual_bindtag)
        self.canvas.bindtags(tags)

    def _unbind_events(self):
        self._disable_manual_bindtag()

    def deactivate(self):
        self.active = False
        self.palette.place_forget()
        self._clear_manual_drawings()
        self.box_editor.set_enabled(True)
        self._edit_mode_active = False
        self._unbind_events()
        self._clear_mask_overlay()
        if self._mask_was_visible and self.annotator.mask_available:
            self.annotator.mask_overlay_visible = True
            self.annotator.mask_overlay_var.set(True)
            self.annotator._show_mask_overlay()
        self.palette_visible = False
        self.polygon_editor.set_enabled(False)
        self.callback = None
        self._notify_state(active_override=False)
        self.annotator._overlay_dirty = True
        
    def _clear_manual_drawings(self):
        self.canvas.delete(self.annotation_tag)
        self.clear_prompt_points()
        self.polygon_editor.clear()
        self.box_start = None
        self.box_preview_id = None
        self._box_prompt_label = None
    
    def _add_prompt_point(self, event, positive: bool):
        if not self._sam_points_enabled:
            return
        x, y = self._image_coords_from_event(event)
        label = 1 if positive else 0
        self._prompt_points.append((x, y, label))
        self._draw_prompt_points()

    def _draw_prompt_points(self):
        self.canvas.delete(self.point_tag)
        if not self._prompt_points:
            return
        radius = self._point_radius
        for x, y, label in self._prompt_points:
            sx, sy = self._display_coords(x, y)
            color = "#22c55e" if label == 1 else "#ef4444"
            self.canvas.create_oval(
                sx - radius,
                sy - radius,
                sx + radius,
                sy + radius,
                fill=color,
                outline="white",
                width=2,
                tags=(self.annotation_tag, self.point_tag),
            )
        self._raise_annotations()

    def _delete_last_prompt_point(self):
        if not self._prompt_points:
            return False
        self._prompt_points.pop()
        self._draw_prompt_points()
        return True

    def _image_bbox(self):
        if self.annotator.canvas_image_bbox:
            return self.annotator.canvas_image_bbox
        return image_bbox(self.canvas, self.annotator.canvas_image)

    def _display_coords(self, x, y):
        bbox = self._image_bbox()
        scale = self.annotator.scale_factor or 1.0
        return image_to_display_coords(x, y, bbox, scale)

    def _image_coords_from_event(self, event) -> Tuple[int, int]:
        bbox = self._image_bbox()
        scale = self.annotator.scale_factor or 1.0
        display_size = (self.annotator.display_width, self.annotator.display_height)
        image_size = self.annotator.original_image.size
        return event_to_image_coords(
            event,
            self.canvas,
            bbox,
            display_size,
            image_size,
            scale,
        )
    
    def _image_coords_from_event_float(self, event) -> Tuple[float, float]:
        bbox = self._image_bbox()
        scale = self.annotator.scale_factor or 1.0
        image_size = self.annotator.original_image.size
        return event_to_image_coords_float(
            event,
            self.canvas,
            bbox,
            image_size,
            scale,
        )

    def _clamp_polygon_point(self, point: Tuple[int, int]) -> Tuple[int, int]:
        if not self.annotator.original_image:
            return point
        width, height = self.annotator.original_image.size
        return (
            max(0, min(width - 1, point[0])),
            max(0, min(height - 1, point[1])),
        )

    def _trigger_update(self):
        """Trigger a sync with the main application."""
        if self.callback:
            # Gather boxes from main annotator which correctly handles the conversion
            boxes_coords, labels = self.annotator._get_image_boxes_and_labels()
            
            result: AnnotationResult = {
                "boxes": boxes_coords, # Pass converted image coords
                "labels": labels,
                "polygons": self.polygon_editor.get_polygons(),
                "masks": [],
            }
            if self.mask_array is not None and np.any(self.mask_array):
                result["masks"].append(self.mask_array.copy())
            self.callback(result)
            self.annotator._overlay_dirty = True

    def _on_button1_down(self, event):
        if not self.active:
            return
        if self.active_tool == self.TOOL_POINTS:
            self._add_prompt_point(event, positive=True)
            return "break"
        if self.active_tool == self.TOOL_BOX:
            if self._is_ctrl_pressed(event):
                # Modifier+click on empty space clears box selection
                cx = int(self.canvas.canvasx(event.x))
                cy = int(self.canvas.canvasy(event.y))
                hit = False
                if self.box_editor:
                    for box in self.box_editor.boxes:
                        if box.contains_point(cx, cy):
                            hit = True
                            break
                    if not hit:
                        self.box_editor.select_box(None)
                        return "break"

                # Otherwise, delegate to BoxEditor for modifier-select/edit
                self._edit_mode_active = True
                self.box_editor.set_enabled(True)
                try:
                    self.box_editor._on_mouse_down(event)
                except Exception:
                    pass
                return "break"

            # Default: draw new boxes (BoxEditor remains disabled)
            if self._sam3_box_prompts_enabled():
                self._box_prompt_label = 1
            else:
                self._box_prompt_label = None
            self.box_start = self._image_coords_from_event(event)
            self._update_box_preview(event)
            
        elif self.active_tool == self.TOOL_POLYGON:
            point = self._image_coords_from_event(event)
            if self._is_shift_pressed(event):
                if self.polygon_editor.split_selected_polygon_at_point(point):
                    self._after_polygon_history_change()
                    self._raise_annotations()
                    return "break"

                self.polygon_editor.select_polygon_at(point)
                self._raise_annotations()
                return "break"
            if self._is_ctrl_pressed(event):
                picked_idx, vertex_idx = self.polygon_editor._pick_polygon_at(point)
                if picked_idx is None:
                    self.polygon_editor.clear_selection()
                    self._raise_annotations()
                    return "break"

                selelection = self.polygon_editor.selection
                already_selected = (picked_idx == selelection.primary) or (picked_idx in selelection.items)

                if already_selected:
                    selelection.primary = picked_idx
                    selelection.items.add(picked_idx)
                    if vertex_idx is not None:
                        self.polygon_editor.selected_vertex = vertex_idx
                    self.polygon_editor.redraw()
                else:
                    self.polygon_editor.select_polygon(picked_idx, additive=True)

                self._raise_annotations()

                # Allow modifier-drag
                if self.polygon_editor.start_drag(point):
                    self._polygon_dragging = True
                    self._current_drag_point = point
                    self._last_drag_canvas = (self.canvas.canvasx(event.x), self.canvas.canvasy(event.y))
                    self._drag_remainder_img = (0.0, 0.0)
                    self._raise_annotations()
                    return "break"

                return "break"

            self._add_polygon_vertex(event)
            return "break"

    def _on_button1_motion(self, event):
        if not self.active:
            return
        if self._edit_mode_active and self.active_tool == self.TOOL_BOX:
            # Forward drag events to the BoxEditor while modifier-editing.
            try:
                self.box_editor._on_mouse_move(event)
            except Exception:
                pass
            return "break"
        if self.active_tool == self.TOOL_BOX and self.box_start:
            self._update_box_preview(event)
        if self.active_tool == self.TOOL_POLYGON and self._polygon_dragging:
            cur_canvas = (self.canvas.canvasx(event.x), self.canvas.canvasy(event.y))
            if self._last_drag_canvas is None or self._current_drag_point is None:
                self._last_drag_canvas = cur_canvas
                return "break"

            dx_canvas = cur_canvas[0] - self._last_drag_canvas[0]
            dy_canvas = cur_canvas[1] - self._last_drag_canvas[1]
            scale = self.annotator.scale_factor or 1.0
            dx_img_f = dx_canvas / scale
            dy_img_f = dy_canvas / scale

            accum_x = self._drag_remainder_img[0] + dx_img_f
            accum_y = self._drag_remainder_img[1] + dy_img_f
            step_x = math.floor(accum_x) if accum_x >= 0 else math.ceil(accum_x)
            step_y = math.floor(accum_y) if accum_y >= 0 else math.ceil(accum_y)
            self._drag_remainder_img = (accum_x - step_x, accum_y - step_y)

            moved = False
            if step_x or step_y:
                new_point = (self._current_drag_point[0] + step_x, self._current_drag_point[1] + step_y)
                if self.polygon_editor.drag_to(new_point):
                    self._current_drag_point = new_point
                    moved = True

            self._last_drag_canvas = cur_canvas
            if moved:
                self._raise_annotations()
            return "break"

    def _on_button1_release(self, event):
        if not self.active:
            return
        if self._edit_mode_active and self.active_tool == self.TOOL_BOX:
            # Finish BoxEditor interaction and disable it again.
            try:
                self.box_editor._on_mouse_up(event)
            except Exception:
                pass
            self.box_editor.set_enabled(False)
            self._edit_mode_active = False
            return "break"
        if self.active_tool == self.TOOL_POLYGON and self._polygon_dragging:
            point = self._image_coords_from_event(event)
            self.polygon_editor.drag_to(point)
            self.polygon_editor.end_drag()
            self._polygon_dragging = False
            self._current_drag_point = None
            self._last_drag_canvas = None
            self._drag_remainder_img = (0.0, 0.0)
            self._after_polygon_history_change()
            return "break"

        if self.active_tool == self.TOOL_BOX and self.box_start:
            self._finalize_box(event)
    
    def _on_button3_release(self, event):
        if not self.active:
            return
        if self.active_tool == self.TOOL_BOX and self.box_start:
            self._finalize_box(event)
            return "break"

    def _on_button3_down(self, event):
        if not self.active:
            return
        if self.active_tool == self.TOOL_BOX:
            if not self._sam3_box_prompts_enabled():
                return
            self._box_prompt_label = 0
            self.box_start = self._image_coords_from_event(event)
            self._update_box_preview(event)
            return "break"
        if self.active_tool == self.TOOL_POINTS:
            self._add_prompt_point(event, positive=False)
            return "break"
        if self.active_tool == self.TOOL_POLYGON:
            self._close_current_polygon()

    def _on_button3_motion(self, event):
        if not self.active:
            return
        if self.active_tool == self.TOOL_BOX and self.box_start:
            self._update_box_preview(event)
            return "break"

    def _on_double_click(self, event):
        if not self.active:
            return
        if self.active_tool == self.TOOL_POLYGON:
            self._close_current_polygon()

    def _update_box_preview(self, event):
        if self.box_preview_id:
            self.canvas.delete(self.box_preview_id)
        if not self.box_start:
            return
        end = self._image_coords_from_event(event)
        sx, sy = self._display_coords(*self.box_start)
        ex, ey = self._display_coords(*end)
        self.box_preview_id = self.canvas.create_rectangle(
            sx,
            sy,
            ex,
            ey,
            dash=(3, 3),
            outline="#f1c40f",
            width=2,
            tags=(self.annotation_tag, self.box_tag),
        )

    def _finalize_box(self, event):
        if self.box_preview_id:
            self.canvas.delete(self.box_preview_id)
            self.box_preview_id = None
        if not self.box_start:
            return
        end = self._image_coords_from_event(event)
        x1, y1 = self.box_start
        x2, y2 = end
        x1, x2 = sorted((x1, x2))
        y1, y2 = sorted((y1, y2))
        if abs(x2 - x1) >= 5 and abs(y2 - y1) >= 5:
            # Instead of storing locally, we add to BoxEditor via callback sync
            image_boxes, image_labels = self.annotator._get_image_boxes_and_labels()
            prompt_labels = self.annotator._get_box_prompt_labels()

            if len(prompt_labels) < len(image_boxes):
                prompt_labels = list(prompt_labels) + [None] * (len(image_boxes) - len(prompt_labels))

            image_boxes.append([x1, y1, x2, y2])
            image_labels.append("") # keep label empty
            prompt_labels.append(self._box_prompt_label)
            
            result: AnnotationResult = {
                "boxes": image_boxes,
                "labels": image_labels,
                "box_prompt_labels": prompt_labels,
                "polygons": self.polygon_editor.get_polygons(),
                "masks": [],
            }
            if self.mask_array is not None and np.any(self.mask_array):
                result["masks"].append(self.mask_array.copy())
            
            if self.callback:
                self.callback(result)
        
        self._box_prompt_label = None
        self.box_start = None

    def _redraw_polygons(self):
        self.polygon_editor.redraw()
        self._raise_annotations()
        self.annotator._overlay_dirty = True

    def _after_polygon_history_change(self):
        self._raise_annotations()
        self._trigger_update()
        self.annotator._overlay_dirty = True

    def _add_polygon_vertex(self, event):
        point = self._image_coords_from_event(event)
        if self.polygon_editor.add_vertex(point):
            self._raise_annotations()

    def _close_current_polygon(self):
        if not self.polygon_editor.close_current_polyline():
            return
        self._after_polygon_history_change()

    def _delete_last_polygon(self):
        if self.polygon_editor.delete_last_polygon():
            self._after_polygon_history_change()

    def _update_mask_overlay(self):
        if self.mask_array is None or not self.mask_overlay_controller:
            return
        disp_w = self.annotator.display_width or 1
        disp_h = self.annotator.display_height or 1
        key = (disp_w, disp_h)

        def _build(size):
            mask_img = Image.fromarray(self.mask_array, mode="L")
            mask_img = mask_img.resize(size, Image.Resampling.NEAREST)
            mask_arr = np.array(mask_img)
            overlay_data = np.zeros((size[1], size[0], 4), dtype=np.uint8)
            overlay_data[mask_arr > 128] = [255, 0, 0, 120]
            return ImageTk.PhotoImage(Image.fromarray(overlay_data, mode="RGBA"))

        overlay = self.mask_overlay_controller.get_or_build(key, _build)
        if overlay is None:
            return

        bbox = self._image_bbox()
        if bbox == (0, 0, 0, 0):
            return

        self.mask_overlay_controller.show(bbox, lower_tag=self.annotation_tag)
        self._raise_annotations()
        self.annotator._overlay_dirty = True

    def _clear_mask_overlay(self):
        if self.mask_overlay_controller:
            self.mask_overlay_controller.hide(clear_cache=True)
            self.annotator._overlay_dirty = True

    def _raise_annotations(self):
        self.canvas.tag_raise(self.annotation_tag)
    
    def refresh_overlay(self):
        """Resync manual overlays (polygons/masks) after zoom or resize."""
        if not self.active:
            return
        self.polygon_editor.redraw()
        self._draw_prompt_points()
        self._raise_annotations()
        if (
            self.mask_array is not None
            and self.mask_overlay_controller
            and self.mask_overlay_controller.overlay_id
        ): self._update_mask_overlay()

    def _on_delete_key(self, event=None):
        if not self.active:
            return
        if self.active_tool == self.TOOL_POINTS:
            self._delete_last_prompt_point()
            return "break"
        if self.active_tool == self.TOOL_POLYGON:
            has_vertex = (
                self.polygon_editor is not None
                and self.polygon_editor.selection.primary is not None
                and self.polygon_editor.selected_vertex is not None
            )
            if has_vertex:
                if self.polygon_editor.delete_selected_vertex():
                    self._after_polygon_history_change()
                return "break"

            count = self.polygon_editor.selected_count() if self.polygon_editor else 0
            if not self.annotator._confirm_delete_annotations(0, count):
                return "break"
            if self.polygon_editor.delete_selected_polygon():
                self._after_polygon_history_change()
                return "break"
            return
        if self.active_tool == self.TOOL_BOX and self.box_editor:
            self.annotator.delete_selected_annotations()
            self._trigger_update()
            return "break"

    def _on_select_all_shortcut(self, event=None):
        """Primary modifier+A: select all polygons and boxes (both)."""
        if not self.active:
            return
        poly_count = 0
        box_count = 0
        if self.polygon_editor:
            poly_count = self.polygon_editor.select_all()
            if poly_count:
                self._raise_annotations()
        if self.box_editor:
            box_count = self.box_editor.select_all()
        if box_count or poly_count:
            return "break"

    def _cancel(self):
        if not self.active:
            self.palette.place_forget()
            self.palette_visible = False
            self._notify_state(active_override=False)
            return

        self.palette.place_forget()
        self.palette_visible = False

    def _confirm(self):
        if not self.active:
            self.activate(
                initial_boxes=self._pending_boxes,
                initial_polygons=self._pending_polygons,
                callback=self.callback,
            )
            self.palette.place_forget()
            self.palette_visible = False
            return

        self._trigger_update()
        self.palette.place_forget()
        self.palette_visible = False
        self._notify_state(active_override=True)

    def show_palette(self):
        if not self.active or self.palette_visible:
            return
        self.palette.place(in_=self.canvas, x=10, y=10)
        self.palette_visible = True
        self.palette.lift()
