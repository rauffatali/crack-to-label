"""
Box editing functionality for interactive bounding box manipulation.
Uses a robust state pattern for handling different editing modes.
Includes undo functionality with history tracking.
"""
from __future__ import annotations

from typing import List, Tuple, Optional, Callable, Sequence
from enum import Enum, auto
from dataclasses import dataclass, field

import tkinter as tk
import tkinter.font as tkfont

from core.editors.base import BaseEditor, SelectionState, CanvasItemGroup
from core.ui.platform import UI_FONT_FAMILY, shortcut_state_mask

class EditMode(Enum):
    """Different modes for box interaction"""
    IDLE = auto()
    MOVE = auto()
    RESIZE = auto()


@dataclass
class Box:
    """Represents a bounding box with coordinates and label."""
    x1: int
    y1: int
    x2: int
    y2: int
    label: str = ""
    prompt_label: Optional[int] = None
    score: Optional[float] = None
    canvas_items: CanvasItemGroup = field(default_factory=CanvasItemGroup)
    
    @property
    def width(self) -> int:
        return abs(self.x2 - self.x1)
    
    @property
    def height(self) -> int:
        return abs(self.y2 - self.y1)
    
    @property
    def area(self) -> int:
        return self.width * self.height
    
    def contains_point(self, x: int, y: int, margin: int = 5) -> bool:
        """Check if point is inside box with margin."""
        return (self.x1 - margin <= x <= self.x2 + margin and 
                self.y1 - margin <= y <= self.y2 + margin)
    
    def get_handle_at(self, x: int, y: int, size: int = 8) -> Optional[str]:
        """Get resize handle at point if any."""
        half = size // 2
        
        # Check corners
        corners = {
            'nw': (self.x1, self.y1),
            'ne': (self.x2, self.y1),
            'sw': (self.x1, self.y2),
            'se': (self.x2, self.y2)
        }
        
        for handle, (hx, hy) in corners.items():
            if abs(x - hx) <= half and abs(y - hy) <= half:
                return handle
        
        return None
    
    def move_by(self, dx: int, dy: int, min_size: int = 10, bounds: tuple = None):
        """Move box by delta while ensuring minimum size and staying within bounds."""
        new_x1 = self.x1 + dx
        new_y1 = self.y1 + dy
        new_x2 = self.x2 + dx
        new_y2 = self.y2 + dy
        
        if bounds:
            bound_x1, bound_y1, bound_x2, bound_y2 = bounds
            
            # Constrain within bounds
            if new_x1 < bound_x1:
                offset = bound_x1 - new_x1
                new_x1 = bound_x1
                new_x2 += offset
            if new_y1 < bound_y1:
                offset = bound_y1 - new_y1
                new_y1 = bound_y1
                new_y2 += offset
            if new_x2 > bound_x2:
                offset = new_x2 - bound_x2
                new_x2 = bound_x2
                new_x1 -= offset
            if new_y2 > bound_y2:
                offset = new_y2 - bound_y2
                new_y2 = bound_y2
                new_y1 -= offset
            
            new_x1 = max(bound_x1, new_x1)
            new_y1 = max(bound_y1, new_y1)
            new_x2 = min(bound_x2, new_x2)
            new_y2 = min(bound_y2, new_y2)
        
        self.x1 = new_x1
        self.y1 = new_y1
        self.x2 = new_x2
        self.y2 = new_y2
    
    def resize_by(self, handle: str, dx: int, dy: int, min_size: int = 10, bounds: tuple = None):
        """Resize box using handle while ensuring minimum size and staying within bounds."""
        new_x1, new_y1, new_x2, new_y2 = self.x1, self.y1, self.x2, self.y2
        if 'n' in handle:
            new_y1 = self.y1 + dy
        if 's' in handle:
            new_y2 = self.y2 + dy
        if 'w' in handle:
            new_x1 = self.x1 + dx
        if 'e' in handle:
            new_x2 = self.x2 + dx
        
        if bounds:
            bound_x1, bound_y1, bound_x2, bound_y2 = bounds
            new_x1 = max(bound_x1, min(bound_x2, new_x1))
            new_y1 = max(bound_y1, min(bound_y2, new_y1))
            new_x2 = max(bound_x1, min(bound_x2, new_x2))
            new_y2 = max(bound_y1, min(bound_y2, new_y2))
        
        if abs(new_x2 - new_x1) >= min_size and abs(new_y2 - new_y1) >= min_size:
            self.x1 = new_x1
            self.y1 = new_y1
            self.x2 = new_x2
            self.y2 = new_y2


class BoxEditor(BaseEditor):
    """
    Manages box editing operations using a state pattern approach.
    """
    
    def __init__(self, canvas: tk.Canvas, bind_shortcuts: bool = True):
        self.canvas = canvas
        super().__init__(canvas, bind_shortcuts=bind_shortcuts)

        self.boxes: List[Box] = []
        # Track primary selection and multi-select set
        self.selection = SelectionState()
        self.enabled = True
        
        # Image boundary constraints (x1, y1, x2, y2)
        self.image_bounds: Optional[Tuple[int, int, int, int]] = None
        
        # State variables
        self.mode = EditMode.IDLE
        self.active_handle: Optional[str] = None
        self.last_x: Optional[int] = None
        self.last_y: Optional[int] = None
        self.has_moved: bool = False
        self.selection_changed_on_down: bool = False
        self._history_recorded_for_drag: bool = False

        # Visual settings
        self.colors = {
            'normal': '#2ecc71',    
            'selected': '#3498db',
            'handle': '#1abc9c',
            'negative': '#e74c3c',
            'negative_selected': '#c0392b',
        }
        self.box_width = 2
        self.handle_size = 8
        self.label_font = tkfont.Font(family=UI_FONT_FAMILY, size=11, weight="bold")
        self.label_color = '#f8f8f8'
        self.label_bg_color = '#111111'
        self.label_padding = (4, 2)
        self.label_gap = 3

        # Score overlay settings
        self.show_scores = False
        self.score_font = tkfont.Font(family=UI_FONT_FAMILY, size=10, weight="bold")
        self.score_color = "#f8f8f8"
        self.score_bg_color = "#1f2937"
        self.score_padding = (4, 2)
        self.score_gap = 3

        # Canvas tags for efficient cleanup
        self.box_item_tag = "box_editor_item"
        self.box_rect_tag = "box_editor_rect"
        self.box_handle_tag = "box_editor_handle"
        self.box_label_tag = "box_editor_label"
        self.box_label_bg_tag = "box_editor_label_bg"
        self.box_score_tag = "box_editor_score"
        self.box_score_bg_tag = "box_editor_score_bg"
        self._block_click_tags: set[str] = set()
        
        # Callbacks
        self.on_box_selected: Optional[Callable[[Optional[int]], None]] = None
        self.on_box_modified: Optional[Callable[[int], None]] = None
        
        self.bind_events()
    
    def bind_events(self):
        """Set up canvas event bindings."""
        self.canvas.bind('<Button-1>', self._on_mouse_down)
        self.canvas.bind('<B1-Motion>', self._on_mouse_move)
        self.canvas.bind('<ButtonRelease-1>', self._on_mouse_up)
        self.canvas.bind('<Motion>', self._on_mouse_motion)
        self.canvas.bind('<Double-Button-1>', self._on_double_click)
        self.canvas.focus_set()
    
    def _get_canvas_coords(self, event) -> Tuple[int, int]:
        """Get true canvas coordinates from event."""
        try:
            x = int(self.canvas.canvasx(event.x))
            y = int(self.canvas.canvasy(event.y))
            return x, y
        except (tk.TclError, ValueError):
            return 0, 0
    
    def _on_mouse_down(self, event):
        """Handle mouse button press."""
        if not self.enabled:
            return
        try:
            self.canvas.focus_set()
            ctrl_down = bool(getattr(event, "state", 0) & shortcut_state_mask())
            
            x, y = self._get_canvas_coords(event)
            if self._hit_blocked_tag(x, y):
                return

            self._history_recorded_for_drag = False
            
            # First check if clicked on a handle of selected box
            if self.selection.primary is not None:
                box = self.boxes[self.selection.primary]
                handle = box.get_handle_at(x, y, self.handle_size)
                if handle:
                    self.mode = EditMode.RESIZE
                    self.active_handle = handle
                    self.last_x, self.last_y = x, y
                    return
            
            # Then check if clicked inside any box
            boxes_under_cursor = []
            for i, box in enumerate(self.boxes):
                if box.contains_point(x, y):
                    boxes_under_cursor.append(i)
            
            if boxes_under_cursor:
                # Sort by area (smallest first)
                boxes_under_cursor.sort(key=lambda i: self.boxes[i].area)
                
                new_selection = self.selection.primary
                if self.selection.primary is not None and self.selection.primary in boxes_under_cursor:
                    pass 
                else:
                    new_selection = boxes_under_cursor[0]

                if ctrl_down:
                    # Modifier-click toggles selection without entering drag/edit
                    self.select_box(new_selection, additive=True)
                    self.mode = EditMode.IDLE
                    return

                self.selection_changed_on_down = (new_selection != self.selection.primary)
                if self.selection_changed_on_down:
                    self.select_box(new_selection)

                self.mode = EditMode.MOVE
                self.last_x, self.last_y = x, y
                self.has_moved = False # Reset move flag
                return
            
            # If no box clicked, clear selection
            if ctrl_down:
                self.mode = EditMode.IDLE
            else:
                self.select_box(None)
                self.selection_changed_on_down = True
                self.mode = EditMode.IDLE
            
        except Exception as e:
            print(f"Error in mouse down: {e}")
            self.mode = EditMode.IDLE
    
    def _on_mouse_move(self, event):
        """Handle mouse movement."""
        if not self.enabled:
            return
        try:
            if self.mode == EditMode.IDLE:
                return
                
            x, y = self._get_canvas_coords(event)
            if self.last_x is None:
                self.last_x, self.last_y = x, y
                return
            
            dx = x - self.last_x
            dy = y - self.last_y

            if (self.mode in (EditMode.MOVE, EditMode.RESIZE)
                    and not self._history_recorded_for_drag
                    and (dx != 0 or dy != 0)):
                self.record_history()
                self._history_recorded_for_drag = True
            
            if self.selection.primary is not None and 0 <= self.selection.primary < len(self.boxes):
                box = self.boxes[self.selection.primary]
                before = (box.x1, box.y1, box.x2, box.y2)
                if self.mode == EditMode.MOVE:
                    box.move_by(dx, dy, bounds=self.image_bounds)
                elif self.mode == EditMode.RESIZE and self.active_handle:
                    box.resize_by(self.active_handle, dx, dy, min_size=1, bounds=self.image_bounds)
                    self._handle_resize_axis_flip(box)
                after = (box.x1, box.y1, box.x2, box.y2)
                if after != before:
                    self.has_moved = True
                
                self._redraw_box(self.selection.primary)
            
            self.last_x, self.last_y = x, y
            
        except Exception as e:
            print(f"Error in mouse move: {e}")
            self.mode = EditMode.IDLE
    
    def _on_mouse_up(self, event):
        """Handle mouse button release."""
        if self.mode == EditMode.MOVE and not self.has_moved and self.selection.primary is not None:
            try:
                if not self.selection_changed_on_down:
                    x, y = self._get_canvas_coords(event)
                    boxes_under_cursor = [i for i, box in enumerate(self.boxes) if box.contains_point(x, y)]
                    
                    if len(boxes_under_cursor) > 1:
                        boxes_under_cursor.sort(key=lambda i: self.boxes[i].area)
                        if self.selection.primary in boxes_under_cursor:
                            curr_idx = boxes_under_cursor.index(self.selection.primary)
                            next_idx = boxes_under_cursor[(curr_idx + 1) % len(boxes_under_cursor)]
                            self.select_box(next_idx)
            except Exception:
                pass
        
        if self.has_moved and self.selection.primary is not None and self.on_box_modified:
            self.on_box_modified(self.selection.primary)

        self.mode = EditMode.IDLE
        self.active_handle = None
        self.last_x = None
        self.last_y = None
        self.has_moved = False
        self.selection_changed_on_down = False
        self._history_recorded_for_drag = False
    
    def _on_mouse_motion(self, event):
        """Handle mouse motion for cursor updates."""
        if not self.enabled:
            return
        if self.mode != EditMode.IDLE:
            return
            
        x, y = self._get_canvas_coords(event)
        
        if self.selection.primary is not None:
            box = self.boxes[self.selection.primary]
            handle = box.get_handle_at(x, y, self.handle_size)
            
            if handle:
                if handle in ['nw', 'se']:
                    self.canvas.config(cursor='size_nw_se')
                elif handle in ['ne', 'sw']:
                    self.canvas.config(cursor='size_ne_sw')
                return
                
            if box.contains_point(x, y):
                self.canvas.config(cursor='fleur')
                return
        
        self.canvas.config(cursor='')
    
    def _on_double_click(self, event):
        if not self.enabled:
            return
        """Handle double click for label editing."""
        if self.selection.primary is not None and self.on_box_selected:
            self.on_box_selected(self.selection.primary)
    
    def _redraw_all(self):
        """Redraw all boxes and handles."""
        self.canvas.delete(self.box_item_tag)
        for box in self.boxes:
            box.canvas_items.clear_ids()
        for idx in range(len(self.boxes)):
            self._redraw_box(idx, clear_existing=False)
    
    def _get_label_rect(self, box: Box) -> Optional[Tuple[int, int, int, int]]:
        text = box.label
        if not text:
            return None

        pad_x, pad_y = self.label_padding
        text_w = self.label_font.measure(text)
        text_h = self.label_font.metrics("linespace")
        label_w = text_w + (pad_x * 2)
        label_h = text_h + (pad_y * 2)

        if self.image_bounds:
            bx1, by1, bx2, by2 = self.image_bounds
        else:
            bx1, by1 = 0, 0
            bx2 = self.canvas.winfo_width()
            by2 = self.canvas.winfo_height()

        x = box.x1
        y = box.y1 - label_h - self.label_gap

        if y < by1:
            y = box.y1 + self.label_gap

        max_x = bx2 - label_w
        if max_x < bx1:
            x = bx1
        else:
            x = max(bx1, min(x, max_x))

        max_y = by2 - label_h
        if max_y < by1:
            y = by1
        else:
            y = max(by1, min(y, max_y))

        return x, y, x + label_w, y + label_h

    def _format_score(self, score: Optional[float]) -> str:
        if score is None:
            return ""
        try:
            return f"{float(score):.2f}"
        except Exception:
            return ""

    def _get_score_rect(self, box: Box) -> Optional[Tuple[int, int, int, int]]:
        if not self.show_scores:
            return None

        text = self._format_score(box.score)
        if not text:
            return None

        pad_x, pad_y = self.score_padding
        text_w = self.score_font.measure(text)
        text_h = self.score_font.metrics("linespace")
        label_w = text_w + (pad_x * 2)
        label_h = text_h + (pad_y * 2)

        if self.image_bounds:
            bx1, by1, bx2, by2 = self.image_bounds
        else:
            bx1, by1 = 0, 0
            bx2 = self.canvas.winfo_width()
            by2 = self.canvas.winfo_height()

        # Top-right of the box
        x = box.x2 - label_w
        y = box.y1 - label_h - self.score_gap

        if y < by1:
            y = box.y1 + self.score_gap

        max_x = bx2 - label_w
        if max_x < bx1:
            x = bx1
        else:
            x = max(bx1, min(x, max_x))

        max_y = by2 - label_h
        if max_y < by1:
            y = by1
        else:
            y = max(by1, min(y, max_y))

        return x, y, x + label_w, y + label_h
    
    def _redraw_box(self, idx: int, clear_existing: bool = True):
        """Redraw a single box instead of rebuilding the entire layer."""
        if not (0 <= idx < len(self.boxes)):
            return
        box = self.boxes[idx]
        if clear_existing:
            box.canvas_items.clear(self.canvas)

        is_selected = idx in self.selection.items
        prompt_label = getattr(box, "prompt_label", None)
        if prompt_label == 0:
            color = self.colors.get("negative_selected" if is_selected else "negative", self.colors["normal"])
        elif prompt_label == 1:
            # keep positive boxes green even when selected
            color = self.colors["normal"]
        else:
            color = self.colors["selected"] if is_selected else self.colors["normal"]

        rect_id = self.canvas.create_rectangle(
            box.x1, box.y1, box.x2, box.y2,
            outline=color,
            width=self.box_width,
            tags=(self.box_item_tag, self.box_rect_tag, "ann"),
        )
        box.canvas_items.add(rect_id)

        if is_selected:
            overlay_id = self.canvas.create_rectangle(
                box.x1, box.y1, box.x2, box.y2,
                outline=self.colors["selected"],
                width=1,
                dash=(4, 2),
                tags=(self.box_item_tag, self.box_rect_tag, "ann"),
            )
            box.canvas_items.add(overlay_id)

        if box.label and idx == self.selection.primary:
            label_rect = self._get_label_rect(box)
            if label_rect:
                lx1, ly1, lx2, ly2 = label_rect
                bg_id = self.canvas.create_rectangle(
                    lx1, ly1, lx2, ly2,
                    fill=self.label_bg_color,
                    outline="",
                    tags=(self.box_item_tag, self.box_rect_tag, "ann"),
                )
                box.canvas_items.add(bg_id)

                pad_x, pad_y = self.label_padding
                text_id = self.canvas.create_text(
                    lx1 + pad_x, ly1 + pad_y,
                    text=box.label,
                    anchor='nw',
                    fill=self.label_color,
                    font=self.label_font,
                    tags=(self.box_item_tag, self.box_rect_tag, "ann"),
                )
                box.canvas_items.add(text_id)

        if idx == self.selection.primary:
            self._draw_handles(box)
        
        score_rect = self._get_score_rect(box) if idx == self.selection.primary else None
        if score_rect:
            sx1, sy1, sx2, sy2 = score_rect
            score_text = self._format_score(box.score)
            if score_text:
                bg_id = self.canvas.create_rectangle(
                    sx1, sy1, sx2, sy2,
                    fill=self.score_bg_color,
                    outline="",
                    tags=(self.box_item_tag, self.box_rect_tag, "ann"),
                )
                box.canvas_items.add(bg_id)

                pad_x, pad_y = self.score_padding
                text_id = self.canvas.create_text(
                    sx1 + pad_x, sy1 + pad_y,
                    text=score_text,
                    anchor="nw",
                    fill=self.score_color,
                    font=self.score_font,
                    tags=(self.box_item_tag, self.box_rect_tag, "ann"),
                )
                box.canvas_items.add(text_id)
    
    def _draw_handles(self, box: Box):
        """Draw resize handles for a box."""
        size = self.handle_size
        half = size // 2
        
        corners = [
            (box.x1, box.y1), (box.x2, box.y1),
            (box.x1, box.y2), (box.x2, box.y2)
        ]
        
        for x, y in corners:
            handle_id = self.canvas.create_rectangle(
                x - half, y - half,
                x + half, y + half,
                fill=self.colors['handle'],
                outline='white',
                tags=(self.box_item_tag, self.box_handle_tag, "ann", "handles")
            )
            box.canvas_items.add(handle_id)
    
    def _handle_resize_axis_flip(self, box: Box) -> None:
        """Allow handles to cross over the opposite edge by swapping coords/handle."""
        if not self.active_handle:
            return

        handle = self.active_handle
        flipped = False

        if box.x1 > box.x2:
            box.x1, box.x2 = box.x2, box.x1
            if 'w' in handle:
                handle = handle.replace('w', 'e')
            elif 'e' in handle:
                handle = handle.replace('e', 'w')
            flipped = True

        if box.y1 > box.y2:
            box.y1, box.y2 = box.y2, box.y1
            if 'n' in handle:
                handle = handle.replace('n', 's')
            elif 's' in handle:
                handle = handle.replace('s', 'n')
            flipped = True

        if flipped:
            self.active_handle = handle
    
    def set_boxes(
        self,
        boxes: List[List[int]],
        labels: Optional[List[str]] = None,
        scores: Optional[Sequence[Optional[float]]] = None,
        record_history: bool = True,
    ):
        """Set the boxes to be managed."""
        if record_history and self.boxes:
            self.record_history()
        self.canvas.delete(self.box_item_tag)
        for box in self.boxes:
            box.canvas_items.clear_ids()

        self.boxes.clear()
        self.selection.primary = None
        self.selection.items.clear()
        self.mode = EditMode.IDLE
        self.active_handle = None
        self.last_x = None
        self.last_y = None

        if labels is None:
            labels = ["" for _ in boxes]
        labels = list(labels)
        if len(labels) < len(boxes):
            labels.extend([""] * (len(boxes) - len(labels)))
        elif len(labels) > len(boxes):
            labels = labels[: len(boxes)]

        scores_list = list(scores) if scores is not None else []
        if len(scores_list) < len(boxes):
            scores_list.extend([None] * (len(boxes) - len(scores_list)))
        elif len(scores_list) > len(boxes):
            scores_list = scores_list[: len(boxes)]

        for box_coords, label, score in zip(boxes, labels, scores_list):
            x1, y1, x2, y2 = box_coords
            self.boxes.append(
                Box(x1, y1, x2, y2, label, prompt_label=None, score=score)
            )

        self._redraw_all()
    
    def get_boxes(self) -> Tuple[List[List[int]], List[str]]:
        """Get current boxes and labels."""
        coords = [[box.x1, box.y1, box.x2, box.y2] for box in self.boxes]
        labels = [box.label for box in self.boxes]
        return coords, labels
    
    def get_prompt_labels(self) -> List[Optional[int]]:
        return [box.prompt_label for box in self.boxes]

    def set_prompt_labels(self, labels: Optional[List[Optional[int]]]) -> None:
        if labels is None:
            return
        if len(labels) < len(self.boxes):
            labels = list(labels) + [None] * (len(self.boxes) - len(labels))
        for box, val in zip(self.boxes, labels):
            box.prompt_label = val
        self._redraw_all()
    
    def set_show_scores(self, show: bool) -> None:
        show = bool(show)
        if self.show_scores == show:
            return
        self.show_scores = show
        self._redraw_all()

    def get_scores(self) -> List[Optional[float]]:
        return [box.score for box in self.boxes]

    def set_scores(self, scores: Sequence[Optional[float]]) -> None:
        scores_list = list(scores) if scores is not None else []
        if len(scores_list) < len(self.boxes):
            scores_list.extend([None] * (len(self.boxes) - len(scores_list)))
        elif len(scores_list) > len(self.boxes):
            scores_list = scores_list[: len(self.boxes)]

        changed = False
        for box, score in zip(self.boxes, scores_list):
            if box.score != score:
                box.score = score
                changed = True

        if changed:
            self._redraw_all()
    
    def select_box(self, index: Optional[int], additive: bool = False):
        """Select a box by index; additive allows modifier+click style toggling."""
        old_primary = self.selection.primary
        old_selected = set(self.selection.items)

        self.selection.select(index, additive=additive)
        new_selected = set(self.selection.items)

        indices = old_selected ^ new_selected
        if old_primary is not None:
            indices.add(old_primary)
        if self.selection.primary is not None:
            indices.add(self.selection.primary)

        for idx in indices:
            self._redraw_box(idx)

        if self.on_box_selected:
            self.on_box_selected(self.selection.primary)

    def get_selected_indices(self) -> List[int]:
        """Return sorted list of selected box indices."""
        return self.selection.sorted_items()
    
    def select_all(self) -> int:
        """Select all boxes; returns count selected."""
        count = len(self.boxes)
        if count == 0:
            return 0
        self.selection.select_all(count)
        self._redraw_all()
        if self.on_box_selected:
            self.on_box_selected(self.selection.primary)
        return count
    
    def update_box_label(self, index: int, label: str):
        """Update box label."""
        if 0 <= index < len(self.boxes):
            self.boxes[index].label = label
            self._redraw_all()
            if self.on_box_modified:
                self.on_box_modified(index)
    
    def clear_boxes(self, record_history: bool = True):
        """Remove all boxes and their canvas objects."""
        if record_history and self.boxes:
            self.record_history()
        self.canvas.delete(self.box_item_tag)
            
        for box in self.boxes:
            box.canvas_items.clear_ids()
        
        self.boxes.clear()
        self.selection.primary = None
        self.selection.items.clear()
        
        self.mode = EditMode.IDLE
        self.active_handle = None
        self.last_x = None
        self.last_y = None
        
        self.canvas.update_idletasks()
        self.canvas.delete('box')
        self.canvas.delete('handle')
    
    def remove_box(self, index: int):
        """Remove a specific box."""
        if 0 <= index < len(self.boxes):
            self.record_history()
            box = self.boxes.pop(index)
            box.canvas_items.clear(self.canvas)
            if self.selection.primary == index:
                self.selection.primary = None
            elif self.selection.primary > index:
                self.selection.primary -= 1

            new_selected = set()
            for i in self.selection.items:
                if i == index:
                    continue
                new_selected.add(i - 1 if i > index else i)
            self.selection.items = new_selected
            self._redraw_all()

    def delete_selected(self) -> int:
        """Delete all currently selected boxes. Returns count removed."""
        targets = self.get_selected_indices()
        if not targets and self.selection.primary is not None:
            targets = [self.selection.primary]
        if not targets:
            return 0

        self.record_history()
        removed = 0
        for idx in sorted(targets, reverse=True):
            if 0 <= idx < len(self.boxes):
                box = self.boxes.pop(idx)
                box.canvas_items.clear(self.canvas)
                removed += 1

        self.selection.items.clear()
        self.selection.primary = None
        self.mode = EditMode.IDLE
        self.active_handle = None
        self.last_x = None
        self.last_y = None

        self._redraw_all()
        return removed
    
    def filter_boxes_by_size(self, min_area: int = 0):
        """Remove boxes smaller than min_area."""
        original_len = len(self.boxes)
        
        if self.boxes:
            self.record_history()
            
        self.boxes = [box for box in self.boxes if box.area >= min_area]
        
        if len(self.boxes) != original_len:
            self.selection.primary = None
            self.selection.items.clear()
            self._redraw_all()
    
    def set_image_bounds(self, bounds: Tuple[int, int, int, int]):
        """Set the image boundary constraints for box editing."""
        self.image_bounds = bounds
    
    def set_block_click_tags(self, tags: set[str]) -> None:
        self._block_click_tags = set(tags)
    
    def _hit_blocked_tag(self, x: int, y: int) -> bool:
        if not self._block_click_tags:
            return False
        try:
            hit_items = self.canvas.find_overlapping(x, y, x, y)
        except tk.TclError:
            return False
        for item in hit_items:
            if set(self.canvas.gettags(item)) & self._block_click_tags:
                return True
        return False
    
    def _scale_box_list(self, boxes: Sequence[Box], ratio: float, anchor: Tuple[float, float]) -> None:
        if ratio == 1.0:
            return
        ax, ay = anchor
        for box in boxes:
            box.x1 = int(round(ax + (box.x1 - ax) * ratio))
            box.y1 = int(round(ay + (box.y1 - ay) * ratio))
            box.x2 = int(round(ax + (box.x2 - ax) * ratio))
            box.y2 = int(round(ay + (box.y2 - ay) * ratio))
            if box.x1 > box.x2:
                box.x1, box.x2 = box.x2, box.x1
            if box.y1 > box.y2:
                box.y1, box.y2 = box.y2, box.y1
    
    def apply_canvas_transform(self, ratio: float, anchor: Tuple[float, float]) -> None:
        self._scale_box_list(self.boxes, ratio, anchor)

        for entry in self.history_stack:
            boxes_copy = entry.state[0]
            self._scale_box_list(boxes_copy, ratio, anchor)

        for entry in self.redo_stack:
            boxes_copy = entry.state[0]
            self._scale_box_list(boxes_copy, ratio, anchor)
    
    def apply_canvas_translate(self, dx: float, dy: float) -> None:
        if dx == 0 and dy == 0:
            return
        for box in self.boxes:
            box.x1 = int(round(box.x1 + dx))
            box.y1 = int(round(box.y1 + dy))
            box.x2 = int(round(box.x2 + dx))
            box.y2 = int(round(box.y2 + dy))
    
    def request_redraw(self) -> None:
        self._redraw_all()

    def _capture_state(self):
        boxes_copy = [
            Box(box.x1, box.y1, box.x2, box.y2, box.label,
                prompt_label=box.prompt_label, score=box.score) for box in self.boxes
        ]
        return boxes_copy, self.selection.primary, self.get_selected_indices()

    def _restore_state(self, state):
        boxes_copy, selected_idx, selected_indices = state
        self.boxes = [
            Box(box.x1, box.y1, box.x2, box.y2, box.label,
                prompt_label=box.prompt_label, score=box.score) for box in boxes_copy
        ]
        self.selection.primary = selected_idx
        self.selection.items = set(selected_indices)
        self.mode = EditMode.IDLE
        self.active_handle = None
        self.last_x = None
        self.last_y = None
        self._redraw_all()

    def _after_history_operation(self):
        if self.on_box_modified and self.boxes:
            self.on_box_modified(self.selection.primary if self.selection.primary is not None else 0)
