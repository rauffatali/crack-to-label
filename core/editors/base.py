from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import sys
from typing import Any, List, Optional

from weakref import WeakSet
import tkinter as tk

HistoryState = Any

@dataclass
class HistoryEntry:
    seq: int
    state: HistoryState

StateStack = List[HistoryEntry]


@dataclass
class SelectionState:
    primary: Optional[int] = None
    items: set[int] = field(default_factory=set)

    def clear(self) -> None:
        self.primary = None
        self.items.clear()

    def select(self, index: Optional[int], additive: bool = False) -> Optional[int]:
        if additive:
            if index is None:
                return self.primary
            if index in self.items:
                self.items.remove(index)
                if self.primary == index:
                    self.primary = next(iter(self.items), None)
            else:
                self.items.add(index)
                self.primary = index
        else:
            self.items = set([index]) if index is not None else set()
            self.primary = index
        return self.primary

    def select_all(self, count: int) -> int:
        if count <= 0:
            self.clear()
            return 0
        self.items = set(range(count))
        self.primary = 0
        return count

    def count(self) -> int:
        if self.items:
            return len(self.items)
        if self.primary is not None:
            return 1
        return 0

    def sorted_items(self) -> List[int]:
        return sorted(self.items)


@dataclass
class CanvasItemGroup:
    ids: List[int] = field(default_factory=list)

    def add(self, item_id: int) -> None:
        self.ids.append(item_id)

    def extend(self, item_ids: List[int]) -> None:
        self.ids.extend(item_ids)

    def clear(self, canvas: tk.Canvas) -> None:
        for item_id in self.ids:
            try:
                canvas.delete(item_id)
            except tk.TclError:
                pass
        self.ids.clear()
    
    def clear_ids(self) -> None:
        self.ids.clear()


class BaseEditor(ABC):
    """Foundation for canvas-based editors: history, enable/disable, and shortcuts."""

    _canvas_editors: dict[int, WeakSet["BaseEditor"]] = {}
    _history_seq: int = 0

    @staticmethod
    def _next_history_seq() -> int:
        BaseEditor._history_seq += 1
        return BaseEditor._history_seq

    def __init__(self, canvas: tk.Canvas, max_history_size: int = 50, bind_shortcuts: bool = True):
        self.canvas = canvas
        self.max_history_size = max_history_size
        self.enabled = True

        self._history_stack: StateStack = []
        self._redo_stack: StateStack = []
        self._undo_in_progress = False

        canvas_id = id(canvas)
        if canvas_id not in BaseEditor._canvas_editors:
            BaseEditor._canvas_editors[canvas_id] = WeakSet()
        BaseEditor._canvas_editors[canvas_id].add(self)

        if bind_shortcuts:
            self._bind_default_shortcuts()

    def _bind_default_shortcuts(self):
        if sys.platform == "darwin":
            self.canvas.bind("<Command-z>", self._handle_undo_shortcut)
            self.canvas.bind("<Command-Z>", self._handle_undo_shortcut)
            self.canvas.bind("<Command-y>", self._handle_redo_shortcut)
            self.canvas.bind("<Command-Y>", self._handle_redo_shortcut)
            self.canvas.bind("<Command-Shift-Z>", self._handle_redo_shortcut)
            self.canvas.bind("<Command-Shift-z>", self._handle_redo_shortcut)
        else:
            self.canvas.bind("<Control-z>", self._handle_undo_shortcut)
            self.canvas.bind("<Control-Z>", self._handle_undo_shortcut)
            self.canvas.bind("<Control-y>", self._handle_redo_shortcut)
            self.canvas.bind("<Control-Y>", self._handle_redo_shortcut)
        self.canvas.focus_set()

    def _handle_undo_shortcut(self, event):
        """Handle undo - finds the editor with most recent action across all editors on this canvas."""
        canvas_id = id(self.canvas)
        editors = BaseEditor._canvas_editors.get(canvas_id, [])
        
        best_editor = None
        best_seq = -1
        for editor in editors:
            if editor.can_undo():
                seq = editor._top_history_seq()
                if seq > best_seq:
                    best_seq = seq
                    best_editor = editor
        
        if best_editor and best_editor.undo():
            return "break"
        return None

    def _handle_redo_shortcut(self, event):
        """Handle redo - finds the editor with most recent redo action."""
        canvas_id = id(self.canvas)
        editors = BaseEditor._canvas_editors.get(canvas_id, [])
        
        best_editor = None
        best_seq = float("inf")
        for editor in editors:
            if editor.can_redo():
                seq = editor._top_redo_seq()
                if seq < best_seq:
                    best_seq = seq
                    best_editor = editor
        
        if best_editor and best_editor.redo():
            return "break"
        return None
    
    def _top_history_seq(self) -> int:
        return self._history_stack[-1].seq if self._history_stack else -1

    def _top_redo_seq(self) -> int:
        return self._redo_stack[-1].seq if self._redo_stack else float("inf")
    
    def set_enabled(self, enabled: bool):
        self.enabled = enabled

    def undo(self) -> bool:
        if not self._history_stack:
            return False
        self._undo_in_progress = True
        try:
            current = self._capture_state()
            entry = self._history_stack.pop()
            self._push_state(self._redo_stack, HistoryEntry(entry.seq, current))
            self._restore_state(entry.state)
            self.request_redraw()
            self._after_history_operation()
            return True
        finally:
            self._undo_in_progress = False

    def redo(self) -> bool:
        if not self._redo_stack:
            return False
        self._undo_in_progress = True
        try:
            current = self._capture_state()
            entry = self._redo_stack.pop()
            self._push_state(self._history_stack, HistoryEntry(entry.seq, current))
            self._restore_state(entry.state)
            self.request_redraw()
            self._after_history_operation()
            return True
        finally:
            self._undo_in_progress = False
    
    def can_undo(self) -> bool:
        return bool(self._history_stack)

    def can_redo(self) -> bool:
        return bool(self._redo_stack)
        
    def record_history(self):
        if self._undo_in_progress:
            return
        entry = HistoryEntry(self._next_history_seq(), self._capture_state())
        self._push_state(self._history_stack, entry)
        self._redo_stack.clear()

    def clear_history(self):
        self._history_stack.clear()
        self._redo_stack.clear()

    def _push_state(self, stack: StateStack, state: HistoryState) -> None:
        stack.append(state)
        if len(stack) > self.max_history_size:
            stack.pop(0)
    
    @property
    def history_stack(self) -> StateStack:
        return self._history_stack
    
    @property
    def redo_stack(self) -> StateStack:
        return self._redo_stack

    @abstractmethod
    def _capture_state(self) -> HistoryState:
        """Capture the editor-specific state for history."""
        raise NotImplementedError

    @abstractmethod
    def _restore_state(self, state: HistoryState) -> None:
        """Restore a previously captured state."""
        raise NotImplementedError

    @abstractmethod
    def request_redraw(self) -> None:
        """Derived editor should redraw the canvas after state changes."""
        raise NotImplementedError
    
    def bind_events(self):
        """Optional hook for derived editors to bind UI events."""
        return

    def _after_history_operation(self):
        """Hook for derived editors to react once history operations finish."""
        return
