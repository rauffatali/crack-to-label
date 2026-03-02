"""
Utility functions for the CustomTkinter interface, including procedural icon generation.
"""
from __future__ import annotations

from typing import Optional, Tuple
from PIL import Image, ImageDraw

import tkinter as tk
import customtkinter as ctk

WINDOW_VERTICAL_RAISE = 40


class IconUtils:
    """Helper class to generate icons programmatically using PIL."""
    
    @staticmethod
    def create_icon(name: str, size: tuple = (20, 20), color: str = "white") -> ctk.CTkImage:
        """
        Create a specific icon by name.
        
        Args:
            name (str): Name of the icon ('zoom_in', 'zoom_out', 'arrow_left', 'arrow_right', 'trash', 'save', 'menu')
            size (tuple): Size of the icon (width, height)
            color (str): Fill color for the icon
            
        Returns:
            ctk.CTkImage: The generated icon
        """
        # Create a transparent image
        img = Image.new('RGBA', (size[0]*2, size[1]*2), (0, 0, 0, 0)) # Draw at 2x for antialiasing
        draw = ImageDraw.Draw(img)
        
        w, h = size[0]*2, size[1]*2
        padding = w // 4
        stroke = max(2, w // 12)
        
        if name == 'zoom_in':
            # Magnifying glass handle
            draw.line([(w-padding, h-padding), (w//2 + w//6, h//2 + h//6)], fill=color, width=stroke)
            # Circle
            draw.ellipse([padding, padding, w-padding*1.2, h-padding*1.2], outline=color, width=stroke)
            # Plus
            cx, cy = (w-padding*1.2 + padding)//2, (h-padding*1.2 + padding)//2
            plus_size = w // 6
            draw.line([(cx-plus_size, cy), (cx+plus_size, cy)], fill=color, width=stroke)
            draw.line([(cx, cy-plus_size), (cx, cy+plus_size)], fill=color, width=stroke)
            
        elif name == 'zoom_out':
            # Magnifying glass handle
            draw.line([(w-padding, h-padding), (w//2 + w//6, h//2 + h//6)], fill=color, width=stroke)
            # Circle
            draw.ellipse([padding, padding, w-padding*1.2, h-padding*1.2], outline=color, width=stroke)
            # Minus
            cx, cy = (w-padding*1.2 + padding)//2, (h-padding*1.2 + padding)//2
            plus_size = w // 6
            draw.line([(cx-plus_size, cy), (cx+plus_size, cy)], fill=color, width=stroke)
            
        elif name == 'arrow_left':
            # Triangle pointing left
            points = [(w-padding, padding), (padding, h//2), (w-padding, h-padding)]
            draw.line(points, fill=color, width=stroke, joint='curve')
            
        elif name == 'arrow_right':
            # Triangle pointing right
            points = [(padding, padding), (w-padding, h//2), (padding, h-padding)]
            draw.line(points, fill=color, width=stroke, joint='curve')
            
        elif name == 'trash':
            # Bin body
            draw.rectangle([padding*1.2, padding*1.5, w-padding*1.2, h-padding], outline=color, width=stroke)
            # Lid
            draw.line([padding, padding*1.5, w-padding, padding*1.5], fill=color, width=stroke)
            # Handle
            draw.line([w//2-padding//2, padding, w//2+padding//2, padding], fill=color, width=stroke)
            # Vertical lines
            draw.line([w//3 + padding//2, padding*2, w//3 + padding//2, h-padding*1.5], fill=color, width=stroke)
            draw.line([w*2//3 - padding//2, padding*2, w*2//3 - padding//2, h-padding*1.5], fill=color, width=stroke)

        elif name == 'menu':
            # Hamburger menu
            draw.line([padding, h//4, w-padding, h//4], fill=color, width=stroke)
            draw.line([padding, h//2, w-padding, h//2], fill=color, width=stroke)
            draw.line([padding, h*3//4, w-padding, h*3//4], fill=color, width=stroke)
            
        elif name == 'settings':
            # Gear simplified
            draw.ellipse([padding, padding, w-padding, h-padding], outline=color, width=stroke)
            draw.ellipse([w//2 - w//8, h//2 - h//8, w//2 + w//8, h//2 + h//8], outline=color, width=stroke)
            
        elif name == 'chevron_left':
             draw.line([(w*0.7, padding), (w*0.3, h//2), (w*0.7, h-padding)], fill=color, width=stroke)

        elif name == 'chevron_right':
             draw.line([(w*0.3, padding), (w*0.7, h//2), (w*0.3, h-padding)], fill=color, width=stroke)

        # Resize back to target size for antialiasing effect
        img = img.resize(size, Image.Resampling.LANCZOS)
        
        # Return as CTkImage (with dark/light mode support if needed, here we assume single color for simplicity or pass distinct colors)
        return ctk.CTkImage(light_image=img, dark_image=img, size=size)

class LabelSelectionDialog(ctk.CTkToplevel):
    """Modal dialog for selecting, adding, removing, or renaming class labels."""
    def __init__(self, parent, title, initial_value, options, mode="full", on_add=None, on_remove=None, on_rename=None):
        super().__init__(parent)
        self.geometry("400x280")
        self.title(title)
        self.result = None
        self.options = options
        self.mode = mode  # "full" or "rename_only"
        self.on_add = on_add
        self.on_remove = on_remove
        self.on_rename = on_rename
        self.initial_value = initial_value # Keep track for rename logic
        
        # Make modal
        self.transient(parent)
        self.grab_set()
        
        self.label = ctk.CTkLabel(self, text="Select or type Class Label:", font=("Roboto", 12, "bold"))
        self.label.pack(pady=(15, 5))
        
        self.combo_var = ctk.StringVar(value=initial_value)
        self.combo = ctk.CTkComboBox(self, values=options, width=250, variable=self.combo_var, command=self.on_combo_change)
        self.combo.pack(pady=10)
        
        # Bind key release to detect typing for rename button visibility
        self.combo._entry.bind("<KeyRelease>", self.on_key_release)
        
        # Management buttons frame
        self.mgmt_frame = ctk.CTkFrame(self, fg_color="transparent")
        self.mgmt_frame.pack(pady=5)
        
        if self.mode == "full":
            self.add_btn = ctk.CTkButton(self.mgmt_frame, text="Add New", width=100, 
                                       fg_color="#2ecc71", hover_color="#27ae60",
                                       command=self.add_label)
            self.add_btn.pack(side="left", padx=5)
            
            self.remove_btn = ctk.CTkButton(self.mgmt_frame, text="Remove", width=100,
                                          fg_color="#e74c3c", hover_color="#c0392b",
                                          command=self.remove_label)
            self.remove_btn.pack(side="left", padx=5)
        
        # Rename button (initially hidden or managed separately)
        self.rename_btn = ctk.CTkButton(self.mgmt_frame, text="Rename", width=100,
                                      fg_color="#f39c12", hover_color="#d35400",
                                      command=self.rename_label)
        # Not packed initially
        
        self.btn_frame = ctk.CTkFrame(self, fg_color="transparent")
        self.btn_frame.pack(pady=15, fill="x", side="bottom")
        
        # Center Apply and Cancel buttons
        # Use a container frame that is centered
        center_container = ctk.CTkFrame(self.btn_frame, fg_color="transparent")
        center_container.pack(side="top")
        
        self.ok_btn = ctk.CTkButton(center_container, text="Apply", width=100, command=self.on_ok)
        self.ok_btn.pack(side="left", padx=10)
        
        self.cancel_btn = ctk.CTkButton(center_container, text="Cancel", width=100, 
                                      fg_color="transparent", border_width=1, 
                                      command=self.destroy)
        self.cancel_btn.pack(side="left", padx=10)
        
        # Center on parent while avoiding taskbar overlap
        self.update_idletasks()
        center_window_on_parent(self, parent, 400, 280)
        
        self.wait_window(self)
    
    def on_combo_change(self, choice):
        """Handle selection change."""
        self.selected_label = choice
        self.check_rename_visibility()
        
    def on_key_release(self, event):
        """Handle typing events."""
        self.check_rename_visibility()
        
    def check_rename_visibility(self):
        """Show rename button if text differs from selection but original selection exists."""
        current_text = self.combo.get().strip()
        
        if current_text in self.options:
            self.rename_btn.pack_forget()
            if self.mode == "full":
                if self.remove_btn.winfo_manager() == "":
                    self.remove_btn.pack(side="left", padx=5)
            return

        if hasattr(self, 'selected_label') and self.selected_label and self.selected_label in self.options:
             # Show rename button: "Rename {selected_label} to {current_text}"
            self.rename_btn.configure(text="Rename")
            
            if self.mode == "full":
                self.remove_btn.pack_forget()
                self.rename_btn.pack(side="left", padx=5)
            else:
                self.rename_btn.pack(side="left", padx=5)
        else:
            self.rename_btn.pack_forget()
            
            if self.mode == "full":
                if self.remove_btn.winfo_manager() == "":
                    self.remove_btn.pack(side="left", padx=5)

    def add_label(self):
        input_text = self.combo.get()
        # Split by comma and strip whitespace
        new_labels = [l.strip() for l in input_text.split(',') if l.strip()]

        added_count = 0
        last_added = None

        for new_label in new_labels:
            if new_label and new_label not in self.options:
                if self.on_add:
                    if self.on_add(new_label):
                        self.options.append(new_label)
                        added_count += 1
                        last_added = new_label

        if added_count > 0:
            self.combo.configure(values=self.options)
            if last_added:
                self.combo.set(last_added)
                self.selected_label = last_added
                self.check_rename_visibility()
        elif len(new_labels) == 1 and new_labels[0] in self.options:
            pass  # Already exists 
            
    def remove_label(self):
        label_to_remove = self.combo.get()
        if label_to_remove in self.options:
            if self.on_remove:
                if self.on_remove(label_to_remove):
                    self.options.remove(label_to_remove)
                    self.combo.configure(values=self.options)
                    self.combo.set("")
                    self.selected_label = None
                    self.check_rename_visibility()

    def rename_label(self):
        new_name = self.combo.get().strip()
        if hasattr(self, 'selected_label') and self.selected_label and new_name:
            if self.on_rename:
                if self.on_rename(self.selected_label, new_name):
                    if self.mode == "full":
                        idx = self.options.index(self.selected_label)
                        self.options[idx] = new_name
                        self.combo.configure(values=self.options)
                    self.combo.set(new_name)
                    self.selected_label = new_name
                    self.check_rename_visibility()
        
    def on_ok(self):
        self.result = self.combo.get()
        self.destroy()


def _get_work_area(window):
    """
    Return the work area (screen minus taskbar/docks) for the monitor
    containing the window. Falls back to full screen if unavailable.
    """
    try:
        import sys
        if not sys.platform.startswith("win"):
            raise RuntimeError("Not Windows")

        import ctypes
        from ctypes import wintypes

        MONITOR_DEFAULTTONEAREST = 2

        class MONITORINFO(ctypes.Structure):
            _fields_ = [
                ("cbSize", wintypes.DWORD),
                ("rcMonitor", wintypes.RECT),
                ("rcWork", wintypes.RECT),
                ("dwFlags", wintypes.DWORD),
            ]

        hwnd = window.winfo_id()
        monitor = ctypes.windll.user32.MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST)
        info = MONITORINFO()
        info.cbSize = ctypes.sizeof(MONITORINFO)

        if ctypes.windll.user32.GetMonitorInfoW(monitor, ctypes.byref(info)):
            r = info.rcWork
            return r.left, r.top, r.right, r.bottom
    except Exception:
        pass

    return 0, 0, window.winfo_screenwidth(), window.winfo_screenheight()


def center_window_on_screen(window, width: Optional[int] = None, height: Optional[int] = None, raise_amount: int = WINDOW_VERTICAL_RAISE):
    """
    Center the given window on the screen while raising it slightly so the
    taskbar does not cover the bottom edge.
    """
    window.update_idletasks()
    actual_width = width if width is not None else window.winfo_width()
    actual_height = height if height is not None else window.winfo_height()
    screen_width = window.winfo_screenwidth()
    screen_height = window.winfo_screenheight()
    x = (screen_width - actual_width) // 2
    y = max(((screen_height - actual_height) // 2) - raise_amount, 0)
    geometry = f"+{x}+{y}"
    if width is not None and height is not None:
        geometry = f"{actual_width}x{actual_height}{geometry}"
    window.geometry(geometry)


def center_window_on_parent(window, parent, width: Optional[int] = None, height: Optional[int] = None, raise_amount: int = WINDOW_VERTICAL_RAISE):
    """
    Center the window relative to its parent while applying the same vertical
    raise so dialogs avoid the taskbar.
    """
    window.update_idletasks()
    parent.update_idletasks()
    actual_width = width if width is not None else window.winfo_width()
    actual_height = height if height is not None else window.winfo_height()
    parent_width = parent.winfo_width()
    parent_height = parent.winfo_height()
    parent_x = parent.winfo_x()
    parent_y = parent.winfo_y()
    left, top, right, bottom = _get_work_area(window)
    x = parent_x + (parent_width - actual_width) // 2
    y = parent_y + (parent_height - actual_height) // 2 - raise_amount
    max_x = max(right - actual_width, left)
    max_y = max(bottom - actual_height, top)
    x = min(max(x, left), max_x)
    y = min(max(y, top), max_y)
    geometry = f"+{x}+{y}"
    if width is not None and height is not None:
        geometry = f"{actual_width}x{actual_height}{geometry}"
    window.geometry(geometry)


def center_canvas_on_zoom(canvas: tk.Canvas, bbox: Tuple[int, int, int, int]) -> None:
    x1, y1, x2, y2 = bbox
    region_w = max(1, x2 - x1)
    region_h = max(1, y2 - y1)
    canvas_w = max(1, canvas.winfo_width())
    canvas_h = max(1, canvas.winfo_height())
    if region_w > canvas_w:
        target_left = ((x1 + x2) / 2) - (canvas_w / 2)
        frac_x = (target_left - x1) / region_w
        canvas.xview_moveto(min(max(frac_x, 0.0), 1.0))
    if region_h > canvas_h:
        target_top = ((y1 + y2) / 2) - (canvas_h / 2)
        frac_y = (target_top - y1) / region_h
        canvas.yview_moveto(min(max(frac_y, 0.0), 1.0))


def position_window_near_button(window, button,
                                h_pos: str, v_pos: str,
                                h_offset: int = 10, v_offset: int = 0):
        """
        Position the window near the specified button.
        
        Args:
            window: The window to position (CTkToplevel, CTkInputDialog, etc.)
            button: The button to position relative to
            h_pos: "left", "right", "center" - horizontal positioning
            v_pos: "above", "below", "center" - vertical positioning  
            h_offset: Horizontal offset from button edge (pixels)
            v_offset: Vertical offset from button edge (pixels)
        """
        button.update_idletasks()
        window.update_idletasks()
        
        button_x = button.winfo_rootx()
        button_y = button.winfo_rooty()
        button_width = button.winfo_width()
        button_height = button.winfo_height()

        # horizontal position
        if h_pos == "left":
            window_x = button_x - window.winfo_width() - h_offset
        elif h_pos == "right":
            window_x = button_x + button_width + h_offset
        elif h_pos == "center":
            window_x = button_x + (button_width // 2) - (window.winfo_width() // 2) + h_offset
        else:
            window_x = button_x + h_offset
        
        # vertical position
        if v_pos == "above":
            window_y = button_y - window.winfo_height() - v_offset
        elif v_pos == "below":
            window_y = button_y + button_height + v_offset
        elif v_pos == "center":
            window_y = button_y + (button_height // 2) - (window.winfo_height() // 2) + v_offset
        else:
            window_y = button_y + v_offset
        
        window.geometry(f"+{window_x}+{window_y}")


def is_widget_in_hierarchy(widget, parent):
    """Check if widget is a child of parent."""
    try:
        while widget:
            if widget == parent:
                return True
            widget = widget.master
        return False
    except:
        return False


def int_var(var, default=0) -> int:
    try:
        return int(str(var.get()).strip())
    except (TypeError, ValueError, tk.TclError):
        return default


def float_var(var, default=0.0) -> float:
    try:
        return float(str(var.get()).strip())
    except (TypeError, ValueError, tk.TclError):
        return default