from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Callable, Optional, Tuple, List

from PIL import Image

import tkinter as tk
from tkinter import messagebox
import customtkinter as ctk
import tkintermapview

from collector.utils.geo_utils import focus_map_on_location
from collector.config.config import RAW_IMAGES_DIR, PROCESSED_IMAGES_DIR
from gui.ctk.utils import center_window_on_parent, center_window_on_screen


class InputValidator:
    """Real-time input validation for numeric fields."""
    
    @staticmethod
    def validate_range(entry: ctk.CTkEntry, var: ctk.StringVar, 
                       min_val: float, max_val: float, 
                       allow_empty: bool = False) -> bool:
        """
        Validate that entry value is within range.
        Returns True if valid, False otherwise.
        Also updates entry border color for visual feedback.
        """
        value = var.get().strip()
        
        if not value:
            if allow_empty:
                entry.configure(border_color=("gray50", "gray50"))
                return True
            entry.configure(border_color=("#e74c3c", "#c0392b"))
            return False
        
        try:
            num_value = float(value)
            if min_val <= num_value <= max_val:
                entry.configure(border_color=("#2ecc71", "#27ae60"))
                return True
            else:
                entry.configure(border_color=("#e74c3c", "#c0392b"))
                return False
        except ValueError:
            entry.configure(border_color=("#e74c3c", "#c0392b"))
            return False
    
    @staticmethod
    def reset_border(entry: ctk.CTkEntry):
        """Reset entry border to default."""
        entry.configure(border_color=("gray50", "gray50"))


def bind_validation(entry: ctk.CTkEntry, var: ctk.StringVar, 
                    min_val: float, max_val: float):
    """Bind real-time validation to an entry widget."""
    def on_change(*args):
        InputValidator.validate_range(entry, var, min_val, max_val, allow_empty=True)
    var.trace_add("write", on_change)


def create_tooltip(widget, message: str, delay: float = 0.5):
    """
    Create a tooltip for a widget.
    Falls back gracefully if CTkToolTip is not installed.
    """
    try:
        from CTkToolTip import CTkToolTip
        return CTkToolTip(widget, message=message, delay=delay)
    except ImportError:
        # CTkToolTip not installed - skip tooltips
        return None


class APIKeyWindow:
    """Window for entering Google Street View API key."""
    
    def __init__(self, parent: ctk.CTk):
        self.root = ctk.CTkToplevel(parent)
        self.root.transient(parent)
        self.root.grab_set()
        self.root.lift()
        self.root.focus_force()
        self.root.title("Google Street View API Key")
        
        width, height = 500, 220
        self.root.geometry(f"{width}x{height}")
        center_window_on_screen(self.root, width, height)
        self.root.resizable(False, False)
        
        # Main frame
        main_frame = ctk.CTkFrame(self.root, fg_color="transparent")
        main_frame.pack(fill="both", expand=True, padx=20, pady=20)
        
        # Welcome message
        welcome_text = (
            "Welcome to Street View Road Surface Data Collector!\n"
            "Please enter your Google Street View API key to continue."
        )
        ctk.CTkLabel(
            main_frame,
            text=welcome_text,
            wraplength=450,
            justify="center"
        ).pack(pady=(0, 20))
        
        # API key entry
        api_key_frame = ctk.CTkFrame(main_frame, fg_color="transparent")
        api_key_frame.pack(fill="x", pady=(0, 20))
        
        ctk.CTkLabel(api_key_frame, text="API Key:").pack(side="left", padx=(0, 10))
        
        self.api_key_var = ctk.StringVar()
        self.api_key_entry = ctk.CTkEntry(
            api_key_frame,
            textvariable=self.api_key_var,
            width=350,
            placeholder_text="Enter your Google Maps API key"
        )
        self.api_key_entry.pack(side="left", fill="x", expand=True)
        
        # Submit button
        ctk.CTkButton(
            main_frame,
            text="Submit",
            command=self.submit_api_key,
            width=120
        ).pack()
        
        self.api_key: Optional[str] = None
        
    def submit_api_key(self):
        """Validate and save the API key."""
        api_key = self.api_key_var.get().strip()
        if not api_key:
            messagebox.showerror("Error", "Please enter an API key")
            return
            
        # Save API key to .env file
        env_path = Path(__file__).resolve().parents[2] / ".env"
        lines = []
        if env_path.exists():
            with open(env_path, "r", encoding="utf-8") as file:
                lines = file.readlines()

        key_updated = False
        with open(env_path, "w", encoding="utf-8") as file:
            for line in lines:
                if line.startswith("GOOGLE_MAPS_API_KEY="):
                    file.write(f"GOOGLE_MAPS_API_KEY={api_key}\n")
                    key_updated = True
                else:
                    file.write(line)

            if not key_updated:
                if lines and not lines[-1].endswith("\n"):
                    file.write("\n")
                file.write(f"GOOGLE_MAPS_API_KEY={api_key}\n")
        
        self.api_key = api_key
        self.root.destroy()
        
    def run(self) -> Optional[str]:
        self.root.wait_window()
        return self.api_key


class ProgressWindow:
    """Modal window showing collection progress."""
    
    def __init__(self, parent: ctk.CTk):
        self.window = ctk.CTkToplevel(parent)
        self.window.title("Collection Progress")
        
        width, height = 420, 180
        self.window.geometry(f"{width}x{height}")
        center_window_on_parent(self.window, parent, width, height)
        self.window.resizable(False, False)
        
        # Main frame
        main_frame = ctk.CTkFrame(self.window, fg_color="transparent")
        main_frame.pack(fill="both", expand=True, padx=20, pady=20)
        
        # Status label
        self.status_var = ctk.StringVar(value="Starting collection...")
        ctk.CTkLabel(
            main_frame,
            textvariable=self.status_var,
            font=ctk.CTkFont(size=13)
        ).pack(pady=(0, 15))
        
        # Progress bar
        self.progress_bar = ctk.CTkProgressBar(main_frame, width=360)
        self.progress_bar.pack(pady=(0, 20))
        self.progress_bar.set(0)
        
        # Stop button
        self.stop_button = ctk.CTkButton(
            main_frame,
            text="Stop Collection",
            command=self._on_stop,
            width=150,
            fg_color=("#e74c3c", "#c0392b"),
            hover_color=("#c0392b", "#a93226")
        )
        self.stop_button.pack()
        
        self.on_stop_callback: Optional[Callable] = None
        
        # Make modal
        self.window.transient(parent)
        self.window.grab_set()
    
    def set_on_stop_callback(self, callback: Callable):
        """Set the callback for stop button."""
        self.on_stop_callback = callback
    
    def _on_stop(self):
        """Handle stop button click."""
        if self.on_stop_callback:
            self.on_stop_callback()
            self.stop_button.configure(state="disabled")
    
    def update_progress(self, progress: float, status_text: Optional[str] = None):
        """Update progress bar and status text. Progress is 0-100."""
        self.progress_bar.set(progress / 100.0)  # CTkProgressBar uses 0-1
        if status_text:
            self.status_var.set(status_text)
    
    def close(self):
        try:
            if self.window and self.window.winfo_exists():
                self.window.destroy()
        except tk.TclError:
            pass


class MapSelectionWindow:
    """Window for selecting start and end points on a map."""
    def __init__(self, parent: ctk.CTk, country: str, city: str, callback: Callable):
        self.window = ctk.CTkToplevel(parent)
        self.window.title(self._get_window_title())
        self.window.transient(parent)
        self.window.grab_set()
        self.window.lift()
        self.window.focus_force()
        
        width, height = 750, 600
        self.window.geometry(f"{width}x{height}")
        center_window_on_parent(self.window, parent, width, height)
        
        self.callback = callback
        self.start_coords: Optional[Tuple[float, float]] = None
        self.end_coords: Optional[Tuple[float, float]] = None
        
        # Main container
        main_frame = ctk.CTkFrame(self.window, fg_color="transparent")
        main_frame.pack(fill="both", expand=True, padx=10, pady=10)
        
        # Instructions
        ctk.CTkLabel(
            main_frame,
            text=self._get_instructions(),
            font=ctk.CTkFont(size=12),
            justify="center"
        ).pack(pady=(0, 10))
        
        # Map widget (uses standard tkinter internally)
        self.map_widget = tkintermapview.TkinterMapView(main_frame, width=width-20, height=height-100)
        self.map_widget.pack(pady=10)
        
        # Focus map on location
        message = focus_map_on_location(self.map_widget, city, country)
        if message:
            def _show_warning():
                try:
                    if self.window.winfo_exists():
                        messagebox.showwarning(*message, parent=self.window)
                except tk.TclError:
                    pass
            try:
                self.window.after(100, _show_warning)
            except tk.TclError:
                pass
        
        # Status display
        self._setup_status_display(main_frame)
        
        # Mouse bindings
        self._setup_mouse_bindings()
        
        # Buttons
        self._setup_buttons(main_frame)
    
    def _get_window_title(self) -> str:
        """Get window title - override in subclasses."""
        return "Select Start and End Points"
    
    def _get_instructions(self) -> str:
        """Get instructions text - override in subclasses."""
        return (
            "Select points on the map:\n"
            "1. Left-click to set start point (green)\n"
            "2. Right-click to set end point (red)\n"
            "3. Click 'Confirm Selection' when done"
        )
    
    def _setup_status_display(self, parent: ctk.CTkFrame):
        """Setup status labels - override in subclasses."""
        status_frame = ctk.CTkFrame(parent, fg_color="transparent")
        status_frame.pack(fill="x", pady=5)
        
        self.start_label = ctk.CTkLabel(
            status_frame,
            text="Start Point: Not set",
            text_color=("#2ecc71", "#27ae60")
        )
        self.start_label.pack(side="left", padx=10)
        
        self.end_label = ctk.CTkLabel(
            status_frame,
            text="End Point: Not set",
            text_color=("#e74c3c", "#c0392b")
        )
        self.end_label.pack(side="left", padx=10)
    
    def _setup_mouse_bindings(self):
        """Setup mouse event bindings - override in subclasses."""
        self.map_widget.add_left_click_map_command(self._set_start_point)
        
        def on_right_click(event):
            coords = self.map_widget.convert_canvas_coords_to_decimal_coords(event.x, event.y)
            if coords:
                self._set_end_point(coords)
        
        self.map_widget.canvas.bind("<Button-3>", on_right_click)
    
    def _setup_buttons(self, parent: ctk.CTkFrame):
        """Setup action buttons."""
        button_frame = ctk.CTkFrame(parent, fg_color="transparent")
        button_frame.pack(pady=10)
        
        self.validate_button = ctk.CTkButton(
            button_frame,
            text="Confirm Selection",
            command=self._validate_selection,
            state="disabled",
            width=140
        )
        self.validate_button.pack(side="left", padx=5)
        
        ctk.CTkButton(
            button_frame,
            text="Cancel",
            command=self.window.destroy,
            width=100,
            fg_color="transparent",
            border_width=1
        ).pack(side="left", padx=5)
    
    def _set_start_point(self, coords: Tuple[float, float]):
        """Set start point marker."""
        self.start_coords = coords
        self.start_label.configure(text=f"Start Point: {coords[0]:.6f}, {coords[1]:.6f}")
        
        self.map_widget.delete_all_marker()
        self.map_widget.delete_all_path()
        
        self.map_widget.set_marker(
            coords[0], coords[1],
            text="Start",
            marker_color_circle="green",
            marker_color_outside="green4"
        )
        
        if self.end_coords:
            self.map_widget.set_marker(
                self.end_coords[0], self.end_coords[1],
                text="End",
                marker_color_circle="red",
                marker_color_outside="red4"
            )
            self.map_widget.set_path([coords, self.end_coords])
        
        self._update_validate_button()
    
    def _set_end_point(self, coords: Tuple[float, float]):
        """Set end point marker."""
        self.end_coords = coords
        self.end_label.configure(text=f"End Point: {coords[0]:.6f}, {coords[1]:.6f}")
        
        self.map_widget.delete_all_marker()
        self.map_widget.delete_all_path()
        
        if self.start_coords:
            self.map_widget.set_marker(
                self.start_coords[0], self.start_coords[1],
                text="Start",
                marker_color_circle="green",
                marker_color_outside="green4"
            )
        
        self.map_widget.set_marker(
            coords[0], coords[1],
            text="End",
            marker_color_circle="red",
            marker_color_outside="red4"
        )
        
        if self.start_coords:
            self.map_widget.set_path([self.start_coords, coords])
        
        self._update_validate_button()
    
    def _update_validate_button(self):
        """Update validate button state."""
        state = "normal" if (self.start_coords and self.end_coords) else "disabled"
        self.validate_button.configure(state=state)
    
    def _validate_selection(self):
        """Validate and return selection."""
        if self.start_coords and self.end_coords:
            self.callback(self.start_coords, self.end_coords)
            self.window.destroy()


class TestMapSelectionWindow(MapSelectionWindow):
    """Window for selecting a single test point on a map."""
    
    def _get_window_title(self) -> str:
        return "Select Test Point"
    
    def _get_instructions(self) -> str:
        return (
            "Click on the map to select the test point.\n"
            "The selected point will be used for the test view.\n"
            "Click 'Confirm Selection' when done"
        )
    
    def _setup_status_display(self, parent: ctk.CTkFrame):
        """Single point status display."""
        status_frame = ctk.CTkFrame(parent, fg_color="transparent")
        status_frame.pack(fill="x", pady=5)
        
        self.status_label = ctk.CTkLabel(
            status_frame,
            text="Point: Not set",
            text_color=("#3498db", "#2980b9")
        )
        self.status_label.pack(pady=5)
    
    def _setup_mouse_bindings(self):
        """Only left-click for single point selection."""
        self.map_widget.add_left_click_map_command(self._set_point)
    
    def _set_point(self, coords: Tuple[float, float]):
        """Set the single test point."""
        self.start_coords = coords
        self.status_label.configure(text=f"Point: {coords[0]:.6f}, {coords[1]:.6f}")
        
        self.map_widget.delete_all_marker()
        self.map_widget.delete_all_path()
        
        self.map_widget.set_marker(
            coords[0], coords[1],
            text="Test Point",
            marker_color_circle="blue",
            marker_color_outside="blue4"
        )
        
        self.validate_button.configure(state="normal")
    
    def _update_validate_button(self):
        """Update based on single point."""
        state = "normal" if self.start_coords else "disabled"
        self.validate_button.configure(state=state)
    
    def _validate_selection(self):
        """Return single point."""
        if self.start_coords:
            self.callback(self.start_coords)
            self.window.destroy()


class ImageReviewWindow:
    """Window for reviewing and managing collected images."""
    
    def __init__(self, parent: ctk.CTk):
        self.window = ctk.CTkToplevel(parent)
        self.window.title("Image Review")
        
        width, height = 850, 750
        self.window.geometry(f"{width}x{height}")
        center_window_on_parent(self.window, parent, width, height)
        self.window.resizable(False, False)
        
        # Main frame
        main_frame = ctk.CTkFrame(self.window, fg_color="transparent")
        main_frame.pack(fill="both", expand=True, padx=20, pady=20)
        
        # Image display (using standard tk.Label for PhotoImage compatibility)
        self.image_frame = ctk.CTkFrame(main_frame)
        self.image_frame.pack(fill="both", expand=True, pady=10)
        
        mode = ctk.get_appearance_mode()
        bg_color = "#2b2b2b" if mode == "Dark" else "#dbdbdb"
        self.image_label = tk.Label(self.image_frame, bg=bg_color)
        self.image_label.pack(expand=True)
        
        # Navigation buttons
        nav_frame = ctk.CTkFrame(main_frame, fg_color="transparent")
        nav_frame.pack(pady=10)
        
        self.prev_button = ctk.CTkButton(
            nav_frame,
            text="← Previous",
            command=self._show_previous,
            width=120
        )
        self.prev_button.pack(side="left", padx=5)
        
        self.next_button = ctk.CTkButton(
            nav_frame,
            text="Next →",
            command=self._show_next,
            width=120
        )
        self.next_button.pack(side="left", padx=5)
        
        # Action buttons
        action_frame = ctk.CTkFrame(main_frame, fg_color="transparent")
        action_frame.pack(pady=10)
        
        self.keep_button = ctk.CTkButton(
            action_frame,
            text="Keep",
            command=self._keep_image,
            width=120,
            fg_color=("#2ecc71", "#27ae60"),
            hover_color=("#27ae60", "#1e8449")
        )
        self.keep_button.pack(side="left", padx=5)
        
        self.remove_button = ctk.CTkButton(
            action_frame,
            text="Remove",
            command=self._remove_image,
            width=120,
            fg_color=("#e74c3c", "#c0392b"),
            hover_color=("#c0392b", "#a93226")
        )
        self.remove_button.pack(side="left", padx=5)
        
        # Status label
        self.status_var = ctk.StringVar(value="")
        self.status_label = ctk.CTkLabel(
            main_frame,
            textvariable=self.status_var,
            font=ctk.CTkFont(size=12),
            text_color="gray70",
        )
        self.status_label.pack(pady=5)
        
        # State
        self.image_files: List[str] = []
        self.current_index = -1
        self._photo_container: dict = {}
        
        # Load images
        self._load_images()
    
    def _set_status(self, message: str, is_error: bool = False):
        self.status_var.set(message)
        self.status_label.configure(
            text_color=("#e74c3c", "#ff6b6b") if is_error else "gray70"
        )
    
    def _load_images(self):
        """Load list of images from raw directory."""
        if not os.path.exists(RAW_IMAGES_DIR):
            self._set_status("Raw images directory not found", is_error=True)
            self._disable_buttons()
            return
            
        self.image_files = [
            f for f in os.listdir(RAW_IMAGES_DIR)
            if f.lower().endswith(('.png', '.jpg', '.jpeg'))
        ]
        self.image_files.sort()
        
        if self.image_files:
            self.current_index = 0
            self._show_current_image()
        else:
            self._set_status("No images found in raw images directory", is_error=True)
            self._disable_buttons()
    
    def _show_current_image(self):
        """Display the current image."""
        if not (0 <= self.current_index < len(self.image_files)):
            return
            
        image_path = os.path.join(RAW_IMAGES_DIR, self.image_files[self.current_index])
        try:
            image = Image.open(image_path)
            image.thumbnail((750, 550))
            
            from PIL import ImageTk
            photo = ImageTk.PhotoImage(image)
            self._photo_container['current'] = photo
            
            self.image_label.configure(image=photo)
            self._set_status(f"Image {self.current_index + 1} of {len(self.image_files)}")
            self._update_button_states()
        except Exception as e:
            self._set_status(f"Error loading image: {str(e)}", is_error=True)
    
    def _show_next(self):
        """Show next image."""
        if self.current_index < len(self.image_files) - 1:
            self.current_index += 1
            self._show_current_image()
    
    def _show_previous(self):
        """Show previous image."""
        if self.current_index > 0:
            self.current_index -= 1
            self._show_current_image()
    
    def _keep_image(self):
        """Move current image to processed directory."""
        if not (0 <= self.current_index < len(self.image_files)):
            return
            
        src_path = os.path.join(RAW_IMAGES_DIR, self.image_files[self.current_index])
        dst_path = os.path.join(PROCESSED_IMAGES_DIR, self.image_files[self.current_index])
        
        try:
            os.makedirs(PROCESSED_IMAGES_DIR, exist_ok=True)
            shutil.move(src_path, dst_path)
            self._handle_image_action()
        except Exception as e:
            self._set_status(f"Failed to move image: {str(e)}", is_error=True)
    
    def _remove_image(self):
        """Delete current image."""
        if not (0 <= self.current_index < len(self.image_files)):
            return
            
        image_path = os.path.join(RAW_IMAGES_DIR, self.image_files[self.current_index])
        
        try:
            os.remove(image_path)
            self._handle_image_action()
        except Exception as e:
            self._set_status(f"Failed to delete image: {str(e)}", is_error=True)
    
    def _handle_image_action(self):
        """Handle post-action updates."""
        self.image_files.pop(self.current_index)
        
        if not self.image_files:
            self._set_status("No more images to review")
            self._disable_buttons()
            self.image_label.configure(image='')
            self.window.after(1000, self.window.destroy)
        else:
            if self.current_index >= len(self.image_files):
                self.current_index = len(self.image_files) - 1
            self._show_current_image()
    
    def _update_button_states(self):
        """Update navigation button states."""
        self.prev_button.configure(state="normal" if self.current_index > 0 else "disabled")
        self.next_button.configure(state="normal" if self.current_index < len(self.image_files) - 1 else "disabled")
        self.keep_button.configure(state="normal" if self.image_files else "disabled")
        self.remove_button.configure(state="normal" if self.image_files else "disabled")
    
    def _disable_buttons(self):
        """Disable all buttons."""
        for button in [self.prev_button, self.next_button, self.keep_button, self.remove_button]:
            button.configure(state="disabled")