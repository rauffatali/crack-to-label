from __future__ import annotations

import os
import re
import time
import threading
from typing import Optional, Tuple

import tkinter as tk
import customtkinter as ctk

from gui.ctk.utils import center_window_on_parent, center_window_on_screen
from .components import (
    ProgressWindow, 
    MapSelectionWindow, 
    TestMapSelectionWindow, 
    ImageReviewWindow,
    bind_validation,
    create_tooltip,
)
from collector.utils import (
    collect_road_images, 
    geocode_address, 
    reverse_geocode, 
    GeocodingError,
)
from collector.utils.test_utils import (
    test_view_image,
    run_test_image_collection,
    process_test_image,
    delete_test_image,
    refresh_test_image_display,
)
from collector.config.config import (
    DEFAULT_HEADING, 
    DEFAULT_PITCH, 
    DEFAULT_FOV, 
    RAW_IMAGES_DIR,
    SAVE_FORMAT
)


class DataCollectorGUI:
    """Main GUI for Street View Road Surface Data Collection."""
    
    def __init__(self, parent: Optional[ctk.CTk] = None, dataset_path: Optional[str] = None, on_close_callback: Optional[callable] = None):
        """
        Initialize the Data Collector GUI.
        
        Args:
            parent: Optional parent window. If None, creates standalone window.
            dataset_path: Optional path to dataset. If provided, images saved there.
        """
        # Create window
        if parent:
            self.root = ctk.CTkToplevel(parent)
            self.is_toplevel = True
            # Associate with parent window
            self.root.transient(parent)
        else:
            self.root = ctk.CTk()
            self.is_toplevel = False
            ctk.set_appearance_mode("Dark")
            ctk.set_default_color_theme("blue")
        
        self.root.title("Street View Road Surface Data Collector")
        
        # Window size and positioning
        width, height = 880, 760
        self.root.geometry(f"{width}x{height}")

        # Dataset and output configuration
        self.dataset_path = dataset_path
        self.output_config = self._configure_output_paths()
        self.on_close_callback = on_close_callback
        
        # State variables
        self._closing = False
        self.is_collecting = False
        self._last_progress_ui_ts = 0.0
        self._progress_ui_interval_s = 0.12
        self._last_progress_pct = -1
        self.progress_window: Optional[ProgressWindow] = None
        self.start_coords: Optional[Tuple[float, float]] = None
        self.end_coords: Optional[Tuple[float, float]] = None
        self._photo_container: dict = {}
        self._test_image_resize_after_id = None
        self.current_test_image: Optional[str] = None
        self.test_status_label = None
        self.collect_status_var = ctk.StringVar(value="Ready for collection")
        self.collect_status_label = None
        
        # Build UI
        self._create_header()
        self._create_tabview()
        self._setup_collect_tab()
        self._setup_test_tab()

        # Center window
        self.root.update_idletasks()
        if parent:
            parent.update_idletasks()
            def _center():
                if self.root.winfo_exists() and parent.winfo_exists():
                    center_window_on_parent(self.root, parent, raise_amount=0)
            self._safe_after(0, _center)
        else:
            center_window_on_screen(self.root)

        # Bring window to front
        if self.is_toplevel:
            self.root.lift()
            self.root.focus_force()
            
        # Bind close event
        if self.is_toplevel:
            self.root.protocol("WM_DELETE_WINDOW", self._on_window_close)
    
    def _configure_output_paths(self) -> dict:
        """
        Configure output paths to save directly into dataset's images folder.

        Returns:
            dict with keys: base_dir, has_splits, splits, split_dirs, current_split_index,
                            images_added, target_dirs, next_image_id
        """
        config = {
            "base_dir": None,
            "has_splits": False,
            "splits": [],
            "split_dirs": {},
            "current_split_index": 0,
            "images_added": 0,
            "target_dirs": [],
            "next_image_id": 1,
        }

        if self.dataset_path:
            potential_splits = ["train", "val", "validation", "test"]
            found_splits = []

            for split in potential_splits:
                split_images = os.path.join(self.dataset_path, split, "images")
                if os.path.isdir(split_images):
                    found_splits.append(split)
                    config["split_dirs"][split] = split_images

            if len(found_splits) >= 2:
                config["has_splits"] = True
                config["splits"] = found_splits
                config["base_dir"] = self.dataset_path
                config["target_dirs"] = list(config["split_dirs"].values())
            else:
                images_dir = os.path.join(self.dataset_path, "images")
                os.makedirs(images_dir, exist_ok=True)
                config["base_dir"] = images_dir
                config["target_dirs"] = [images_dir]
        else:
            from collector.config.config import RAW_IMAGES_DIR, DATA_DIR
            os.makedirs(DATA_DIR, exist_ok=True)
            os.makedirs(RAW_IMAGES_DIR, exist_ok=True)
            config["base_dir"] = RAW_IMAGES_DIR
            config["target_dirs"] = [RAW_IMAGES_DIR]

        max_numeric_id = 0
        total_images = 0
        image_exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".pgm", ".webp"}

        for img_dir in config["target_dirs"]:
            if not os.path.isdir(img_dir):
                continue
            for name in os.listdir(img_dir):
                path = os.path.join(img_dir, name)
                if not os.path.isfile(path):
                    continue
                stem, ext = os.path.splitext(name)
                if ext.lower() not in image_exts:
                    continue
                total_images += 1
                m = re.match(r"^(\d+)(?:_c)?$", stem)
                if m:
                    max_numeric_id = max(max_numeric_id, int(m.group(1)))

        config["next_image_id"] = (max_numeric_id + 1) if max_numeric_id > 0 else (total_images + 1)
        return config
    
    def _get_next_output_path(self, _filename: str) -> str:
        """
        Get the next output path for a collected image.
        Uses numeric naming so new images continue after existing dataset images.
        """
        self.output_config["images_added"] += 1

        if self.output_config["has_splits"]:
            splits = self.output_config["splits"]
            idx = self.output_config["current_split_index"]
            current_split = splits[idx]
            self.output_config["current_split_index"] = (idx + 1) % len(splits)
            target_dir = self.output_config["split_dirs"][current_split]
        else:
            target_dir = self.output_config["base_dir"]

        next_id = self.output_config["next_image_id"]
        self.output_config["next_image_id"] = next_id + 1

        next_name = f"{next_id}_c.{SAVE_FORMAT}"
        return os.path.join(target_dir, next_name)
    
    def get_images_added_count(self) -> int:
        """Return count of images added during this session."""
        return self.output_config.get('images_added', 0)
    
    def _invalidate_dataset_cache(self):
        """Delete the dataset index cache to force rescan on next load."""
        if self.dataset_path:
            cache_file = os.path.join(self.dataset_path, ".crack_to_label_index.json")
            if os.path.exists(cache_file):
                try:
                    os.remove(cache_file)
                except Exception:
                    pass
    
    def _on_window_close(self):
        """Handle window close - notify parent if images were added."""
        self._closing = True
        self.is_collecting = False
        images_added = self.get_images_added_count()
        if self.on_close_callback and images_added > 0:
            self.on_close_callback(images_added)
        self._close_progress_window()
        self.root.destroy()
    
    def _safe_after(self, delay_ms: int, callback, *args):
        """Schedule UI callback only if root is still alive."""
        if self._closing:
            return None
        try:
            if not self.root.winfo_exists():
                return None
            return self.root.after(delay_ms, callback, *args)
        except tk.TclError:
            return None

    def _close_progress_window(self):
        """Close progress window safely."""
        if not self.progress_window:
            return
        try:
            self.progress_window.close()
        except tk.TclError:
            pass
        self.progress_window = None
    
    def _create_header(self):
        """Create header bar. Theme toggle only shown in standalone mode."""
        header_frame = ctk.CTkFrame(self.root, height=45, corner_radius=0)
        header_frame.pack(fill="x", padx=0, pady=0)
        header_frame.pack_propagate(False)
        
        # Title
        ctk.CTkLabel(
            header_frame,
            text="Street View Data Collector",
            font=ctk.CTkFont(size=16, weight="bold")
        ).pack(side="left", padx=15)
                
        # Show output location if dataset mode
        if self.dataset_path:
            if self.output_config['has_splits']:
                output_info = f"{', '.join(self.output_config['splits'])}/images/"
            else:
                output_info = "images/"
            
            ctk.CTkLabel(
                header_frame,
                text=f"→ {output_info}",
                font=ctk.CTkFont(size=11),
                text_color=("#27ae60", "#2ecc71")
            ).pack(side="left", padx=5)

        # Theme toggle - ONLY in standalone mode (not when opened from parent)
        if not self.is_toplevel:
            theme_frame = ctk.CTkFrame(header_frame, fg_color="transparent")
            theme_frame.pack(side="right", padx=15)
            
            ctk.CTkLabel(theme_frame, text="Theme:", text_color="gray60").pack(side="left", padx=(0, 5))
            
            # Get current theme
            current_theme = ctk.get_appearance_mode()
            self.theme_var = ctk.StringVar(value=current_theme)
            self.theme_switch = ctk.CTkSegmentedButton(
                theme_frame,
                values=["Light", "Dark"],
                variable=self.theme_var,
                command=self._on_theme_change,
                width=120
            )
            self.theme_switch.pack(side="left")
    
    def _on_theme_change(self, value: str):
        """Handle theme change (standalone mode only)."""
        ctk.set_appearance_mode(value)
        self._update_label_backgrounds()
    
    def _update_label_backgrounds(self):
        """Update standard tk.Label backgrounds for theme consistency."""
        mode = ctk.get_appearance_mode()
        bg_color = "#2b2b2b" if mode == "Dark" else "#dbdbdb"
        
        if hasattr(self, 'image_label'):
            self.image_label.configure(bg=bg_color)
    
    def _create_tabview(self):
        """Create the main tabview widget."""
        self.tabview = ctk.CTkTabview(self.root, width=850, height=680)
        self.tabview._segmented_button.configure(dynamic_resizing=False)
        self.tabview.pack(fill="both", expand=True, padx=10, pady=10)
        
        self.tabview.add("Collect")
        self.tabview.add("Test")
        
        # Get tab frames for building UI
        self.collect_tab = self.tabview.tab("Collect")
        self.test_tab = self.tabview.tab("Test")
    
    def _setup_collect_tab(self):
        """Setup the collection tab."""
        # Main scrollable frame
        scroll_frame = ctk.CTkScrollableFrame(self.collect_tab, fg_color="transparent")
        scroll_frame.pack(fill="both", expand=True, padx=5, pady=5)
        
        # === Location Details Section ===
        self._create_section_label(scroll_frame, "LOCATION DETAILS")
        location_frame = ctk.CTkFrame(scroll_frame)
        location_frame.pack(fill="x", pady=(0, 10))
        
        # Country
        row1 = ctk.CTkFrame(location_frame, fg_color="transparent")
        row1.pack(fill="x", padx=10, pady=5)
        ctk.CTkLabel(row1, text="Country:", width=100, anchor="w").pack(side="left")
        self.country_var = ctk.StringVar()
        self.country_entry = ctk.CTkEntry(row1, textvariable=self.country_var, placeholder_text="e.g. United States")
        self.country_entry.pack(side="left", fill="x", expand=True)
        
        # City
        row2 = ctk.CTkFrame(location_frame, fg_color="transparent")
        row2.pack(fill="x", padx=10, pady=5)
        ctk.CTkLabel(row2, text="City:", width=100, anchor="w").pack(side="left")
        self.city_var = ctk.StringVar()
        self.city_entry = ctk.CTkEntry(row2, textvariable=self.city_var, placeholder_text="e.g. New York")
        self.city_entry.pack(side="left", fill="x", expand=True)
        
        # === Street Selection Section ===
        self._create_section_label(scroll_frame, "STREET SELECTION")
        street_frame = ctk.CTkFrame(scroll_frame)
        street_frame.pack(fill="x", pady=(0, 10))
        
        # Start Street
        row3 = ctk.CTkFrame(street_frame, fg_color="transparent")
        row3.pack(fill="x", padx=10, pady=5)
        ctk.CTkLabel(row3, text="Start Street:", width=100, anchor="w").pack(side="left")
        self.start_street_var = ctk.StringVar()
        self.start_street_entry = ctk.CTkEntry(row3, textvariable=self.start_street_var, placeholder_text="Starting point")
        self.start_street_entry.pack(side="left", fill="x", expand=True)
        
        # End Street
        row4 = ctk.CTkFrame(street_frame, fg_color="transparent")
        row4.pack(fill="x", padx=10, pady=5)
        ctk.CTkLabel(row4, text="End Street:", width=100, anchor="w").pack(side="left")
        self.end_street_var = ctk.StringVar()
        self.end_street_entry = ctk.CTkEntry(row4, textvariable=self.end_street_var, placeholder_text="Ending point")
        self.end_street_entry.pack(side="left", fill="x", expand=True)
        
        # Map selection button
        map_row = ctk.CTkFrame(street_frame, fg_color="transparent")
        map_row.pack(fill="x", padx=10, pady=10)
        ctk.CTkLabel(map_row, text="Don't know the street names?", text_color="gray60").pack(side="left", padx=(0, 10))
        ctk.CTkButton(map_row, text="Select on Map", command=self._open_map_selection, width=130).pack(side="left")
        
        # === Camera Settings Section ===
        self._create_section_label(scroll_frame, "CAMERA SETTINGS")
        camera_frame = ctk.CTkFrame(scroll_frame)
        camera_frame.pack(fill="x", pady=(0, 10))
        
        # Interval
        interval_row = ctk.CTkFrame(camera_frame, fg_color="transparent")
        interval_row.pack(fill="x", padx=10, pady=5)
        ctk.CTkLabel(interval_row, text="Interval (meters):", width=130, anchor="w").pack(side="left")
        self.interval_var = ctk.StringVar(value="10")
        self.interval_entry = ctk.CTkEntry(interval_row, textvariable=self.interval_var, width=80)
        self.interval_entry.pack(side="left")
        
        # Pitch Range
        pitch_row = ctk.CTkFrame(camera_frame, fg_color="transparent")
        pitch_row.pack(fill="x", padx=10, pady=5)
        ctk.CTkLabel(pitch_row, text="Pitch Range:", width=130, anchor="w").pack(side="left")
        self.pitch_min_var = ctk.StringVar(value="-90")
        self.pitch_min_entry = ctk.CTkEntry(pitch_row, textvariable=self.pitch_min_var, width=60)
        self.pitch_min_entry.pack(side="left", padx=(0, 5))
        ctk.CTkLabel(pitch_row, text="to").pack(side="left", padx=5)
        self.pitch_max_var = ctk.StringVar(value="90")
        self.pitch_max_entry = ctk.CTkEntry(pitch_row, textvariable=self.pitch_max_var, width=60)
        self.pitch_max_entry.pack(side="left", padx=(5, 10))
        ctk.CTkLabel(pitch_row, text="(-90° to 90°)", text_color="gray60").pack(side="left")
        
        # FOV Range
        fov_row = ctk.CTkFrame(camera_frame, fg_color="transparent")
        fov_row.pack(fill="x", padx=10, pady=5)
        ctk.CTkLabel(fov_row, text="FOV Range:", width=130, anchor="w").pack(side="left")
        self.fov_min_var = ctk.StringVar(value="10")
        self.fov_min_entry = ctk.CTkEntry(fov_row, textvariable=self.fov_min_var, width=60)
        self.fov_min_entry.pack(side="left", padx=(0, 5))
        ctk.CTkLabel(fov_row, text="to").pack(side="left", padx=5)
        self.fov_max_var = ctk.StringVar(value="120")
        self.fov_max_entry = ctk.CTkEntry(fov_row, textvariable=self.fov_max_var, width=60)
        self.fov_max_entry.pack(side="left", padx=(5, 10))
        ctk.CTkLabel(fov_row, text="(10° to 120°)", text_color="gray60").pack(side="left")
        
        # Heading Range
        heading_row = ctk.CTkFrame(camera_frame, fg_color="transparent")
        heading_row.pack(fill="x", padx=10, pady=5)
        ctk.CTkLabel(heading_row, text="Heading Range:", width=130, anchor="w").pack(side="left")
        self.heading_min_var = ctk.StringVar(value="0")
        self.heading_min_entry = ctk.CTkEntry(heading_row, textvariable=self.heading_min_var, width=60)
        self.heading_min_entry.pack(side="left", padx=(0, 5))
        ctk.CTkLabel(heading_row, text="to").pack(side="left", padx=5)
        self.heading_max_var = ctk.StringVar(value="360")
        self.heading_max_entry = ctk.CTkEntry(heading_row, textvariable=self.heading_max_var, width=60)
        self.heading_max_entry.pack(side="left", padx=(5, 10))
        ctk.CTkLabel(heading_row, text="(0° to 360°)", text_color="gray60").pack(side="left")
        
        # === Action Buttons ===
        button_frame = ctk.CTkFrame(scroll_frame, fg_color="transparent")
        button_frame.pack(fill="x", pady=15)
        
        self.start_button = ctk.CTkButton(
            button_frame,
            text="Start Collection",
            command=self._start_collection,
            width=180,
            height=40,
            font=ctk.CTkFont(size=14, weight="bold")
        )
        self.start_button.pack(pady=5)
        
        self.review_button = ctk.CTkButton(
            button_frame,
            text="Review Images",
            command=self._open_review_window,
            width=180,
            fg_color="transparent",
            border_width=1
        )
        self.review_button.pack(pady=5)

        self.collect_status_label = ctk.CTkLabel(
            button_frame,
            textvariable=self.collect_status_var,
            text_color="gray60",
        )
        self.collect_status_label.pack(pady=(6, 0))

        # Bind validation to numeric inputs
        bind_validation(self.interval_entry, self.interval_var, 1, 1000)
        bind_validation(self.pitch_min_entry, self.pitch_min_var, -90, 90)
        bind_validation(self.pitch_max_entry, self.pitch_max_var, -90, 90)
        bind_validation(self.fov_min_entry, self.fov_min_var, 10, 120)
        bind_validation(self.fov_max_entry, self.fov_max_var, 10, 120)
        bind_validation(self.heading_min_entry, self.heading_min_var, 0, 360)
        bind_validation(self.heading_max_entry, self.heading_max_var, 0, 360)

        # Add tooltips
        create_tooltip(self.interval_entry, "Distance in meters between image captures (1-1000)")
        create_tooltip(self.pitch_min_entry, "Minimum camera pitch angle (-90° = looking down)")
        create_tooltip(self.pitch_max_entry, "Maximum camera pitch angle (90° = looking up)")
        create_tooltip(self.fov_min_entry, "Minimum field of view (10° = zoomed in)")
        create_tooltip(self.fov_max_entry, "Maximum field of view (120° = wide angle)")
        create_tooltip(self.heading_min_entry, "Minimum heading (0° = North)")
        create_tooltip(self.heading_max_entry, "Maximum heading (360° = North)")
        create_tooltip(self.start_button, "Start collecting images from Google Street View")
        create_tooltip(self.review_button, "Review and filter collected images")
        
        self._update_review_button_state()
    
    def _create_section_label(self, parent: ctk.CTkFrame, text: str):
        """Create a section header label."""
        ctk.CTkLabel(
            parent,
            text=text,
            font=ctk.CTkFont(size=11, weight="bold"),
            text_color="gray60"
        ).pack(anchor="w", padx=5, pady=(10, 5))
    
    def _set_collect_status(
        self,
        message: str,
        is_error: bool = False,
        is_success: bool = False,
    ):
        self.collect_status_var.set(message)
        if self.collect_status_label is None:
            return

        if is_error:
            color = ("#e74c3c", "#ff6b6b")
        elif is_success:
            color = ("#27ae60", "#2ecc71")
        else:
            color = "gray60"

        self.collect_status_label.configure(text_color=color)
    
    def _set_test_status(self, message: str, is_error: bool = False):
        self.test_status_var.set(message)
        if self.test_status_label is not None:
            self.test_status_label.configure(
                text_color=("#e74c3c", "#ff6b6b") if is_error else "gray60"
            )
        
    def _setup_test_tab(self):
        """Setup the test tab."""
        # Two-column layout
        left_frame = ctk.CTkFrame(self.test_tab, fg_color="transparent")
        left_frame.pack(side="left", fill="both", padx=10, pady=10)
        
        right_frame = ctk.CTkFrame(self.test_tab)
        right_frame.pack(side="right", fill="both", expand=True, padx=10, pady=10)
        
        # === Left Side: Inputs ===
        ctk.CTkLabel(
            left_frame,
            text="Test Location",
            font=ctk.CTkFont(size=16, weight="bold")
        ).pack(pady=(0, 15))
        
        # Country
        ctk.CTkLabel(left_frame, text="Country:", anchor="w").pack(anchor="w")
        self.test_country_var = ctk.StringVar()
        self.test_country_entry = ctk.CTkEntry(left_frame, textvariable=self.test_country_var, width=280)
        self.test_country_entry.pack(pady=(0, 10))
        
        # City
        ctk.CTkLabel(left_frame, text="City:", anchor="w").pack(anchor="w")
        self.test_city_var = ctk.StringVar()
        self.test_city_entry = ctk.CTkEntry(left_frame, textvariable=self.test_city_var, width=280)
        self.test_city_entry.pack(pady=(0, 10))
        
        # Street
        ctk.CTkLabel(left_frame, text="Street:", anchor="w").pack(anchor="w")
        self.test_street_var = ctk.StringVar()
        self.test_street_entry = ctk.CTkEntry(left_frame, textvariable=self.test_street_var, width=280)
        self.test_street_entry.pack(pady=(0, 10))
        
        # Map selection
        map_frame = ctk.CTkFrame(left_frame, fg_color="transparent")
        map_frame.pack(fill="x", pady=10)
        ctk.CTkLabel(map_frame, text="Don't know the street?", text_color="gray60").pack(side="left")
        ctk.CTkButton(map_frame, text="Select on Map", command=self._open_test_map_selection, width=120).pack(side="right")
        
        # Camera Settings header
        ctk.CTkLabel(
            left_frame,
            text="Camera Settings",
            font=ctk.CTkFont(size=16, weight="bold")
        ).pack(pady=(20, 15))
        
        # Pitch
        pitch_frame = ctk.CTkFrame(left_frame, fg_color="transparent")
        pitch_frame.pack(fill="x", pady=5)
        ctk.CTkLabel(pitch_frame, text="Pitch (degrees):", width=130, anchor="w").pack(side="left")
        self.test_pitch_var = ctk.StringVar(value=str(DEFAULT_PITCH))
        self.test_pitch_entry = ctk.CTkEntry(pitch_frame, textvariable=self.test_pitch_var, width=80)
        self.test_pitch_entry.pack(side="left")
        ctk.CTkLabel(pitch_frame, text="(-90° to 90°)", text_color="gray60").pack(side="left", padx=10)
        
        # FOV
        fov_frame = ctk.CTkFrame(left_frame, fg_color="transparent")
        fov_frame.pack(fill="x", pady=5)
        ctk.CTkLabel(fov_frame, text="FOV (degrees):", width=130, anchor="w").pack(side="left")
        self.test_fov_var = ctk.StringVar(value=str(DEFAULT_FOV))
        self.test_fov_entry = ctk.CTkEntry(fov_frame, textvariable=self.test_fov_var, width=80)
        self.test_fov_entry.pack(side="left")
        ctk.CTkLabel(fov_frame, text="(10° to 120°)", text_color="gray60").pack(side="left", padx=10)
        
        # Heading
        heading_frame = ctk.CTkFrame(left_frame, fg_color="transparent")
        heading_frame.pack(fill="x", pady=5)
        ctk.CTkLabel(heading_frame, text="Heading:", width=130, anchor="w").pack(side="left")
        headings = ["0° (North)", "45° (NE)", "90° (East)", "135° (SE)", 
                    "180° (South)", "225° (SW)", "270° (West)", "315° (NW)"]
        self.test_heading_var = ctk.StringVar(value=str(DEFAULT_HEADING))
        self.test_heading_combo = ctk.CTkComboBox(
            heading_frame,
            variable=self.test_heading_var,
            values=headings,
            width=150
        )
        self.test_heading_combo.pack(side="left")
        
        # Test button
        self.test_button = ctk.CTkButton(
            left_frame,
            text="Test View",
            command=self._test_view,
            width=200,
            height=40,
            font=ctk.CTkFont(size=14, weight="bold")
        )
        self.test_button.pack(pady=25)
        
        # Status
        self.test_status_var = ctk.StringVar(value="Ready for testing")
        self.test_status_label = ctk.CTkLabel(
            left_frame,
            textvariable=self.test_status_var,
            text_color="gray60",
        )
        self.test_status_label.pack()
        
        # === Right Side: Image Display ===
        # Use theme-aware background color
        mode = ctk.get_appearance_mode()
        bg_color = "#2b2b2b" if mode == "Dark" else "#dbdbdb"
        self.image_label = tk.Label(right_frame, bg=bg_color)
        self.image_label.pack(fill="both", expand=True, padx=10, pady=10)
        self.image_label.bind("<Configure>", self._on_test_image_label_configure)
        
        self.delete_button = ctk.CTkButton(
            right_frame,
            text="Delete Image",
            command=self._delete_test_image,
            state="disabled",
            fg_color=("#e74c3c", "#c0392b"),
            hover_color=("#c0392b", "#a93226")
        )
        self.delete_button.pack(side="bottom", pady=(0, 45))

        # Bind validation to test inputs
        bind_validation(self.test_pitch_entry, self.test_pitch_var, -90, 90)
        bind_validation(self.test_fov_entry, self.test_fov_var, 10, 120)

        # tooltips
        create_tooltip(self.test_pitch_entry, "Camera angle: -90° (down) to 90° (up). Use negative for road surface.")
        create_tooltip(self.test_fov_entry, "Field of view: 10° (telephoto) to 120° (wide angle)")
        create_tooltip(self.test_button, "Fetch a single test image with current settings")

    def _test_view(self):
        """Test the view with current settings."""
        country = self.test_country_var.get().strip()
        city = self.test_city_var.get().strip()
        street = self.test_street_var.get().strip()
        
        coords, validation_error = test_view_image(self.start_coords, country, city, street)
        if validation_error:
            self._set_test_status(validation_error, is_error=True)
            return
        self.start_coords = coords
        
        try:
            pitch = float(self.test_pitch_var.get())
            fov = float(self.test_fov_var.get())
            heading = float(self.test_heading_var.get().split('°')[0])
        except ValueError:
            self._set_test_status("Please enter valid numbers for pitch and FOV", is_error=True)
            return

        if not (-90 <= pitch <= 90):
            self._set_test_status("Pitch must be between -90 and 90", is_error=True)
            return
        if not (10 <= fov <= 120):
            self._set_test_status("FOV must be between 10 and 120", is_error=True)
            return
        if not (0 <= heading <= 360):
            self._set_test_status("Heading must be between 0 and 360", is_error=True)
            return
        
        self._set_test_status("Getting test image...")
        self.test_button.configure(state="disabled")
        
        thread = threading.Thread(
            target=run_test_image_collection,
            args=(
                self.start_coords[0], self.start_coords[1],
                heading, pitch, fov,
                self.root,
                self._test_complete,
                self._test_error
            )
        )
        thread.daemon = True
        thread.start()
    
    def _test_complete(self, filename: str):
        """Called when test is complete."""
        saved_file, error_msg = process_test_image(
            filename,
            self.test_button,
            self.image_label,
            self.delete_button,
            self._photo_container,
        )
        self.current_test_image = saved_file

        if saved_file:
            self._set_test_status("Test image saved successfully!")
        else:
            self._set_test_status(error_msg or "Failed to display image", is_error=True)
    
    def _delete_test_image(self):
        """Delete the current test image."""
        success, error_msg = delete_test_image(
            self.current_test_image,
            self.image_label,
            self.delete_button,
        )
        if success:
            self.current_test_image = None
            self._photo_container.clear()
            self._set_test_status("Test image deleted")
        else:
            self._set_test_status(error_msg or "Failed to delete test image", is_error=True)
    
    def _on_test_image_label_configure(self, _event=None):
        if self._test_image_resize_after_id:
            try:
                self.root.after_cancel(self._test_image_resize_after_id)
            except tk.TclError:
                pass
        self._test_image_resize_after_id = self._safe_after(100, self._refresh_test_image_preview)

    def _refresh_test_image_preview(self):
        self._test_image_resize_after_id = None
        if self._closing or not self.root.winfo_exists():
            return
        err = refresh_test_image_display(self.image_label, self._photo_container)
        if err:
            self._set_test_status(err, is_error=True)

    def _test_error(self, error_msg: str):
        """Called when an error occurs during test."""
        if self._closing or not self.root.winfo_exists():
            return
        self.test_button.configure(state="normal")
        self.image_label.configure(image="")
        self._set_test_status(f"Error: {error_msg}", is_error=True)
    
    def _start_collection(self):
        """Start the image collection process."""
        if not self.start_coords or not self.end_coords:
            country = self.country_var.get().strip()
            city = self.city_var.get().strip()
            start_street = self.start_street_var.get().strip()
            end_street = self.end_street_var.get().strip()

            if not all([country, city, start_street, end_street]):
                self._set_collect_status("Please enter country, city, start street and end street", is_error=True)
                return

            self.start_button.configure(state="disabled")

            start_address = f"{start_street}, {city}, {country}"
            end_address = f"{end_street}, {city}, {country}"

            def _resolve_addresses():
                try:
                    start_coords = geocode_address(start_address)
                    if not start_coords:
                        self._safe_after(0, self._on_collection_geocode_failed, "Could not find coordinates for the start street")
                        return

                    end_coords = geocode_address(end_address)
                    if not end_coords:
                        self._safe_after(0, self._on_collection_geocode_failed, "Could not find coordinates for the end street")
                        return

                    self._safe_after(0, self._on_collection_geocode_success, start_coords, end_coords)
                except GeocodingError as exc:
                    self._safe_after(0, self._on_collection_geocode_failed, str(exc))
                except Exception as exc:
                    self._safe_after(0, self._on_collection_geocode_failed, str(exc))

            threading.Thread(target=_resolve_addresses, daemon=True).start()
            return
        
        self._start_collection_with_current_params()
    
    def _on_collection_geocode_success(self, start_coords: Tuple[float, float], end_coords: Tuple[float, float]):
        """Apply resolved addresses and continue collection startup."""
        if self._closing or not self.root.winfo_exists():
            return
        self.start_button.configure(state="normal")
        self.start_coords = start_coords
        self.end_coords = end_coords
        self._start_collection_with_current_params()

    def _on_collection_geocode_failed(self, error_msg: str):
        """Handle address geocoding failure during collection startup."""
        if self._closing or not self.root.winfo_exists():
            return
        self.start_button.configure(state="normal")
        self._set_collect_status(f"Geocoding failed: {error_msg}", is_error=True)

    def _start_collection_with_current_params(self):
        """Parse params and launch collection worker."""
        try:
            interval = float(self.interval_var.get())
            pitch_min = float(self.pitch_min_var.get())
            pitch_max = float(self.pitch_max_var.get())
            fov_min = float(self.fov_min_var.get())
            fov_max = float(self.fov_max_var.get())
            heading_min = float(self.heading_min_var.get())
            heading_max = float(self.heading_max_var.get())
        except ValueError:
            self._set_collect_status("Please enter valid numbers for interval, pitch, FOV, and heading", is_error=True)
            return

        self.progress_window = ProgressWindow(self.root)
        self.progress_window.set_on_stop_callback(self._stop_collection)

        self.is_collecting = True
        self._set_collect_status("Collecting images...")
        self._toggle_inputs(False)

        self._last_progress_ui_ts = 0.0
        self._last_progress_pct = -1

        thread = threading.Thread(
            target=self._run_collection,
            args=(
                self.start_coords[0], self.start_coords[1],
                self.end_coords[0], self.end_coords[1],
                interval, pitch_min, pitch_max, fov_min, fov_max,
                heading_min, heading_max
            ),
            daemon=True,
        )
        thread.start()
    
    def _stop_collection(self):
        """Stop the ongoing collection."""
        if self.is_collecting:
            self.is_collecting = False
            if self.progress_window:
                self.progress_window.update_progress(0, "Stopping collection...")
    
    def _update_progress(self, progress: float):
        """Update progress display."""
        if self._closing or not self.progress_window or not self.is_collecting:
            return

        progress_pct = int(progress * 100)
        if progress < 1.0 and progress_pct == self._last_progress_pct:
            return

        self._last_progress_pct = progress_pct
        self.progress_window.update_progress(progress_pct, f"Collecting images... {progress_pct}%")
    
    def _run_collection(self, start_lat, start_lon, end_lat, end_lon, interval, 
                        pitch_min, pitch_max, fov_min, fov_max, heading_min, heading_max):
        """Run collection in background thread."""
        try:
            if not (-90 <= pitch_min <= pitch_max <= 90):
                raise ValueError("Invalid pitch range. Must be between -90° and 90°")
            if not (10 <= fov_min <= fov_max <= 120):
                raise ValueError("Invalid FOV range. Must be between 10° and 120°")
            if not (0 <= heading_min <= heading_max <= 360):
                raise ValueError("Invalid heading range. Must be between 0° and 360°")
            
            def progress_callback(progress):
                if self._closing:
                    raise InterruptedError("Window closed")
                if not self.is_collecting:
                    raise InterruptedError("Collection stopped by user")

                now = time.monotonic()
                if progress < 1.0 and (now - self._last_progress_ui_ts) < self._progress_ui_interval_s:
                    return

                self._last_progress_ui_ts = now

                if self._safe_after(0, self._update_progress, progress) is None:
                    raise InterruptedError("Window destroyed")
            
            collect_road_images(
                start_lat, start_lon, end_lat, end_lon,
                interval=interval,
                progress_callback=progress_callback,
                pitch_min=pitch_min,
                pitch_max=pitch_max,
                fov_min=fov_min,
                fov_max=fov_max,
                heading_min=heading_min,
                heading_max=heading_max,
                output_path_callback=self._get_next_output_path
            )
            
            self._safe_after(0, self._collection_complete)
        except InterruptedError:
            self._safe_after(0, self._collection_stopped)
        except Exception as e:
            self._safe_after(0, self._collection_error, str(e))
    
    def _collection_complete(self):
        """Handle successful collection."""
        self.is_collecting = False
        if self.progress_window:
            self.progress_window.update_progress(100, "Collection completed! (100%)")
            self._safe_after(1000, self._close_progress_window)
        self._toggle_inputs(True)
        self._update_review_button_state()
        
        # Invalidate cache so new images are found on reload
        self._invalidate_dataset_cache()
        
        count = self.get_images_added_count()
        self._set_collect_status(
            f"Collection completed: {count} images added. Reload dataset in annotation window to see updates.",
            is_success=True,
        )

    def _collection_stopped(self):
        """Handle stopped collection."""
        if self.progress_window:
            self.progress_window.update_progress(0, "Collection stopped by user")
            self._safe_after(1000, self._close_progress_window)
        self._toggle_inputs(True)
        self._set_collect_status("Collection stopped by user")
    
    def _collection_error(self, error_msg: str):
        """Handle collection error."""
        self.is_collecting = False
        if self.progress_window:
            self.progress_window.update_progress(0, "Error occurred!")
            self._safe_after(1000, self._close_progress_window)
        self._toggle_inputs(True)
        self._set_collect_status(f"Collection error: {error_msg}", is_error=True)
    
    def _toggle_inputs(self, enabled: bool):
        """Enable or disable input fields."""
        state = "normal" if enabled else "disabled"
        widgets = [
            self.country_entry, self.city_entry, 
            self.start_street_entry, self.end_street_entry,
            self.interval_entry, self.pitch_min_entry, self.pitch_max_entry,
            self.fov_min_entry, self.fov_max_entry,
            self.heading_min_entry, self.heading_max_entry,
            self.start_button, self.review_button
        ]
        for widget in widgets:
            widget.configure(state=state)
    
    def _open_map_selection(self):
        """Open map selection window."""
        country = self.country_var.get().strip()
        city = self.city_var.get().strip()
        
        if not country or not city:
            self._set_collect_status("Please enter country and city first", is_error=True)
            return

        self._set_collect_status("Select start and end points on the map")
        MapSelectionWindow(self.root, country, city, self._handle_map_selection)
    
    def _handle_map_selection(self, start_coords: Tuple[float, float], end_coords: Tuple[float, float]):
        """Handle coordinates from map selection without blocking UI."""
        self.start_coords = start_coords
        self.end_coords = end_coords

        self.start_street_var.set(f"({start_coords[0]:.6f}, {start_coords[1]:.6f})")
        self.end_street_var.set(f"({end_coords[0]:.6f}, {end_coords[1]:.6f})")

        def _worker():
            start_street = None
            end_street = None

            try:
                start_street = reverse_geocode(start_coords[0], start_coords[1])
            except GeocodingError:
                pass

            try:
                end_street = reverse_geocode(end_coords[0], end_coords[1])
            except GeocodingError:
                pass

            self._safe_after(0, self._apply_map_reverse_geocode, start_street, end_street)

        threading.Thread(target=_worker, daemon=True).start()
    
    def _open_test_map_selection(self):
        """Open test map selection window."""
        country = self.test_country_var.get().strip()
        city = self.test_city_var.get().strip()
        
        if not country or not city:
            self._set_test_status("Please enter country and city first", is_error=True)
            return

        self._set_test_status("Select a point on the map")
        TestMapSelectionWindow(self.root, country, city, self._handle_test_map_selection)
    
    def _handle_test_map_selection(self, coords: Tuple[float, float]):
        """Handle coordinates from test map selection without blocking UI."""
        self.start_coords = coords
        self.test_street_var.set(f"({coords[0]:.6f}, {coords[1]:.6f})")

        def _worker():
            street_name = None
            try:
                street_name = reverse_geocode(coords[0], coords[1])
            except GeocodingError:
                pass

            self._safe_after(0, self._apply_test_reverse_geocode, street_name)

        threading.Thread(target=_worker, daemon=True).start()
    
    def _apply_map_reverse_geocode(self, start_street: Optional[str], end_street: Optional[str]):
        """Apply reverse-geocoded names if available."""
        if self._closing or not self.root.winfo_exists():
            return
        if start_street:
            self.start_street_var.set(start_street)
        if end_street:
            self.end_street_var.set(end_street)

    def _apply_test_reverse_geocode(self, street_name: Optional[str]):
        """Apply reverse-geocoded test street if available."""
        if self._closing or not self.root.winfo_exists():
            return
        if street_name:
            self.test_street_var.set(street_name)
    
    def _open_review_window(self):
        """Open image review window."""
        ImageReviewWindow(self.root)
    
    def _update_review_button_state(self):
        """Update review button based on available images."""
        if os.path.exists(RAW_IMAGES_DIR):
            has_images = any(
                f.lower().endswith(('.png', '.jpg', '.jpeg'))
                for f in os.listdir(RAW_IMAGES_DIR)
            )
            self.review_button.configure(state="normal" if has_images else "disabled")
        else:
            self.review_button.configure(state="disabled")
    
    def run(self):
        """Start the GUI application."""
        self.root.mainloop()


if __name__ == '__main__':
    app = DataCollectorGUI()
    app.run()