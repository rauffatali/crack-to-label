"""
Initial setup window for dataset path and class labels configuration using CustomTkinter.
"""
from __future__ import annotations

import customtkinter as ctk
import tkinter as tk
from tkinter import filedialog, messagebox
from typing import Callable, List, Optional
import os

from gui.ctk.utils import center_window_on_screen
from core.io.data_loader import get_dataset_info, extract_dataset_labels


class DatasetSetupWindow:
    """
    Initial setup window for dataset configuration.
    """
    
    def __init__(self, root: ctk.CTk, callback: Callable[[str, List[str], List[str]], None]):
        """
        Initialize the setup window.
        
        Args:
            root (ctk.CTk): Parent window
            callback (callable): Callback function to call when setup is complete
        """
        self.root = root
        self.callback = callback
        self.window: Optional[ctk.CTkToplevel] = None
        
        # State variables
        self.dataset_var = tk.StringVar()
        self.labels_var = tk.StringVar()
        self.status_var = tk.StringVar()
        self.progress_var = tk.StringVar(value="0%")
        self.progress_frame = None
        self.progress_bar = None
        self.progress_label = None
        self.labels_from_dataset = False
        self.loaded_dataset_path = None
        self.loaded_image_files = None
        self.dataset_loaded = False
        self.start_btn = None
        self.default_btn = None

        # Default class labels
        self.default_labels = ["alligator", "longitudinal", "transverse", "diagonal", 
                               "block", "reflective", "edge", "pothole"]
        
        self.setup_window()
        self.setup_ui()
        
    def setup_window(self):
        """Setup the dataset setup window properties."""
        self.window = ctk.CTkToplevel(self.root)
        self.window.title("Dataset Setup - Image Annotation App")
        self.window.resizable(True, False)
        center_window_on_screen(self.window, 800, 750)
        
        self.window.transient(self.root)
        self.window.grab_set()
        self.window.lift()
        self.window.focus_force()
        
        self.window.protocol("WM_DELETE_WINDOW", self.cancel)
        
    def setup_ui(self):
        """Setup the user interface components."""
        main_frame = ctk.CTkFrame(self.window, corner_radius=0, fg_color="transparent")
        main_frame.pack(fill="both", expand=True, padx=20, pady=20)
        
        # Title section
        self._create_title_section(main_frame)
        
        # Dataset configuration section
        self._create_dataset_section(main_frame)
        
        # Class labels section
        self._create_labels_section(main_frame)
        
        # Info/Preview section
        self._create_info_section(main_frame)
        
        # Buttons section
        self._create_buttons_section(main_frame)
        
        # Status section
        self._create_status_section(main_frame)
        
    def _create_title_section(self, parent):
        """Create the title section."""
        title_frame = ctk.CTkFrame(parent, fg_color="transparent")
        title_frame.pack(fill="x", pady=(0, 15))
        
        title_label = ctk.CTkLabel(
            title_frame,
            text="🖼️ Image Annotation App Setup",
            font=("Segoe UI Emoji", 24, "bold")
        )
        title_label.pack()
        
        subtitle_label = ctk.CTkLabel(
            title_frame,
            text="Configure your dataset and class labels for annotation",
            font=("Roboto", 12),
            text_color="gray70"
        )
        subtitle_label.pack(pady=(5, 0))
        
    def _create_dataset_section(self, parent):
        """Create the dataset configuration section."""
        dataset_frame = ctk.CTkFrame(parent)
        dataset_frame.pack(fill="x", pady=(0, 10))
        
        # Header
        ctk.CTkLabel(dataset_frame, text="Dataset Configuration", font=("Roboto Medium", 14)).pack(anchor="w", padx=10, pady=(10, 5))
        
        # Dataset structure info
        info_text = """Required Dataset Structure:
📂 dataset_folder/
├── 📂 images/         (Contains .jpg, .png files)
└── 📂 masks/          (Optional: Contains segmentation masks)
└── 📂 labels/         (Optional: YOLO txt files)
└── 📂 annotations/    (Optional: VOC xml or COCO json files)
"""
        
        info_label = ctk.CTkLabel(
            dataset_frame,
            text=info_text,
            font=("Courier", 12),
            justify="left",
            text_color="gray70"
        )
        info_label.pack(anchor="w", padx=10)
        
        ctk.CTkLabel(dataset_frame, text="Dataset Path:", font=("Roboto", 12, "bold")).pack(anchor="w", padx=10, pady=(0, 5))
        
        path_frame = ctk.CTkFrame(dataset_frame, fg_color="transparent")
        path_frame.pack(fill="x", padx=10, pady=(0, 10))
        
        self.dataset_entry = ctk.CTkEntry(path_frame, textvariable=self.dataset_var, placeholder_text="/path/to/dataset")
        self.dataset_entry.pack(side="left", fill="x", expand=True, padx=(0, 10))
        
        browse_btn = ctk.CTkButton(path_frame, text="Browse", width=80, command=self.browse_dataset)
        browse_btn.pack(side="right")
        
    def _create_labels_section(self, parent):
        """Create the class labels configuration section."""
        labels_frame = ctk.CTkFrame(parent)
        labels_frame.pack(fill="x", pady=(0, 10))
        
        ctk.CTkLabel(labels_frame, text="Class Labels Configuration", font=("Roboto Medium", 14)).pack(anchor="w", padx=10, pady=(10, 5))
        
        ctk.CTkLabel(
            labels_frame,
            text="Enter class labels (comma-separated):",
            font=("Roboto", 12)
        ).pack(anchor="w", padx=10, pady=(0, 5))
        
        labels_input_frame = ctk.CTkFrame(labels_frame, fg_color="transparent")
        labels_input_frame.pack(fill="x", padx=10, pady=(0, 10))
        
        self.labels_entry = ctk.CTkEntry(labels_input_frame, textvariable=self.labels_var, placeholder_text="e.g. dog, cat, bird")
        self.labels_entry.pack(side="left", fill="x", expand=True, padx=(0, 10))
        
        self.default_btn = ctk.CTkButton(
            labels_input_frame,
            text="Use Defaults",
            width=100,
            command=self.use_default_labels,
            fg_color="transparent",
            border_width=1,
            state="disabled"
        )
        self.default_btn.pack(side="right")
        
        example_label = ctk.CTkLabel(
            labels_frame,
            text=f"Example: {', '.join(self.default_labels)}",
            font=("Roboto", 11),
            text_color="gray60"
        )
        example_label.pack(anchor="w", padx=10, pady=(0, 10))
        
    def _create_info_section(self, parent):
        """Create the dataset information/preview section."""
        self.info_frame = ctk.CTkFrame(parent)
        self.info_frame.pack(fill="x", pady=(0, 10))
        
        ctk.CTkLabel(self.info_frame, text="Dataset Information", font=("Roboto Medium", 14)).pack(anchor="w", padx=10, pady=(10, 5))
        
        self.info_text = ctk.CTkTextbox(
            self.info_frame,
            height=100,
            font=("Courier", 12),
            activate_scrollbars=True
        )
        self.info_text.pack(fill="x", padx=10, pady=(0, 10))
        
        # Initial message
        self._update_info_display("Select a dataset directory to see information here...")
        
    def _create_buttons_section(self, parent):
        """Create the buttons section."""
        button_frame = ctk.CTkFrame(parent, fg_color="transparent")
        button_frame.pack(fill="x", pady=(10, 0))
        
        self.start_btn = ctk.CTkButton(
            button_frame,
            text="Start",
            command=self.start_annotation,
            font=("Roboto Medium", 14),
            height=40,
            state="disabled"
        )
        self.start_btn.pack(side="right", padx=5)

        load_btn = ctk.CTkButton(
            button_frame,
            text="Load Dataset",
            command=self.load_dataset,
            font=("Roboto Medium", 14),
            height=40
        )
        load_btn.pack(side="right", padx=5)

        rebuild_btn = ctk.CTkButton(
            button_frame,
            text="Rebuild Index",
            command=self.rebuild_index,
            fg_color="transparent",
            border_width=1,
            text_color=("gray10", "gray90"),
            height=40
        )
        rebuild_btn.pack(side="right", padx=5)
        
        cancel_btn = ctk.CTkButton(
            button_frame,
            text="Cancel",
            command=self.cancel,
            fg_color="transparent",
            border_width=1,
            text_color=("gray10", "gray90"),
            height=40
        )
        cancel_btn.pack(side="right", padx=5)
        
    def _create_status_section(self, parent):
        """Create the status message section."""
        self.status_label = ctk.CTkLabel(
            parent,
            textvariable=self.status_var,
            font=("Roboto", 12),
            text_color="gray70"
        )
        self.status_label.pack(pady=(10, 0))

        self.progress_frame = ctk.CTkFrame(parent, fg_color="transparent")
        self.progress_frame.pack(fill="x", pady=(6, 0))

        self.progress_bar = ctk.CTkProgressBar(self.progress_frame)
        self.progress_bar.pack(side="left", fill="x", expand=True, padx=(0, 10))
        self.progress_bar.set(0)

        self.progress_label = ctk.CTkLabel(
            self.progress_frame,
            textvariable=self.progress_var,
            font=("Roboto", 11),
            text_color="gray70"
        )
        self.progress_label.pack(side="right")

        self.progress_frame.pack_forget()
        
        self.status_var.set("Ready to configure dataset...")
    
    def _show_loading_progress(self):
        if self.progress_frame:
            self.progress_frame.pack(fill="x", pady=(6, 0))

    def _hide_loading_progress(self):
        if self.progress_frame:
            self.progress_frame.pack_forget()

    def _update_loading_progress(self, percent: int, message: Optional[str] = None):
        percent = max(0, min(100, int(percent)))
        self.progress_var.set(f"{percent}%")
        if self.progress_bar:
            self.progress_bar.set(percent / 100.0)
        if message:
            self.status_var.set(message)
        if self.window:
            self.window.update_idletasks()
        
    def browse_dataset(self):
        """Open file dialog to browse for dataset folder."""
        folder = filedialog.askdirectory(
            title="Select Dataset Folder",
            mustexist=True
        )
        
        if folder:
            self.dataset_var.set(folder)
            self.loaded_dataset_path = None
            self.loaded_image_files = None
            self.dataset_loaded = False
            if self.start_btn:
                self.start_btn.configure(state="disabled")
            if self.default_btn:
                self.default_btn.configure(state="disabled")
            self.status_var.set("Dataset folder selected. Click 'Load Dataset' to validate and load.")
            
    def use_default_labels(self):
        """Set default class labels."""
        self.labels_var.set(", ".join(self.default_labels))
        self.labels_from_dataset = False  # These are user defaults, not from dataset
        self.status_var.set("Default class labels loaded.")
            
    def _display_dataset_info(self, info: dict):
        """Display comprehensive dataset information in the info section."""
        if info["valid"]:
            # Build statistics section
            stats_lines = [f"Images: {info['num_images']}"]
            
            if info.get('bbox_files', 0) > 0:
                stats_lines.append(f"Bbox files: {info['bbox_files']} ({info['total_boxes']} bboxes)")
            
            if info.get('polygon_files', 0) > 0:
                stats_lines.append(f"Polygon files: {info['polygon_files']} ({info['total_polygons']} polygons)")
            
            if info.get('mask_files', 0) > 0:
                stats_lines.append(f"Mask files: {info['mask_files']}")
            
            stats_str = "\n".join(stats_lines)
            
            # Build annotation formats section (simple list)
            ann_types = info.get('annotation_types', [])
            if ann_types:
                formats_str = "\n".join(ann_types)
            else:
                formats_str = "None detected"

            info_text = f"""✅ Dataset Status: Valid

📊 Statistics:
{stats_str}

📁 Annotation Formats:
{formats_str}

📂 Path: {info['path']}

✅ Ready for annotation!"""
        else:
            info_text = f"""❌ Dataset Status: Invalid

Error: {info.get('error', 'Unknown error')}

Please check the dataset structure and try again."""
            
        self._update_info_display(info_text)
        
    def _update_info_display(self, text: str):
        """Update the info display with new text."""
        self.info_text.configure(state="normal")
        self.info_text.delete("0.0", "end")
        self.info_text.insert("0.0", text)
        self.info_text.configure(state="disabled")
    
    def validate_dataset(self, progress_cb: Optional[Callable[[int, str], None]] = None):
        """Validate the selected dataset structure."""
        dataset_path = self.dataset_var.get().strip()
        
        if not dataset_path:
            self.status_var.set("Please select a dataset directory first.")
            return False
            
        try:
            info = get_dataset_info(dataset_path, progress_cb=progress_cb)
            is_valid, message = info["valid"], info["error"]

            if is_valid:
                self._display_dataset_info(info)
                
                # Auto-detect labels (only if empty)
                detected_labels = extract_dataset_labels(dataset_path)
                current_labels = self.labels_var.get().strip()
                if detected_labels and not current_labels:
                    self.labels_var.set(", ".join(detected_labels))
                    self.labels_from_dataset = True
                    self.status_var.set("✅ Dataset valid. Found labels loaded.")
                elif current_labels:
                    self.labels_from_dataset = False
                else:
                    self.labels_from_dataset = False
                
                return True
            else:
                self._update_info_display(f"❌ Validation Error:\n{message}")
                self.status_var.set("❌ Dataset validation failed.")
                return False
                
        except Exception as e:
            error_msg = f"Error validating dataset: {str(e)}"
            self._update_info_display(f"❌ Error:\n{error_msg}")
            self.status_var.set("❌ Error during validation.")
            return False
        
    def load_dataset(self):
        """Validate inputs and load the dataset."""
        dataset_path = self.dataset_var.get().strip()
        if not dataset_path:
            messagebox.showerror("Error", "Please enter a valid dataset path")
            return
            
        try:
            self._show_loading_progress()
            self._update_loading_progress(0, "Validating dataset...")
            def progress_cb(percent: int, message: str):
                self._update_loading_progress(percent, message)
            
            if not self.validate_dataset(progress_cb=progress_cb):
                self._hide_loading_progress()
                messagebox.showerror("Error", "Dataset validation failed. Please check the dataset structure.")
                return

            # Load image files
            from core.io.data_loader import load_images
            self._update_loading_progress(0, "Loading dataset...")        
            image_files = load_images(dataset_path, progress_cb=progress_cb)
            if not image_files:
                self._hide_loading_progress()
                messagebox.showerror("Error", "No images found in the specified directory")
                return
                
            # Success: store loaded data and enable Start
            self.loaded_dataset_path = dataset_path
            self.loaded_image_files = image_files
            self.dataset_loaded = True
            if self.start_btn:
                self.start_btn.configure(state="normal")
            if self.default_btn:
                self.default_btn.configure(state="normal")

            self._update_loading_progress(100, "✅ Dataset loaded. Review labels, then click Start.")
            self._hide_loading_progress()
            
        except Exception as e:
            self._hide_loading_progress()
            messagebox.showerror("Error", f"Failed to load dataset: {str(e)}")
            self.status_var.set("❌ Failed to load dataset.")
    
    def start_annotation(self):
        """Start annotation with the loaded dataset."""
        if not self.dataset_loaded or not self.loaded_image_files:
            messagebox.showerror("Error", "Please load a dataset first.")
            return

        labels_input = self.labels_var.get().strip()
        if not labels_input:
            messagebox.showerror("Error", "Please enter at least one class label")
            return

        class_labels = [label.strip() for label in labels_input.split(",") if label.strip()]
        if not class_labels:
            messagebox.showerror("Error", "Please enter valid class labels")
            return

        self.callback(
            self.loaded_dataset_path,
            class_labels,
            self.loaded_image_files,
            self.labels_from_dataset
        )
        self.window.destroy()

    def rebuild_index(self):
        """Delete the dataset index cache to force a rescan on next load."""
        dataset_path = self.dataset_var.get().strip()
        if not dataset_path:
            messagebox.showerror("Error", "Please select a dataset path first.")
            return
        cache_path = os.path.join(dataset_path, ".crack_to_label_index.json")
        if not os.path.exists(cache_path):
            self.status_var.set("No index cache found to rebuild.")
            return
        if not messagebox.askyesno("Confirm", "Delete the index cache and rebuild on next load?"):
            return
        try:
            os.remove(cache_path)
            self.status_var.set("Index cache deleted. It will rebuild on next load.")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to delete index cache: {str(e)}")
            self.status_var.set("❌ Failed to delete index cache.")

    def cancel(self):
        """Cancel setup and close window."""
        if messagebox.askyesno("Confirm", "Are you sure you want to cancel the setup?"):
            self.window.destroy()
            
    def show(self):
        """Show the setup window."""
        if self.window:
            self.window.deiconify()
            self.window.lift()
            self.window.focus_force()

