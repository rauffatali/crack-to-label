"""
Main annotation window with image canvas, box tools, and annotation controls using CustomTkinter.
"""

from __future__ import annotations

import copy
import json
import os
import threading
import tkinter as tk
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from tkinter import messagebox, simpledialog
from typing import Dict, List, Optional, Sequence, Tuple

import customtkinter as ctk
import numpy as np
from PIL import Image, ImageTk

from core.controllers import AnnotationController, MaskOverlayController
from core.editors import BoxEditor, PolygonEditor
from core.io.data_loader import (
    find_source_annotation_files,
    find_image_mask_path,
    find_output_annotation_files,
    load_coco_annotations,
    load_image_and_mask_cached,
    load_image_payload,
    load_voc_annotations,
    load_yolo_annotations,
)
from core.io.export import (
    sync_dataset_exports,
)
from core.io.image import get_exif_metadata
from core.io.utils import polygons_to_binary_mask
from core.models.config import find_model_descriptor, format_ai_info, get_size_display
from core.models.hypes import default_model_params
from core.models.prompt import (
    is_promptable_model_selected,
    prompt_model_kind,
)
from core.models.registry import create_model_runner
from core.models.sam import SAMPrompt, is_sam_model_selected
from core.models.utils import (
    ai_score_threshold,
    filter_prediction_by_label,
    filter_prediction_by_polygon_area,
    has_box_meeting_min_area,
    min_area_px2,
)
from core.services.box import (
    box_matches_any,
    filter_boxes_by_min_area,
)
from core.services.canvas_bounds import scale_boxes_to_display
from core.services.geometry import (
    display_box_to_image,
    display_boxes_to_image,
    event_to_image_coords,
    image_bbox,
    image_to_display_coords,
)
from core.services.mask import (
    build_label_color_map,
    load_and_binarize_mask,
    mask_to_boxes,
    normalize_mask_values,
    polygons_from_instance_mask,
    polygons_from_mask,
    polygons_to_overlay_mask_image,
    prepare_mask_overlay,
)
from core.services.polygon import (
    filter_polygons_by_area,
    normalize_polygons,
    polygon_area,
)
from core.session.annotator import AnnotationSession
from core.state import AppState, UIState, ViewportState
from core.state.annotation_provenance import AnnotationProvenance, provenance_list, safe_model_id
from core.tools.tool_manager import ToolManager
from core.ui.canvas_adapter import CanvasAdapter
from core.view.renderer import ViewportRenderer
from gui.ctk.ai_model_window import AIModelConfigWindow
from gui.ctk.collector_window import launch_collector
from gui.ctk.manual_annotation import AnnotationResult, ManualAnnotationTool
from gui.ctk.settings_window import SettingsWindow
from gui.ctk.setup_window import DatasetSetupWindow
from gui.ctk.utils import (
    IconUtils,
    LabelSelectionDialog,
    center_canvas_on_zoom,
    center_window_on_screen,
    float_var,
    int_var,
    is_widget_in_hierarchy,
    position_window_near_button,
)
from core.ui.platform import IS_MACOS, UI_FONT_FAMILY, shortcut_event
from models.base import dispose_model_runner


SHORTCUT_LABEL_PREFIX = "Cmd" if IS_MACOS else "Ctrl"


class SegmentationAnnotator:
    """
    Main annotation interface for the Image Annotation App (CustomTkinter version).
    """

    SHORTCUT_BINDINGS = [
        (
            "General",
            [
                (f"{SHORTCUT_LABEL_PREFIX}+Z", "Undo last edit (box or polygon)"),
                (f"{SHORTCUT_LABEL_PREFIX}+Y", "Redo last edit (box or polygon)"),
                ("Delete / Backspace", "Delete selection"),
                (f"{SHORTCUT_LABEL_PREFIX}+A", "Select all annotations (active tool)"),
                (f"{SHORTCUT_LABEL_PREFIX}+M", "Toggle mask overlay"),
                (f"{SHORTCUT_LABEL_PREFIX}+MouseWheel", "Zoom in/out"),
                (f"{SHORTCUT_LABEL_PREFIX}+(+/-)", f"Zoom in/out (also {SHORTCUT_LABEL_PREFIX}+=, numpad +/-)"),
                ("MouseWheel", "Scroll vertically"),
                ("Shift+MouseWheel", "Scroll horizontally"),
            ],
        ),
        (
            "Box",
            [
                ("Left Click", "Select box"),
                ("Drag", "Move selected box"),
                ("Drag handle", "Resize selected box"),
                (f"{SHORTCUT_LABEL_PREFIX}+Click", "Toggle box selection"),
                ("Double Click", "Edit box label"),
                ("Manual mode: Click-drag", "Draw new box"),
                (f"Manual mode: {SHORTCUT_LABEL_PREFIX}+Click", "Select/edit box"),
            ],
        ),
        (
            "Mask (Polygon)",
            [
                ("Left Click", "Select polygon (edit) / add vertex (manual)"),
                (f"{SHORTCUT_LABEL_PREFIX}+Click", "Toggle polygon selection"),
                ("Drag", "Move polygon or vertex"),
                ("Double Click", "Insert/move vertex (edit) / close polygon (manual)"),
                ("Right Click", "Close polygon (manual)"),
                ("Shift+Click (2nd vertex)", "Split selected polygon into two"),
                ("M", "Confirm merge (when prompted)"),
            ],
        ),
        (
            "Points (SAM)",
            [
                ("Manual mode: Left Click", "Add positive point"),
                ("Manual mode: Right Click", "Add negative point"),
                ("Manual mode: Backspace", "Delete last point"),
            ],
        ),
    ]
    SESSION_STATE_FILENAME = ".crack_to_label_session.json"

    def __init__(self, root: ctk.CTk):
        """
        Initialize the annotation interface.

        Args:
            root (ctk.CTk): Main window root
        """
        self.root = root
        self.setup_window()

        self.app_state = AppState()
        self.controller = AnnotationController(self.app_state)
        self.session = AnnotationSession(self.app_state, self.controller)

        self.dataset_path = ""
        self.class_labels = []
        self.labels_from_dataset = False
        self.current_image_idx = 0
        self.image_files = []
        self.mask_polygon_instance_ids = []
        self._suppress_polygon_modified = False

        self.split_components_var = ctk.BooleanVar(value=False)
        self.cc_connectivity_var = ctk.StringVar(value="8")
        self.min_cc_area_var = ctk.StringVar(value="10")
        self.gap_closing_var = ctk.StringVar(value="0")
        self.polygon_detail_var = ctk.StringVar(value="0.0007")
        self.polygon_min_area_var = ctk.StringVar(value="0")
        self.clear_boxes_var = ctk.BooleanVar(value=False)
        self.clear_masks_var = ctk.BooleanVar(value=False)
        self.filter_boxes_var = ctk.BooleanVar(value=False)
        self.filter_masks_var = ctk.BooleanVar(value=False)

        self.ai_config = {
            "category": "",
            "model": "",
            "provider": "",
            "weights": "pretrained",
            "custom_weights_path": "",
            "size": "",
            "min_area": 100,
            "model_params": {},
        }
        self._ai_runner = None
        self._ai_runner_cache_key = None
        self._ai_runner_ready = False
        self._ai_runner_config = None
        self._ai_inference_in_progress = False

        # Image display state
        self.original_image = None
        self.current_image = None
        self.displayed_image = None
        self.canvas_image = None
        self.original_orientation = 1
        self.scale_factor = 1.0
        self.display_width = 0
        self.display_height = 0

        # Mask overlay state
        self.current_mask = None
        self.displayed_mask = None
        self.canvas_mask = None
        self.canvas_image_bbox = None
        self.mask_overlay_visible = False
        self._overlay_dirty = True  # True = mask/manual overlays need rebuilding
        self.mask_overlay_controller: Optional[MaskOverlayController] = None
        self.mask_available = False

        # Prediction score overlay state
        self.prediction_scores_visible = False
        self._box_scores_by_image: Dict[str, List[Optional[float]]] = {}

        # UI State
        self.left_panel_visible = True
        self.right_panel_visible = True

        # Message states
        self.welcome_text_id = None
        self.completion_text_id = None

        # Menu popup states
        self.view_popup = None
        self.theme_popup = None
        self._close_menus_binding_id = None
        self.shortcuts_window = None
        self._settings_window = None
        self._ai_model_window = None

        # Key bindings info
        self.shortcut_bindings = list(self.SHORTCUT_BINDINGS)

        # Box editor
        self.box_editor: Optional[BoxEditor] = None
        self.mask_polygon_editor: Optional[PolygonEditor] = None
        self.tool_manager: Optional[ToolManager] = None
        self.mask_polygons: List[List[Tuple[int, int]]] = []
        self.mask_polygon_labels: List[str] = []
        self.box_sources: List[str] = []
        self.polygon_sources: List[str] = []
        self.mask_generated_boxes: List[List[int]] = []
        self.mask_generated_labels: List[str] = []
        self.mask_generated_image_boxes: List[List[int]] = []
        self._mask_annotation_tag = "mask_annotation"
        self._mask_polygon_tag = "mask_polygon"
        self._active_selection_kind: Optional[str] = None
        self.list_tab_var: Optional[tk.StringVar] = None

        self._allow_mask_export = False
        self._base_export_formats = [
            "YOLO",
            "COCO",
            "Pascal VOC",
            "Image Mask",
        ]
        self._mask_sub_formats = [
            "Binary",
            "Multi-class",
            "Instance",
            "Instance RGB",
        ]
        self._selected_mask_format = "Binary"
        self._mask_export_label = "Image Mask"

        self.export_yolo_var = None
        self.export_coco_var = None
        self.export_voc_var = None
        self.export_mask_var = None
        self.keep_export_selection_var = None
        self.sync_export_button = None

        self.canvas_adapter: Optional[CanvasAdapter] = None
        self.viewport: Optional[ViewportState] = None
        self.viewport_renderer: Optional[ViewportRenderer] = None
        self._render_scheduled = False
        self._render_after_id = None
        self._zoom_preview_photo = None
        self._zoom_finalize_ms = 80
        self._recenter_after_zoom = False
        self._pending_zoom_anchor_state: Optional[
            Tuple[float, float, float, float, float, float]
        ] = None
        self._pending_annotation_reload = False
        self._export_in_progress = False

        self._image_cache = {}
        self._image_cache_order = []
        self._image_cache_max = 3
        self._image_cache_generation = 0
        self._prefetch_in_progress = set()
        self._disk_hydrated_images: set[str] = set()

        # Debounce flags
        self._box_list_update_scheduled: bool = False
        self._box_list_after_id = None
        self._box_list_refresh_ui_pending: bool = True
        self._poly_list_update_scheduled: bool = False
        self._poly_list_after_id = None
        self._poly_list_refresh_ui_pending: bool = True
        self._ui_refresh_scheduled: bool = False
        self._ui_refresh_after_id = None
        self._tool_btn_update_scheduled: bool = False
        self._tool_btn_after_id = None
        self._canvas_render_after_id = None
        # Per-image caches
        self._ann_files_cache: Dict[str, dict] = {}
        self._mask_file_cache: Dict[str, Optional[str]] = {}
        # Row-widget caches for in-place list updates
        self._box_list_rows: List[Dict] = []
        self._poly_list_rows: List[Dict] = []

        self._nav_state = {
            "can_prev": None,
            "can_next": None,
            "image_label_text": None,
        }

        self.ui_font = UI_FONT_FAMILY

        self.setup_initial_ui()
        self.root.protocol("WM_DELETE_WINDOW", self._on_app_close)

    @property
    def dataset_path(self) -> str:
        return str(self.app_state.dataset_path) if self.app_state.dataset_path else ""

    @dataset_path.setter
    def dataset_path(self, value: str):
        self.app_state.dataset_path = Path(value) if value else Path()

    @property
    def class_labels(self) -> list[str]:
        return self.app_state.class_labels

    @class_labels.setter
    def class_labels(self, labels: list[str]):
        self.app_state.class_labels = list(labels) if labels is not None else []

    @property
    def image_files(self) -> list[str]:
        return self.app_state.images

    @image_files.setter
    def image_files(self, images: list[str]):
        self.app_state.images = list(images) if images is not None else []

    @property
    def current_image_idx(self) -> int:
        return self.app_state.current_index

    @current_image_idx.setter
    def current_image_idx(self, idx: int):
        try:
            self.app_state.current_index = int(idx)
        except (TypeError, ValueError):
            self.app_state.current_index = 0

    def _session_state_path(self) -> str:
        if not self.dataset_path:
            return ""
        return os.path.join(self.dataset_path, self.SESSION_STATE_FILENAME)

    def _save_session_state(self) -> None:
        if not self.dataset_path or not self.image_files:
            return

        state_path = self._session_state_path()
        if not state_path:
            return

        idx = int(self.current_image_idx)
        if idx < 0:
            idx = 0
        current_image = ""
        if idx < len(self.image_files):
            current_image = self.image_files[idx]

        payload = {
            "version": 1,
            "current_index": idx,
            "current_image": current_image,
            "image_count": len(self.image_files),
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }

        try:
            with open(state_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=True, indent=2)
        except Exception:
            pass

    def _has_app_output(self, dataset_path: str) -> bool:
        if not dataset_path:
            return False
        if os.path.isdir(os.path.join(dataset_path, "output")):
            return True
        for split in ("train", "test", "valid"):
            if os.path.isdir(os.path.join(dataset_path, split, "output")):
                return True
        return False

    def _output_annotation_files(self, image_fname: str) -> Dict[str, Tuple[str, str]]:
        return find_output_annotation_files(image_fname, self.dataset_path)

    def _image_has_disk_annotations(self, image_fname: str) -> bool:
        ann_files = self._output_annotation_files(image_fname)
        return any(
            key in ann_files
            for key in (
                "YOLO_BBOX",
                "YOLO_SEG",
                "VOC",
                "VOC_SEG",
                "COCO",
                "COCO_SEG",
                "IMAGE_MASK",
            )
        )

    def _find_first_unannotated_index(self) -> int:
        if not self.image_files:
            return 0
        for idx, fname in enumerate(self.image_files):
            if not self._image_has_disk_annotations(fname):
                return idx
        return max(0, len(self.image_files) - 1)

    def _restore_session_index(self) -> int:
        if not self.image_files:
            return 0

        state_path = self._session_state_path()
        if state_path and os.path.exists(state_path):
            try:
                with open(state_path, "r", encoding="utf-8") as f:
                    payload = json.load(f)

                current_image = str(payload.get("current_image", "")).strip()
                if current_image and current_image in self.image_files:
                    return self.image_files.index(current_image)

                current_index = payload.get("current_index")
                if isinstance(current_index, int):
                    if current_index >= len(self.image_files):
                        if self._has_app_output(self.dataset_path):
                            return self._find_first_unannotated_index()
                        return max(0, len(self.image_files) - 1)
                    return max(0, current_index)
            except Exception:
                pass

        if self._has_app_output(self.dataset_path):
            return self._find_first_unannotated_index()
        return 0

    def _on_app_close(self):
        self._save_session_state()
        self._reset_ai_runner_cache()
        # Cancel only callbacks owned by this window. CustomTkinter keeps its
        # own timers and expects to dispose of them during widget destruction.
        for attr in (
            "_render_after_id",
            "_box_list_after_id",
            "_poly_list_after_id",
            "_ui_refresh_after_id",
            "_tool_btn_after_id",
            "_canvas_render_after_id",
        ):
            callback_id = getattr(self, attr, None)
            if callback_id:
                try:
                    self.root.after_cancel(callback_id)
                except Exception:
                    pass
                setattr(self, attr, None)
        self.root.destroy()

    def __del__(self):
        """Cleanup when object is destroyed."""
        try:
            if self._close_menus_binding_id:
                self.root.unbind("<Button-1>", self._close_menus_binding_id)
        except:
            pass

    def setup_window(self):
        """Setup the main window properties."""
        screen_width = self.root.winfo_screenwidth()
        screen_height = self.root.winfo_screenheight()

        window_width = int(screen_width * 0.91)
        window_height = int(screen_height * 0.91)

        self.root.geometry(f"{window_width}x{window_height}")
        center_window_on_screen(self.root, window_width, window_height)
        self.root.title("Image Annotation App")

        # Set grid layout
        self.root.grid_rowconfigure(1, weight=1)
        self.root.grid_columnconfigure(0, minsize=320)
        self.root.grid_columnconfigure(1, weight=1)  # Canvas column

    def setup_initial_ui(self):
        """Setup the initial UI before dataset is loaded."""
        # 1. Header / Toolbar
        self._create_header()

        # 2. Left Panel (Controls)
        self._create_left_panel()

        # 3. Canvas Area (Center)
        self._create_canvas_area()

        # 4. Right Panel (Info/List)
        self._create_right_panel()

        # 5. Status Bar
        self._create_status_bar()

        self._show_welcome_message()

    def _create_header(self):
        """Create the top header bar."""
        header_frame = ctk.CTkFrame(
            self.root, height=50, corner_radius=0, fg_color=("gray90", "gray15")
        )
        header_frame.grid(row=0, column=0, columnspan=3, sticky="ew")

        # Left side: Open, View, Theme
        left_box = ctk.CTkFrame(header_frame, fg_color="transparent")
        left_box.pack(side="left", padx=10)

        # Open button
        ctk.CTkButton(
            left_box, text="Open", command=self.show_setup_dialog, height=30, width=60
        ).pack(side="left", padx=(0, 5))
        # AI Model button
        ctk.CTkButton(
            left_box,
            text="AI Model",
            command=self.open_ai_model_config,
            height=30,
            width=80,
        ).pack(side="left", padx=5)
        # Get More Data button
        self.btn_get_more_data = ctk.CTkButton(
            left_box,
            text="Get More Data",
            command=self._open_data_collector,
            height=30,
            width=110,
            state="disabled",
        )
        self.btn_get_more_data.pack(side="left", padx=5)

        # View Menu Button
        self.view_menu_btn = ctk.CTkButton(
            left_box,
            text="View ▼",
            command=self.toggle_view_menu,
            width=80,
            height=30,
            fg_color=("gray80", "gray25"),
            hover_color=("gray70", "gray30"),
        )
        self.view_menu_btn.pack(side="left", padx=5)

        # Theme Menu Button
        self.theme_menu_btn = ctk.CTkButton(
            left_box,
            text="Theme ▼",
            command=self.toggle_theme_menu,
            width=80,
            height=30,
            fg_color=("gray80", "gray25"),
            hover_color=("gray70", "gray30"),
        )
        self.theme_menu_btn.pack(side="left", padx=5)

        # Right side: Shortcuts button
        right_box = ctk.CTkFrame(header_frame, fg_color="transparent")
        right_box.pack(side="right", padx=10)

        self.shortcuts_btn = ctk.CTkButton(
            right_box,
            text="Shortcuts",
            command=self.toggle_shortcuts_window,
            width=90,
            height=30,
            fg_color=("gray80", "gray25"),
            hover_color=("gray70", "gray30"),
        )
        self.shortcuts_btn.pack(side="right", padx=5)

        self._create_view_menu()
        self._create_theme_menu()

    def _create_left_panel(self):
        """Create the left control panel."""
        self.left_frame = ctk.CTkFrame(self.root, corner_radius=0)
        self.left_frame.grid(row=1, column=0, sticky="nsew")
        self.left_frame.grid_propagate(False)

        content_frame = ctk.CTkScrollableFrame(
            self.left_frame, width=290, fg_color="transparent"
        )
        content_frame.pack(fill="both", expand=True, padx=5, pady=5)

        # Section: Tools
        self._create_section_label(content_frame, "TOOLS")

        self.btn_gen_mask = ctk.CTkButton(
            content_frame,
            text="Generate from Mask",
            state="disabled",
            command=self.generate_boxes,
        )
        self.btn_gen_mask.pack(fill="x", pady=5)

        self.btn_gen_model = ctk.CTkButton(
            content_frame,
            text="Auto-Detect (AI)",
            state="disabled",
            command=self._on_auto_detect_clicked,
        )
        self.btn_gen_model.pack(fill="x", pady=5)

        self.btn_manual = ctk.CTkButton(
            content_frame,
            text="Manual Draw",
            state="disabled",
            command=self.manual_draw_boxes,
        )
        self.btn_manual.pack(fill="x", pady=5)

        self.btn_settings = ctk.CTkButton(
            content_frame, text="Settings", command=self.open_settings, state="disabled"
        )
        self.btn_settings.pack(fill="x", pady=5)

        # Section: Image Info
        self._create_section_label(content_frame, "IMAGE INFO")
        self.image_info_text = ctk.CTkTextbox(
            content_frame, height=175, font=("Courier", 11)
        )
        self.image_info_text.pack(fill="x", pady=5)

        # Section: AI Model Info
        self._create_section_label(content_frame, "AI MODEL INFO")
        self.ai_info_text = ctk.CTkTextbox(
            content_frame, height=90, font=("Courier", 11)
        )
        self.ai_info_text.pack(fill="x", pady=5)
        self._update_ai_info_display()

        # Section: Actions
        self._create_section_label(content_frame, "ACTIONS")
        btn_row = ctk.CTkFrame(content_frame, fg_color="transparent")
        btn_row.pack(fill="x", pady=5)

        self.btn_load_boxes = ctk.CTkButton(
            btn_row,
            text="Load Boxes",
            command=self.load_existing_boxes_from_file,
            state="disabled",
        )
        self.btn_load_boxes.pack(side="left", fill="x", expand=True, padx=(0, 5))

        self.btn_load_masks = ctk.CTkButton(
            btn_row,
            text="Load Masks",
            command=self.load_mask_polygons,
            state="disabled",
        )
        self.btn_load_masks.pack(side="left", fill="x", expand=True)

        clear_frame = ctk.CTkFrame(content_frame, fg_color="transparent")
        clear_frame.pack(fill="x", pady=5)

        self.btn_clear = ctk.CTkButton(
            clear_frame,
            text="Clear",
            state="disabled",
            command=self.clear_annotations,
            fg_color="#e74c3c",
            hover_color="#c0392b",
        )
        self.btn_clear.pack(side="left", fill="x", expand=True)

        clear_option_frame = ctk.CTkFrame(clear_frame, fg_color="transparent")
        clear_option_frame.pack(side="left", padx=2, pady=2)
        self.clear_boxes_checkbox = ctk.CTkCheckBox(
            clear_option_frame,
            text="Boxes",
            width=0,
            variable=self.clear_boxes_var,
            state="disabled",
        )
        self.clear_boxes_checkbox.pack(side="left", padx=5)
        self.clear_masks_checkbox = ctk.CTkCheckBox(
            clear_option_frame,
            text="Masks",
            width=0,
            variable=self.clear_masks_var,
            state="disabled",
        )
        self.clear_masks_checkbox.pack(side="left")

        filter_frame = ctk.CTkFrame(content_frame, fg_color="transparent")
        filter_frame.pack(fill="x", pady=5)

        self.btn_filter = ctk.CTkButton(
            filter_frame,
            text="Filter Small",
            state="disabled",
            command=self.filter_small_annotation,
            fg_color="transparent",
            border_width=1,
            text_color=("gray10", "gray90"),
        )
        self.btn_filter.pack(side="left", fill="x", expand=True)

        filter_option_frame = ctk.CTkFrame(filter_frame, fg_color="transparent")
        filter_option_frame.pack(side="left", padx=2, pady=2)
        self.filter_boxes_checkbox = ctk.CTkCheckBox(
            filter_option_frame,
            text="Boxes",
            width=0,
            variable=self.filter_boxes_var,
            state="disabled",
        )
        self.filter_boxes_checkbox.pack(side="left", padx=5)
        self.filter_masks_checkbox = ctk.CTkCheckBox(
            filter_option_frame,
            text="Masks",
            width=0,
            variable=self.filter_masks_var,
            state="disabled",
        )
        self.filter_masks_checkbox.pack(side="left")

    def _create_canvas_area(self):
        """Create the central canvas area."""
        self.center_frame = ctk.CTkFrame(
            self.root, corner_radius=0, fg_color="transparent"
        )
        self.center_frame.grid(row=1, column=1, sticky="nsew", padx=0, pady=0)
        self.center_frame.grid_rowconfigure(0, weight=1)
        self.center_frame.grid_columnconfigure(0, weight=1)

        # Canvas wrapper for scrolling
        canvas_container = ctk.CTkFrame(self.center_frame, fg_color="transparent")
        canvas_container.grid(row=0, column=0, sticky="nsew")
        canvas_container.grid_rowconfigure(0, weight=1)
        canvas_container.grid_columnconfigure(0, weight=1)

        # Actual Canvas
        self.canvas = tk.Canvas(canvas_container, bg="#1e1e1e", highlightthickness=0)
        self.canvas.grid(row=0, column=0, sticky="nsew")

        self.canvas_adapter = CanvasAdapter(self.canvas)

        # Scrollbars (Modern style, overlay if possible but grid is safer)
        v_scrollbar = ctk.CTkScrollbar(
            canvas_container, orientation="vertical", command=self.canvas.yview
        )
        v_scrollbar.grid(row=0, column=1, sticky="ns")
        h_scrollbar = ctk.CTkScrollbar(
            canvas_container, orientation="horizontal", command=self.canvas.xview
        )
        h_scrollbar.grid(row=1, column=0, sticky="ew")

        self.canvas.configure(
            yscrollcommand=v_scrollbar.set, xscrollcommand=h_scrollbar.set
        )

        # Bind events
        self.canvas.bind("<Configure>", self._on_canvas_resize)
        self.canvas.bind(shortcut_event("m"), lambda e: self.toggle_mask_overlay())
        self.canvas.bind("<Delete>", self._on_delete_key)
        self.canvas.bind(shortcut_event("MouseWheel"), self._on_mousewheel_zoom)
        self.canvas.bind(shortcut_event("plus"), lambda e: self._handle_zoom_shortcut(True))
        self.canvas.bind(
            shortcut_event("equal"), lambda e: self._handle_zoom_shortcut(True)
        )  # covers modifier+=
        self.canvas.bind(
            shortcut_event("KP_Add"), lambda e: self._handle_zoom_shortcut(True)
        )  # numpad +
        self.canvas.bind(shortcut_event("minus"), lambda e: self._handle_zoom_shortcut(False))
        self.canvas.bind(
            shortcut_event("KP_Subtract"), lambda e: self._handle_zoom_shortcut(False)
        )  # numpad -
        self.canvas.bind("<MouseWheel>", self._on_mousewheel_scroll)
        self.canvas.bind("<Shift-MouseWheel>", self._on_mousewheel_horizontal)
        self.canvas.bind(shortcut_event("a"), self._on_select_all)
        self.canvas.focus_set()

        # Floating HUD (Head-Up Display) for Navigation & Zoom
        self.hud_frame = ctk.CTkFrame(
            self.center_frame,
            height=50,
            width=400,
            corner_radius=0,
            fg_color=("white", "gray10"),
        )
        self.hud_frame.place(relx=0.5, rely=0.92, anchor="center")

        # HUD Controls
        # Previous
        self._prev_icon = IconUtils.create_icon("arrow_left")
        self.prev_btn = ctk.CTkButton(
            self.hud_frame,
            text="",
            image=self._prev_icon,
            width=40,
            height=40,
            corner_radius=20,
            fg_color="transparent",
            hover_color=("gray90", "gray20"),
            command=self.previous_image,
            state="disabled",
        )
        self.prev_btn.pack(side="left", padx=10, pady=5)

        # Image Counter
        self.image_label = ctk.CTkLabel(
            self.hud_frame, text="0 / 0", font=("Roboto Medium", 14), width=80
        )
        self.image_label.pack(side="left", padx=5)

        # Next
        self._next_icon = IconUtils.create_icon("arrow_right")
        self.next_btn = ctk.CTkButton(
            self.hud_frame,
            text="",
            image=self._next_icon,
            width=40,
            height=40,
            corner_radius=20,
            fg_color="transparent",
            hover_color=("gray90", "gray20"),
            command=self.next_image,
            state="disabled",
        )
        self.next_btn.pack(side="left", padx=10)

        # Divider
        ctk.CTkFrame(self.hud_frame, width=1, height=20, fg_color="gray50").pack(
            side="left", padx=5
        )

        # Zoom Controls
        ctk.CTkButton(
            self.hud_frame,
            text="",
            image=IconUtils.create_icon("zoom_out", size=(18, 18)),
            width=35,
            height=35,
            fg_color="transparent",
            hover_color=("gray90", "gray20"),
            command=self.zoom_out,
        ).pack(side="left", padx=2)
        ctk.CTkButton(
            self.hud_frame,
            text="Fit",
            width=40,
            height=30,
            fg_color="transparent",
            hover_color=("gray90", "gray20"),
            command=self.fit_to_window,
        ).pack(side="left", padx=2)
        ctk.CTkButton(
            self.hud_frame,
            text="",
            image=IconUtils.create_icon("zoom_in", size=(18, 18)),
            width=35,
            height=35,
            fg_color="transparent",
            hover_color=("gray90", "gray20"),
            command=self.zoom_in,
        ).pack(side="left", padx=2)

        # Box/Polygon/Manual Editors
        self.box_editor = BoxEditor(self.canvas)
        self.box_editor.set_show_scores(self.prediction_scores_visible)
        self.box_editor.on_box_selected = self._on_box_selected
        self.box_editor.on_box_modified = self._on_box_modified
        self.manual_tool = ManualAnnotationTool(self)
        self.manual_tool.set_state_callback(self._on_manual_state_change)
        self.manual_tool.set_prompt_points_enabled(
            is_sam_model_selected(self.ai_config)
        )
        self.box_editor.set_block_click_tags(
            {
                self._mask_polygon_tag,
                self._mask_annotation_tag,
                self.manual_tool.polygon_tag,
                self.manual_tool.annotation_tag,
            }
        )
        self.mask_polygon_editor = PolygonEditor(
            canvas=self.canvas,
            to_display_coords=self._mask_polygon_to_display_coords,
            event_to_image=self._image_coords_from_event,
            annotation_tag=self._mask_annotation_tag,
            polygon_tag=self._mask_polygon_tag,
        )
        self.mask_polygon_editor.set_clamp_fn(self._clamp_mask_polygon_point)
        self.mask_polygon_editor.on_polygon_selected = self._on_polygon_selected
        self.mask_polygon_editor.on_polygon_modified = self._on_polygon_modified

        self.tool_manager = ToolManager()
        self.tool_manager.register("boxes", self.box_editor, supports_bounds=True)
        self.tool_manager.register(
            "polygons", self.mask_polygon_editor, supports_clamp=True
        )

    def _create_right_panel(self):
        """Create the right panel."""
        self.right_frame = ctk.CTkFrame(self.root, width=250, corner_radius=0)
        self.right_frame.grid(row=1, column=2, sticky="nsew")

        # Top: Box Properties
        props_frame = ctk.CTkFrame(self.right_frame, fg_color="transparent")
        props_frame.pack(fill="x", padx=10, pady=10)

        self._create_section_label(props_frame, "SELECTION")

        self.label_var = tk.StringVar()
        self.label_combo = ctk.CTkComboBox(
            props_frame,
            variable=self.label_var,
            state="disabled",
            command=self._on_label_changed,
        )
        self.label_combo.set("")
        self.label_combo.pack(fill="x", pady=5)

        btn_row = ctk.CTkFrame(props_frame, fg_color="transparent")
        btn_row.pack(fill="x", pady=5)

        self.edit_btn = ctk.CTkButton(
            btn_row,
            text="Edit",
            command=self.open_label_manager,
            state="disabled",
            width=75,
        )
        self.edit_btn.pack(side="left", expand=True, fill="x", padx=(0, 5))

        self.predict_btn = ctk.CTkButton(
            btn_row,
            text="Predict",
            command=self._on_predict_clicked,
            state="disabled",
            width=75,
        )
        self.predict_btn.pack(side="left", expand=True, fill="x", padx=5)

        self.delete_box_btn = ctk.CTkButton(
            btn_row,
            text="Delete Selection",
            fg_color="#e74c3c",
            hover_color="#c0392b",
            command=self.delete_selected_annotations,
            state="disabled",
        )
        self.delete_box_btn.pack(side="left", expand=True, fill="x", padx=(5, 0))

        ctk.CTkFrame(self.right_frame, height=1, fg_color="gray50").pack(
            fill="x", padx=10, pady=5
        )

        # Middle: Annotation Lists with toggle
        self.list_tab_var = tk.StringVar(value="Boxes")
        tab_row = ctk.CTkFrame(self.right_frame, fg_color="transparent")
        tab_row.pack(fill="x", padx=10, pady=(5, 2))
        self.list_tab = ctk.CTkSegmentedButton(
            tab_row,
            values=["Boxes", "Polygons"],
            variable=self.list_tab_var,
            command=self._on_list_tab_change,
        )
        self.list_tab.pack(fill="x")

        # Box list container
        self.box_list_container = ctk.CTkFrame(self.right_frame, fg_color="transparent")
        self.box_list_container.pack(fill="both", expand=True, padx=10, pady=5)
        self._create_section_label(self.box_list_container, "BOX LIST", padx=0)
        header = ctk.CTkFrame(
            self.box_list_container, height=24, fg_color="transparent"
        )
        header.pack(fill="x")
        header.grid_columnconfigure(0, minsize=10)
        header.grid_columnconfigure(1, weight=1)
        header.grid_columnconfigure(2, minsize=10)
        ctk.CTkLabel(header, text="#", font=("Roboto", 12, "bold")).grid(
            row=0, column=0
        )
        ctk.CTkLabel(header, text="Label", font=("Roboto", 12, "bold")).grid(
            row=0, column=1
        )
        ctk.CTkLabel(header, text="Area", width=180, font=("Roboto", 12, "bold")).grid(
            row=0, column=2
        )
        self.box_list_frame = ctk.CTkScrollableFrame(self.box_list_container)
        self.box_list_frame.pack(fill="both", expand=True, pady=5)

        # Polygon list container (hidden initially)
        self.polygon_list_container = ctk.CTkFrame(
            self.right_frame, fg_color="transparent"
        )
        self._create_section_label(self.polygon_list_container, "POLYGON LIST", padx=0)
        poly_header = ctk.CTkFrame(
            self.polygon_list_container, height=24, fg_color="transparent"
        )
        poly_header.pack(fill="x")
        poly_header.grid_columnconfigure(0, minsize=10)
        poly_header.grid_columnconfigure(1, weight=1)
        poly_header.grid_columnconfigure(2, minsize=10)
        ctk.CTkLabel(poly_header, text="#", font=("Roboto", 12, "bold")).grid(
            row=0, column=0
        )
        ctk.CTkLabel(poly_header, text="Label", font=("Roboto", 12, "bold")).grid(
            row=0, column=1
        )
        ctk.CTkLabel(
            poly_header, text="Area", width=180, font=("Roboto", 12, "bold")
        ).grid(row=0, column=2)
        self.polygon_list_frame = ctk.CTkScrollableFrame(self.polygon_list_container)
        self.polygon_list_frame.pack(fill="both", expand=True, pady=5)
        # Start with polygons hidden
        self.polygon_list_container.pack_forget()

        # Bottom: Save settings
        save_frame = ctk.CTkFrame(self.right_frame, fg_color="transparent")
        self.export_frame = save_frame
        save_frame.pack(fill="x", padx=10, pady=10)

        self.export_yolo_var = ctk.BooleanVar(value=False)
        self.export_coco_var = ctk.BooleanVar(value=False)
        self.export_voc_var = ctk.BooleanVar(value=False)
        self.export_mask_var = ctk.BooleanVar(value=False)
        self.keep_export_selection_var = ctk.BooleanVar(value=False)

        export_header_row = ctk.CTkFrame(save_frame, fg_color="transparent")
        export_header_row.pack(fill="x")
        ctk.CTkLabel(
            export_header_row,
            text="EXPORT FORMATS",
            font=("Roboto", 11, "bold"),
            text_color="gray60",
        ).pack(side="left", anchor="w", pady=(5, 2))

        self.sync_export_button = ctk.CTkButton(
            export_header_row,
            text="⟳",
            width=28,
            height=24,
            command=self._sync_selected_exports,
            state="disabled",
        )
        self.sync_export_button.pack(side="right", anchor="e", padx=(50, 0))

        self.keep_export_checkbox = ctk.CTkCheckBox(
            export_header_row,
            text="Keep",
            variable=self.keep_export_selection_var,
            font=("Roboto", 11),
            state="disabled",
        )
        self.keep_export_checkbox.pack(side="right", anchor="e", pady=(2, 0))

        export_columns = ctk.CTkFrame(save_frame, fg_color="transparent")
        export_columns.pack(fill="x", pady=5)

        left_col = ctk.CTkFrame(export_columns, fg_color="transparent", width=170)
        left_col.pack(side="left", anchor="nw", padx=(0, 18))
        right_col = ctk.CTkFrame(export_columns, fg_color="transparent")
        self.mask_subformat_frame = right_col

        self.export_yolo_checkbox = ctk.CTkCheckBox(
            left_col,
            text="YOLO",
            variable=self.export_yolo_var,
            font=("Roboto", 11),
            state="disabled",
        )
        self.export_yolo_checkbox.pack(anchor="w", pady=2)

        self.export_coco_checkbox = ctk.CTkCheckBox(
            left_col,
            text="COCO",
            variable=self.export_coco_var,
            font=("Roboto", 11),
            state="disabled",
        )
        self.export_coco_checkbox.pack(anchor="w", pady=2)

        self.export_voc_checkbox = ctk.CTkCheckBox(
            left_col,
            text="Pascal VOC",
            variable=self.export_voc_var,
            font=("Roboto", 11),
            state="disabled",
        )
        self.export_voc_checkbox.pack(anchor="w", pady=2)

        self.export_mask_checkbox = ctk.CTkCheckBox(
            left_col,
            text="Image Mask",
            variable=self.export_mask_var,
            command=self._refresh_ui_state,
            font=("Roboto", 11),
            state="disabled",
        )
        self.export_mask_checkbox.pack(anchor="w", pady=2)

        self.mask_format_vars = {}
        self.mask_format_buttons = {}
        for mask_type in self._mask_sub_formats:
            var = ctk.BooleanVar(value=False)
            self.mask_format_vars[mask_type] = var
            btn = ctk.CTkCheckBox(
                right_col,
                text=mask_type,
                variable=var,
                font=("Roboto", 11),
                state="disabled",
            )
            btn.pack(anchor="w", pady=2)
            self.mask_format_buttons[mask_type] = btn
        self.mask_format_vars["Binary"].set(True)
        self._allow_mask_export = False

    def _create_status_bar(self):
        """Create status bar."""
        self.status_frame = ctk.CTkFrame(
            self.root, height=25, corner_radius=0, fg_color=("gray95", "gray10")
        )
        self.status_frame.grid(row=2, column=0, columnspan=3, sticky="ew")

        self.status_var = tk.StringVar(value="Ready")
        ctk.CTkLabel(
            self.status_frame, textvariable=self.status_var, font=("Roboto", 11)
        ).pack(side="left", padx=10)

        self.progress_var = tk.StringVar(value="")
        self.progress_label = ctk.CTkLabel(
            self.status_frame,
            textvariable=self.progress_var,
            font=("Roboto", 11),
        )
        self.progress_label.pack(side="right", padx=10)

        self.ai_progress = ctk.CTkProgressBar(
            self.status_frame, mode="indeterminate", width=140
        )
        self.ai_progress.set(0)
        self.ai_progress.stop()

    def _create_view_menu(self):
        """Create the View dropdown menu with checkboxes."""
        self.view_popup = ctk.CTkFrame(
            self.root,
            fg_color=("white", "gray20"),
            corner_radius=0,
            border_width=1,
            border_color=("gray60", "gray40"),
        )

        # Checkbox variables
        self.left_panel_var = ctk.BooleanVar(value=True)
        self.right_panel_var = ctk.BooleanVar(value=True)
        self.mask_overlay_var = ctk.BooleanVar(value=False)
        self.prediction_scores_var = ctk.BooleanVar(value=False)

        # Left Panel checkbox
        ctk.CTkCheckBox(
            self.view_popup,
            text="Left Panel",
            variable=self.left_panel_var,
            command=self._toggle_left_panel_from_menu,
        ).pack(anchor="w", padx=5, pady=5)

        # Right Panel checkbox
        ctk.CTkCheckBox(
            self.view_popup,
            text="Right Panel",
            variable=self.right_panel_var,
            command=self._toggle_right_panel_from_menu,
        ).pack(anchor="w", padx=5, pady=5)

        # Mask Overlay checkbox
        self.mask_checkbox = ctk.CTkCheckBox(
            self.view_popup,
            text="Show Mask Overlay",
            variable=self.mask_overlay_var,
            command=self._toggle_mask_from_menu,
            state="disabled",  # Initially disabled until dataset is loaded
        )
        self.mask_checkbox.pack(anchor="w", padx=5, pady=5)

        # Prediction Score Overlay checkbox
        self.scores_checkbox = ctk.CTkCheckBox(
            self.view_popup,
            text="Show Prediction Scores",
            variable=self.prediction_scores_var,
            command=self._toggle_scores_from_menu,
            state="disabled",
        )
        self.scores_checkbox.pack(anchor="w", padx=5, pady=5)

        # Hide initially
        self.view_popup.place_forget()

    def _create_theme_menu(self):
        """Create the Theme dropdown menu."""
        self.theme_popup = ctk.CTkFrame(
            self.root,
            fg_color=("white", "gray20"),
            corner_radius=0,
            border_width=1,
            border_color=("gray60", "gray40"),
        )

        # Light theme button
        ctk.CTkButton(
            self.theme_popup,
            text="☀️ Light",
            command=lambda: self._set_theme("Light"),
            font=(self.ui_font, 14),
            fg_color="transparent",
            hover_color=("gray90", "gray30"),
            anchor="w",
        ).pack(fill="x", padx=2, pady=2)

        # Dark theme button
        ctk.CTkButton(
            self.theme_popup,
            text="🌙 Dark",
            command=lambda: self._set_theme("Dark"),
            font=(self.ui_font, 14),
            fg_color="transparent",
            hover_color=("gray90", "gray30"),
            anchor="w",
        ).pack(fill="x", padx=2, pady=2)

        # Hide initially
        self.theme_popup.place_forget()

    def show_setup_dialog(self):
        DatasetSetupWindow(self.root, self._on_dataset_loaded)

    def _create_section_label(self, parent, text, padx=0):
        ctk.CTkLabel(
            parent, text=text, font=("Roboto", 11, "bold"), text_color="gray60"
        ).pack(anchor="w", pady=(5, 2), padx=padx)

    def toggle_view_menu(self):
        """Toggle the View dropdown menu."""
        if self.view_popup.winfo_ismapped():
            self._close_all_menus()
        else:
            # Hide theme menu if open and position View menu
            self._close_all_menus()
            self._show_view_menu()

    def toggle_theme_menu(self):
        """Toggle the Theme dropdown menu."""
        if self.theme_popup.winfo_ismapped():
            self._close_all_menus()
        else:
            self._close_all_menus()
            self._show_theme_menu()

    def _show_view_menu(self):
        """Show the View dropdown menu at correct position."""
        self.root.update_idletasks()

        btn_x = self.view_menu_btn.winfo_rootx() - self.root.winfo_rootx() - 40
        btn_y = (
            self.view_menu_btn.winfo_rooty()
            - self.root.winfo_rooty()
            + self.view_menu_btn.winfo_height()
        )

        screen_width = self.root.winfo_screenwidth()
        menu_width = 150  # Approximate menu width
        if btn_x + menu_width > screen_width:
            btn_x = screen_width - menu_width - 10

        self.view_popup.place(x=btn_x, y=btn_y)
        self.view_popup.lift()

        try:
            self.root.unbind("<Button-1>", self._close_menus_binding_id)
        except:
            pass
        self._close_menus_binding_id = self.root.bind(
            "<Button-1>", self._close_menus_on_outside_click
        )

    def _show_theme_menu(self):
        """Show the Theme dropdown menu at correct position."""
        self.root.update_idletasks()

        btn_x = self.theme_menu_btn.winfo_rootx() - self.root.winfo_rootx() - 65
        btn_y = (
            self.theme_menu_btn.winfo_rooty()
            - self.root.winfo_rooty()
            + self.theme_menu_btn.winfo_height()
        )

        screen_width = self.root.winfo_screenwidth()
        menu_width = 120  # Approximate menu width
        if btn_x + menu_width > screen_width:
            btn_x = screen_width - menu_width - 10

        self.theme_popup.place(x=btn_x, y=btn_y)
        self.theme_popup.lift()

        try:
            self.root.unbind("<Button-1>", self._close_menus_binding_id)
        except:
            pass
        self._close_menus_binding_id = self.root.bind(
            "<Button-1>", self._close_menus_on_outside_click
        )

    def _close_all_menus(self):
        """Close all dropdown menus and unbind events."""
        self.view_popup.place_forget()
        self.theme_popup.place_forget()
        if self._close_menus_binding_id:
            try:
                self.root.unbind("<Button-1>", self._close_menus_binding_id)
                self._close_menus_binding_id = None
            except:
                pass

    def _close_menus_on_outside_click(self, event):
        """Close dropdown menus when clicking outside."""
        widget = event.widget

        # Check if click is outside both menus and their buttons
        if (
            not is_widget_in_hierarchy(widget, self.view_popup)
            and not is_widget_in_hierarchy(widget, self.theme_popup)
            and widget != self.view_menu_btn
            and widget != self.theme_menu_btn
        ):
            self._close_all_menus()

    def _toggle_left_panel_from_menu(self):
        """Toggle left panel from View menu checkbox."""
        if self.left_panel_var.get():
            self.left_frame.grid()
            self.left_panel_visible = True
        else:
            self.left_frame.grid_remove()
            self.left_panel_visible = False

        self._handle_panel_toggle()

    def _toggle_right_panel_from_menu(self):
        """Toggle right panel from View menu checkbox."""
        if self.right_panel_var.get():
            self.right_frame.grid()
            self.right_panel_visible = True
        else:
            self.right_frame.grid_remove()
            self.right_panel_visible = False

        self._handle_panel_toggle()

    def _handle_panel_toggle(self):
        """Handle UI updates after panel toggle."""
        self.root.grid_columnconfigure(0, minsize=320 if self.left_panel_visible else 0)
        self.root.grid_columnconfigure(
            2, minsize=250 if self.right_panel_visible else 0
        )
        self.root.update_idletasks()

        if self.original_image and self.image_files:
            self.display_image()
            self._load_existing_annotations()

    def _toggle_mask_from_menu(self):
        """Toggle mask overlay from View menu checkbox."""
        if not self._mask_overlay_available():
            self.mask_overlay_var.set(False)
            self.mask_overlay_visible = False
            self._hide_mask_overlay()
            return
        self.mask_overlay_visible = self.mask_overlay_var.get()
        if self.mask_overlay_visible:
            self._show_mask_overlay()
        else:
            self._hide_mask_overlay()
        self._overlay_dirty = False

    def _toggle_scores_from_menu(self):
        if not self._prediction_scores_available_for_current():
            self.prediction_scores_visible = False
            self.prediction_scores_var.set(False)
            if self.box_editor and hasattr(self.box_editor, "set_show_scores"):
                self.box_editor.set_show_scores(False)
            return

        self.prediction_scores_visible = bool(self.prediction_scores_var.get())
        if self.box_editor and hasattr(self.box_editor, "set_show_scores"):
            self.box_editor.set_show_scores(self.prediction_scores_visible)

    def _set_theme(self, mode):
        """Set the application theme."""
        ctk.set_appearance_mode(mode)
        # Update canvas bg color manually as it's a TK widget
        bg_color = "#1e1e1e" if mode == "Dark" else "#e0e0e0"
        self.canvas.configure(bg=bg_color)

        # Close all menus after selection
        self._close_all_menus()

    def _sync_menu_checkboxes(self):
        """Sync menu checkbox states with current panel visibility."""
        self.left_panel_var.set(self.left_panel_visible)
        self.right_panel_var.set(self.right_panel_visible)
        self.mask_overlay_var.set(self.mask_overlay_visible)
        if hasattr(self, "prediction_scores_var"):
            self.prediction_scores_var.set(self.prediction_scores_visible)

    def toggle_shortcuts_window(self):
        """Toggle the floating shortcuts helper window."""
        if self.shortcuts_window and self.shortcuts_window.winfo_exists():
            self._close_shortcuts_window()
        else:
            self._show_shortcuts_window()

    def _show_shortcuts_window(self):
        """Show the window describing the key bindings."""
        if self.shortcuts_window and self.shortcuts_window.winfo_exists():
            self.shortcuts_window.lift()
            return

        self.shortcuts_window = ctk.CTkToplevel(self.root)
        self.shortcuts_window.title("Key Bindings")
        self.shortcuts_window.resizable(False, False)
        self.shortcuts_window.transient(self.root)
        self.shortcuts_window.geometry("360x320")
        self.shortcuts_window.protocol("WM_DELETE_WINDOW", self._close_shortcuts_window)

        container = ctk.CTkFrame(self.shortcuts_window, fg_color="transparent")
        container.pack(fill="both", expand=True, padx=10, pady=10)

        header = ctk.CTkLabel(
            container, text="Keyboard Shortcuts", font=("Roboto Medium", 12), anchor="w"
        )
        header.pack(fill="x", pady=(0, 5))

        scroll = ctk.CTkScrollableFrame(container, fg_color="transparent")
        scroll.pack(fill="both", expand=True, pady=(0, 10))

        for section, bindings in self.shortcut_bindings:
            top_divider = ctk.CTkFrame(
                scroll,
                height=2,
                corner_radius=0,
                fg_color=("gray70", "gray30"),
            )
            top_divider.pack(fill="x", pady=(2, 2))
            top_divider.pack_propagate(False)

            section_label = ctk.CTkLabel(
                scroll,
                text=section.upper(),
                font=ctk.CTkFont(family="Roboto", size=10, weight="bold"),
                text_color=("#111111", "#f1f5f9"),
                anchor="w",
            )
            section_label.pack(fill="x", pady=(3, 3))

            bottom_divider = ctk.CTkFrame(
                scroll,
                height=2,
                corner_radius=0,
                fg_color=("gray70", "gray30"),
            )
            bottom_divider.pack(fill="x", pady=(2, 2))
            bottom_divider.pack_propagate(False)

            for key_combo, description in bindings:
                row = ctk.CTkFrame(scroll, fg_color="transparent")
                row.pack(fill="x", pady=2)

                ctk.CTkLabel(
                    row,
                    text=key_combo,
                    font=("Roboto Medium", 11),
                    width=120,
                    anchor="w",
                ).pack(side="left")

                ctk.CTkLabel(
                    row, text=description, font=("Roboto", 11), anchor="w"
                ).pack(side="left", padx=(5, 0))

        ctk.CTkButton(
            container, text="Close", command=self._close_shortcuts_window, width=80
        ).pack(anchor="e")

        position_window_near_button(
            self.shortcuts_window, self.shortcuts_btn, "center", "below", -300, 10
        )

    def _close_shortcuts_window(self):
        """Destroy the shortcuts helper window."""
        if self.shortcuts_window:
            try:
                self.shortcuts_window.destroy()
            except tk.TclError:
                pass
            finally:
                self.shortcuts_window = None

    def _image_coords_from_event(self, event) -> Tuple[int, int]:
        if not self.original_image or not self.canvas_image:
            return 0, 0

        bbox = self.canvas_image_bbox or image_bbox(self.canvas, self.canvas_image)
        if bbox == (0, 0, 0, 0):
            return 0, 0

        disp_w = self.display_width or self.original_image.size[0]
        disp_h = self.display_height or self.original_image.size[1]
        scale = self.scale_factor or 1.0
        return event_to_image_coords(
            event,
            self.canvas,
            bbox,
            (disp_w, disp_h),
            self.original_image.size,
            scale,
        )

    def _mask_polygon_to_display_coords(self, x: int, y: int) -> Tuple[int, int]:
        if not self.canvas_image or not self.original_image:
            return x, y
        bbox = self.canvas_image_bbox or image_bbox(self.canvas, self.canvas_image)
        if bbox == (0, 0, 0, 0):
            return x, y
        scale = self.scale_factor or 1.0
        return image_to_display_coords(x, y, bbox, scale)

    def _current_boxes_and_labels(self) -> tuple[list[list[int]], list[str]]:
        if self.box_editor:
            return self.box_editor.get_boxes()
        return [], []

    def _current_image_key(self) -> Optional[str]:
        path = self.controller.current_image_path()
        return str(path) if path else None

    def _get_scores_for_current(self, count: int) -> List[Optional[float]]:
        key = self._current_image_key()
        if not key:
            return [None] * count
        scores = list(self._box_scores_by_image.get(key, []))
        if len(scores) < count:
            scores.extend([None] * (count - len(scores)))
        elif len(scores) > count:
            scores = scores[:count]
        return scores

    def _store_scores_for_current(self, scores: Sequence[Optional[float]]) -> None:
        key = self._current_image_key()
        if not key:
            return
        self._box_scores_by_image[key] = list(scores)

    def _clear_scores_for_current(self) -> None:
        key = self._current_image_key()
        if not key:
            return
        self._box_scores_by_image.pop(key, None)

    def _reconcile_scores_with_boxes(self) -> List[Optional[float]]:
        boxes, _ = self._current_boxes_and_labels()
        count = len(boxes)
        if count == 0:
            self._clear_scores_for_current()
            return []

        current_scores: List[Optional[float]] = []
        if self.box_editor and hasattr(self.box_editor, "get_scores"):
            current_scores = list(self.box_editor.get_scores())

        if len(current_scores) < count:
            current_scores.extend([None] * (count - len(current_scores)))
        elif len(current_scores) > count:
            current_scores = current_scores[:count]

        self._store_scores_for_current(current_scores)

        if self.box_editor and hasattr(self.box_editor, "set_scores"):
            self.box_editor.set_scores(current_scores)

        return current_scores

    def _prediction_scores_available_for_current(self) -> bool:
        if not self.image_files:
            return False

        boxes, _ = self._current_boxes_and_labels()
        if not boxes:
            return False

        scores: List[Optional[float]] = []
        if self.box_editor and hasattr(self.box_editor, "get_scores"):
            scores = list(self.box_editor.get_scores())

        if not scores:
            scores = self._get_scores_for_current(len(boxes))

        if len(scores) < len(boxes):
            scores.extend([None] * (len(boxes) - len(scores)))
        else:
            scores = scores[: len(boxes)]

        return any(score is not None for score in scores)

    def _update_scores_checkbox_state(self) -> None:
        if not hasattr(self, "scores_checkbox"):
            return

        available = self._prediction_scores_available_for_current()
        self.scores_checkbox.configure(state="normal" if available else "disabled")

        if not available:
            self.prediction_scores_visible = False
            if hasattr(self, "prediction_scores_var"):
                self.prediction_scores_var.set(False)
            if self.box_editor and hasattr(self.box_editor, "set_show_scores"):
                self.box_editor.set_show_scores(False)

    def _strip_generated_boxes(
        self, boxes: List[List[int]], labels: List[str]
    ) -> tuple[List[List[int]], List[str]]:
        """
        Remove boxes that match the last mask-generated set using image coordinates
        (robust to zoom/scale changes).
        """
        if not self.mask_generated_image_boxes:
            return boxes, labels

        image_boxes, _ = self._get_image_boxes_and_labels()

        remaining_boxes: List[List[int]] = []
        remaining_labels: List[str] = []

        for disp_box, img_box, label in zip(boxes, image_boxes, labels):
            if box_matches_any(img_box, self.mask_generated_image_boxes):
                continue
            remaining_boxes.append(disp_box)
            remaining_labels.append(label)

        return remaining_boxes, remaining_labels

    def _clamp_mask_polygon_point(self, point: Tuple[int, int]) -> Tuple[int, int]:
        if not self.original_image:
            return point
        width, height = self.original_image.size
        x, y = point
        return (
            max(0, min(width - 1, int(round(x)))),
            max(0, min(height - 1, int(round(y)))),
        )

    def _on_list_tab_change(self, choice=None):
        if not hasattr(self, "box_list_container") or not hasattr(
            self, "polygon_list_container"
        ):
            return
        tab = self.list_tab_var.get() if self.list_tab_var else "Boxes"
        # Maintain Export section position by packing lists before export_frame
        if tab == "Polygons":
            self.box_list_container.pack_forget()
            self.polygon_list_container.pack(
                fill="both",
                expand=True,
                padx=10,
                pady=5,
                before=getattr(self, "export_frame", None),
            )
        else:
            self.polygon_list_container.pack_forget()
            self.box_list_container.pack(
                fill="both",
                expand=True,
                padx=10,
                pady=5,
                before=getattr(self, "export_frame", None),
            )
        self._refresh_ui_state()

    def _sync_editor_to_state(self):
        """Push current editor boxes/labels into controller state."""
        boxes, labels = self._current_boxes_and_labels()
        self.session.sync_editor_to_state(boxes, labels)
        if self.mask_polygon_editor:
            self.mask_polygons = self.mask_polygon_editor.get_polygons()
        self._ensure_polygon_label_count()
        self.controller.set_polygons_for_current(
            self.mask_polygons, self.mask_polygon_labels
        )

    def _update_labeled_progress(self) -> None:
        boxes, labels = self._current_boxes_and_labels()
        total = len(boxes)
        labeled = sum(1 for l in labels if l)
        self.progress_var.set(f"{labeled}/{total} labeled")

    def _update_box_list(self, refresh_ui: bool = True):
        if not self.box_editor:
            for rd in self._box_list_rows:
                rd["frame"].destroy()
            self._box_list_rows.clear()
            self._refresh_ui_state()
            return

        boxes, labels = self._current_boxes_and_labels()
        n = len(boxes)
        selected = set(self._selected_box_indices())
        image_boxes, _ = self._get_image_boxes_and_labels()
        if len(image_boxes) == len(boxes):
            area_values = [
                max(0, (ib[2] - ib[0]) * (ib[3] - ib[1])) for ib in image_boxes
            ]
        else:
            area_values = [max(0, (b[2] - b[0]) * (b[3] - b[1])) for b in boxes]

        # Remove excess rows
        while len(self._box_list_rows) > n:
            self._box_list_rows.pop()["frame"].destroy()

        # Add missing rows
        for _ in range(len(self._box_list_rows), n):
            row = ctk.CTkFrame(self.box_list_frame, fg_color="transparent", height=30)
            row.pack(fill="x", pady=1)
            row.grid_columnconfigure(0, minsize=30)
            row.grid_columnconfigure(1, weight=1)
            row.grid_columnconfigure(2, minsize=90)
            id_lbl = ctk.CTkLabel(row, text="", width=30, anchor="w")
            id_lbl.grid(row=0, column=0, sticky="w")
            lbl_w = ctk.CTkLabel(row, text="", anchor="w")
            lbl_w.grid(row=0, column=1, sticky="w", padx=5)
            area_lbl = ctk.CTkLabel(row, text="", anchor="e")
            area_lbl.grid(row=0, column=2, sticky="e", padx=(5, 10))
            self._box_list_rows.append(
                {"frame": row, "id_lbl": id_lbl, "lbl": lbl_w, "area": area_lbl}
            )

        # Update content in-place
        for i, rd in enumerate(self._box_list_rows):
            bg_col = ("gray85", "gray25") if i in selected else "transparent"
            rd["frame"].configure(fg_color=bg_col)
            rd["id_lbl"].configure(text=str(i + 1))
            rd["lbl"].configure(text=labels[i] if labels[i] else "No Label")
            rd["area"].configure(text=f"{area_values[i]:,} px²")

            def _make_select(idx):
                def _select():
                    self.box_editor.select_box(idx)
                    self._active_selection_kind = "box"
                    self._update_box_list()

                return _select

            fn = _make_select(i)
            for w in (rd["frame"], rd["id_lbl"], rd["lbl"], rd["area"]):
                w.bind("<Button-1>", lambda e, f=fn: f())

        self._update_labeled_progress()
        if refresh_ui:
            self._refresh_ui_state()

    def _update_polygon_list(self, refresh_ui: bool = True):
        polygons = self.mask_polygons or []
        self._ensure_polygon_label_count()
        labels = self.mask_polygon_labels
        areas = [polygon_area(poly) for poly in polygons] if polygons else []
        n = len(polygons)
        selected = set(self._selected_polygon_indices())

        # Remove excess rows
        while len(self._poly_list_rows) > n:
            self._poly_list_rows.pop()["frame"].destroy()

        # Add missing rows
        for _ in range(len(self._poly_list_rows), n):
            row = ctk.CTkFrame(
                self.polygon_list_frame, fg_color="transparent", height=30
            )
            row.pack(fill="x", pady=1)
            row.grid_columnconfigure(0, minsize=30)
            row.grid_columnconfigure(1, weight=1)
            row.grid_columnconfigure(2, minsize=90)
            id_lbl = ctk.CTkLabel(row, text="", width=30, anchor="w")
            id_lbl.grid(row=0, column=0, sticky="w")
            lbl_w = ctk.CTkLabel(row, text="", anchor="w")
            lbl_w.grid(row=0, column=1, sticky="w", padx=5)
            area_lbl = ctk.CTkLabel(row, text="", anchor="e")
            area_lbl.grid(row=0, column=2, sticky="e", padx=(5, 10))
            self._poly_list_rows.append(
                {"frame": row, "id_lbl": id_lbl, "lbl": lbl_w, "area": area_lbl}
            )

        # Update content in-place
        for i, rd in enumerate(self._poly_list_rows):
            bg_col = ("gray85", "gray25") if i in selected else "transparent"
            rd["frame"].configure(fg_color=bg_col)
            rd["id_lbl"].configure(text=str(i + 1))
            rd["lbl"].configure(text=labels[i] if labels[i] else "No Label")
            rd["area"].configure(text=f"{areas[i]:,} px²")

            def _make_select(idx):
                def _select():
                    if not self.mask_polygon_editor:
                        return
                    self.mask_polygon_editor.select_polygon(idx)
                    self._raise_mask_polygons()
                    self._active_selection_kind = "polygon"
                    self._update_polygon_list()

                return _select

            fn = _make_select(i)
            for w in (rd["frame"], rd["id_lbl"], rd["lbl"], rd["area"]):
                w.bind("<Button-1>", lambda e, f=fn: f())

        if refresh_ui:
            self._refresh_ui_state()

    def _on_dataset_loaded(
        self, dataset_path, class_labels, image_files, labels_from_dataset=False
    ):
        self.labels_from_dataset = labels_from_dataset
        self._reset_after_dataset_load(dataset_path, class_labels, image_files)
        self.current_image_idx = self._restore_session_index()
        self.load_current_image()
        self._save_session_state()
        self.status_var.set(f"Loaded {len(image_files)} images")

    def _on_box_selected(self, box_index: Optional[int]):
        if box_index is not None:
            self._active_selection_kind = "box"
        elif self._selected_polygon_indices():
            self._active_selection_kind = "polygon"
        else:
            self._active_selection_kind = None
        self._schedule_box_list_update()
        self._update_label_from_selection()

    def _on_box_modified(self, idx=None):
        if self.current_image_idx >= len(self.image_files):
            return
        disp_boxes, labels = self._current_boxes_and_labels()
        self._ensure_box_source_count(len(disp_boxes))
        self._reconcile_scores_with_boxes()
        self.session.sync_editor_to_state(disp_boxes, labels)
        self._apply_boxes_to_editor(record_history=False, reset_history=False)
        self._schedule_box_list_update(refresh_ui=False)
        self._schedule_tool_btn_update()

    def _on_polygon_selected(self, selected_idx: Optional[int]):
        if not self.mask_polygon_editor:
            return
        self._raise_mask_polygons()

        has_selection = bool(self._selected_polygon_indices())
        self._active_selection_kind = "polygon" if has_selection else None

        self._schedule_poly_list_update()

        if has_selection:
            count = self.mask_polygon_editor.selected_count()
            if count > 1:
                self.status_var.set(f"Selected {count} mask polygon(s)")
            elif selected_idx is not None:
                self.status_var.set(f"Selected mask polygon #{selected_idx + 1}")

    def _on_polygon_modified(self):
        if getattr(self, "_suppress_polygon_modified", False):
            return
        if not self.mask_polygon_editor:
            return
        new_polygons = self.mask_polygon_editor.get_polygons()
        if new_polygons == self.mask_polygons:
            return
        self.mask_polygons = new_polygons
        self._ensure_polygon_source_count(len(self.mask_polygons))
        self._ensure_polygon_label_count()
        self.mask_polygon_instance_ids = [0] * len(self.mask_polygons)
        self._store_polygons_for_current_image(
            self.mask_polygons, self.mask_polygon_labels, refresh_ui=False
        )
        self._active_selection_kind = (
            "polygon" if self._selected_polygon_indices() else None
        )
        self._render_mask_polygons()
        self._refresh_mask_overlay()
        self._schedule_tool_btn_update()

    def _on_label_changed(self, choice):
        label = choice or ""
        selected_polys = self._selected_polygon_indices()
        selected_boxes = self._selected_box_indices()

        if selected_polys and selected_boxes:
            self._apply_label_to_polygons(label)
            if self.box_editor:
                for idx in selected_boxes:
                    try:
                        self.box_editor.update_box_label(idx, label)
                    except Exception:
                        continue
                self._on_box_modified()
            return

        target = self._selection_target()
        if target == "polygon":
            self._apply_label_to_polygons(label)
            return

        if target == "box" and self.box_editor:
            if not selected_boxes:
                return
            for idx in selected_boxes:
                try:
                    self.box_editor.update_box_label(idx, label)
                except Exception:
                    continue
            self._on_box_modified()

    def _reset_after_dataset_load(self, dataset_path, class_labels, image_files):
        self._image_cache_generation += 1
        self._image_cache.clear()
        self._image_cache_order.clear()
        self._prefetch_in_progress.clear()
        self.session.set_dataset(dataset_path, image_files, class_labels)
        self._invalidate_file_caches()
        self._reset_export_format_selection(force=True)
        self._box_scores_by_image.clear()
        self._disk_hydrated_images.clear()
        if self.box_editor:
            self.box_editor.clear_history()
        self._clear_mask_state()
        self._update_polygon_list()
        if hasattr(self, "btn_get_more_data"):
            self.btn_get_more_data.configure(state="normal")

    def _clear_mask_state(self):
        self.current_mask = None
        self.session.display_state.current_mask = self.current_mask
        self.displayed_mask = None
        self.canvas_mask = None
        self.mask_overlay_visible = False
        self.mask_available = False
        self.mask_polygons = []
        self.mask_polygon_labels = []
        self.mask_polygon_instance_ids = []
        self.polygon_sources = []
        self.mask_generated_boxes = []
        self.mask_generated_labels = []
        self.mask_generated_image_boxes = []
        self._active_selection_kind = None
        if self.mask_polygon_editor:
            self.mask_polygon_editor.clear()
        for rd in self._poly_list_rows:
            rd["frame"].destroy()
        self._poly_list_rows.clear()

    def _mask_overlay_available(self) -> bool:
        if self.current_mask is not None:
            return True
        polygons = (
            self.mask_polygon_editor.get_polygons()
            if self.mask_polygon_editor
            else self.mask_polygons
        )
        return bool(polygons)

    def _build_polygon_overlay_mask(self) -> Optional[Image.Image]:
        if not self.original_image:
            return None
        polygons = (
            self.mask_polygon_editor.get_polygons()
            if self.mask_polygon_editor
            else self.mask_polygons
        )
        if not polygons:
            return None
        labels = list(self.mask_polygon_labels or [])
        if len(labels) < len(polygons):
            labels.extend(["" for _ in range(len(polygons) - len(labels))])
        elif len(labels) > len(polygons):
            labels = labels[: len(polygons)]
        return polygons_to_overlay_mask_image(
            polygons,
            self.original_image.size,
            polygon_labels=labels,
            class_labels=self.class_labels,
        )

    def _refresh_mask_overlay(self):
        if not self._mask_overlay_available():
            self.mask_overlay_visible = False
            if hasattr(self, "mask_overlay_var"):
                self.mask_overlay_var.set(False)
            self._hide_mask_overlay()
            self._overlay_dirty = False
            self._sync_menu_checkboxes()
            return
        self._overlay_dirty = True
        if self.mask_overlay_visible:
            self._prepare_mask_overlay()
            self._show_mask_overlay()
            self._overlay_dirty = False

    def _update_ai_info_display(self):
        text = format_ai_info(self.ai_config)
        self.ai_info_text.configure(state="normal")
        self.ai_info_text.delete("0.0", "end")
        if text:
            self.ai_info_text.insert("0.0", text)
        self.ai_info_text.configure(state="disabled")

    def _ai_runner_key(self):
        params = self.ai_config.get("model_params", {}) or {}
        params_key = tuple(sorted((str(k), repr(v)) for k, v in params.items()))
        return (
            self.ai_config.get("category", ""),
            self.ai_config.get("model", ""),
            self.ai_config.get("weights", "pretrained"),
            self.ai_config.get("custom_weights_path", ""),
            self.ai_config.get("size", ""),
            params_key,
        )

    def _reset_ai_runner_cache(self):
        runner = getattr(self, "_ai_runner", None)
        self._ai_runner = None
        self._ai_runner_cache_key = None
        self._ai_runner_ready = False
        self._ai_runner_config = None
        dispose_model_runner(runner)

    def _ensure_ai_runner(self):
        """Load or reuse a runner for the currently selected configuration."""
        descriptor = find_model_descriptor(
            self.ai_config.get("category", ""), self.ai_config.get("model", "")
        )
        if descriptor is None:
            return None

        selected_size = self.ai_config.get("size", "").strip()
        if selected_size:
            descriptor = replace(descriptor, default_size=selected_size)

        key = self._ai_runner_key()
        if self._ai_runner and self._ai_runner_cache_key == key:
            return self._ai_runner

        previous_runner = self._ai_runner
        previous_cache_key = self._ai_runner_cache_key
        previous_ready = bool(previous_runner and previous_cache_key)
        previous_config = getattr(self, "_ai_runner_config", None)
        model_params = self.ai_config.get("model_params", {})
        runner = create_model_runner(
            descriptor,
            model_params=model_params,
        )
        if runner is None:
            return None

        try:
            runner.load_weights(
                self.ai_config.get("weights", "pretrained"),
                self.ai_config.get("custom_weights_path", ""),
            )
            runner.ensure_model_device()
        except Exception:
            dispose_model_runner(runner)
            self._ai_runner = previous_runner
            self._ai_runner_cache_key = previous_cache_key
            self._ai_runner_ready = previous_ready
            self._ai_runner_config = previous_config
            raise

        self._ai_runner = runner
        self._ai_runner_cache_key = key
        self._ai_runner_ready = True
        self._ai_runner_config = copy.deepcopy(self.ai_config)
        if previous_runner is not None and previous_runner is not runner:
            dispose_model_runner(previous_runner)
        return runner

    def _compute_ui_state(self) -> UIState:
        has_images = bool(self.image_files)
        is_exporting = getattr(self, "_export_in_progress", False)
        can_prev = has_images and self.current_image_idx > 0 and not is_exporting
        can_next = (
            has_images
            and self.current_image_idx < len(self.image_files)
            and not is_exporting
        )

        if not has_images:
            image_label_text = "0 / 0"
        else:
            image_label_text = f"{self.current_image_idx + 1} / {len(self.image_files)}"
            if self.current_image_idx >= len(self.image_files):
                image_label_text = "Done"

        mask_available = self._mask_overlay_available() if has_images else False
        has_labels = bool(self.class_labels)
        label_values = list(self.class_labels) if has_labels else []
        has_selection = bool(
            self._selected_box_indices() or self._selected_polygon_indices()
        )
        allow_mask_export = bool(getattr(self, "_allow_mask_export", False))
        export_mask_checked = (
            bool(self.export_mask_var.get())
            if hasattr(self, "export_mask_var")
            else False
        )
        num_labels = len(self.class_labels) if self.class_labels else 0

        return UIState(
            has_images=has_images,
            can_prev=can_prev,
            can_next=can_next,
            image_label_text=image_label_text,
            mask_available=mask_available,
            has_labels=has_labels,
            label_values=label_values,
            has_selection=has_selection,
            allow_mask_export=allow_mask_export,
            export_mask_checked=export_mask_checked,
            num_labels=num_labels,
        )

    def _invalidate_nav_state(self) -> None:
        """Reset cached nav-button state so the next _apply_ui_state always
        re-applies both the state and the icon image, preventing CTk from
        silently dropping icons during re-renders across image navigations."""
        self._nav_state["can_prev"] = None
        self._nav_state["can_next"] = None
        self._nav_state["image_label_text"] = None

    def _apply_ui_state(self, ui: UIState) -> None:
        if hasattr(self, "prev_btn") and self._nav_state["can_prev"] != ui.can_prev:
            self.prev_btn.configure(
                state="normal" if ui.can_prev else "disabled",
                image=getattr(self, "_prev_icon", None),
            )
            self._nav_state["can_prev"] = ui.can_prev
        if hasattr(self, "next_btn") and self._nav_state["can_next"] != ui.can_next:
            self.next_btn.configure(
                state="normal" if ui.can_next else "disabled",
                image=getattr(self, "_next_icon", None),
            )
            self._nav_state["can_next"] = ui.can_next
        if (
            hasattr(self, "image_label")
            and self._nav_state["image_label_text"] != ui.image_label_text
        ):
            self.image_label.configure(text=ui.image_label_text)
            self._nav_state["image_label_text"] = ui.image_label_text
        if hasattr(self, "btn_settings"):
            self.btn_settings.configure(state="normal" if ui.has_images else "disabled")

        self.mask_available = ui.mask_available

        if hasattr(self, "mask_checkbox"):
            state = "normal" if ui.mask_available else "disabled"
            self.mask_checkbox.configure(state=state)

            if not ui.mask_available:
                self.mask_overlay_visible = False
                self.mask_overlay_var.set(False)
                self._hide_mask_overlay()

        if hasattr(self, "scores_checkbox"):
            self._update_scores_checkbox_state()

        export_base_state = "normal" if ui.has_images else "disabled"
        is_exporting = getattr(self, "_export_in_progress", False)
        if hasattr(self, "export_yolo_checkbox"):
            self.export_yolo_checkbox.configure(state=export_base_state)
        if hasattr(self, "export_coco_checkbox"):
            self.export_coco_checkbox.configure(state=export_base_state)
        if hasattr(self, "export_voc_checkbox"):
            self.export_voc_checkbox.configure(state=export_base_state)
        if hasattr(self, "keep_export_checkbox"):
            self.keep_export_checkbox.configure(state=export_base_state)
        if hasattr(self, "sync_export_button") and self.sync_export_button is not None:
            sync_state = "normal" if ui.has_images and not is_exporting else "disabled"
            self.sync_export_button.configure(state=sync_state)

        if hasattr(self, "export_mask_checkbox"):
            if ui.allow_mask_export:
                self.export_mask_checkbox.configure(state="normal")
                if ui.export_mask_checked:
                    if not self.mask_subformat_frame.winfo_ismapped():
                        self.mask_subformat_frame.pack(anchor="nw")
                else:
                    self.mask_subformat_frame.pack_forget()
            else:
                self.export_mask_checkbox.configure(state="disabled")
                self.mask_subformat_frame.pack_forget()

        if hasattr(self, "mask_format_buttons") and hasattr(self, "mask_format_vars"):
            if (not ui.export_mask_checked) or (not ui.allow_mask_export):
                for btn in self.mask_format_buttons.values():
                    btn.configure(state="disabled")
            else:
                self.mask_format_buttons["Binary"].configure(state="normal")
                needs_multiple = ["Multi-class", "Instance", "Instance RGB"]
                for fmt in needs_multiple:
                    if ui.num_labels > 1:
                        self.mask_format_buttons[fmt].configure(state="normal")
                    else:
                        self.mask_format_buttons[fmt].configure(state="disabled")
                        self.mask_format_vars[fmt].set(False)

        if (
            hasattr(self, "label_combo")
            and hasattr(self, "edit_btn")
            and hasattr(self, "delete_box_btn")
        ):
            label_state = "readonly" if ui.has_images and ui.has_labels else "disabled"
            self.label_combo.configure(state=label_state, values=ui.label_values)
            if not ui.has_labels:
                self.label_combo.set("")

            self.edit_btn.configure(state="normal" if ui.has_labels else "disabled")
            self.delete_box_btn.configure(
                state="normal" if ui.has_selection else "disabled"
            )
            if hasattr(self, "predict_btn"):
                can_predict = bool(ui.has_images and self._ai_runner_ready)
                self.predict_btn.configure(
                    state="normal" if can_predict else "disabled"
                )
            self._update_label_from_selection()

        self._sync_menu_checkboxes()

    def _refresh_ui_state(self) -> None:
        ui = self._compute_ui_state()
        self._apply_ui_state(ui)

    def _schedule_box_list_update(self, refresh_ui: bool = True) -> None:
        """Coalesce rapid _update_box_list calls into one per idle tick."""
        if refresh_ui:
            self._box_list_refresh_ui_pending = True
        if not self._box_list_update_scheduled:
            self._box_list_update_scheduled = True
            self._box_list_after_id = self.root.after_idle(self._flush_box_list_update)

    def _flush_box_list_update(self) -> None:
        self._box_list_update_scheduled = False
        self._box_list_after_id = None
        refresh = self._box_list_refresh_ui_pending
        self._box_list_refresh_ui_pending = True
        self._update_box_list(refresh_ui=refresh)

    def _schedule_poly_list_update(self, refresh_ui: bool = True) -> None:
        """Coalesce rapid _update_polygon_list calls into one per idle tick."""
        if refresh_ui:
            self._poly_list_refresh_ui_pending = True
        if not self._poly_list_update_scheduled:
            self._poly_list_update_scheduled = True
            self._poly_list_after_id = self.root.after_idle(self._flush_poly_list_update)

    def _flush_poly_list_update(self) -> None:
        self._poly_list_update_scheduled = False
        self._poly_list_after_id = None
        refresh = self._poly_list_refresh_ui_pending
        self._poly_list_refresh_ui_pending = True
        self._update_polygon_list(refresh_ui=refresh)

    def _schedule_ui_refresh(self) -> None:
        """Coalesce rapid _refresh_ui_state calls into one per idle tick."""
        if not self._ui_refresh_scheduled:
            self._ui_refresh_scheduled = True
            self._ui_refresh_after_id = self.root.after_idle(self._flush_ui_refresh)

    def _flush_ui_refresh(self) -> None:
        self._ui_refresh_scheduled = False
        self._ui_refresh_after_id = None
        self._refresh_ui_state()

    def _schedule_tool_btn_update(self) -> None:
        """Coalesce rapid _update_tool_buttons_state calls into one per idle tick."""
        if not self._tool_btn_update_scheduled:
            self._tool_btn_update_scheduled = True
            self._tool_btn_after_id = self.root.after_idle(self._flush_tool_btn_update)

    def _flush_tool_btn_update(self) -> None:
        self._tool_btn_update_scheduled = False
        self._tool_btn_after_id = None
        self._update_tool_buttons_state()

    def _get_ann_files_cached(self, fname: str) -> dict:
        """Return cached source annotations; recomputed only on image load."""
        if fname not in self._ann_files_cache:
            self._ann_files_cache[fname] = find_source_annotation_files(
                fname, self.dataset_path
            )
        return self._ann_files_cache[fname]

    def _invalidate_file_caches(self, fname: str | None = None) -> None:
        """Invalidate filesystem caches. Pass None to clear all (dataset load),
        or a specific fname to clear just that image (after export)."""
        if fname is None:
            self._ann_files_cache.clear()
            self._mask_file_cache.clear()
        else:
            self._ann_files_cache.pop(fname, None)
            self._mask_file_cache.pop(fname, None)

    def display_image(self):
        if not self.viewport or not self.viewport_renderer:
            return
        self.viewport.update_canvas_size(
            self.canvas.winfo_width(), self.canvas.winfo_height()
        )
        render = self.viewport_renderer.render()

        info = self.canvas_adapter.set_image(render.photo, render.origin)
        self.canvas_image = self.canvas_adapter.image_item
        self.canvas_image_bbox = info.bbox
        self.display_width, self.display_height = render.display_size
        self.scale_factor = render.scale

        self.session.set_display_geometry(
            self.canvas_image_bbox,
            self.scale_factor,
            self.display_width,
            self.display_height,
        )

        if self._mask_overlay_available() and self._overlay_dirty:
            self._prepare_mask_overlay()
            if self.mask_overlay_visible:
                self._show_mask_overlay()
            self._overlay_dirty = False

        if self.box_editor and self.canvas_image_bbox:
            clamp_fn = getattr(self, "_clamp_mask_polygon_point", None)
            self.tool_manager.set_viewport(
                self.canvas_image_bbox,
                self.scale_factor,
                clamp_fn,
            )
            self.root.after_idle(self.box_editor.request_redraw)

        if self.mask_polygon_editor:
            self.mask_polygon_editor.set_scale_factor(self.scale_factor)

        if hasattr(self, "manual_tool") and getattr(self.manual_tool, "active", False):
            self.root.after_idle(self.manual_tool.refresh_overlay)
            self._overlay_dirty = False

        canvas_w = max(1, self.canvas.winfo_width())
        canvas_h = max(1, self.canvas.winfo_height())
        scroll_w = max(canvas_w, render.bbox[2])
        scroll_h = max(canvas_h, render.bbox[3])
        self.canvas.configure(scrollregion=(0, 0, scroll_w, scroll_h))

    def _update_image_info(self, filename, image: Image.Image):
        """Display rich image info including EXIF when available."""
        info = (
            f"Filename: {filename}\n"
            f"Size: {image.size[0]} × {image.size[1]}\n"
            f"Mode: {image.mode}\n"
            f"Format: {getattr(self, 'image_format', None) or 'Unknown'}"
        )

        exif = get_exif_metadata(image, lookup_country=True)
        if any(exif.values()):
            info += "\n"
            camera_line = (
                f"{(exif.get('make') or '')} {(exif.get('model') or '')}".strip()
            )
            if camera_line:
                info += f"\nCamera: {camera_line}"
            if exif.get("taken"):
                info += f"\nDate: {exif['taken']}"
            if exif.get("focal"):
                info += f"\nFocal Length: {exif['focal']}mm"
            if exif.get("lat") is not None and exif.get("lon") is not None:
                info += f"\nGPS: {exif['lat']:.6f}, {exif['lon']:.6f}"
            if exif.get("country"):
                info += f"\nCountry: {exif['country']}"
            info += "\n"

        info += (
            f"\nScale: {self.scale_factor:.2f}x"
            f"\nDisplay: {self.display_width} × {self.display_height}"
        )

        self.image_info_text.configure(state="normal")
        self.image_info_text.delete("0.0", "end")
        self.image_info_text.insert("0.0", info)
        self.image_info_text.configure(state="disabled")

    def _store_image_cache(self, fname: str, payload: dict) -> None:
        if fname in self._image_cache_order:
            self._image_cache_order.remove(fname)
        self._image_cache_order.append(fname)
        self._image_cache[fname] = payload
        while len(self._image_cache_order) > self._image_cache_max:
            victim = self._image_cache_order.pop(0)
            self._image_cache.pop(victim, None)

    def _prefetch_image_payload(self, index: int) -> None:
        if not self.image_files or index < 0 or index >= len(self.image_files):
            return
        fname = self.image_files[index]
        if fname in self._image_cache or fname in self._prefetch_in_progress:
            return

        self._prefetch_in_progress.add(fname)
        generation = self._image_cache_generation
        dataset_path = self.dataset_path

        def _worker():
            payload = None
            try:
                payload = load_image_payload(dataset_path, fname)
            except Exception:
                payload = None

            def _finish():
                if generation != self._image_cache_generation:
                    return
                self._prefetch_in_progress.discard(fname)
                if payload:
                    self._store_image_cache(fname, payload)

            self.root.after(0, _finish)

        threading.Thread(target=_worker, daemon=True).start()

    def load_current_image(self):
        self._clear_welcome_message()
        self._clear_completion_message()
        if not self.image_files:
            return
        self._reset_export_format_selection(force=False)
        if self.box_editor:
            self.box_editor.clear_history()
            self.box_editor.clear_boxes(record_history=False)
        self.mask_polygons = []
        self.mask_polygon_labels = []
        if self.mask_polygon_editor:
            self.mask_polygon_editor.reset([], [])
        self.mask_generated_boxes = []
        self.mask_generated_labels = []
        self.mask_generated_image_boxes = []
        self.box_sources = []
        self.polygon_sources = []
        self._update_polygon_list()

        fname = self.image_files[self.current_image_idx]
        self._invalidate_file_caches(fname)
        self._save_session_state()
        try:
            payload = self._image_cache.get(fname)
            if not payload:
                payload = load_image_payload(self.dataset_path, fname)
                self._store_image_cache(fname, payload)

            self.original_image_raw_size = payload["raw_size"]
            self.original_orientation = payload["orientation"]
            self.original_image = payload["image"]
            self.viewport = ViewportState(self.original_image.copy())
            self.viewport_renderer = ViewportRenderer(self.viewport)
            self.canvas_image = None
            self.canvas_image_bbox = None
            self.viewport.update_canvas_size(
                self.canvas.winfo_width(), self.canvas.winfo_height()
            )
            self.image_format = self.original_image.format

            self.current_mask = payload["mask"]
            self.mask_available = bool(payload["mask_path"])
            self._ensure_mask_overlay_controller()
            if self.mask_overlay_controller:
                self.mask_overlay_controller.clear_cache()
            self.displayed_mask = None
            self._overlay_dirty = True
            self.session.display_state.current_mask = self.current_mask
            self._update_tool_buttons_state()

            # Auto-fit on load
            self._pending_annotation_reload = True
            self.fit_to_window(force_update=True, recenter=False)
            self._update_image_info(fname, self.original_image)
            display_name = os.path.basename(fname)
            self.status_var.set(f"Loaded: {display_name}")

            self._prefetch_image_payload(self.current_image_idx + 1)
            self._prefetch_image_payload(self.current_image_idx - 1)
        except Exception as e:
            messagebox.showerror("Error", str(e))

    def _load_boxes_from_annotation_files(
        self,
        fname: str,
        ann_files: Dict[str, Tuple[str, str]],
    ) -> Tuple[List[List[int]], List[str]]:
        boxes: List[List[int]] = []
        labels: List[str] = []

        if "YOLO_BBOX" in ann_files and self.original_image:
            try:
                file_path = ann_files["YOLO_BBOX"][0]
                iw, ih = self.original_image.size
                boxes, labels, _, _ = load_yolo_annotations(
                    file_path,
                    iw,
                    ih,
                    self.class_labels,
                    self.labels_from_dataset,
                )
            except Exception:
                boxes, labels = [], []

        if not boxes and "VOC" in ann_files:
            try:
                file_path = ann_files["VOC"][0]
                boxes, labels, _, _ = load_voc_annotations(file_path)
            except Exception:
                boxes, labels = [], []

        if not boxes and "COCO" in ann_files:
            try:
                file_path = ann_files["COCO"][0]
                boxes, labels, _, _ = load_coco_annotations(
                    file_path,
                    fname,
                )
            except Exception:
                boxes, labels = [], []

        return boxes, labels

    def _load_polygons_from_annotation_files(
        self,
        fname: str,
        ann_files: Dict[str, Tuple[str, str]],
    ) -> Tuple[List[List[Tuple[int, int]]], List[str]]:
        polygons: List[List[Tuple[int, int]]] = []
        polygon_labels: List[str] = []

        if "YOLO_SEG" in ann_files and self.original_image:
            try:
                file_path = ann_files["YOLO_SEG"][0]
                iw, ih = self.original_image.size
                _, _, polygons, polygon_labels = load_yolo_annotations(
                    file_path,
                    iw,
                    ih,
                    self.class_labels,
                    self.labels_from_dataset,
                )
            except Exception:
                polygons, polygon_labels = [], []

        if not polygons and "VOC_SEG" in ann_files:
            try:
                xml_path = ann_files.get("VOC", ("", ""))[0]
                mask_path = ann_files["VOC_SEG"][0]
                _, _, polygons, polygon_labels = load_voc_annotations(
                    xml_path, mask_path
                )
            except Exception:
                polygons, polygon_labels = [], []

        if not polygons and "COCO_SEG" in ann_files:
            try:
                file_path = ann_files["COCO_SEG"][0]
                _, _, polygons, polygon_labels = load_coco_annotations(
                    file_path,
                    fname,
                )
            except Exception:
                polygons, polygon_labels = [], []

        if not polygons and "IMAGE_MASK" in ann_files:
            try:
                mask_path = ann_files["IMAGE_MASK"][0]
                orientation = getattr(self, "original_orientation", 1) or 1
                mask_image = load_and_binarize_mask(
                    mask_path,
                    orientation,
                    target_size=self.original_image.size
                    if self.original_image
                    else None,
                    raw_size=getattr(self, "original_image_raw_size", None),
                    corrected_image=self.original_image,
                    image_path=os.path.join(self.dataset_path, fname),
                    dataset_root=self.dataset_path,
                )
                if (
                    mask_image
                    and self.original_image
                    and mask_image.size != self.original_image.size
                ):
                    mask_image = mask_image.resize(
                        self.original_image.size, Image.Resampling.NEAREST
                    )
                if mask_image:
                    mask_array = np.array(mask_image)
                    polygons = polygons_from_mask(
                        mask_array=mask_array,
                        min_area=int_var(self.polygon_min_area_var, 0),
                        simplify_factor=float_var(self.polygon_detail_var, 0.0007),
                    )
                    if polygons:
                        polygons = normalize_polygons(polygons)
                        polygon_labels = ["" for _ in polygons]
            except Exception:
                polygons, polygon_labels = [], []

        return polygons, polygon_labels

    def _hydrate_current_annotations_from_disk(self) -> None:
        current_path = self.controller.current_image_path()
        current_key = str(current_path) if current_path else None
        if not current_key or current_key in self._disk_hydrated_images:
            return
        self._disk_hydrated_images.add(current_key)

        entry = self.controller.current_entry()
        has_existing_boxes = bool(entry and (entry.boxes or []))
        has_existing_polygons = bool(entry and (entry.polygons or []))
        if has_existing_boxes and has_existing_polygons:
            return
        if not self.image_files or self.current_image_idx >= len(self.image_files):
            return

        fname = self.image_files[self.current_image_idx]
        ann_files = self._output_annotation_files(fname)
        if not ann_files:
            return

        boxes: List[List[int]] = []
        labels: List[str] = []
        polygons: List[List[Tuple[int, int]]] = []
        polygon_labels: List[str] = []

        if not has_existing_boxes:
            boxes, labels = self._load_boxes_from_annotation_files(fname, ann_files)
        if not has_existing_polygons:
            polygons, polygon_labels = self._load_polygons_from_annotation_files(
                fname, ann_files
            )

        loaded_boxes = (not has_existing_boxes) and bool(boxes)
        loaded_polygons = (not has_existing_polygons) and bool(polygons)

        if loaded_boxes:
            self.controller.set_boxes_for_current(boxes, labels)
            entry = self.controller.current_entry()
            if entry is not None:
                entry.box_provenance = provenance_list(None, len(boxes))
            self._store_scores_for_current([None for _ in boxes])

        if loaded_polygons:
            self.controller.set_polygons_for_current(polygons, polygon_labels)
            entry = self.controller.current_entry()
            if entry is not None:
                entry.polygon_provenance = provenance_list(None, len(polygons))

    def _load_existing_annotations(self):
        """Load existing annotations from state, hydrating from disk on first view."""
        self._hydrate_current_annotations_from_disk()
        self._apply_boxes_to_editor(reset_history=True)

        prev_single = None
        prev_multi: list[int] = []
        prev_vertex = None
        if self.mask_polygon_editor:
            prev_single = self.mask_polygon_editor.selection.primary
            prev_multi = self.mask_polygon_editor.selection.sorted_items()
            prev_vertex = self.mask_polygon_editor.selected_vertex

        polygons, polygon_labels = self.controller.get_polygons_for_current()
        self.mask_polygons = polygons
        self.mask_polygon_labels = list(polygon_labels or [])
        self._ensure_polygon_label_count()

        if self.mask_polygon_editor:
            self.mask_polygon_editor.reset(self.mask_polygons, self.mask_polygon_labels)

            valid_count = len(self.mask_polygons)
            restored = False
            if prev_multi:
                first = prev_multi[0]
                if first is not None and first < valid_count:
                    self.mask_polygon_editor.select_polygon(first)
                    restored = True
                    for idx in prev_multi[1:]:
                        if idx < valid_count:
                            self.mask_polygon_editor.select_polygon(idx, additive=True)
            elif prev_single is not None and prev_single < valid_count:
                self.mask_polygon_editor.select_polygon(prev_single)
                restored = True

            if restored and prev_vertex is not None:
                if (
                    self.mask_polygon_editor.selection.primary is not None
                    and prev_vertex
                    < len(
                        self.mask_polygons[self.mask_polygon_editor.selection.primary]
                    )
                ):
                    self.mask_polygon_editor.selected_vertex = prev_vertex
                    self.mask_polygon_editor.redraw()

            self._render_mask_polygons()

        self._update_box_list(refresh_ui=False)
        self._update_polygon_list(refresh_ui=False)
        self._refresh_mask_overlay()
        self._update_tool_buttons_state()

    def load_mask_polygons(self):
        """Load polygons from image masks, YOLO segmentation, or VOC."""
        if not self.image_files:
            return

        fname = self.image_files[self.current_image_idx]
        ann_files = find_source_annotation_files(fname, self.dataset_path)

        all_polygons = []
        all_polygon_labels = []

        # Priority 1: Load from YOLO segmentation .txt file
        if "YOLO_SEG" in ann_files:
            try:
                file_path = ann_files["YOLO_SEG"][0]
                if self.original_image:
                    iw, ih = self.original_image.size
                    _, _, polygons, polygon_labels = load_yolo_annotations(
                        file_path, iw, ih, self.class_labels, self.labels_from_dataset
                    )
                    all_polygons.extend(polygons)
                    all_polygon_labels.extend(polygon_labels)
            except Exception as e:
                print(f"Error loading YOLO segmentation: {e}")

        # Priority 2: Load from VOC
        if "VOC_SEG" in ann_files and not all_polygons:
            try:
                xml_path = ann_files.get("VOC", ("", ""))[0]
                mask_path = ann_files["VOC_SEG"][0]
                _, _, polygons, polygon_labels = load_voc_annotations(
                    xml_path, mask_path
                )
                all_polygons.extend(polygons)
                all_polygon_labels.extend(polygon_labels)
            except Exception as e:
                print(f"Error loading VOC polygons: {e}")

        # Priority 3: Load from COCO
        if "COCO_SEG" in ann_files and not all_polygons:
            try:
                file_path = ann_files["COCO_SEG"][0]
                _, _, polygons, polygon_labels = load_coco_annotations(file_path, fname)
                all_polygons.extend(polygons)
                all_polygon_labels.extend(polygon_labels)
            except Exception as e:
                print(f"Error loading COCO polygons: {e}")

        # Priority 4: Convert from image mask (fallback)
        if "IMAGE_MASK" in ann_files and not all_polygons:
            try:
                if self.current_mask is None:
                    self._load_current_mask(fname)
                    if self.current_mask:
                        self._prepare_mask_overlay()

                if self.current_mask:
                    self.mask_available = True
                    mask_array = np.array(self.current_mask)
                    polygons = polygons_from_mask(
                        mask_array=mask_array,
                        min_area=int_var(self.polygon_min_area_var, 0),
                        simplify_factor=float_var(self.polygon_detail_var, 0.0007),
                    )

                    if polygons:
                        all_polygons = normalize_polygons(polygons)
                        all_polygon_labels = ["" for _ in range(len(all_polygons))]
            except Exception as e:
                print(f"Error converting image mask: {e}")

        # Apply polygons if found
        if all_polygons:
            all_polygons = normalize_polygons(all_polygons)
            if len(all_polygon_labels) < len(all_polygons):
                all_polygon_labels.extend(
                    ["" for _ in range(len(all_polygons) - len(all_polygon_labels))]
                )
            elif len(all_polygon_labels) > len(all_polygons):
                all_polygon_labels = all_polygon_labels[: len(all_polygons)]

            slot_key = "__loaded__"

            existing_polys = list(self.mask_polygons)
            existing_labels = list(self.mask_polygon_labels)
            existing_ids = list(self.mask_polygon_instance_ids)
            self._ensure_polygon_source_count(len(existing_polys))
            existing_sources = list(self.polygon_sources)

            if len(existing_ids) < len(existing_polys):
                existing_ids.extend([0] * (len(existing_polys) - len(existing_ids)))

            kept_polys = []
            kept_labels = []
            kept_ids = []
            kept_sources = []
            for poly, lbl, iid, src in zip(
                existing_polys, existing_labels, existing_ids, existing_sources
            ):
                if src == slot_key:
                    continue
                kept_polys.append(poly)
                kept_labels.append(lbl)
                kept_ids.append(iid)
                kept_sources.append(src)

            combined_polys = kept_polys + all_polygons
            combined_labels = kept_labels + all_polygon_labels
            combined_ids = kept_ids + [0] * len(all_polygons)
            combined_sources = kept_sources + [slot_key] * len(all_polygons)

            self.mask_polygons = combined_polys
            self.mask_polygon_labels = combined_labels
            self.mask_polygon_instance_ids = combined_ids
            self.polygon_sources = combined_sources

            if self.mask_polygon_editor:
                self.mask_polygon_editor.reset(
                    self.mask_polygons, self.mask_polygon_labels
                )
                self._render_mask_polygons()

            self._store_polygons_for_current_image(
                self.mask_polygons, self.mask_polygon_labels, refresh_ui=False
            )
            self._refresh_mask_overlay()
            self.status_var.set(f"Loaded {len(all_polygons)} polygon(s)")
            self._update_tool_buttons_state()
        else:
            messagebox.showinfo(
                "Mask Polygons",
                "No mask or segmentation data available for this image.",
            )

    def _load_current_mask(self, fname):
        mask_path = find_image_mask_path(fname, self.dataset_path)
        self.mask_available = bool(mask_path)
        self._ensure_mask_overlay_controller()
        if mask_path:
            orientation = getattr(self, "original_orientation", 1) or 1
            m = load_and_binarize_mask(
                mask_path,
                orientation,
                target_size=self.original_image.size if self.original_image else None,
                raw_size=getattr(self, "original_image_raw_size", None),
                corrected_image=self.original_image,
                image_path=os.path.join(self.dataset_path, fname),
                dataset_root=self.dataset_path,
            )
            # Resize mask to match the image size to keep polygons aligned
            if m and self.original_image and m.size != self.original_image.size:
                m = m.resize(self.original_image.size, Image.Resampling.NEAREST)
            self.current_mask = m
            if self.mask_overlay_controller:
                self.mask_overlay_controller.clear_cache()
            self.displayed_mask = None
        else:
            self.current_mask = None

        self._overlay_dirty = True
        self.session.display_state.current_mask = self.current_mask
        self._refresh_ui_state()

    def _render_mask_polygons(self):
        if not self.mask_polygon_editor:
            return
        self.mask_polygon_editor.redraw()
        self._raise_mask_polygons()

    def _raise_mask_polygons(self):
        if not self.mask_polygon_editor:
            return
        tag = self.mask_polygon_editor.annotation_tag
        if not tag:
            return
        if hasattr(self, "canvas_mask") and self.canvas_mask:
            self.canvas.tag_raise(tag, self.canvas_mask)
        else:
            self.canvas.tag_raise(tag)

    def _store_polygons_for_current_image(
        self,
        polygons: List[List[Tuple[int, int]]],
        labels: Optional[Sequence[str]] = None,
        refresh_ui: bool = True,
    ):
        if not self.image_files or self.current_image_idx >= len(self.image_files):
            return
        self.mask_polygons = polygons
        if labels is not None:
            self.mask_polygon_labels = list(labels)
        self._ensure_polygon_label_count()
        self.controller.set_polygons_for_current(
            self.mask_polygons, self.mask_polygon_labels
        )
        self._schedule_poly_list_update(refresh_ui=refresh_ui)

    def load_existing_boxes_from_file(self):
        """Manually load boxes from file if available."""
        if not self.image_files:
            return

        fname = self.image_files[self.current_image_idx]
        ann_files = find_source_annotation_files(fname, self.dataset_path)

        if not ann_files:
            messagebox.showinfo("Info", "No annotation files found for this image.")
            return

        try:
            all_boxes = []
            all_labels = []

            for fmt, (file_path, _) in ann_files.items():
                if fmt == "YOLO_BBOX":
                    if self.original_image:
                        iw, ih = self.original_image.size
                        boxes, labels, _, _ = load_yolo_annotations(
                            file_path,
                            iw,
                            ih,
                            self.class_labels,
                            self.labels_from_dataset,
                        )
                        all_boxes.extend(boxes)
                        all_labels.extend(labels)

                elif fmt == "COCO":
                    boxes, labels, _, _ = load_coco_annotations(file_path, fname)
                    all_boxes.extend(boxes)
                    all_labels.extend(labels)

                elif fmt == "VOC":
                    boxes, labels, _, _ = load_voc_annotations(
                        file_path
                    )  # Get only boxes
                    all_boxes.extend(boxes)
                    all_labels.extend(labels)

            if all_boxes:
                bbox = image_bbox(self.canvas, self.canvas_image)
                if bbox != (0, 0, 0, 0):
                    ix, iy = bbox[0], bbox[1]
                    scaled = scale_boxes_to_display(
                        all_boxes, (ix, iy), self.scale_factor
                    )
                    scores = [None for _ in scaled]
                    self.box_editor.set_boxes(scaled, all_labels, scores=scores)
                    self._store_scores_for_current(scores)
                    self.session.sync_editor_to_state(scaled, all_labels)
                    self.status_var.set(f"Loaded {len(all_boxes)} box(es)")
            else:
                messagebox.showinfo("Info", "No boxes found in annotation files.")
        except Exception as e:
            messagebox.showerror("Error", f"Error loading boxes: {e}")

        self._update_box_list(refresh_ui=False)
        self._update_tool_buttons_state()

    def _update_tool_buttons_state(self):
        """Update state of tool buttons based on current image context."""
        if not self.image_files:
            self.btn_load_boxes.configure(state="disabled")
            self.btn_gen_mask.configure(state="disabled")
            self.btn_clear.configure(state="disabled")
            self.btn_filter.configure(state="disabled")
            self.clear_boxes_checkbox.configure(state="disabled")
            self.clear_masks_checkbox.configure(state="disabled")
            self.filter_boxes_checkbox.configure(state="disabled")
            self.filter_masks_checkbox.configure(state="disabled")
            return

        fname = self.image_files[self.current_image_idx]

        # Check for annotation file
        ann_files = self._get_ann_files_cached(fname)

        has_bbox_format = any(fmt in ann_files for fmt in ["YOLO_BBOX", "VOC", "COCO"])
        self.btn_load_boxes.configure(state="normal" if has_bbox_format else "disabled")

        has_polygon_format = any(
            fmt in ann_files
            for fmt in ["YOLO_SEG", "VOC_SEG", "COCO_SEG", "IMAGE_MASK"]
        )
        self.btn_load_masks.configure(
            state="normal" if has_polygon_format else "disabled"
        )

        # Check for mask
        mask_file = self._mask_file_cache.get(fname)
        if mask_file is None and fname not in self._mask_file_cache:
            mask_file = find_image_mask_path(fname, self.dataset_path)
            self._mask_file_cache[fname] = mask_file
        self.btn_gen_mask.configure(state="normal" if mask_file else "disabled")
        self.mask_available = mask_file

        ai_ready = bool(self.ai_config.get("model"))
        self.btn_gen_model.configure(state="normal" if ai_ready else "disabled")
        self.btn_manual.configure(state="normal" if self.original_image else "disabled")
        if hasattr(self, "manual_tool") and self.manual_tool:
            self.manual_tool.set_prompt_points_enabled(
                is_sam_model_selected(self.ai_config)
            )

        # Check for existing boxes
        has_boxes = bool(self.box_editor and self.box_editor.boxes)
        mask_polys = []
        if self.mask_polygon_editor:
            mask_polys = self.mask_polygon_editor.get_polygons()
        else:
            mask_polys = self.mask_polygons
        has_masks = bool(mask_polys)
        has_targets = has_boxes or has_masks
        self._allow_mask_export = has_masks
        state = "normal" if has_targets else "disabled"
        self.btn_clear.configure(state=state)
        self.btn_filter.configure(state=state)

        # Update checkbox states based on current image context
        if not has_boxes:
            self.clear_boxes_var.set(False)
        self.clear_boxes_checkbox.configure(state="normal" if has_boxes else "disabled")
        if not has_masks:
            self.clear_masks_var.set(False)
        self.clear_masks_checkbox.configure(state="normal" if has_masks else "disabled")
        if not has_boxes:
            self.filter_boxes_var.set(False)
        self.filter_boxes_checkbox.configure(
            state="normal" if has_boxes else "disabled"
        )
        if not has_masks:
            self.filter_masks_var.set(False)
        self.filter_masks_checkbox.configure(
            state="normal" if has_masks else "disabled"
        )

        self._schedule_ui_refresh()

    def manual_draw_boxes(self):
        if not self.original_image:
            messagebox.showwarning(
                "Manual Annotation", "Load an image before manual drawing."
            )
            return

        if not self.image_files:
            return

        boxes, _ = self._get_image_boxes_and_labels()
        polygons, _ = self.controller.get_polygons_for_current()

        if not hasattr(self, "manual_tool"):
            self.manual_tool = ManualAnnotationTool(self)
        self.manual_tool.set_state_callback(self._on_manual_state_change)

        if self.manual_tool.active:
            self.manual_tool.deactivate()
        else:
            self.manual_tool.prepare_session(
                initial_boxes=boxes,
                initial_polygons=polygons,
                callback=lambda result: self._on_manual_annotation_result(result),
            )

    def generate_boxes(self):
        if not self.image_files:
            return
        fname = self.image_files[self.current_image_idx]
        path = os.path.join(self.dataset_path, fname)

        mask_path = find_image_mask_path(fname, self.dataset_path)
        if not mask_path:
            messagebox.showinfo("Info", "No mask found")
            return

        try:
            _, mask = load_image_and_mask_cached(
                path, mask_path
            )
            if mask is None:
                return
            boxes = mask_to_boxes(
                mask,
                split_connected_components=self.split_components_var.get(),
                connectivity=int_var(self.cc_connectivity_var, 0),
                min_component_area=int_var(self.min_cc_area_var, 0),
                gap_closing=int_var(self.gap_closing_var, 8),
            )

            bbox = image_bbox(self.canvas, self.canvas_image)
            if bbox == (0, 0, 0, 0):
                return
            ix, iy = bbox[0], bbox[1]
            scaled = scale_boxes_to_display(boxes, (ix, iy), self.scale_factor)

            # Preserve manual boxes; strip previous mask-generated boxes by value
            existing_boxes, existing_labels = self._current_boxes_and_labels()
            manual_boxes, manual_labels = self._strip_generated_boxes(
                existing_boxes, existing_labels
            )

            # Filter out boxes that exactly match existing manual boxes (image coords)
            manual_image_boxes = self._display_boxes_to_image_boxes(manual_boxes)

            filtered_boxes = []
            filtered_scaled = []
            for img_box, disp_box in zip(boxes, scaled):
                if box_matches_any(img_box, manual_image_boxes):
                    continue
                filtered_boxes.append(img_box)
                filtered_scaled.append(disp_box)

            labels_generated = ["" for _ in filtered_scaled]

            combined_boxes = manual_boxes + filtered_scaled
            combined_labels = manual_labels + labels_generated

            self.mask_generated_boxes = filtered_scaled
            self.mask_generated_labels = labels_generated
            self.mask_generated_image_boxes = filtered_boxes

            scores = [None for _ in combined_boxes]
            self.box_editor.set_boxes(combined_boxes, combined_labels, scores=scores)
            self._store_scores_for_current(scores)
            self.session.sync_editor_to_state(combined_boxes, combined_labels)
            self._update_box_list(refresh_ui=False)
            if len(filtered_boxes) == 1:
                self.status_var.set(f"Generated 1 box")
            else:
                self.status_var.set(f"Generated {len(filtered_boxes)} boxes")
            self._update_tool_buttons_state()
        except Exception as e:
            messagebox.showerror("Error", str(e))

    def _apply_boxes_to_editor(
        self,
        record_history: bool = False,
        reset_history: bool = False,
        force_apply: bool = False,
    ):
        if not self.box_editor or not self.canvas_image:
            return

        prev_primary = self.box_editor.selection.primary
        prev_multi = self.box_editor.get_selected_indices()

        scaled, labels = self.session.apply_boxes_from_state()
        scores = self._get_scores_for_current(len(scaled))
        if scaled:
            current_boxes, current_labels = self.box_editor.get_boxes()
            current_scores = (
                self.box_editor.get_scores()
                if hasattr(self.box_editor, "get_scores")
                else []
            )
            if (
                (not force_apply)
                and scaled == current_boxes
                and labels == current_labels
                and current_scores == scores
            ):
                return

            # Record empty -> non-empty transitions for first box addition.
            if record_history and not self.box_editor.boxes:
                self.box_editor.record_history()

            self.box_editor.set_boxes(
                scaled, labels, scores=scores, record_history=record_history
            )
            self.box_sources = [""] * len(scaled)
            self._store_scores_for_current(scores)

            restored = False
            if prev_multi:
                first = prev_multi[0]
                if first is not None and first < len(self.box_editor.boxes):
                    self.box_editor.select_box(first)
                    restored = True
                    for idx in prev_multi[1:]:
                        if idx < len(self.box_editor.boxes):
                            self.box_editor.select_box(idx, additive=True)
            elif prev_primary is not None and prev_primary < len(self.box_editor.boxes):
                self.box_editor.select_box(prev_primary)
                restored = True

            if not restored:
                pass
        else:
            self.box_editor.clear_boxes(record_history=record_history)
            self.box_sources = []
            self._clear_scores_for_current()

        if reset_history:
            self.box_editor.clear_history()

    def _on_manual_annotation_result(self, result: AnnotationResult):
        boxes = result.get("boxes", [])
        labels = result.get("labels", [])
        box_prompt_labels = result.get("box_prompt_labels")
        polygons = result.get("polygons", [])
        polygon_labels = result.get("polygon_labels")
        polygon_labels = (
            list(polygon_labels)
            if polygon_labels is not None
            else list(self.mask_polygon_labels)
        )

        # Ensure label count matches boxes
        if len(labels) != len(boxes):
            if len(labels) < len(boxes):
                labels.extend(["" for _ in range(len(boxes) - len(labels))])
            else:
                labels = labels[: len(boxes)]

        prev_boxes, prev_labels = self.controller.get_boxes_for_current()
        prev_polys, prev_poly_labels = self.controller.get_polygons_for_current()

        normalized_polygons = normalize_polygons(polygons)
        normalized_labels = list(polygon_labels[: len(normalized_polygons)])
        if len(normalized_labels) < len(normalized_polygons):
            normalized_labels.extend(
                ["" for _ in range(len(normalized_polygons) - len(normalized_labels))]
            )

        boxes_changed = (prev_boxes != boxes) or (prev_labels != labels)
        polys_changed = (prev_polys != normalized_polygons) or (
            prev_poly_labels != normalized_labels
        )

        if boxes_changed:
            self.controller.set_boxes_for_current(boxes, labels)
            entry = self.controller.current_entry()
            if entry is not None:
                entry.ensure_label_lengths()
                for idx in range(len(entry.boxes)):
                    entry.box_provenance[idx] = AnnotationProvenance(
                        origin="manual", ai_assisted=False,
                        human_modified=False, human_confirmed=True,
                    )
            self._store_scores_for_current([None for _ in boxes])
            self._apply_boxes_to_editor(record_history=True)
            if (
                box_prompt_labels is not None
                and self.box_editor
                and hasattr(self.box_editor, "set_prompt_labels")
            ):
                self.box_editor.set_prompt_labels(box_prompt_labels)

        if polys_changed:
            self.mask_polygons = normalized_polygons
            self.mask_polygon_labels = list(normalized_labels)
            self.mask_polygon_instance_ids = [0] * len(self.mask_polygons)
            self.polygon_sources = [""] * len(self.mask_polygons)
            self.controller.set_polygons_for_current(
                self.mask_polygons, self.mask_polygon_labels
            )
            entry = self.controller.current_entry()
            if entry is not None:
                entry.ensure_label_lengths()
                for idx in range(len(entry.polygons)):
                    entry.polygon_provenance[idx] = AnnotationProvenance(
                        origin="manual", ai_assisted=False,
                        human_modified=False, human_confirmed=True,
                    )

            if self.mask_polygon_editor:
                self.mask_polygon_editor.reset(self.mask_polygons)
                self._render_mask_polygons()

        self._update_polygon_list(refresh_ui=False)
        self._update_box_list(refresh_ui=False)
        self._update_tool_buttons_state()

        if self.manual_tool and getattr(self.manual_tool, "active", False):
            active_tool = getattr(self.manual_tool, "active_tool", "box")
            self._on_manual_state_change(True, active_tool)
        else:
            self.status_var.set("Manual annotations applied")

    def _ensure_polygon_label_count(self):
        """Keep polygon label list aligned with current polygons."""
        if len(self.mask_polygon_labels) < len(self.mask_polygons):
            self.mask_polygon_labels.extend(
                [
                    ""
                    for _ in range(
                        len(self.mask_polygons) - len(self.mask_polygon_labels)
                    )
                ]
            )
        elif len(self.mask_polygon_labels) > len(self.mask_polygons):
            self.mask_polygon_labels = self.mask_polygon_labels[
                : len(self.mask_polygons)
            ]

        if len(self.mask_polygon_instance_ids) < len(self.mask_polygons):
            self.mask_polygon_instance_ids.extend(
                [0] * (len(self.mask_polygons) - len(self.mask_polygon_instance_ids))
            )
        elif len(self.mask_polygon_instance_ids) > len(self.mask_polygons):
            self.mask_polygon_instance_ids = self.mask_polygon_instance_ids[
                : len(self.mask_polygons)
            ]

    def _ensure_box_source_count(self, count: int) -> None:
        if len(self.box_sources) < count:
            self.box_sources.extend([""] * (count - len(self.box_sources)))
        elif len(self.box_sources) > count:
            self.box_sources = self.box_sources[:count]

    def _ensure_polygon_source_count(self, count: int) -> None:
        if len(self.polygon_sources) < count:
            self.polygon_sources.extend([""] * (count - len(self.polygon_sources)))
        elif len(self.polygon_sources) > count:
            self.polygon_sources = self.polygon_sources[:count]

    def _selected_box_indices(self) -> List[int]:
        if not self.box_editor:
            return []
        indices: List[int] = []
        if hasattr(self.box_editor, "get_selected_indices"):
            try:
                indices = list(self.box_editor.get_selected_indices())
            except Exception:
                indices = []
        if not indices and self.box_editor.selection.primary is not None:
            indices = [self.box_editor.selection.primary]
        return [idx for idx in indices if idx is not None]

    def _selected_polygon_indices(self) -> List[int]:
        if not self.mask_polygon_editor:
            return []
        if self.mask_polygon_editor.selection.items:
            return self.mask_polygon_editor.selection.sorted_items()
        if self.mask_polygon_editor.selection.primary is not None:
            return [self.mask_polygon_editor.selection.primary]
        return []

    def _selection_target(self) -> Optional[str]:
        if (
            self._active_selection_kind == "polygon"
            and self._selected_polygon_indices()
        ):
            return "polygon"
        if self._active_selection_kind == "box" and self._selected_box_indices():
            return "box"
        if self._selected_polygon_indices():
            return "polygon"
        if self._selected_box_indices():
            return "box"
        return None

    def _update_label_from_selection(self):
        selected_boxes = self._selected_box_indices()
        selected_polys = self._selected_polygon_indices()
        if selected_boxes and selected_polys:
            _, box_labels = self._current_boxes_and_labels()
            self._ensure_polygon_label_count()
            selected_labels = set()
            selected_labels.update(
                box_labels[i] if i < len(box_labels) else "" for i in selected_boxes
            )
            selected_labels.update(
                self.mask_polygon_labels[i] if i < len(self.mask_polygon_labels) else ""
                for i in selected_polys
            )
            self.label_var.set(
                selected_labels.pop() if len(selected_labels) == 1 else ""
            )
            return

        target = self._selection_target()
        if target == "box":
            _, labels = self._current_boxes_and_labels()
            idxs = self._selected_box_indices()
            if not idxs:
                self.label_var.set("")
                return
            selected_labels = {labels[i] if i < len(labels) else "" for i in idxs}
            self.label_var.set(
                selected_labels.pop() if len(selected_labels) == 1 else ""
            )
        elif target == "polygon":
            self._ensure_polygon_label_count()
            idxs = self._selected_polygon_indices()
            if not idxs:
                self.label_var.set("")
                return
            selected_labels = {
                self.mask_polygon_labels[i] if i < len(self.mask_polygon_labels) else ""
                for i in idxs
            }
            self.label_var.set(
                selected_labels.pop() if len(selected_labels) == 1 else ""
            )
        else:
            self.label_var.set("")

    def _remove_selected_prompt_boxes(self) -> int:
        if not self.box_editor:
            return 0
        removed = self.box_editor.delete_selected()
        if removed:
            self._reconcile_scores_with_boxes()
            boxes, labels = self.box_editor.get_boxes()
            self.session.sync_editor_to_state(boxes, labels)
            self._update_box_list(refresh_ui=False)
            self._update_tool_buttons_state()
        return removed

    def _apply_label_to_polygons(self, label: str):
        indices = self._selected_polygon_indices()
        if not indices:
            return
        self._ensure_polygon_label_count()
        for idx in indices:
            if 0 <= idx < len(self.mask_polygon_labels):
                self.mask_polygon_labels[idx] = label
        self.controller.set_polygons_for_current(
            self.mask_polygons, self.mask_polygon_labels
        )
        self._update_polygon_list()

    def _remove_polygon_labels(self, indices: Sequence[int]):
        if not indices:
            return
        for idx in sorted(indices, reverse=True):
            if 0 <= idx < len(self.mask_polygon_labels):
                self.mask_polygon_labels.pop(idx)
        self._ensure_polygon_label_count()

    def open_settings(self, tab: str = "Mask"):
        mask_available = self._mask_overlay_available()
        if self._settings_window and self._settings_window.window.winfo_exists():
            self._settings_window.set_mask_available(mask_available)
            self._settings_window.show(tab)
            return

        self._settings_window = SettingsWindow(
            self.root,
            self.ai_config,
            mask_available=mask_available,
            split_components_var=self.split_components_var,
            cc_connectivity_var=self.cc_connectivity_var,
            min_cc_area_var=self.min_cc_area_var,
            gap_closing_var=self.gap_closing_var,
            polygon_detail_var=self.polygon_detail_var,
            polygon_min_area_var=self.polygon_min_area_var,
            initial_tab=tab,
            on_apply=self._on_settings_applied,
            on_close=self._on_settings_window_closed,
        )

    def _on_settings_applied(self, _config: dict | None = None):
        """Reload the AI runner after settings are applied."""
        previous_config = copy.deepcopy(
            getattr(self, "_ai_runner_config", None) or self.ai_config
        )
        previous_ready = self._ai_runner_ready
        self.status_var.set("Reloading AI model with new parameters...")
        self._ai_runner_ready = False
        self._update_tool_buttons_state()

        def _worker():
            runner = None
            error = None
            try:
                runner = self._ensure_ai_runner()
            except Exception as exc:
                error = exc
                self.ai_config.clear()
                self.ai_config.update(previous_config)

            def _finish():
                self._ai_runner_ready = previous_ready if error else runner is not None
                if error:
                    messagebox.showerror(
                        "Model Reload Error", f"Failed to reload model: {error}"
                    )
                else:
                    self.status_var.set("AI model reloaded with new parameters.")
                self._update_ai_info_display()
                self._update_tool_buttons_state()

            self.root.after(0, _finish)

        threading.Thread(target=_worker, daemon=True).start()

    def _on_settings_window_closed(self):
        self._settings_window = None

    def _set_ai_inference_state(self, running: bool, message: str | None = None):
        self._ai_inference_in_progress = running
        if running:
            if message:
                self.status_var.set(message)
            self.progress_var.set("Running...")
            if hasattr(self, "ai_progress"):
                self.ai_progress.configure(mode="indeterminate")
                if not self.ai_progress.winfo_ismapped():
                    self.ai_progress.pack(
                        side="right", padx=(0, 10), before=self.progress_label
                    )
                self.ai_progress.start()
            if hasattr(self, "btn_gen_model"):
                self.btn_gen_model.configure(state="disabled")
            if hasattr(self, "predict_btn"):
                self.predict_btn.configure(state="disabled")
            if hasattr(self, "btn_manual"):
                self.btn_manual.configure(state="disabled")
            if hasattr(self, "prev_btn"):
                self.prev_btn.configure(state="disabled")
            if hasattr(self, "next_btn"):
                self.next_btn.configure(state="disabled")
            if hasattr(self, "_nav_state"):
                self._nav_state["can_prev"] = None
                self._nav_state["can_next"] = None
        else:
            if hasattr(self, "ai_progress"):
                self.ai_progress.stop()
                self.ai_progress.pack_forget()
                self.ai_progress.configure(mode="indeterminate")
                self.ai_progress._indeterminate_value = 0
                self.ai_progress._draw()
            self._update_labeled_progress()
            self._update_tool_buttons_state()

    def _run_ai_inference(self, status_text, infer_fn, on_success):
        if self._ai_inference_in_progress:
            messagebox.showinfo("Please Wait", "AI inference is already running.")
            return

        self._set_ai_inference_state(True, status_text)

        def _worker():
            prediction = None
            error = None
            try:
                prediction = infer_fn()
            except Exception as exc:
                error = exc

            def _finish():
                self._set_ai_inference_state(False)
                if error:
                    messagebox.showerror("AI Error", f"{error}")
                    return
                on_success(prediction)

            self.root.after(0, _finish)

        threading.Thread(target=_worker, daemon=True).start()

    def _warn_no_detection(
        self, label: Optional[str] = None, reason: Optional[str] = None
    ) -> None:
        min_area = min_area_px2(self.ai_config)
        model_params = self.ai_config.get("model_params", {})
        thresholds = ai_score_threshold(self.ai_config, model_params)
        threshold_text = ", ".join(f"{name} {value:.2f}" for name, value in thresholds)
        label_part = f" for '{label}'" if label else ""

        if reason == "min_area" and min_area > 0:
            messagebox.showwarning(
                "Not Detected",
                f"No objects detected{label_part} after min area filtering. Try reducing min area (current: {min_area} px^2).",
            )
            return

        if reason == "threshold":
            if threshold_text:
                messagebox.showwarning(
                    "Not Detected",
                    f"No objects detected{label_part}. Try reducing {threshold_text}.",
                )
                return
            messagebox.showwarning(
                "Not Detected",
                f"No objects detected{label_part}. Try reducing the model thresholds.",
            )
            return

        if reason == "label" and label:
            message = f"No objects detected for label '{label}'."
            hints = []
            if min_area > 0:
                hints.append(f"min area {min_area} px^2")
            if threshold_text:
                hints.append(threshold_text)
            if hints:
                message += " Try reducing " + " or ".join(hints) + "."
            messagebox.showinfo("Not Detected", message)
            return

        message = f"No objects detected{label_part}. The model might not detect anything in this image."
        hints = []
        if min_area > 0:
            hints.append(f"min area {min_area} px^2")
        if threshold_text:
            hints.append(threshold_text)
        if hints:
            message += " Try reducing " + " or ".join(hints) + "."
        messagebox.showinfo("Not Detected", message)

    def _on_predict_clicked(self):
        if not self.image_files or not self.original_image:
            messagebox.showwarning(
                "No Image", "Load an image before running prediction."
            )
            return

        label = self.label_var.get().strip()
        has_box_selection = bool(self._selected_box_indices())
        box_label = self._selected_box_label() if has_box_selection else ""
        effective_label = label or box_label
        pos_points = []
        neg_points = []
        mask_prompt = None
        has_point_prompt = False
        has_mask_prompt = False
        prompt_kind = prompt_model_kind(self.ai_config)
        is_sam_family = prompt_kind == "sam"
        is_yoloe_family = prompt_kind == "yoloe"

        if is_sam_family:
            mask_prompt = self._mask_prompt_selection()
            has_mask_prompt = mask_prompt is not None
            if getattr(self, "manual_tool", None):
                pos_points, neg_points = self.manual_tool.get_prompt_points()
                has_point_prompt = bool(pos_points or neg_points)

        if (
            not effective_label
            and not has_box_selection
            and not has_point_prompt
            and not has_mask_prompt
        ):
            messagebox.showwarning(
                "Selection Required",
                "Select a label, box, points, or a mask polygon before running prediction.",
            )
            return

        if not self.ai_config.get("model"):
            messagebox.showinfo(
                "AI Model Required", "Configure an AI model before running prediction."
            )
            self.open_ai_model_config()
            return

        descriptor = find_model_descriptor(
            self.ai_config["category"], self.ai_config["model"]
        )
        if descriptor is None:
            messagebox.showerror(
                "Unsupported Model", "The selected model is not available."
            )
            return

        try:
            runner = self._ensure_ai_runner()
        except Exception as exc:
            self._ai_runner_ready = False
            self._refresh_ui_state()
            messagebox.showerror("Model Load Error", f"Failed to load model: {exc}")
            return

        if runner is None:
            messagebox.showinfo(
                "Model Unsupported", "No runner exists for the chosen AI model."
            )
            return

        if not is_promptable_model_selected(self.ai_config) and not label:
            messagebox.showwarning("Label Required", "Select a label for this model.")
            return

        prompt = None
        sam_version = None
        if is_sam_family:
            sam_version = runner.sam_version
            if sam_version == 3 and has_mask_prompt:
                messagebox.showinfo(
                    "SAM 3 Restriction",
                    "SAM 3 does not support mask prompts. Use boxes, points, or text.",
                )
                has_mask_prompt = False
                mask_prompt = None

            if prompt is None and has_mask_prompt:
                prompt = SAMPrompt(mask=mask_prompt)

            if has_mask_prompt and prompt is not None:
                prompt.mask = mask_prompt

            if has_box_selection:
                prompt = self._box_prompt_from_selection(effective_label)

            if prompt is None and has_point_prompt:
                prompt = SAMPrompt()

            # SAM1/2 do NOT accept text prompts
            if prompt is None and effective_label:
                if sam_version in (1, 2):
                    messagebox.showwarning(
                        "SAM v1/v2 Restriction",
                        "SAM v1/v2 do not support text prompts. Select a box, or add SAM prompt points (or use SAM 3).",
                    )
                    return
                prompt = SAMPrompt(text_prompt=effective_label)
            if prompt is None:
                messagebox.showwarning(
                    "Prompt Required",
                    "Select a box, enter a label, or add SAM prompt points to build a SAM prompt.",
                )
                return
            if has_point_prompt:
                prompt.positive_points = list(pos_points)
                prompt.negative_points = list(neg_points)
            if sam_version == 3 and effective_label and not prompt.text_prompt:
                prompt.text_prompt = effective_label
        elif is_yoloe_family:
            if has_box_selection:
                prompt = self._box_prompt_from_selection(effective_label)

            if prompt is None and effective_label:
                prompt = SAMPrompt(text_prompt=effective_label)

            if prompt is None:
                messagebox.showwarning(
                    "Prompt Required",
                    "Select one or more boxes or enter a text prompt for YOLO26-E.",
                )
                return

            prompt.positive_points = []
            prompt.negative_points = []
            prompt.mask = None
            prompt.box_prompt_labels = []

        def _infer():
            runner = self._ensure_ai_runner()
            if runner is None:
                raise RuntimeError("No runner exists for the chosen AI model.")
            if prompt:
                return runner.prompt_predict(self.original_image, prompt)
            return runner.predict(self.original_image)

        def _handle(prediction):
            if not prediction or (not prediction.boxes and prediction.mask is None):
                model_params = self.ai_config.get("model_params", {})
                thresholds = ai_score_threshold(self.ai_config, model_params)
                reason = (
                    "threshold"
                    if any(value >= 0.6 for _, value in thresholds)
                    else None
                )
                self._warn_no_detection(
                    label=effective_label or label or None, reason=reason
                )
                return

            label_hint = effective_label or label or None
            if is_sam_family:
                if prediction.mask is not None:
                    if not filter_prediction_by_polygon_area(
                        self.ai_config, prediction
                    ):
                        self._warn_no_detection(label=label_hint, reason="min_area")
                        return
                if sam_version == 3 and prediction.mask is not None:
                    mask_array = normalize_mask_values(
                        prediction.mask, preserve_instances=True
                    )
                    if mask_array is not None:
                        min_area = min_area_px2(self.ai_config)
                        boxes_from_mask = mask_to_boxes(
                            mask_array,
                            split_connected_components=True,
                            min_component_area=min_area,
                        )
                        if boxes_from_mask:
                            prediction.boxes = boxes_from_mask
                            if prediction.scores:
                                prediction.scores = prediction.scores[
                                    : len(prediction.boxes)
                                ]
                if not prediction.boxes:
                    model_params = self.ai_config.get("model_params", {})
                    thresholds = ai_score_threshold(self.ai_config, model_params)
                    reason = (
                        "threshold"
                        if any(value >= 0.6 for _, value in thresholds)
                        else None
                    )
                    self._warn_no_detection(label=label_hint, reason=reason)
                    return
                if effective_label:
                    prediction.labels = [effective_label for _ in prediction.boxes]
            elif is_yoloe_family:
                if prediction.mask is not None:
                    if not filter_prediction_by_polygon_area(
                        self.ai_config, prediction
                    ):
                        self._warn_no_detection(label=label_hint, reason="min_area")
                        return
                else:
                    min_area = min_area_px2(self.ai_config)
                    if min_area > 0 and not has_box_meeting_min_area(
                        prediction.boxes, min_area
                    ):
                        self._warn_no_detection(label=label_hint, reason="min_area")
                        return

                if not prediction.boxes:
                    model_params = self.ai_config.get("model_params", {})
                    thresholds = ai_score_threshold(self.ai_config, model_params)
                    reason = (
                        "threshold"
                        if any(value >= 0.6 for _, value in thresholds)
                        else None
                    )
                    self._warn_no_detection(label=label_hint, reason=reason)
                    return
            else:
                filtered = filter_prediction_by_label(prediction, label)
                if not filtered or not filtered.boxes:
                    self._warn_no_detection(label=label, reason="label")
                    return
                filtered.labels = [label for _ in filtered.boxes]
                prediction = filtered

                if prediction.mask is not None:
                    if not filter_prediction_by_polygon_area(
                        self.ai_config, prediction
                    ):
                        self._warn_no_detection(label=label, reason="min_area")
                        return
                else:
                    min_area = min_area_px2(self.ai_config)
                    if min_area > 0 and not has_box_meeting_min_area(
                        prediction.boxes, min_area
                    ):
                        self._warn_no_detection(label=label, reason="min_area")
                        return

            if has_box_selection:
                self._remove_selected_prompt_boxes()

            slot_key = effective_label or "__sam__"
            if is_yoloe_family:
                slot_key = effective_label or "__yoloe__"
            elif not is_sam_family:
                slot_key = label

            if not self._display_prediction_boxes(
                prediction, descriptor, append=True, slot_key=slot_key
            ):
                return
            self._apply_model_mask_prediction(
                prediction, append=True, slot_key=slot_key
            )

        self._run_ai_inference("Running Predict...", _infer, _handle)

    def _selected_box_label(self) -> str:
        if not self.box_editor:
            return ""
        _, labels = self._current_boxes_and_labels()
        idxs = self._selected_box_indices()
        selected = {labels[i] if i < len(labels) else "" for i in idxs}
        selected.discard("")
        return selected.pop() if len(selected) == 1 else ""

    def _on_auto_detect_clicked(self):
        """Run the configured AI model to populate boxes."""
        if not self.image_files:
            return

        if not self.ai_config.get("model"):
            messagebox.showinfo(
                "AI Model Required",
                "Configure an AI model before running auto-segmentation.",
            )
            self.open_ai_model_config()
            return

        if not self.original_image:
            messagebox.showwarning(
                "No Image", "Load an image before running the model."
            )
            return

        descriptor = find_model_descriptor(
            self.ai_config["category"], self.ai_config["model"]
        )
        if descriptor is None:
            messagebox.showerror(
                "Unsupported Model", "The selected model is not available."
            )
            return

        try:
            runner = self._ensure_ai_runner()
        except Exception as exc:
            messagebox.showerror("Model Load Error", f"Failed to load model: {exc}")
            return

        if runner is None:
            messagebox.showinfo(
                "Model Unsupported", "No runner exists for the chosen AI model."
            )
            return

        if is_sam_model_selected(self.ai_config):
            model_name = str(self.ai_config.get("model", ""))
            if "sam 3" in model_name.lower() or "sam3" in model_name.lower():
                messagebox.showinfo(
                    "SAM3 Auto-Detect",
                    "SAM3 doesn't support auto mask generation. Use prompts (box/point/text) instead.",
                )
                return

        def _infer():
            runner = self._ensure_ai_runner()
            if runner is None:
                raise RuntimeError("No runner exists for the chosen AI model.")
            return runner.predict(self.original_image)

        def _handle(prediction):
            if not prediction or (not prediction.boxes and prediction.mask is None):
                model_params = self.ai_config.get("model_params", {})
                thresholds = ai_score_threshold(self.ai_config, model_params)
                reason = (
                    "threshold"
                    if any(value >= 0.6 for _, value in thresholds)
                    else None
                )
                self._warn_no_detection(reason=reason)
                return

            if prediction.mask is not None:
                if not filter_prediction_by_polygon_area(self.ai_config, prediction):
                    self._warn_no_detection(reason="min_area")
                    return
            else:
                min_area = min_area_px2(self.ai_config)
                if min_area > 0 and not has_box_meeting_min_area(
                    prediction.boxes, min_area
                ):
                    self._warn_no_detection(reason="min_area")
                    return

            slot_key = "__auto__"
            if not self._display_prediction_boxes(
                prediction, descriptor, append=True, slot_key=slot_key
            ):
                return
            self._apply_model_mask_prediction(
                prediction, append=True, slot_key=slot_key
            )

        self._run_ai_inference("Running Auto-Detect (AI)...", _infer, _handle)

    def _display_prediction_boxes(
        self,
        prediction,
        descriptor,
        append: bool = False,
        slot_key: Optional[str] = None,
    ):
        """Populate the editor with the boxes generated by a prediction."""
        boxes = [[int(round(coord)) for coord in box] for box in prediction.boxes]
        if not boxes:
            messagebox.showinfo(
                "No Objects", "The AI model did not detect any objects."
            )
            return False

        min_area = min_area_px2(self.ai_config)
        if min_area > 0:
            kept_boxes = []
            kept_labels = []
            kept_scores = []
            has_labels = bool(prediction.labels)
            has_scores = bool(prediction.scores)
            for i, box in enumerate(boxes):
                x1, y1, x2, y2 = box
                area = max(0, x2 - x1) * max(0, y2 - y1)
                if area >= min_area:
                    kept_boxes.append(box)
                    if has_labels:
                        kept_labels.append(
                            prediction.labels[i] if i < len(prediction.labels) else ""
                        )
                    if has_scores:
                        kept_scores.append(
                            prediction.scores[i] if i < len(prediction.scores) else None
                        )
            boxes = kept_boxes
            if has_labels:
                prediction.labels = kept_labels
            if has_scores:
                prediction.scores = kept_scores

        labels = prediction.labels or []
        if len(labels) < len(boxes):
            labels = labels + [descriptor.name] * (len(boxes) - len(labels))
        labels = [str(label) for label in labels[: len(boxes)]]

        pred_scores: List[Optional[float]] = []
        if prediction.scores:
            pred_scores = [
                float(s) if s is not None else None
                for s in prediction.scores[: len(boxes)]
            ]

        if len(pred_scores) < len(boxes):
            pred_scores.extend([None] * (len(boxes) - len(pred_scores)))

        bbox = image_bbox(self.canvas, self.canvas_image)
        if bbox == (0, 0, 0, 0):
            messagebox.showwarning(
                "Canvas Error", "Unable to position boxes on the canvas."
            )
            return False

        ix, iy = bbox[0], bbox[1]
        scaled = scale_boxes_to_display(boxes, (ix, iy), self.scale_factor)
        added_count = len(scaled)

        if append and self.box_editor:
            current_boxes, current_labels = self.box_editor.get_boxes()
            current_scores = (
                self.box_editor.get_scores()
                if hasattr(self.box_editor, "get_scores")
                else []
            )

            self._ensure_box_source_count(len(current_boxes))
            current_sources = list(self.box_sources)

            if slot_key:
                kept_boxes = []
                kept_labels = []
                kept_scores = []
                kept_sources = []
                for box, lbl, score, src in zip(
                    current_boxes, current_labels, current_scores, current_sources
                ):
                    if src == slot_key:
                        continue
                    kept_boxes.append(box)
                    kept_labels.append(lbl)
                    kept_scores.append(score)
                    kept_sources.append(src)
                current_boxes, current_labels, current_scores, current_sources = (
                    kept_boxes,
                    kept_labels,
                    kept_scores,
                    kept_sources,
                )

            scaled = list(current_boxes) + list(scaled)
            labels = list(current_labels) + list(labels)
            pred_scores = list(current_scores) + list(pred_scores)

            if slot_key:
                self.box_sources = current_sources + [slot_key] * added_count
            else:
                self.box_sources = current_sources + [""] * added_count
        else:
            self.box_sources = (
                [slot_key] * added_count if slot_key else [""] * added_count
            )

        self.box_editor.set_boxes(scaled, labels, scores=pred_scores)
        self._store_scores_for_current(pred_scores)
        self.session.sync_editor_to_state(scaled, labels)
        entry = self.controller.current_entry()
        if entry is not None:
            entry.ensure_label_lengths()
            model_id, model_version = safe_model_id(self.ai_config)
            for idx in range(max(0, len(entry.boxes) - added_count), len(entry.boxes)):
                entry.box_provenance[idx] = AnnotationProvenance(origin="ai", ai_assisted=True, model_id=model_id, model_version=model_version, initial_score=pred_scores[idx - (len(entry.boxes) - added_count)] if idx - (len(entry.boxes) - added_count) < len(pred_scores) else None, human_confirmed=True)

        if self.canvas_image:
            canvas_bbox = image_bbox(self.canvas, self.canvas_image)
            if canvas_bbox != (0, 0, 0, 0):
                clamp_fn = getattr(self, "_clamp_mask_polygon_point", None)
                self.tool_manager.set_viewport(
                    self.canvas_image_bbox,
                    self.scale_factor,
                    clamp_fn,
                )

        self._update_box_list(refresh_ui=False)
        self._update_tool_buttons_state()

        size_code = self.ai_config.get("size", "")
        size_label = get_size_display(descriptor, size_code) if size_code else ""
        size_suffix = f" · {size_label}" if size_label else ""
        desc = f"{descriptor.name}{size_suffix} ({self.ai_config['weights']})"
        score_info = ""
        if prediction.scores:
            valid_scores = [s for s in prediction.scores if s is not None]
            if valid_scores:
                best_score = max(valid_scores)
                score_info = f" | confidences up to {best_score:.2f}"

        self.status_var.set(f"AI generated {len(boxes)} boxes with {desc}{score_info}")
        return True

    def _apply_model_mask_prediction(
        self, prediction, append: bool = False, slot_key: Optional[str] = None
    ) -> bool:
        """Apply model mask output to overlay + polygons."""
        if prediction.mask is None:
            return False

        mask_array = normalize_mask_values(prediction.mask, preserve_instances=True)
        raw_mask = np.asarray(prediction.mask)
        use_raw_for_labels = (
            is_sam_model_selected(self.ai_config)
            and prediction.labels
            and raw_mask.ndim == 2
            and np.issubdtype(raw_mask.dtype, np.integer)
        )
        mask_for_labels = raw_mask if use_raw_for_labels else mask_array
        if mask_array is None:
            return False

        existing_mask = None
        existing_polys = list(self.mask_polygons) if append else []
        existing_poly_labels = list(self.mask_polygon_labels) if append else []
        existing_ids = list(self.mask_polygon_instance_ids) if append else []
        existing_sources = list(self.polygon_sources) if append else []

        if append:
            self._ensure_polygon_source_count(len(existing_polys))
            existing_sources = list(self.polygon_sources)

        if append and self.current_mask is not None:
            existing_mask = normalize_mask_values(
                np.array(self.current_mask), preserve_instances=True
            )

        merged_mask = mask_array
        shifted_mask = mask_array
        if existing_mask is not None:
            max_id = int(existing_mask.max()) if existing_mask.size else 0
            if max_id > 0:
                shifted_mask = mask_array.astype(np.uint16, copy=True)
                shifted_mask[shifted_mask > 0] += max_id
            merged_mask = existing_mask.astype(np.uint16, copy=True)
            merged_mask[shifted_mask > 0] = shifted_mask[shifted_mask > 0]

        was_visible = self.mask_overlay_visible
        was_checked = (
            self.mask_overlay_var.get() if hasattr(self, "mask_overlay_var") else False
        )

        if not append:
            self._clear_mask_state()

        mode = "I;16" if mask_array.dtype == np.uint16 else "L"
        self.current_mask = Image.fromarray(merged_mask, mode=mode)
        self.session.display_state.current_mask = self.current_mask
        self.mask_available = True

        self._ensure_mask_overlay_controller()
        self._overlay_dirty = True
        self._prepare_mask_overlay()

        # Restore overlay toggle state
        self.mask_overlay_visible = was_visible or was_checked
        if hasattr(self, "mask_overlay_var"):
            self.mask_overlay_var.set(self.mask_overlay_visible)
        if self.mask_overlay_visible:
            self._show_mask_overlay()

        # Convert mask to polygons for editing/export (keep labels per instance)
        min_area = max(
            int_var(self.polygon_min_area_var, 0), min_area_px2(self.ai_config)
        )
        simplify_factor = float_var(self.polygon_detail_var, 0.0007)
        labels = [str(lbl) for lbl in (prediction.labels or [])]

        polygons, polygon_labels, polygon_instance_ids = polygons_from_instance_mask(
            mask_array=mask_for_labels,
            labels=labels,
            fallback_label="",
            min_area=min_area,
            simplify_factor=simplify_factor,
        )

        if polygons:
            if len(polygon_instance_ids) < len(polygons):
                polygon_instance_ids.extend(
                    [0] * (len(polygons) - len(polygon_instance_ids))
                )

            normalized = normalize_polygons(polygons)
            new_labels = polygon_labels[: len(normalized)]
            new_ids = polygon_instance_ids[: len(normalized)]

            if append and slot_key:
                kept_polys = []
                kept_labels = []
                kept_ids = []
                kept_sources = []
                for poly, lbl, iid, src in zip(
                    existing_polys, existing_poly_labels, existing_ids, existing_sources
                ):
                    if src == slot_key:
                        continue
                    kept_polys.append(poly)
                    kept_labels.append(lbl)
                    kept_ids.append(iid)
                    kept_sources.append(src)
                existing_polys = kept_polys
                existing_poly_labels = kept_labels
                existing_ids = kept_ids
                existing_sources = kept_sources

            if append:
                self.mask_polygons = existing_polys + normalized
                self.mask_polygon_labels = existing_poly_labels + new_labels
                self.mask_polygon_instance_ids = existing_ids + new_ids
                if slot_key:
                    self.polygon_sources = existing_sources + [slot_key] * len(
                        normalized
                    )
                else:
                    self.polygon_sources = existing_sources + [""] * len(normalized)
            else:
                self.mask_polygons = normalized
                self.mask_polygon_labels = new_labels
                self.mask_polygon_instance_ids = new_ids
                self.polygon_sources = (
                    [slot_key] * len(normalized) if slot_key else [""] * len(normalized)
                )

            if self.mask_polygon_editor:
                self._suppress_polygon_modified = True
                try:
                    self.mask_polygon_editor.reset(
                        self.mask_polygons, self.mask_polygon_labels
                    )
                    self._render_mask_polygons()
                finally:
                    self._suppress_polygon_modified = False

            self._store_polygons_for_current_image(
                self.mask_polygons, self.mask_polygon_labels, refresh_ui=False
            )
            entry = self.controller.current_entry()
            if entry is not None:
                entry.ensure_label_lengths()
                model_id, model_version = safe_model_id(self.ai_config)
                start = max(0, len(entry.polygons) - len(normalized))
                for idx in range(start, len(entry.polygons)):
                    entry.polygon_provenance[idx] = AnnotationProvenance(
                        origin="ai", ai_assisted=True, model_id=model_id,
                        model_version=model_version, human_confirmed=True,
                    )

        self._update_polygon_list(refresh_ui=False)
        self._update_tool_buttons_state()
        return True

    def _box_prompt_from_selection(self, label: str) -> SAMPrompt | None:
        if not self.box_editor or not self.canvas_image or not self.original_image:
            return None

        selected_idxs = self._selected_box_indices()
        if not selected_idxs:
            return None

        display_boxes, display_labels = self._current_boxes_and_labels()
        display_prompt_labels = []
        if self.box_editor and hasattr(self.box_editor, "get_prompt_labels"):
            display_prompt_labels = self.box_editor.get_prompt_labels()
        bbox = image_bbox(self.canvas, self.canvas_image)
        if bbox == (0, 0, 0, 0):
            return None

        use_prompt_labels = False
        box_prompt_labels = []
        if is_sam_model_selected(self.ai_config):
            model_name = str(self.ai_config.get("model", "")).lower()
            use_prompt_labels = ("sam3" in model_name) or ("sam 3" in model_name)

        scale = self.scale_factor or 1.0
        image_boxes = []
        box_labels = []
        for idx in selected_idxs:
            if idx >= len(display_boxes):
                continue
            converted = display_box_to_image(
                display_boxes[idx], bbox, scale, self.original_image.size
            )
            if not converted:
                continue
            image_boxes.append(converted)
            lbl = display_labels[idx] if idx < len(display_labels) else ""
            if not lbl and label:
                lbl = label
            box_labels.append(lbl)
            if use_prompt_labels:
                prompt_val = (
                    display_prompt_labels[idx]
                    if idx < len(display_prompt_labels)
                    else None
                )
                if prompt_val in (0, 1):
                    box_prompt_labels.append(int(prompt_val))
                else:
                    box_prompt_labels.append(1)

        if not image_boxes:
            return None

        prompt = SAMPrompt(
            boxes=image_boxes,
            box_labels=box_labels,
            box_prompt_labels=box_prompt_labels if use_prompt_labels else [],
        )
        if label:
            prompt.text_prompt = label
        else:
            label_candidates = [lbl for lbl in box_labels if lbl]
            if label_candidates:
                prompt.text_prompt = label_candidates[-1]
        return prompt

    def _mask_prompt_selection(self) -> Optional[np.ndarray]:
        if not self.mask_polygon_editor or not self.original_image:
            return None
        idxs = self._selected_polygon_indices()
        if not idxs:
            return None

        polygons = self.mask_polygon_editor.get_polygons()
        selected = [polygons[i] for i in idxs if i < len(polygons)]
        if not selected:
            return None

        if is_sam_model_selected(self.ai_config):
            runner = self._ai_runner
            if runner and hasattr(runner, "low_res_logits_for_instance"):
                self._ensure_polygon_label_count()
                for idx in idxs:
                    if idx < len(self.mask_polygon_instance_ids):
                        instance_id = self.mask_polygon_instance_ids[idx]
                        if instance_id:
                            logits = runner.low_res_logits_for_instance(instance_id)
                            if logits is not None:
                                return logits

        img_w, img_h = self.original_image.size
        mask = polygons_to_binary_mask(selected, img_w, img_h, output_value=1)
        if not np.any(mask):
            return None
        return mask

    def _display_boxes_to_image_boxes(
        self, display_boxes: List[List[int]]
    ) -> List[List[int]]:
        """Convert display-space boxes to image coordinates."""
        if not self.canvas_image or not self.original_image:
            return []
        if not display_boxes:
            return []

        bbox = image_bbox(self.canvas, self.canvas_image)
        if bbox == (0, 0, 0, 0):
            return []

        scale = self.scale_factor or 1.0
        return display_boxes_to_image(
            display_boxes, bbox, scale, self.original_image.size
        )

    def _get_image_boxes_and_labels(self) -> Tuple[List[List[int]], List[str]]:
        """Get current boxes and labels converted to image coordinates."""
        if not self.box_editor or not self.canvas_image or not self.original_image:
            return [], []

        display_boxes, display_labels = self._current_boxes_and_labels()
        if not display_boxes:
            return [], []

        bbox = image_bbox(self.canvas, self.canvas_image)
        if bbox == (0, 0, 0, 0):
            return [], []

        scale = self.scale_factor or 1.0
        image_boxes = []
        image_labels = []

        for box, label in zip(display_boxes, display_labels):
            converted = display_box_to_image(box, bbox, scale, self.original_image.size)
            if not converted:
                continue
            image_boxes.append(converted)
            image_labels.append(label)

        return image_boxes, image_labels

    def _get_box_prompt_labels(self) -> list[Optional[int]]:
        if not self.box_editor or not hasattr(self.box_editor, "get_prompt_labels"):
            return []
        return list(self.box_editor.get_prompt_labels())

    def open_ai_model_config(self):
        self._ai_model_window = AIModelConfigWindow(
            self.root, self.ai_config, self._on_ai_model_configured
        )

    def _on_ai_model_configured(self, config, window):
        from core.services.checkpoint_trust import (
            CHECKPOINT_TRUST_WARNING,
            checkpoint_requires_trust_acknowledgement,
            classify_checkpoint_loader_policy,
            classify_checkpoint_source,
        )

        descriptor = find_model_descriptor(
            config.get("category", ""), config.get("model", "")
        )
        custom_path = str(config.get("custom_weights_path", "") or "")
        source_type = classify_checkpoint_source(
            weights=str(config.get("weights", "pretrained") or "pretrained"),
            custom_path=custom_path,
            descriptor=descriptor,
        )
        if (
            checkpoint_requires_trust_acknowledgement(source_type, custom_path)
            and not bool(config.get("trust_acknowledged", False))
        ):
            messagebox.showwarning(
                "Checkpoint trust acknowledgement required",
                CHECKPOINT_TRUST_WARNING,
                parent=self.root,
            )
            return
        config["source_type"] = source_type.value
        config["checkpoint_load_policy"] = classify_checkpoint_loader_policy(
            descriptor
        ).value

        ui_window = None
        if window is not None:
            if hasattr(window, "window"):
                ui_window = window.window
            else:
                ui_window = window.winfo_toplevel()

        if ui_window and ui_window.winfo_exists():
            window.set_loading(True, "Downloading model weights...")

        def _worker():
            runner = None
            error = None
            previous_config = dict(self.ai_config)
            previous_runner = self._ai_runner
            previous_cache_key = self._ai_runner_cache_key
            previous_ready = self._ai_runner_ready
            previous_runner_config = getattr(self, "_ai_runner_config", None)
            try:
                prev_model = self.ai_config.get("model", "")
                self.ai_config.update(config)
                new_model = self.ai_config.get("model", "")
                if new_model and new_model != prev_model:
                    self.ai_config["model_params"] = default_model_params(new_model)
                elif new_model and not self.ai_config.get("model_params"):
                    self.ai_config["model_params"] = default_model_params(new_model)
                runner = self._ensure_ai_runner()
            except Exception as exc:
                error = exc
                self.ai_config.clear()
                self.ai_config.update(previous_config)
                self._ai_runner = previous_runner
                self._ai_runner_cache_key = previous_cache_key
                self._ai_runner_ready = previous_ready
                self._ai_runner_config = previous_runner_config

            def _finish():
                self._ai_runner_ready = previous_ready if error else runner is not None

                if error:
                    messagebox.showerror(
                        "Model Load Error", f"Failed to load model: {error}"
                    )
                    if ui_window and ui_window.winfo_exists():
                        window.set_loading(False)
                        window.set_status(f"Failed to load: {error}", "red")
                else:
                    size = config.get("size", "")
                    descriptor = find_model_descriptor(
                        config.get("category", ""), config.get("model", "")
                    )
                    size_label = (
                        get_size_display(descriptor, size)
                        if size and descriptor
                        else ""
                    )
                    size_suffix = f" {size_label}" if size_label else ""
                    self.status_var.set(
                        f"AI model configured: {config['category']} - {config['model']}{size_suffix}"
                    )

                    if ui_window and ui_window.winfo_exists():
                        window.set_loading(False)
                        window.set_status("Model loaded successfully.", "green")
                        ui_window.after(200, ui_window.destroy)

                self._update_ai_info_display()
                self._update_tool_buttons_state()

            self.root.after(0, _finish)

        threading.Thread(target=_worker, daemon=True).start()

    def _open_data_collector(self):
        """Open the Data Collector to get more street view images."""
        if not self.dataset_path:
            messagebox.showerror(
                "No Dataset",
                "Please load a dataset first before collecting more data.",
                parent=self.root,
            )
            return

        if messagebox.askyesno(
            "Get More Data",
            f"This will open the Street View Data Collector.\n\n"
            f"New images will be saved directly into your dataset.\n\n"
            "Continue?",
            parent=self.root,
        ):
            launch_collector(
                self.root,
                self.dataset_path,
                on_collection_complete=self._on_collection_complete,
            )

    def _on_collection_complete(self, images_added: int):
        """Called when data collection completes with new images."""
        if images_added > 0:
            if messagebox.askyesno(
                "Reload Dataset",
                f"{images_added} new images were collected.\n\n"
                "Would you like to reload the dataset to include them?",
                parent=self.root,
            ):
                self._reload_current_dataset()

    def _reload_current_dataset(self):
        """Reload the current dataset to pick up new images."""
        if not self.dataset_path:
            return

        try:
            from core.io.data_loader import load_images

            # Reload images
            image_files = load_images(self.dataset_path)

            if image_files:
                # Keep current labels
                current_labels = self.class_labels.copy()

                # Reset with new image list
                self._reset_after_dataset_load(
                    self.dataset_path, current_labels, image_files
                )

                self.current_image_idx = self._restore_session_index()
                self.load_current_image()
                self._save_session_state()
                self.status_var.set(f"Reloaded dataset: {len(image_files)} images")
        except Exception as e:
            messagebox.showerror(
                "Error", f"Failed to reload dataset: {e}", parent=self.root
            )

    def open_label_manager(self):
        """Open dialog to manage labels independently of box selection."""
        dialog = LabelSelectionDialog(
            self.root,
            "Manage Class Labels",
            "",  # No initial selection
            list(self.class_labels),
            on_add=self.add_class_label,
            on_remove=self.remove_class_label,
            on_rename=self.rename_class_label,
        )

    def add_class_label(self, new_label):
        """Callback to add a new class label."""
        if new_label and new_label not in self.class_labels:
            self.class_labels.append(new_label)
            self.label_combo.configure(values=self.class_labels)
            self._refresh_ui_state()
            return True
        return False

    def remove_class_label(self, label_to_remove):
        """Callback to remove a class label."""
        if label_to_remove not in self.class_labels:
            return False

        if not messagebox.askyesno(
            "Confirm", f"Remove '{label_to_remove}' from class list?"
        ):
            return False

        self.class_labels.remove(label_to_remove)
        self._replace_label_in_annotations(label_to_remove, "")
        if self.box_editor:
            boxes, labels = self._current_boxes_and_labels()
            updated = ["" if lbl == label_to_remove else lbl for lbl in labels]
            if updated != labels:
                scores = (
                    self.box_editor.get_scores()
                    if hasattr(self.box_editor, "get_scores")
                    else []
                )
                self.box_editor.set_boxes(boxes, updated, scores=scores)
                self._store_scores_for_current(scores)

        self.label_combo.configure(values=self.class_labels)
        self._update_box_list()
        return True

    def rename_class_label(self, old_label, new_label):
        """Callback to rename a class label."""
        if (
            old_label not in self.class_labels
            or not new_label
            or new_label in self.class_labels
        ):
            return False

        if not messagebox.askyesno(
            "Confirm", f"Rename '{old_label}' to '{new_label}'?"
        ):
            return False

        idx = self.class_labels.index(old_label)
        self.class_labels[idx] = new_label

        self._replace_label_in_annotations(old_label, new_label)

        if self.box_editor:
            boxes, labels = self._current_boxes_and_labels()
            updated = [new_label if lbl == old_label else lbl for lbl in labels]
            if updated != labels:
                scores = (
                    self.box_editor.get_scores()
                    if hasattr(self.box_editor, "get_scores")
                    else []
                )
                self.box_editor.set_boxes(boxes, updated, scores=scores)
                self._store_scores_for_current(scores)

        self.label_combo.configure(values=self.class_labels)
        self._update_box_list()
        return True

    def _replace_label_in_annotations(self, old_label: str, new_label: str):
        current_path = self.controller.current_image_path()
        current_path_str = str(current_path) if current_path else None

        for image_path, entry in self.controller.non_empty_annotations().items():
            labels = entry.labels
            if not labels:
                continue
            updated = [new_label if lbl == old_label else lbl for lbl in labels]
            if updated != labels:
                entry.labels = updated
                if (
                    current_path_str
                    and image_path == current_path_str
                    and self.box_editor
                ):
                    boxes, _ = self._current_boxes_and_labels()
                    scores = (
                        self.box_editor.get_scores()
                        if hasattr(self.box_editor, "get_scores")
                        else []
                    )
                    self.box_editor.set_boxes(boxes, updated, scores=scores)
                    self._store_scores_for_current(scores)

    def _on_manual_state_change(self, active: bool, tool: str):
        """Update UI/status when manual draw tool changes state."""
        tool_label = tool.capitalize() if tool else "Box"
        if active:
            if hasattr(self, "btn_manual"):
                self.btn_manual.configure(text=f"Exit Manual Draw: {tool_label}")
            if self.tool_manager:
                self.tool_manager.set_enabled(False)
            self.status_var.set(f"Manual annotation is open · tool: {tool}")
        else:
            if self.tool_manager:
                self.tool_manager.set_enabled(True)
            if hasattr(self, "btn_manual"):
                self.btn_manual.configure(text="Manual Draw")
            self.status_var.set("Exited manual annotation")

    def _on_delete_key(self, event=None):
        """Delete selected polygon vertex first; otherwise delete selected annotations."""
        if self.mask_polygon_editor:
            has_vertex = (
                self.mask_polygon_editor.selection.primary is not None
                and self.mask_polygon_editor.selected_vertex is not None
            )
            if has_vertex:
                if self.mask_polygon_editor.delete_selected_vertex():
                    self._on_polygon_modified()
                    self._active_selection_kind = "polygon"
                    self.status_var.set("Deleted selected polygon vertex")
                else:
                    self.status_var.set("Cannot delete this vertex")
                return "break"

        self.delete_selected_annotations()
        return "break"

    def _on_select_all(self, event=None):
        """Primary modifier+A: select all annotations (boxes + mask polygons together)."""
        poly_count = 0
        box_count = 0
        if self.mask_polygon_editor and self.mask_polygon_editor.get_polygons():
            poly_count = self.mask_polygon_editor.select_all()
            if poly_count:
                self._raise_mask_polygons()
        if self.box_editor and self.box_editor.boxes:
            box_count = self.box_editor.select_all()
            if box_count:
                self._update_box_list()
        if poly_count or box_count:
            self._active_selection_kind = "polygon" if poly_count else "box"
            self._update_polygon_list()
            parts = []
            if box_count:
                parts.append(f"{box_count} box(es)")
            if poly_count:
                parts.append(f"{poly_count} mask polygon(s)")
            self.status_var.set(f"Selected " + " and ".join(parts))
        return "break"

    def _confirm_delete_annotations(self, box_count: int, poly_count: int) -> bool:
        parts = []
        if box_count:
            box_label = "box" if box_count == 1 else "boxes"
            parts.append(f"{box_count} {box_label}")
        if poly_count:
            poly_label = "mask polygon" if poly_count == 1 else "mask polygons"
            parts.append(f"{poly_count} {poly_label}")

        if not parts:
            return False

        label = "Delete selected annotations"
        label = f"{label} ({', '.join(parts)})?"
        return messagebox.askyesno("Confirm", label)

    def delete_selected_annotations(self):
        """Delete selected annotations (boxes and mask polygons) with one prompt."""
        box_count = 0
        if self.box_editor:
            selected_indices = self._selected_box_indices()
            box_count = len(selected_indices)

        poly_count = 0
        selected_polygons: List[int] = []
        if self.mask_polygon_editor and hasattr(
            self.mask_polygon_editor, "selected_count"
        ):
            selected_polygons = self._selected_polygon_indices()
            poly_count = len(selected_polygons)

        if not box_count and not poly_count:
            return

        if not self._confirm_delete_annotations(box_count, poly_count):
            return

        if poly_count and self.mask_polygon_editor:
            if self.mask_polygon_editor.delete_selected_polygon():
                self._remove_polygon_labels(selected_polygons)
                self.mask_polygons = self.mask_polygon_editor.get_polygons()
                self._store_polygons_for_current_image(
                    self.mask_polygons, self.mask_polygon_labels, refresh_ui=False
                )
                self._render_mask_polygons()
                self._update_tool_buttons_state()

        if box_count and self.box_editor:
            removed = self.box_editor.delete_selected()
            if removed:
                self._on_box_modified()
        if poly_count and not box_count:
            # Ensure selection state reflects polygon removal
            self._active_selection_kind = (
                "polygon" if self._selected_polygon_indices() else None
            )

        self._refresh_ui_state()

    def clear_annotations(self):
        if not (self.clear_boxes_var.get() or self.clear_masks_var.get()):
            messagebox.showinfo("Clear", "Select boxes or masks before clearing.")
            return

        has_boxes = bool(self.box_editor and self.box_editor.boxes)
        mask_polys = (
            self.mask_polygon_editor.get_polygons() if self.mask_polygon_editor else []
        )
        targets = []
        if self.clear_boxes_var.get() and has_boxes:
            targets.append("boxes")
        if self.clear_masks_var.get() and mask_polys:
            targets.append("masks")

        if not targets:
            messagebox.showinfo(
                "Clear", "No matching annotations to clear for the selected targets."
            )
            return

        target_text = " and ".join(targets)
        if not messagebox.askyesno("Confirm", f"Clear {target_text}?"):
            return

        if "masks" in targets:
            self.mask_polygons = []
            self.mask_polygon_labels = []
            if self.mask_polygon_editor:
                self.mask_polygon_editor.clear()
            self._store_polygons_for_current_image([], [], refresh_ui=False)
            self._render_mask_polygons()
            # Also clear any manual-draw mask/polygon state for current image
            if hasattr(self, "manual_tool") and self.manual_tool:
                try:
                    self.manual_tool.polygon_editor.clear()
                    self.manual_tool.mask_array = None
                    self.manual_tool._clear_mask_overlay()
                except Exception:
                    pass

        if "boxes" in targets and self.box_editor:
            self.box_editor.clear_boxes()
            self._on_box_modified()

        # Reset clear checkboxes after the operation
        self.clear_boxes_var.set(False)
        self.clear_masks_var.set(False)

        self._update_box_list(refresh_ui=False)
        self._update_tool_buttons_state()
        self.status_var.set(f"Cleared {target_text}")

    def filter_small_annotation(self):
        if not (self.filter_boxes_var.get() or self.filter_masks_var.get()):
            messagebox.showinfo("Filter", "Select boxes or masks before filtering.")
            return
        min_area = self._prompt_min_area()
        if min_area is None:
            return

        performed = False
        targets = []

        if self.filter_boxes_var.get() and self.box_editor and self.box_editor.boxes:
            if filter_boxes_by_min_area(self.box_editor, min_area, self.scale_factor):
                self._on_box_modified()
                performed = True
                targets.append("boxes")

        if self.filter_masks_var.get() and self.mask_polygon_editor:
            polygons = self.mask_polygon_editor.get_polygons()
            if polygons:
                self._ensure_polygon_label_count()
                kept, kept_labels, changed = filter_polygons_by_area(
                    polygons, self.mask_polygon_labels, min_area
                )
                if changed:
                    self.mask_polygons = kept
                    self.mask_polygon_labels = kept_labels
                    self.mask_polygon_editor.reset(kept)
                    self._render_mask_polygons()
                    self._store_polygons_for_current_image(kept, kept_labels)
                    self._active_selection_kind = (
                        "polygon" if self.mask_polygons else None
                    )
                    performed = True
                    targets.append("masks")

        self._update_box_list(refresh_ui=False)
        self._update_tool_buttons_state()

        if performed:
            target_text = " and ".join(targets)
            self.status_var.set(f"Filtered small {target_text}")
        else:
            messagebox.showinfo(
                "Filter", "No annotations met the criteria for the selected targets."
            )

        # Reset filter checkboxes after the operation
        self.filter_boxes_var.set(False)
        self.filter_masks_var.set(False)

    def _prompt_min_area(self) -> Optional[int]:
        """Prompt user for min area using a CTk dialog if available."""
        prompt_text = "Only keep annotations with area >= (px²):"
        dialog_cls = getattr(ctk, "CTkInputDialog", None)

        if dialog_cls:
            dialog = dialog_cls(text=prompt_text, title="Filter Small Annotations")
            self.root.after(
                10,
                lambda: position_window_near_button(
                    dialog, self.btn_filter, "right", "center", 10, -100
                ),
            )
            raw_value = dialog.get_input()
        else:
            raw_value = simpledialog.askinteger(
                "Filter Small Boxes", prompt_text, initialvalue=100
            )

        if raw_value is None:
            return None

        try:
            value = int(raw_value)
        except (TypeError, ValueError):
            messagebox.showerror(
                "Invalid Input", "Enter a valid integer for the minimum area."
            )
            return None

        return max(0, value)

    # Mouse events
    def _canvas_anchor(self, event=None) -> Tuple[float, float]:
        if event is not None:
            return (self.canvas.canvasx(event.x), self.canvas.canvasy(event.y))

        if self.canvas_image_bbox:
            x1, y1, x2, y2 = self.canvas_image_bbox
            return ((x1 + x2) / 2, (y1 + y2) / 2)

        cx = self.canvas.winfo_width() / 2
        cy = self.canvas.winfo_height() / 2
        return (self.canvas.canvasx(cx), self.canvas.canvasy(cy))

    def _capture_zoom_anchor_state(self, anchor: Tuple[float, float]) -> None:
        """
        Capture anchor state so finalize render can restore the same screen focal point.
        Stores: (anchor_canvas_x, anchor_canvas_y, rel_x, rel_y, left_before, top_before)
        """
        if not self.canvas_image_bbox:
            self._pending_zoom_anchor_state = None
            return

        x1, y1, x2, y2 = self.canvas_image_bbox
        w = max(1.0, float(x2 - x1))
        h = max(1.0, float(y2 - y1))
        ax, ay = anchor
        rel_x = (ax - x1) / w
        rel_y = (ay - y1) / h
        rel_x = max(0.0, min(1.0, rel_x))
        rel_y = max(0.0, min(1.0, rel_y))
        left_before = float(self.canvas.canvasx(0))
        top_before = float(self.canvas.canvasy(0))
        self._pending_zoom_anchor_state = (
            ax,
            ay,
            rel_x,
            rel_y,
            left_before,
            top_before,
        )

    def _restore_zoom_anchor_state(self) -> None:
        state = self._pending_zoom_anchor_state
        self._pending_zoom_anchor_state = None
        if not state or not self.canvas_image_bbox:
            return

        ax, ay, rel_x, rel_y, left_before, top_before = state
        x1, y1, x2, y2 = self.canvas_image_bbox
        target_x = x1 + rel_x * max(1.0, (x2 - x1))
        target_y = y1 + rel_y * max(1.0, (y2 - y1))

        # Preserve the same anchor screen offset before/after redraw.
        screen_anchor_x = ax - left_before
        screen_anchor_y = ay - top_before
        desired_left = target_x - screen_anchor_x
        desired_top = target_y - screen_anchor_y

        scrollregion = self.canvas.cget("scrollregion")
        try:
            sx1, sy1, sx2, sy2 = [float(v) for v in str(scrollregion).split()]
        except Exception:
            return

        canvas_w = float(max(1, self.canvas.winfo_width()))
        canvas_h = float(max(1, self.canvas.winfo_height()))
        span_w = max(1.0, sx2 - sx1)
        span_h = max(1.0, sy2 - sy1)

        max_left = max(sx1, sx2 - canvas_w)
        max_top = max(sy1, sy2 - canvas_h)
        desired_left = max(sx1, min(max_left, desired_left))
        desired_top = max(sy1, min(max_top, desired_top))

        if sx2 > canvas_w:
            x_frac = (desired_left - sx1) / span_w
            self.canvas.xview_moveto(max(0.0, min(1.0, x_frac)))
        else:
            self.canvas.xview_moveto(0.0)

        if sy2 > canvas_h:
            y_frac = (desired_top - sy1) / span_h
            self.canvas.yview_moveto(max(0.0, min(1.0, y_frac)))
        else:
            self.canvas.yview_moveto(0.0)

    def _apply_zoom_transform(
        self, new_scale: float, anchor: Tuple[float, float]
    ) -> None:
        if not self.original_image or not self.canvas_image:
            return
        self._capture_zoom_anchor_state(anchor)
        old_scale = self.scale_factor or 1.0
        if abs(new_scale - old_scale) < 1e-6:
            return
        ratio = new_scale / old_scale
        ax, ay = anchor

        iw, ih = self.original_image.size
        new_w = max(1, int(iw * new_scale))
        new_h = max(1, int(ih * new_scale))

        if self.display_width and self.display_height:
            if (
                abs(new_w - self.display_width) < 6
                and abs(new_h - self.display_height) < 6
            ):
                self.scale_factor = new_scale
                if self.viewport:
                    self.viewport.update_scale(new_scale)
                return

        # Reposition image so zoom anchor stays fixed
        if self.canvas_image_bbox:
            x1, y1, _, _ = self.canvas_image_bbox
            new_x1 = ax + (x1 - ax) * ratio
            new_y1 = ay + (y1 - ay) * ratio
        else:
            new_x1, new_y1 = self.canvas.coords(self.canvas_image)

        preview = self.original_image.resize((new_w, new_h), Image.Resampling.NEAREST)
        self._zoom_preview_photo = ImageTk.PhotoImage(preview)
        self.canvas.itemconfig(self.canvas_image, image=self._zoom_preview_photo)
        self.canvas.coords(self.canvas_image, new_x1, new_y1)

        # Update bbox from the new position + size
        self.canvas_image_bbox = (new_x1, new_y1, new_x1 + new_w, new_y1 + new_h)

        # Fast vector transform for annotations
        self.canvas.scale("ann", ax, ay, ratio, ratio)

        # Update view scale + cached size
        self.scale_factor = new_scale
        if self.viewport:
            self.viewport.update_scale(new_scale)

        self.display_width = new_w
        self.display_height = new_h

        # Scrollregion update (keeps pan correct)
        if self.canvas_image_bbox:
            x1, y1, x2, y2 = self.canvas_image_bbox
            canvas_w = max(1, self.canvas.winfo_width())
            canvas_h = max(1, self.canvas.winfo_height())
            scroll_w = max(canvas_w, int(x2))
            scroll_h = max(canvas_h, int(y2))
            self.canvas.configure(scrollregion=(0, 0, scroll_w, scroll_h))

    def _schedule_zoom_finalize(self):
        if self._render_after_id:
            self.root.after_cancel(self._render_after_id)
        self._render_after_id = self.root.after(
            self._zoom_finalize_ms, self._finalize_zoom_render
        )

    def _finalize_zoom_render(self):
        self._render_after_id = None

        self.display_image()

        if not self._recenter_after_zoom:
            self._restore_zoom_anchor_state()
        else:
            self._pending_zoom_anchor_state = None

        if self._pending_annotation_reload:
            self._load_existing_annotations()
            self._pending_annotation_reload = False
        else:
            self._apply_boxes_to_editor(
                record_history=False, reset_history=False, force_apply=True
            )
            if self.mask_polygon_editor:
                self.mask_polygon_editor.redraw()

        if self._recenter_after_zoom and self.canvas_image_bbox:
            center_canvas_on_zoom(self.canvas, self.canvas_image_bbox)
        self._recenter_after_zoom = False

        if self.mask_overlay_visible:
            self._overlay_dirty = True
            self._prepare_mask_overlay()
            self._show_mask_overlay()
            self._overlay_dirty = False

    def _on_mousewheel_zoom(self, e):
        if getattr(e, "delta", 0) > 0:
            self._handle_zoom_change(
                min(self.scale_factor * 1.2, 5.0), anchor_event=e, recenter=False
            )
        else:
            self._handle_zoom_change(
                max(self.scale_factor / 1.2, 0.1), anchor_event=e, recenter=False
            )

    def _on_mousewheel_scroll(self, e):
        self.canvas.yview_scroll(-1 if getattr(e, "delta", 0) > 0 else 1, "units")

    def _on_mousewheel_horizontal(self, e):
        self.canvas.xview_scroll(-1 if getattr(e, "delta", 0) > 0 else 1, "units")

    def zoom_in(self):
        self._handle_zoom_change(min(self.scale_factor * 1.2, 5.0))

    def zoom_out(self):
        self._handle_zoom_change(max(self.scale_factor / 1.2, 0.1))

    def _handle_zoom_change(
        self, new_scale, force_update=False, anchor_event=None, recenter=True
    ):
        if not self.viewport or not self.original_image:
            return
        if self.canvas_image is None:
            self._pending_zoom_anchor_state = None
            self.viewport.update_scale(new_scale)
            self.scale_factor = new_scale
            self._schedule_zoom_finalize()
            return
        if force_update or abs(self.viewport.scale - new_scale) > 1e-3:
            anchor = self._canvas_anchor(anchor_event)
            self._apply_zoom_transform(new_scale, anchor)
            self._recenter_after_zoom = bool(recenter)
            self._schedule_zoom_finalize()
        else:
            self._pending_zoom_anchor_state = None

    def _handle_zoom_shortcut(self, zoom_in: bool):
        if zoom_in:
            self.zoom_in()
        else:
            self.zoom_out()
        return "break"

    def _schedule_canvas_render(self):
        if self._render_scheduled:
            return
        self._render_scheduled = True
        self._canvas_render_after_id = self.root.after_idle(self._flush_canvas_render)

    def _flush_canvas_render(self):
        self._render_scheduled = False
        self._canvas_render_after_id = None
        self.display_image()
        if self._pending_annotation_reload:
            self._load_existing_annotations()
            self._pending_annotation_reload = False

    def fit_to_window(self, force_update=False, recenter=True):
        if self.original_image:
            w = self.canvas.winfo_width()
            h = self.canvas.winfo_height()
            iw, ih = self.original_image.size
            self._handle_zoom_change(
                min((w - 20) / iw, (h - 20) / ih),
                force_update=force_update,
                recenter=recenter,
            )

    def _advance_to_next_image(self):
        if self.current_image_idx == len(self.image_files) - 1:
            self.current_image_idx += 1
            self._save_session_state()
            self._show_completion_message()
            self._invalidate_nav_state()
            self._refresh_ui_state()
        else:
            self.current_image_idx += 1
            self._save_session_state()
            self._invalidate_nav_state()
            self._refresh_ui_state()
            self.load_current_image()

    def previous_image(self):
        if self.current_image_idx > 0:
            self.current_image_idx -= 1
            self._save_session_state()
            self._invalidate_nav_state()
            self._refresh_ui_state()
            self.load_current_image()

    def next_image(self):
        if self._export_in_progress:
            self.status_var.set("Saving exports...")
            return

        if self.current_image_idx < len(self.image_files):
            # Save logic only if there are annotations (boxes or polygons)
            has_boxes = bool(self.box_editor and self.box_editor.boxes)
            has_polys = bool(
                self.mask_polygon_editor and self.mask_polygon_editor.get_polygons()
            )
            has_annotations = has_boxes or has_polys

            export_tasks = self._build_export_tasks()
            if has_annotations and export_tasks:
                self._start_export_tasks(export_tasks)
                return

            self._advance_to_next_image()

    def _show_completion_message(self):
        if self.canvas_adapter:
            self.canvas_adapter.clear()
        else:
            self.canvas.delete("all")
        self.canvas.delete("ann")
        self.canvas.delete("completion_text")
        w, h = self.canvas.winfo_width(), self.canvas.winfo_height()
        self.completion_text_id = self.canvas.create_text(
            w / 2,
            h / 2,
            text="🎉 Done!",
            font=(UI_FONT_FAMILY, 24),
            fill="#2ecc71",
            tags=("completion_text",),
        )

    def _show_welcome_message(self):
        if self.canvas_adapter:
            self.canvas_adapter.clear()
        else:
            self.canvas.delete("all")
        self.canvas.delete("ann")
        self.canvas.delete("welcome_text")
        w, h = self.canvas.winfo_width(), self.canvas.winfo_height()
        welcome_text = """Image Annotation App

Welcome! To get started:

1. Click 'Open' to load your images and masks
2. Navigate through images using Previous/Next buttons
3. Use one of the tools in controls to generate annotations
4. Click on annotations to assign class labels
5. Your work will auto-save when moving to next image

Ready to annotate your images!"""
        if w > 1:
            self.welcome_text_id = self.canvas.create_text(
                w / 2,
                h / 2,
                text=welcome_text,
                font=(UI_FONT_FAMILY, 16),
                justify=tk.CENTER,
                anchor=tk.CENTER,
                fill="gray",
                tags=("welcome_text",),
            )

    def _clear_welcome_message(self):
        if self.welcome_text_id:
            self.canvas.delete("welcome_text")
            try:
                self.canvas.delete(self.welcome_text_id)
            except tk.TclError:
                pass
            self.welcome_text_id = None

    def _clear_completion_message(self):
        if self.completion_text_id:
            self.canvas.delete("completion_text")
            try:
                self.canvas.delete(self.completion_text_id)
            except tk.TclError:
                pass
            self.completion_text_id = None

    def _on_canvas_resize(self, event):
        """Handle canvas resize events."""
        if not self.image_files:
            self._show_welcome_message()
        elif self.original_image:
            # Re-display image to re-center it with new canvas dimensions
            self._pending_annotation_reload = True
            self._schedule_canvas_render()

    def toggle_mask_overlay(self):
        """Toggle mask overlay (called from keyboard shortcut or other sources)."""
        if not self._mask_overlay_available():
            messagebox.showinfo("Mask Overlay", "No mask is available for this image.")
            self.mask_overlay_var.set(False)
            return
        self.mask_overlay_visible = not self.mask_overlay_visible
        if self.mask_overlay_visible:
            self._show_mask_overlay()
        else:
            self._hide_mask_overlay()
        self._overlay_dirty = False
        self._sync_menu_checkboxes()

    def _ensure_mask_overlay_controller(self):
        if (
            self.mask_overlay_controller is None
            and self._mask_overlay_available()
            and self.canvas
        ):
            self.mask_overlay_controller = MaskOverlayController(
                self.canvas, max_cache_entries=6
            )

    def _show_mask_overlay(self):
        key = (self.display_width, self.display_height)
        if (
            self.canvas_mask
            and self.displayed_mask
            and self.mask_overlay_controller
            and self.mask_overlay_controller.is_current(key)
            and self.mask_overlay_visible
            and not self._overlay_dirty
        ):
            return
        if not self._mask_overlay_available() or not self.canvas_image:
            return
        if not self.displayed_mask:
            self._prepare_mask_overlay()
        if self.displayed_mask:
            bbox = self.canvas_image_bbox or image_bbox(self.canvas, self.canvas_image)
            if bbox != (0, 0, 0, 0) and self.mask_overlay_controller:
                self.canvas_mask = self.mask_overlay_controller.show(
                    bbox, lower_tag="box_editor_item"
                )
                if self.canvas_mask and self.canvas_image:
                    self.canvas.tag_raise(self.canvas_mask, self.canvas_image)
                if self.canvas_adapter:
                    self.canvas_adapter.mask_item = self.canvas_mask

    def _hide_mask_overlay(self):
        if self.mask_overlay_controller:
            self.mask_overlay_controller.hide(clear_cache=False)
        if hasattr(self, "canvas_mask") and self.canvas_mask:
            self.canvas_mask = None
        if self.canvas_adapter:
            self.canvas_adapter.mask_item = None

    def _prepare_mask_overlay(self):
        if not self.mask_overlay_controller:
            return
        overlay_mask = (
            self.current_mask
            if self.current_mask is not None
            else self._build_polygon_overlay_mask()
        )
        if not overlay_mask or self.display_width <= 0 or self.display_height <= 0:
            self.displayed_mask = None
            self.mask_overlay_controller.clear_cache()
            return

        key = (self.display_width, self.display_height)
        color_map = build_label_color_map(self.class_labels, alpha=110)
        if self.current_mask is None:
            self.mask_overlay_controller.clear_cache()

        def _build(size):
            return prepare_mask_overlay(overlay_mask, size, color_map=color_map)

        cached = self.mask_overlay_controller.get_or_build(key, _build)
        self.displayed_mask = cached

    def _reset_export_format_selection(self, force: bool = False):
        keep_enabled = (
            bool(self.keep_export_selection_var.get())
            if self.keep_export_selection_var
            else False
        )
        if not force and keep_enabled:
            return

        if self.export_yolo_var is not None:
            self.export_yolo_var.set(False)
        if self.export_coco_var is not None:
            self.export_coco_var.set(False)
        if self.export_voc_var is not None:
            self.export_voc_var.set(False)
        if self.export_mask_var is not None:
            self.export_mask_var.set(False)

        if hasattr(self, "mask_format_vars") and self.mask_format_vars:
            for mask_type, var in self.mask_format_vars.items():
                var.set(mask_type == "Binary")
        self._selected_mask_format = "Binary"
        self._refresh_ui_state()

    def _build_export_tasks(self):
        tasks = []
        if self.export_yolo_var.get():
            tasks.append(("YOLO", self.session.auto_save_yolo))
        if self.export_coco_var.get():
            tasks.append(("COCO", self.session.auto_save_coco))
        if self.export_voc_var.get():
            tasks.append(("Pascal VOC", self.session.auto_save_voc))
        if self.export_mask_var.get():
            if self.mask_format_vars["Binary"].get():
                tasks.append(("Binary mask", self.session.export_mask_as_binary))
            if self.mask_format_vars["Multi-class"].get():
                tasks.append(
                    ("Multi-class mask", self.session.export_mask_as_multiclass)
                )
            if self.mask_format_vars["Instance"].get():
                tasks.append(("Instance mask", self.session.export_mask_as_instance))
            if self.mask_format_vars["Instance RGB"].get():
                tasks.append(
                    ("Instance RGB mask", self.session.export_mask_as_instance_rgb)
                )
        return tasks

    def _start_export_tasks(
        self,
        tasks,
        advance_after: bool = True,
        start_status: str = "Saving exports...",
        done_status: str = "Exports saved",
    ):
        self._export_in_progress = True
        self._refresh_ui_state()
        self.status_var.set(start_status)
        self._sync_editor_to_state()

        def _worker():
            results = []
            for name, func in tasks:
                try:
                    ok = func()
                    err = None
                except Exception as exc:
                    ok = False
                    err = exc
                results.append((name, ok, err))
            self.root.after(
                0,
                lambda: self._finish_export_tasks(
                    results, advance_after=advance_after, done_status=done_status
                ),
            )

        threading.Thread(target=_worker, daemon=True).start()

    def _finish_export_tasks(
        self, results, advance_after: bool = True, done_status: str = "Exports saved"
    ):
        self._export_in_progress = False
        self._refresh_ui_state()
        failed = [name for name, ok, _ in results if not ok]
        if failed:
            messagebox.showerror("Error", f"Failed to export: {', '.join(failed)}")
        else:
            self.status_var.set(done_status)
        if advance_after:
            self._advance_to_next_image()

    def _sync_selected_exports(self):
        if self._export_in_progress:
            self.status_var.set("Saving exports...")
            return

        has_selected_format = any(
            [
                bool(self.export_yolo_var.get()),
                bool(self.export_coco_var.get()),
                bool(self.export_voc_var.get()),
                bool(self.export_mask_var.get()),
            ]
        )
        if not has_selected_format:
            self.status_var.set("Select at least one export format to sync")
            return

        self._sync_all_images()

    def _sync_all_images(self):
        if not self.image_files:
            self.status_var.set("No images to sync")
            return

        self._export_in_progress = True
        self._refresh_ui_state()
        self._sync_editor_to_state()

        export_yolo = bool(self.export_yolo_var.get())
        export_coco = bool(self.export_coco_var.get())
        export_voc = bool(self.export_voc_var.get())
        export_mask = bool(self.export_mask_var.get())
        export_mask_binary = export_mask and bool(self.mask_format_vars["Binary"].get())
        export_mask_multiclass = export_mask and bool(
            self.mask_format_vars["Multi-class"].get()
        )
        export_mask_instance = export_mask and bool(
            self.mask_format_vars["Instance"].get()
        )
        export_mask_instance_rgb = export_mask and bool(
            self.mask_format_vars["Instance RGB"].get()
        )

        selected_format_labels: List[str] = []
        if export_yolo:
            selected_format_labels.append("YOLO")
        if export_coco:
            selected_format_labels.append("COCO")
        if export_voc:
            selected_format_labels.append("VOC")
        if export_mask and any(
            [
                export_mask_binary,
                export_mask_multiclass,
                export_mask_instance,
                export_mask_instance_rgb,
            ]
        ):
            selected_format_labels.append("Masks")

        target_images = list(self.image_files)
        total_images = len(target_images)
        if len(selected_format_labels) == 1:
            self.status_var.set(
                f"Syncing {selected_format_labels[0]}... 0/{total_images}"
            )
        else:
            self.status_var.set(f"Syncing selected exports... 0/{total_images}")

        min_area = int_var(self.polygon_min_area_var, 0)
        simplify_factor = float_var(self.polygon_detail_var, 0.0007)

        def _worker():
            try:

                def _on_image_progress(i: int, total: int):
                    if len(selected_format_labels) == 1:
                        label = selected_format_labels[0]
                        self.root.after(
                            0,
                            lambda i=i, t=total, l=label: self.status_var.set(
                                f"Syncing {l}... {i}/{t}"
                            ),
                        )
                    else:
                        self.root.after(
                            0,
                            lambda i=i, t=total: self.status_var.set(
                                f"Syncing selected exports... {i}/{t}"
                            ),
                        )

                def _on_split_stage(format_name: str, split_name: str):
                    self.root.after(
                        0,
                        lambda f=format_name, s=split_name: self.status_var.set(
                            f"Syncing {f} ({s})..."
                        ),
                    )

                results = sync_dataset_exports(
                    dataset_path=self.dataset_path,
                    image_files=target_images,
                    class_labels=self.class_labels,
                    labels_from_dataset=self.labels_from_dataset,
                    in_memory_annotations=self.controller.non_empty_annotations(),
                    export_yolo=export_yolo,
                    export_coco=export_coco,
                    export_voc=export_voc,
                    export_mask_binary=export_mask_binary,
                    export_mask_multiclass=export_mask_multiclass,
                    export_mask_instance=export_mask_instance,
                    export_mask_instance_rgb=export_mask_instance_rgb,
                    min_area=min_area,
                    simplify_factor=simplify_factor,
                    on_image_progress=_on_image_progress,
                    on_split_stage=_on_split_stage,
                )
            except Exception as exc:
                results = [("COCO", False, exc)]

            if len(selected_format_labels) == 1:
                done_status = f"{selected_format_labels[0]} synced ({total_images}/{total_images})"
            else:
                done_status = f"Selected exports synced ({total_images}/{total_images})"

            self.root.after(
                0,
                lambda: self._finish_export_tasks(
                    results,
                    advance_after=False,
                    done_status=done_status,
                ),
            )

        threading.Thread(target=_worker, daemon=True).start()

    def _auto_save_yolo(self):
        self._sync_editor_to_state()
        if self.session.auto_save_yolo():
            self.status_var.set("YOLO annotations auto-saved")
        else:
            messagebox.showerror("Error", "Failed to auto-save YOLO annotations")

    def _auto_save_coco(self):
        self._sync_editor_to_state()
        if self.session.auto_save_coco():
            self.status_var.set("COCO annotations auto-saved")
        else:
            messagebox.showerror("Error", "Failed to auto-save COCO annotations")

    def _auto_save_voc(self):
        self._sync_editor_to_state()
        if self.session.auto_save_voc():
            self.status_var.set("Pascal VOC annotations auto-saved")
        else:
            messagebox.showerror("Error", "Failed to auto-save Pascal VOC annotations")

    def _auto_save_mask_binary(self):
        self._sync_editor_to_state()
        if self.session.export_mask_as_binary():
            self.status_var.set("Binary mask exported successfully")
        else:
            messagebox.showerror("Error", "Failed to export binary mask")

    def _auto_save_mask_multiclass(self):
        self._sync_editor_to_state()
        if self.session.export_mask_as_multiclass():
            self.status_var.set("Multi-class mask exported successfully")
        else:
            messagebox.showerror("Error", "Failed to export multi-class mask")

    def _auto_save_mask_instance(self):
        self._sync_editor_to_state()
        if self.session.export_mask_as_instance():
            self.status_var.set("Instance mask exported successfully")
        else:
            messagebox.showerror("Error", "Failed to export instance mask")

    def _auto_save_mask_instance_rgb(self):
        self._sync_editor_to_state()
        if self.session.export_mask_as_instance_rgb():
            self.status_var.set("Instance RGB mask exported successfully")
        else:
            messagebox.showerror("Error", "Failed to export instance RGB mask")


if __name__ == "__main__":
    ctk.set_appearance_mode("Dark")
    root = ctk.CTk()
    app = SegmentationAnnotator(root)
    root.mainloop()


