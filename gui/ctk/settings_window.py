"""
Common settings window with Mask and AI tabs.
"""

from __future__ import annotations

import copy
from typing import Callable, Dict, Optional
from tkinter import messagebox

import customtkinter as ctk

from core.models.hypes import load_hypes, resolve_hypes_key, default_model_params
from gui.ctk.utils import center_window_on_parent


class MaskSettingsPanel(ctk.CTkFrame):
    """Mask settings panel embedded in the Settings window."""

    def __init__(
        self,
        parent,
        *,
        mask_available: bool,
        split_components_var: ctk.BooleanVar,
        cc_connectivity_var: ctk.StringVar,
        min_cc_area_var: ctk.StringVar,
        gap_closing_var: ctk.StringVar,
        polygon_detail_var: ctk.StringVar,
        polygon_min_area_var: ctk.StringVar,
    ):
        super().__init__(parent, fg_color="transparent")
        self._mask_available = bool(mask_available)
        self._split_components_var = split_components_var
        self._cc_connectivity_var = cc_connectivity_var
        self._min_cc_area_var = min_cc_area_var
        self._gap_closing_var = gap_closing_var
        self._polygon_detail_var = polygon_detail_var
        self._polygon_min_area_var = polygon_min_area_var

        # Keep local copies to preserve prior "apply-on-close" behavior.
        self._detail_var = ctk.StringVar(value=self._polygon_detail_var.get())
        self._area_var = ctk.StringVar(value=self._polygon_min_area_var.get())

        self._cc_checkbox = None
        self._cc_param_frame = None

        self._build_ui()

    def persist(self):
        self._polygon_detail_var.set(self._detail_var.get())
        self._polygon_min_area_var.set(self._area_var.get())

    def set_mask_available(self, available: bool):
        self._mask_available = bool(available)
        if not self._mask_available:
            self._split_components_var.set(False)
        self._update_cc_state()
        self._toggle_cc_settings()

    def _build_ui(self):
        content = ctk.CTkFrame(self, fg_color="transparent")
        content.pack(fill="both", expand=True, padx=15, pady=10)

        ctk.CTkLabel(
            content, text="Generation Settings", font=("Roboto", 12, "bold")
        ).pack(anchor="w", pady=(0, 10))

        detail_frame = ctk.CTkFrame(content, fg_color="transparent")
        detail_frame.pack(fill="x", pady=5)
        ctk.CTkLabel(detail_frame, text="Polygon Detail:", font=("Roboto", 12)).pack(
            side="left", padx=(0, 5)
        )
        ctk.CTkEntry(detail_frame, textvariable=self._detail_var, width=60).pack(
            side="left"
        )
        ctk.CTkLabel(
            detail_frame,
            text="0 = exact, higher = fewer points",
            font=("Roboto", 11),
        ).pack(side="left", padx=(5, 0))

        poly_area_frame = ctk.CTkFrame(content, fg_color="transparent")
        poly_area_frame.pack(fill="x", pady=(0, 8))
        ctk.CTkLabel(
            poly_area_frame,
            text="Polygon Min Area (px^2):",
            font=("Roboto", 12),
        ).pack(side="left", padx=(0, 5))
        ctk.CTkEntry(poly_area_frame, textvariable=self._area_var, width=80).pack(
            side="left"
        )

        if not self._mask_available:
            self._split_components_var.set(False)

        self._cc_checkbox = ctk.CTkCheckBox(
            content,
            text="Connected Components Algorithm",
            variable=self._split_components_var,
            font=("Roboto", 11),
            command=self._toggle_cc_settings,
        )
        self._cc_checkbox.pack(anchor="w", pady=5)

        self._cc_param_frame = ctk.CTkFrame(content, fg_color="transparent")

        conn_frame = ctk.CTkFrame(self._cc_param_frame, fg_color="transparent")
        conn_frame.pack(fill="x", pady=2)
        ctk.CTkLabel(conn_frame, text="Connectivity:", font=("Roboto", 11)).pack(
            side="left", padx=(10, 5)
        )
        ctk.CTkSegmentedButton(
            conn_frame,
            values=["4", "8", "12", "24", "80"],
            variable=self._cc_connectivity_var,
            width=160,
        ).pack(side="left")

        area_frame = ctk.CTkFrame(self._cc_param_frame, fg_color="transparent")
        area_frame.pack(fill="x", pady=2)
        ctk.CTkLabel(area_frame, text="Min Area (px):", font=("Roboto", 11)).pack(
            side="left", padx=(10, 5)
        )
        ctk.CTkEntry(area_frame, textvariable=self._min_cc_area_var, width=60).pack(
            side="left"
        )

        gap_frame = ctk.CTkFrame(self._cc_param_frame, fg_color="transparent")
        gap_frame.pack(fill="x", pady=2)
        ctk.CTkLabel(
            gap_frame, text="Gap Closing (dilations):", font=("Roboto", 11)
        ).pack(side="left", padx=(10, 5))
        ctk.CTkEntry(gap_frame, textvariable=self._gap_closing_var, width=60).pack(
            side="left"
        )

        self._update_cc_state()
        self._toggle_cc_settings()

    def _update_cc_state(self):
        state = "normal" if self._mask_available else "disabled"
        if self._cc_checkbox:
            self._cc_checkbox.configure(state=state)

    def _toggle_cc_settings(self):
        if self._split_components_var.get() and self._mask_available:
            self._cc_param_frame.pack(fill="x", padx=20, pady=5)
        else:
            self._cc_param_frame.pack_forget()


class AISettingsPanel(ctk.CTkFrame):
    """AI tuning settings driven by per-model hypes.yaml entries."""

    def __init__(self, parent, ai_config: Dict[str, object]):
        super().__init__(parent, fg_color="transparent")
        self._ai_config = ai_config
        self._models = load_hypes()

        self._model_name = ""
        self._model_key = ""
        self._param_vars: Dict[str, ctk.Variable] = {}
        self._current_params: list[dict] = []

        self._build_ui()
        self.refresh()

    def _build_ui(self):
        content = ctk.CTkFrame(self, fg_color="transparent")
        content.pack(fill="both", expand=True, padx=15, pady=10)

        ctk.CTkLabel(
            content, text="AI Settings", font=("Roboto", 12, "bold")
        ).pack(anchor="w", pady=(0, 10))

        self._body = ctk.CTkFrame(content, fg_color="transparent")
        self._body.pack(fill="both", expand=True)

    def refresh(self):
        for child in self._body.winfo_children():
            child.destroy()

        self._param_vars = {}
        self._current_params = []

        model_name = str(self._ai_config.get("model", "")).strip()
        self._model_name = model_name
        if not model_name:
            ctk.CTkLabel(
                self._body,
                text="Select an AI model to configure settings.",
                font=("Roboto", 10),
                text_color="gray60",
            ).pack(anchor="w")
            return

        model_key = resolve_hypes_key(model_name, self._models)
        self._model_key = model_key or model_name
        params = []
        if model_key:
            params = list(self._models.get(model_key, {}).get("params", []))

        common_params = [
            {
                "key": "min_area",
                "label": "Min Area (px^2)",
                "type": "int",
                "default": self._ai_config.get("min_area", 100),
                "description": "Filter out detections smaller than this area (in pixels^2).",
            }
        ]
        params = common_params + params

        if model_name == "Faster R-CNN (Torchvision)":
            params = [p for p in params if p.get("key") != "mask_threshold"]

        if not params:
            ctk.CTkLabel(
                self._body,
                text="No settings available for this model.",
                font=("Roboto", 10),
                text_color="gray60",
            ).pack(anchor="w")
            return

        model_params = self._ai_config.setdefault("model_params", {})
        if not model_params:
            model_params.update(default_model_params(model_name, self._models))
        stored = model_params

        for param in params:
            key = str(param.get("key", "")).strip()
            if not key:
                continue

            label = param.get("label", key)
            ptype = str(param.get("type", "str"))
            default = param.get("default", "")
            if key == "min_area":
                value = self._ai_config.get("min_area", default)
            else:
                value = stored.get(key, default)

            row = ctk.CTkFrame(self._body, fg_color="transparent")
            row.pack(fill="x", pady=4)

            ctk.CTkLabel(row, text=label, font=("Roboto", 11, "bold")).pack(anchor="w")

            if ptype == "bool":
                var = ctk.BooleanVar(value=bool(value) if value is not None else False)
                ctk.CTkCheckBox(row, text="Enabled", variable=var).pack(anchor="w")
            else:
                var = ctk.StringVar(value="" if value is None else str(value))
                entry = ctk.CTkEntry(row, textvariable=var)
                entry.pack(fill="x", pady=(2, 0))

            desc = str(param.get("description", "")).strip()
            if desc:
                ctk.CTkLabel(
                    row,
                    text=desc,
                    font=("Roboto", 9),
                    text_color="gray60",
                    wraplength=600,
                    justify="left",
                ).pack(anchor="w", pady=(2, 0))

            self._param_vars[key] = var
            self._current_params.append(param)

    def _coerce_value(self, param: dict, var: ctk.Variable):
        ptype = str(param.get("type", "str"))
        allow_null = bool(param.get("allow_null"))
        if ptype == "bool":
            return bool(var.get())

        raw = str(var.get()).strip()
        if raw == "" and allow_null:
            return None

        try:
            if ptype == "int":
                return int(float(raw))
            if ptype == "float":
                return float(raw)
            if ptype.startswith("list"):
                if raw == "":
                    return [] if not allow_null else None
                return [item.strip() for item in raw.split(",") if item.strip()]
        except ValueError:
            label = param.get("label", param.get("key", ""))
            messagebox.showwarning("Invalid Value", f"Invalid value for {label}.")
            return "__invalid__"

        return raw

    def persist(self) -> bool:
        if not self._model_name or not self._current_params:
            return True

        model_params = {}
        for param in self._current_params:
            key = str(param.get("key", "")).strip()
            if not key:
                continue
            var = self._param_vars.get(key)
            if var is None:
                continue
            value = self._coerce_value(param, var)
            if value == "__invalid__":
                return False
            if key == "min_area":
                self._ai_config["min_area"] = value
                continue
            model_params[key] = value

        self._ai_config["model_params"] = model_params
        return True


class SettingsWindow:
    """Combined settings window with Mask and AI tabs."""

    def __init__(
        self,
        parent: ctk.CTk,
        ai_config: Dict[str, object],
        *,
        mask_available: bool,
        split_components_var: ctk.BooleanVar,
        cc_connectivity_var: ctk.StringVar,
        min_cc_area_var: ctk.StringVar,
        gap_closing_var: ctk.StringVar,
        polygon_detail_var: ctk.StringVar,
        polygon_min_area_var: ctk.StringVar,
        initial_tab: str = "Mask",
        on_close: Optional[Callable[[], None]] = None,
        on_apply: Optional[Callable[[Dict[str, object]], None]] = None,
    ):
        self.parent = parent
        self.on_close = on_close
        self.on_apply = on_apply

        # Work on a copy so Cancel truly discards changes.
        self._ai_config_ref = ai_config
        self._ai_config_working = copy.deepcopy(ai_config)

        # Snapshot mask vars because several are bound directly to shared vars.
        self._mask_vars = {
            "split_components": split_components_var,
            "cc_connectivity": cc_connectivity_var,
            "min_cc_area": min_cc_area_var,
            "gap_closing": gap_closing_var,
            "polygon_detail": polygon_detail_var,
            "polygon_min_area": polygon_min_area_var,
        }
        self._mask_snapshot = {key: var.get() for key, var in self._mask_vars.items()}

        self.window = ctk.CTkToplevel(self.parent)
        self.window.title("Settings")
        self.width = 500
        self.height = 520
        self.window.geometry(f"{self.width}x{self.height}")
        self.window.resizable(False, False)
        self.window.transient(self.parent)
        self._first_show = True
        self.window.withdraw()

        self.tabview = ctk.CTkTabview(self.window)
        self.tabview.pack(fill="both", expand=True, padx=15, pady=15)

        mask_tab = self.tabview.add("Mask")
        ai_tab = self.tabview.add("AI")
        
        self.tabview._segmented_button.configure(dynamic_resizing=False)

        self.mask_scroll = ctk.CTkScrollableFrame(mask_tab, fg_color="transparent")
        self.mask_scroll.pack(fill="both", expand=True)

        self.mask_panel = MaskSettingsPanel(
            self.mask_scroll,
            mask_available=mask_available,
            split_components_var=split_components_var,
            cc_connectivity_var=cc_connectivity_var,
            min_cc_area_var=min_cc_area_var,
            gap_closing_var=gap_closing_var,
            polygon_detail_var=polygon_detail_var,
            polygon_min_area_var=polygon_min_area_var,
        )
        self.mask_panel.pack(fill="both", expand=True)

        self.ai_scroll = ctk.CTkScrollableFrame(ai_tab, fg_color="transparent")
        self.ai_scroll.pack(fill="both", expand=True)

        self.ai_panel = AISettingsPanel(self.ai_scroll, self._ai_config_working)
        self.ai_panel.pack(fill="both", expand=True)

        # Bottom button row.
        btn_frame = ctk.CTkFrame(self.window, fg_color="transparent")
        btn_frame.pack(fill="x", padx=15, pady=(5, 15))

        self.cancel_button = ctk.CTkButton(
            btn_frame, 
            text="Cancel", 
            command=self.cancel,
            fg_color="transparent",
            hover_color=("gray80", "gray20")
        )
        self.cancel_button.pack(side="right", padx=(5, 0))

        self.apply_button = ctk.CTkButton(btn_frame, text="Apply", command=self.apply)
        self.apply_button.pack(side="right")

        # Treat window close (X) like Cancel.
        self.window.protocol("WM_DELETE_WINDOW", self.cancel)
        self.show(initial_tab)

    def _center_window(self):
        center_window_on_parent(self.window, self.parent, self.width, self.height)

    def show(self, tab: Optional[str] = None):
        if tab:
            self.tabview.set(tab)
        self.ai_panel.refresh()
        if self._first_show:
            self.window.update_idletasks()
            self._center_window()
        self.window.deiconify()
        self.window.lift()
        self.window.focus_force()
        if self._first_show:
            self.window.grab_set()
            self._first_show = False

    def _destroy(self):
        if self.window.winfo_exists():
            self.window.destroy()
        if self.on_close:
            self.on_close()

    def apply(self):
        if not self.ai_panel.persist():
            return
        self.mask_panel.persist()

        # Commit working AI config into the shared reference.
        self._ai_config_ref.clear()
        self._ai_config_ref.update(copy.deepcopy(self._ai_config_working))

        committed = copy.deepcopy(self._ai_config_ref)
        self._destroy()

        if self.on_apply:
            self.on_apply(committed)

    def cancel(self):
        # Restore mask var snapshot because several are bound directly.
        for key, var in self._mask_vars.items():
            try:
                var.set(self._mask_snapshot[key])
            except Exception:
                pass

        self._destroy()

    # Keep compatibility with existing callers that still invoke close().
    def close(self):
        self.cancel()

    def set_mask_available(self, available: bool):
        self.mask_panel.set_mask_available(available)