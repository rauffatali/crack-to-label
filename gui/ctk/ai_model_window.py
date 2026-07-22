"""
CustomTkinter window for fine-tuning AI model selection settings.
"""
from __future__ import annotations

from tkinter import filedialog, messagebox
from typing import Callable, Dict, Optional

import customtkinter as ctk

from core.models.config import (
    find_model_descriptor,
    get_category_names,
    get_model_backend_filters,
    get_models_for_category,
    get_size_display,
    is_category_available,
    normalize_model_backend_filter,
)
from core.services.checkpoint_trust import (
    CHECKPOINT_TRUST_WARNING,
    checkpoint_requires_trust_acknowledgement,
    classify_checkpoint_loader_policy,
    classify_checkpoint_source,
)

from gui.ctk.utils import center_window_on_parent


AIConfigCallback = Callable[[Dict[str, object], object], None]


class AIModelConfigPanel(ctk.CTkFrame):
    """Embeddable panel to configure AI models using CustomTkinter."""
    def __init__(
        self,
        parent,
        initial_config: Dict[str, object],
        on_apply: AIConfigCallback,
        on_cancel: Optional[Callable[[], None]] = None,
    ):
        super().__init__(parent, fg_color="transparent")
        self.parent = parent
        self.on_apply = on_apply
        self.on_cancel = on_cancel

        self._backend_options = self._build_backend_options()
        self._selected_backend_filter = self._resolve_initial_backend_filter(initial_config)
        self.backend_var = ctk.StringVar(
            value=self._display_for_backend_filter(self._selected_backend_filter)
        )
        self._category_options = self._build_category_options()
        self._selected_category = self._resolve_initial_category(
            str(initial_config.get("category", ""))
        )
        initial_display = self._display_for_category(self._selected_category)
        self.category_var = ctk.StringVar(value=initial_display)
        self._last_valid_category_display = initial_display
        self.model_var = ctk.StringVar(value=str(initial_config.get("model", "")))
        self.size_var = ctk.StringVar(value=str(initial_config.get("size", "")))
        self.weights_var = ctk.StringVar(value=str(initial_config.get("weights", "pretrained")))
        self.custom_path_var = ctk.StringVar(value=str(initial_config.get("custom_weights_path", "")))

        self._build_ui()
        self._update_model_options()

    def _build_backend_options(self):
        return [
            {"filter": key, "display": label}
            for key, label in get_model_backend_filters().items()
        ]

    def _resolve_initial_backend_filter(self, initial_config: Dict[str, object]) -> str:
        raw_explicit = initial_config.get("model_backend_filter")
        if raw_explicit not in (None, ""):
            return normalize_model_backend_filter(raw_explicit)

        backend = str(initial_config.get("backend", "") or "").strip().lower()
        provider = str(initial_config.get("provider", "") or "").strip().lower()
        if backend == "hf":
            return "hf"
        if backend in {"native", "ultralytics", "torchvision", "roboflow"}:
            return backend
        if provider in {"ultralytics", "torchvision", "roboflow"}:
            return provider
        return "all"

    def _build_category_options(self):
        options = []
        for name in get_category_names():
            enabled = is_category_available(name, backend_filter=self._selected_backend_filter)
            display = name if enabled else f"{name} (unavailable)"
            options.append({"category": name, "display": display, "enabled": enabled})
        return options

    def _resolve_initial_category(self, preferred: str) -> str:
        if preferred and is_category_available(preferred, backend_filter=self._selected_backend_filter):
            return preferred

        for option in self._category_options:
            if option["enabled"]:
                return option["category"]

        return self._category_options[0]["category"] if self._category_options else ""

    def _display_for_category(self, category: str) -> str:
        for option in self._category_options:
            if option["category"] == category:
                return option["display"]
        return category

    def _display_for_backend_filter(self, backend_filter: str) -> str:
        for option in self._backend_options:
            if option["filter"] == backend_filter:
                return option["display"]
        return self._backend_options[0]["display"] if self._backend_options else backend_filter

    def _build_ui(self):
        content = ctk.CTkFrame(self, corner_radius=0, fg_color="transparent")
        content.pack(fill="both", expand=True, padx=15, pady=15)

        ctk.CTkLabel(content, text="AI Model Configuration", font=("Roboto Medium", 16)).pack(anchor="w", pady=(0, 10))

        ctk.CTkLabel(content, text="Backend", font=("Roboto", 11, "bold")).pack(anchor="w")
        self.backend_combo = ctk.CTkComboBox(
            content,
            values=[opt["display"] for opt in self._backend_options],
            variable=self.backend_var,
            command=self._on_backend_change,
            state="readonly",
        )
        self.backend_combo.pack(fill="x", pady=(0, 10))

        ctk.CTkLabel(content, text="Model Category", font=("Roboto", 11, "bold")).pack(anchor="w")
        self.category_combo = ctk.CTkComboBox(
            content,
            values=[opt["display"] for opt in self._category_options],
            variable=self.category_var,
            command=self._on_category_change,
            state="readonly"
        )
        self.category_combo.pack(fill="x", pady=(0, 10))

        ctk.CTkLabel(content, text="Available Model", font=("Roboto", 11, "bold")).pack(anchor="w")
        self.model_combo = ctk.CTkComboBox(
            content,
            variable=self.model_var,
            state="readonly",
            command=self._on_model_selected
        )
        self.model_combo.pack(fill="x", pady=(0, 10))

        ctk.CTkLabel(content, text="Model Size", font=("Roboto", 11, "bold")).pack(anchor="w")
        self.size_combo = ctk.CTkComboBox(
            content,
            variable=self.size_var,
            state="readonly",
            command=self._on_size_selected,
        )
        self.size_combo.pack(fill="x", pady=(0, 10))

        self.details_label = ctk.CTkLabel(
            content,
            text="Select a model to view details.",
            wraplength=580,
            justify="left",
            anchor="w",
            text_color="gray70"
        )
        self.details_label.pack(fill="x", pady=(0, 10), anchor="w")

        ctk.CTkLabel(content, text="Weights Source", font=("Roboto", 11, "bold")).pack(anchor="w")
        weights_frame = ctk.CTkFrame(content, fg_color="transparent")
        weights_frame.pack(fill="x", pady=(0, 10))
        self.pretrained_radio = ctk.CTkRadioButton(
            weights_frame,
            text="Pretrained",
            variable=self.weights_var,
            value="pretrained",
            command=self._toggle_custom_entry
        )
        self.pretrained_radio.pack(side="left", padx=(0, 10))

        self.custom_radio = ctk.CTkRadioButton(
            weights_frame,
            text="Custom",
            variable=self.weights_var,
            value="custom",
            command=self._toggle_custom_entry
        )
        self.custom_radio.pack(side="left")

        custom_frame = ctk.CTkFrame(content, fg_color="transparent")
        custom_frame.pack(fill="x", pady=(0, 5))
        self.custom_entry = ctk.CTkEntry(custom_frame, textvariable=self.custom_path_var)
        self.custom_entry.pack(side="left", fill="x", expand=True)
        self.browse_btn = ctk.CTkButton(custom_frame, text="Browse", width=80, command=self._browse_custom_weights)
        self.browse_btn.pack(side="right", padx=(5, 0))

        ctk.CTkLabel(
            content,
            text="Provide a .pt/.pth file for custom weights. Leave empty to use pretrained checkpoints.",
            font=("Roboto", 9),
            text_color="gray60"
        ).pack(anchor="w", pady=(0, 10))

        status_frame = ctk.CTkFrame(content, fg_color="transparent")
        status_frame.pack(fill="x", pady=(0, 10))

        self.progress_bar = ctk.CTkProgressBar(status_frame, mode="indeterminate")
        self.progress_bar.pack(fill="x")
        self.progress_bar.set(0)
        self.progress_bar.stop()

        self.status_label = ctk.CTkLabel(
            status_frame,
            text="Status: idle",
            anchor="w",
            justify="left",
            text_color="gray70"
        )
        self.status_label.pack(fill="x", pady=(0, 5), anchor="w")

        self._toggle_custom_entry()

        btn_frame = ctk.CTkFrame(content, fg_color="transparent")
        btn_frame.pack(fill="x", pady=(10, 0))
        
        self.cancel_btn = ctk.CTkButton(
            btn_frame,
            text="Cancel",
            command=self._handle_cancel,
            fg_color="transparent",
            hover_color=("gray80", "gray20"),
        )
        self.cancel_btn.pack(side="right", padx=(5, 0))

        self.apply_btn = ctk.CTkButton(btn_frame, text="Apply", command=self._apply)
        self.apply_btn.pack(side="right")

    def _handle_cancel(self):
        if self.on_cancel:
            self.on_cancel()
            return

        toplevel = self.winfo_toplevel()
        if isinstance(toplevel, ctk.CTkToplevel):
            toplevel.destroy()

    def _browse_custom_weights(self):
        path = filedialog.askopenfilename(
            title="Select Custom Weights",
            filetypes=[("PyTorch weights", "*.pt *.pth"), ("All files", "*.*")]
        )
        if path:
            self.custom_path_var.set(path)

    def _on_category_change(self, choice: str):
        option = self._option_for_display(choice)
        if option is None:
            return

        if not option["enabled"]:
            messagebox.showinfo("Unavailable", f"{option['category']} does not have enabled models right now.")
            self.category_var.set(self._last_valid_category_display)
            return

        self._selected_category = option["category"]
        self._last_valid_category_display = option["display"]
        self.category_var.set(option["display"])
        self._update_model_options()

    def _on_backend_change(self, choice: str):
        option = self._backend_option_for_display(choice)
        if option is None:
            return

        self._selected_backend_filter = option["filter"]
        self.backend_var.set(option["display"])
        self._category_options = self._build_category_options()
        self.category_combo.configure(values=[opt["display"] for opt in self._category_options])

        if not is_category_available(self._selected_category, backend_filter=self._selected_backend_filter):
            self._selected_category = self._resolve_initial_category("")

        display = self._display_for_category(self._selected_category)
        self.category_var.set(display)
        self._last_valid_category_display = display
        self._update_model_options()

    def _option_for_display(self, display: str):
        for option in self._category_options:
            if option["display"] == display:
                return option
        return None

    def _backend_option_for_display(self, display: str):
        for option in self._backend_options:
            if option["display"] == display:
                return option
        return None

    def _update_model_options(self):
        models = [
            model.name
            for model in get_models_for_category(
                self._selected_category,
                backend_filter=self._selected_backend_filter,
            )
        ]
        self.model_combo.configure(values=models)
        if self.model_var.get() not in models:
            self.model_var.set(models[0] if models else "")
        self._update_size_options()
        self._update_model_summary()

    def _on_model_selected(self, *_):
        self._update_size_options()
        self._update_model_summary()

    def _on_size_selected(self, *_):
        self._update_model_summary()

    def _update_size_options(self):
        descriptor = find_model_descriptor(self._selected_category, self.model_var.get())
        sizes = list(descriptor.available_sizes) if descriptor and descriptor.available_sizes else ["default"]
        if not sizes:
            sizes = ["default"]
        self.size_combo.configure(values=sizes)
        preferred = self.size_var.get()
        if descriptor and descriptor.default_size in sizes and not preferred:
            preferred = descriptor.default_size
        if preferred not in sizes:
            preferred = descriptor.default_size if descriptor and descriptor.default_size in sizes else sizes[0]
        self.size_var.set(preferred)

    def _update_model_summary(self, *_):
        descriptor = find_model_descriptor(self._selected_category, self.model_var.get())
        if descriptor:
            lines = [
                f"Provider: {descriptor.provider}",
                f"Backend: {descriptor.backend}",
                f"Description: {descriptor.description}",
                f"Supported on: {' / '.join(device.upper() for device in descriptor.supported_devices)}",
            ]
            size = self.size_var.get().strip()
            if size:
                size_label = get_size_display(descriptor, size)
                lines.append(f"Size: {size_label}")
            self.details_label.configure(text="\n".join(lines))
        else:
            self.details_label.configure(text="Select a model to view details.")

    def _toggle_custom_entry(self):
        enabled = self.weights_var.get() == "custom"
        self.custom_entry.configure(state="normal" if enabled else "disabled")
        self.browse_btn.configure(state="normal" if enabled else "disabled")

    def _set_controls_state(self, enabled: bool):
        state = "normal" if enabled else "disabled"
        self.backend_combo.configure(state=state)
        self.category_combo.configure(state=state)
        self.model_combo.configure(state=state)
        self.size_combo.configure(state=state)
        self.pretrained_radio.configure(state=state)
        self.custom_radio.configure(state=state)
        self.apply_btn.configure(state=state)
        if enabled:
            self._toggle_custom_entry()
        else:
            self.custom_entry.configure(state="disabled")
            self.browse_btn.configure(state="disabled")

    def set_status(self, message: str, color: str = "gray70"):
        self.status_label.configure(text=message, text_color=color)

    def set_loading(self, loading: bool, message: Optional[str] = None):
        if loading:
            self._set_controls_state(False)
            self.progress_bar.configure(mode="indeterminate")
            self.progress_bar.start()
        else:
            self.progress_bar.stop()
            self.progress_bar.set(1)
            self._set_controls_state(True)
        if message:
            self.set_status(message)

    def _apply(self):
        category = self._selected_category.strip()
        model = self.model_var.get().strip()
        if not category or not model:
            messagebox.showwarning("Missing Selection", "Please select both a category and a model.")
            return

        descriptor = find_model_descriptor(category, model)
        custom_path = (
            self.custom_path_var.get().strip()
            if self.weights_var.get() == "custom"
            else ""
        )
        source_type = classify_checkpoint_source(
            weights=self.weights_var.get(),
            custom_path=custom_path,
            descriptor=descriptor,
        )
        trust_acknowledged = False
        if checkpoint_requires_trust_acknowledgement(source_type, custom_path):
            trust_acknowledged = messagebox.askyesno(
                "Security warning",
                f"{CHECKPOINT_TRUST_WARNING}\n\n"
                "Select Yes only if you trust the source of this checkpoint.",
                parent=self.winfo_toplevel(),
            )
            if not trust_acknowledged:
                self.set_status("Checkpoint loading cancelled; trust was not acknowledged.", "orange")
                return

        config: Dict[str, object] = {
            "category": category,
            "model": descriptor.name if descriptor else model,
            "provider": descriptor.provider if descriptor else "",
            "backend": descriptor.backend if descriptor else "native",
            "model_backend_filter": self._selected_backend_filter,
            "weights": self.weights_var.get(),
            "custom_weights_path": custom_path,
            "source_type": source_type.value,
            "trust_acknowledged": trust_acknowledged,
            "checkpoint_load_policy": classify_checkpoint_loader_policy(descriptor).value,
            "size": self.size_var.get().strip(),
        }

        try:
            self.set_loading(True, "Downloading model weights...")
            self.on_apply(config, self)
        except Exception as exc:
            self.set_loading(False)
            self.set_status(f"Failed to start: {exc}", "red")
            messagebox.showerror("Model Load Error", f"Failed to start model load: {exc}")


class AIModelConfigWindow:
    """Modal dialog to configure AI models using CustomTkinter."""

    def __init__(self, parent: ctk.CTk, initial_config: Dict[str, object], on_apply: AIConfigCallback):
        self.parent = parent
        self.on_apply = on_apply
        self.window = ctk.CTkToplevel(self.parent)
        self.window.title("AI Model Configuration")
        self.width = 640
        self.height = 615
        self.window.geometry(f"{self.width}x{self.height}")
        self.window.resizable(False, False)
        self.window.transient(self.parent)
        self.window.grab_set()

        self.panel = AIModelConfigPanel(
            self.window,
            initial_config,
            on_apply,
            on_cancel=self.window.destroy,
        )
        self.panel.pack(fill="both", expand=True)

        self._center_window()
        self.window.protocol("WM_DELETE_WINDOW", self.window.destroy)

    def _center_window(self):
        center_window_on_parent(self.window, self.parent, self.width, self.height)

    def set_status(self, message: str, color: str = "gray70"):
        self.panel.set_status(message, color)

    def set_loading(self, loading: bool, message: Optional[str] = None):
        self.panel.set_loading(loading, message)
