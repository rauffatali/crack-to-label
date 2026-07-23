from __future__ import annotations

from typing import Any

import torch

from models.base import BaseModelRunner
from core.models.weights import ensure_weights_dir


def require_transformers() -> Any:
    """Import Transformers lazily so native runners still work without it."""
    try:
        import transformers
    except ImportError as exc:
        raise ImportError(
            "Hugging Face model runners require the transformers package. "
            "Install transformers before selecting a Hugging Face backend model."
        ) from exc
    return transformers


class HuggingFaceModelRunner(BaseModelRunner):
    """Shared base for Transformers-backed vision runners."""

    task_name = "huggingface"

    def __init__(
        self,
        descriptor,
        *,
        device: str | None = None,
        model_params: dict | None = None,
    ):
        super().__init__(descriptor, device=device)
        self.model_params = model_params or {}
        self._processor = None
        self._checkpoint_id = ""
        self.hf_token: str | None = None

    def _cache_dir(self) -> str:
        """Return this app's local Hugging Face cache directory."""
        cache_dir = ensure_weights_dir() / "huggingface" / "hub"
        cache_dir.mkdir(parents=True, exist_ok=True)
        return str(cache_dir)

    def _checkpoint_for_source(self, weights_source: str, custom_path: str) -> str:
        if weights_source == "custom":
            if not custom_path:
                raise ValueError("Provide a local Hugging Face model directory or checkpoint ID.")
            return custom_path

        size_key = (weights_source or "").strip() or self.descriptor.default_size
        checkpoint_ids = getattr(self.descriptor, "checkpoint_ids", None) or {}
        checkpoint_id = checkpoint_ids.get(size_key)
        if checkpoint_id:
            return checkpoint_id

        if size_key in (self.descriptor.available_sizes or ()):
            raise ValueError(
                f"No Hugging Face checkpoint is configured for size '{size_key}' "
                f"on model '{self.descriptor.name}'."
            )
        return size_key

    def _from_pretrained_kwargs(self) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "trust_remote_code": False,
            "cache_dir": self._cache_dir(),
        }
        if self.hf_token:
            kwargs["token"] = self.hf_token
        revision = self.model_params.get("revision")
        if revision:
            kwargs["revision"] = str(revision)
        if self.model_params.get("local_files_only"):
            kwargs["local_files_only"] = True
        torch_dtype = self.model_params.get("torch_dtype")
        if torch_dtype:
            kwargs["torch_dtype"] = self._resolve_torch_dtype(torch_dtype)
        return kwargs

    @staticmethod
    def _resolve_torch_dtype(value: Any):
        if value is None or isinstance(value, torch.dtype):
            return value
        normalized = str(value).strip().lower()
        if normalized in {"auto", ""}:
            return "auto"
        dtype = getattr(torch, normalized, None)
        if isinstance(dtype, torch.dtype):
            return dtype
        raise ValueError(f"Unsupported torch dtype '{value}'.")

    def _move_batch_to_device(self, batch: Any) -> Any:
        to_fn = getattr(batch, "to", None)
        if callable(to_fn):
            return to_fn(self.device)
        if isinstance(batch, dict):
            return {
                key: value.to(self.device) if hasattr(value, "to") else value
                for key, value in batch.items()
            }
        return batch

    def _id_to_label(self, class_id: int) -> str:
        id_to_label = getattr(getattr(self._model, "config", None), "id2label", None) or {}
        label = id_to_label.get(int(class_id))
        return str(label) if label is not None else f"class_{int(class_id)}"

    def dispose(self) -> None:
        """Release model, processor, checkpoint, and credential references."""
        self._processor = None
        self._checkpoint_id = ""
        self.hf_token = None
        super().dispose()
