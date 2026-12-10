"""Canonical Trainer identity helpers shared by Annotator and strict workers.

Keep this module standard-library only. Ordered class-map digests retain the
original canonical encoding used by persisted snapshots, runs and Model Lake.
"""

from dataclasses import asdict, is_dataclass
import hashlib
import json
import math
from typing import Any, Mapping, Sequence


class RawOutputValidationError(ValueError):
    """Persisted app output cannot be safely used as reviewed content."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def _digest_json(value: Any) -> str:
    try:
        encoded = json.dumps(
            _json_value(value),
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    except (TypeError, ValueError, OverflowError) as exc:
        raise RawOutputValidationError(
            "invalid_annotations", "Parsed annotations contain invalid values."
        ) from exc
    return hashlib.sha256(encoded).hexdigest()


def _json_value(value: Any) -> Any:
    if is_dataclass(value):
        return _json_value(asdict(value))
    if hasattr(value, "model_dump"):
        return _json_value(value.model_dump(mode="json"))
    if isinstance(value, Mapping):
        return {
            str(key): _json_value(item)
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
        }
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("non-finite value")
        return 0.0 if value == 0 else float(value)
    if isinstance(value, (str, int, bool)) or value is None:
        return value
    if hasattr(value, "item"):
        return _json_value(value.item())
    raise TypeError(f"unsupported annotation value: {type(value).__name__}")


def class_map_digest(class_labels: Sequence[str]) -> str:
    labels = [str(value or "").strip() for value in class_labels]
    if any(not label for label in labels) or len(set(labels)) != len(labels):
        raise RawOutputValidationError("invalid_class_map", "The ordered class map is invalid.")
    return _digest_json({"labels": labels})
