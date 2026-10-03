"""Optional, compact provenance attached to individual annotations.

The structure is deliberately independent from geometry and review fields.  It is
safe to omit for legacy data and is only persisted in the metadata sidecar.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import ntpath
import os
from typing import Any, Mapping, Optional

ORIGINS = {"manual", "ai", "imported", "derived", "unknown"}
MAX_IDENTIFIER_LENGTH = 160


@dataclass
class AnnotationProvenance:
    origin: str = "unknown"
    ai_assisted: bool = False
    model_id: Optional[str] = None
    model_version: Optional[str] = None
    initial_score: Optional[float] = None
    human_modified: bool = False
    human_confirmed: Optional[bool] = None

    def normalized(self) -> "AnnotationProvenance":
        origin = str(self.origin or "unknown").strip().lower()
        if origin not in ORIGINS:
            origin = "unknown"
        def safe(value: Any) -> Optional[str]:
            if value is None:
                return None
            value = str(value).strip()
            if "/" in value or "\\" in value:
                value = ntpath.basename(value)
            return value[:MAX_IDENTIFIER_LENGTH] or None
        score = self.initial_score
        try:
            score = float(score) if score is not None and math.isfinite(float(score)) else None
        except (TypeError, ValueError):
            score = None
        return AnnotationProvenance(
            origin=origin,
            ai_assisted=bool(self.ai_assisted),
            model_id=safe(self.model_id),
            model_version=safe(self.model_version),
            initial_score=score,
            human_modified=bool(self.human_modified),
            human_confirmed=None if self.human_confirmed is None else bool(self.human_confirmed),
        )

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self.normalized())
        return {k: v for k, v in value.items() if v is not None}


def provenance_from_value(value: Any, *, default_origin: str = "unknown") -> AnnotationProvenance:
    if isinstance(value, AnnotationProvenance):
        return value.normalized()
    if hasattr(value, "model_dump"):
        try:
            value = value.model_dump()
        except Exception:
            value = None
    if not isinstance(value, Mapping):
        return AnnotationProvenance(origin=default_origin).normalized()
    return AnnotationProvenance(
        origin=value.get("origin", default_origin),
        ai_assisted=value.get("ai_assisted", False),
        model_id=value.get("model_id"),
        model_version=value.get("model_version"),
        initial_score=value.get("initial_score"),
        human_modified=value.get("human_modified", False),
        human_confirmed=value.get("human_confirmed"),
    ).normalized()


def provenance_list(values: Any, count: int, *, default_origin: str = "unknown") -> list[AnnotationProvenance]:
    raw = list(values or []) if isinstance(values, (list, tuple)) else []
    out = [provenance_from_value(v, default_origin=default_origin) for v in raw[:count]]
    out.extend(AnnotationProvenance(origin=default_origin).normalized() for _ in range(count - len(out)))
    return out


def safe_model_id(config: Mapping[str, Any] | None) -> tuple[Optional[str], Optional[str]]:
    """Derive a logical provider/model identifier without paths or credentials."""
    cfg = dict(config or {})
    provider = str(cfg.get("provider") or cfg.get("backend") or "").strip().lower()
    model = str(cfg.get("model") or cfg.get("repository_id") or "").strip()
    if not model:
        return None, None
    model = os.path.basename(model.replace("\\", "/"))
    ident = f"{provider}:{model}" if provider else model
    revision = cfg.get("repository_revision") or cfg.get("revision") or cfg.get("version")
    if revision:
        revision_text = os.path.basename(str(revision).strip().replace("\\", "/"))
        return ident[:MAX_IDENTIFIER_LENGTH], revision_text[:MAX_IDENTIFIER_LENGTH] or None
    return ident[:MAX_IDENTIFIER_LENGTH], None
