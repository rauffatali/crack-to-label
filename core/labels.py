"""Shared class-label defaults used by setup flows."""

from __future__ import annotations

CORE_TARGET_LABELS: tuple[str, ...] = (
    "crack.fatigue",
    "crack.block",
    "crack.longitudinal",
    "crack.transverse",
    "crack.edge",
    "crack.reflective",
    "pothole",
    "repair.patch",
    "patch.deteriorated",
)

