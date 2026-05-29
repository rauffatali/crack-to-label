"""Shared class-label defaults used by setup flows.

These follow the Table 7 default set: yes, yes/conditional, and conditional
classes that should seed the setup window when a dataset has no labels yet.
"""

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
    "repair.patch_deteriorated",
    "repair.sealed",
    "deformation.rutting",
    "deformation.shoving",
    "surface.raveling",
    "surface.bleeding",
    "edge.deterioration",
    "joint.seal_damage",
    "joint.spalling",
    "surface.scaling",
)
