"""Build and verify MIIRAG baseline splits from a completed dataset audit.

The dataset audit and split manifest are deliberately separate artifacts. The
audit proves that image/mask pairs are structurally usable; the split manifest
freezes only the image IDs used for training, validation, and untouched testing.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Mapping

from core.miirag.splits import (
    DatasetSplitConfig,
    DatasetSplitManifest,
    build_split_manifest,
)


_REQUIRED_ZERO_COUNTS = (
    "missing_mask_count",
    "orphan_mask_count",
    "duplicate_image_stem_count",
    "dimension_mismatch_count",
    "unreadable_file_count",
)


def image_ids_from_audit(report: Mapping[str, Any]) -> tuple[str, ...]:
    """Extract and validate the exact image inventory from an audit report.

    A split must never be frozen from an audit that reported structural issues.
    Every image must have exactly one audited pair entry and image IDs must be
    unique. Mask paths remain in the audit artifact and are not duplicated in
    the baseline split manifest.
    """

    summary = report.get("summary")
    pairs = report.get("pairs")
    if not isinstance(summary, Mapping) or not isinstance(pairs, list):
        raise ValueError("Dataset audit must contain 'summary' and 'pairs'.")
    if not bool(summary.get("ready_for_split")):
        raise ValueError("Dataset audit is not marked ready_for_split.")

    for field in _REQUIRED_ZERO_COUNTS:
        if int(summary.get(field, -1)) != 0:
            raise ValueError(f"Dataset audit cannot be split while {field} is non-zero.")

    expected = int(summary.get("image_count", -1))
    paired = int(summary.get("paired_count", -1))
    if expected <= 0 or paired != expected or len(pairs) != expected:
        raise ValueError("Audit image_count, paired_count, and pair inventory must agree.")

    image_ids: list[str] = []
    for pair in pairs:
        if not isinstance(pair, Mapping):
            raise ValueError("Every audit pair entry must be an object.")
        image_id = str(pair.get("image", "")).replace("\\", "/").strip()
        mask_id = str(pair.get("mask", "")).replace("\\", "/").strip()
        if not image_id or not mask_id:
            raise ValueError("Every audit pair must contain non-empty image and mask paths.")
        image_ids.append(image_id)

    if len(image_ids) != len(set(image_ids)):
        raise ValueError("Audit contains duplicate image IDs.")
    return tuple(sorted(image_ids))


def build_baseline_manifest_from_audit(
    report: Mapping[str, Any],
    config: DatasetSplitConfig | None = None,
    *,
    created_at: datetime | None = None,
) -> DatasetSplitManifest:
    """Freeze a deterministic baseline split from a clean dataset audit."""

    image_ids = image_ids_from_audit(report)
    return build_split_manifest(image_ids, config=config, created_at=created_at)


def verify_manifest_against_audit(
    manifest: DatasetSplitManifest,
    report: Mapping[str, Any],
) -> None:
    """Reject a frozen split if the audited image inventory has changed."""

    manifest.verify_source(image_ids_from_audit(report))
