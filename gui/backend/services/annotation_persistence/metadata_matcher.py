"""Compatibility exports for persisted annotation metadata matching."""

from core.io.metadata_matcher import (
    BOX_EXACT_QUANTUM,
    BOX_TOLERANCE_PX,
    NEAR_TIE_MARGIN_PX,
    POLYGON_EXACT_QUANTUM,
    POLYGON_TOLERANCE_PX,
    MetadataMatchResult,
    match_review_metadata,
)

__all__ = [
    "BOX_EXACT_QUANTUM",
    "BOX_TOLERANCE_PX",
    "NEAR_TIE_MARGIN_PX",
    "POLYGON_EXACT_QUANTUM",
    "POLYGON_TOLERANCE_PX",
    "MetadataMatchResult",
    "match_review_metadata",
]
