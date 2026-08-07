"""Shared dataset-layout constants for source annotation discovery.

The source-mask directory list is intentionally ordered. Canonical Crack-to-Label
layouts (``masks`` and ``mask``) win when more than one representation is present,
while ``annotations`` is accepted as a compatibility fallback for pixel-mask
datasets such as EdmCrack600.

The ``annotations`` directory can still contain Pascal VOC XML or COCO JSON files.
Callers must filter by file type/pattern rather than treating every file in that
directory as a mask.
"""

from __future__ import annotations


SOURCE_MASK_DIR_NAMES: tuple[str, ...] = ("masks", "mask", "annotations")
