"""Lightweight shared identity helpers for annotation metadata sidecars."""

from __future__ import annotations

import hashlib
import json
import os
from typing import Dict


def _stable_hex(value: str) -> str:
    return hashlib.sha1(str(value or "").encode("utf-8", errors="ignore")).hexdigest()


def default_source_dataset_id(dataset_path: str) -> str:
    root = os.path.normpath(str(dataset_path or ""))
    return os.path.basename(root.rstrip("\\/")) or "dataset"


def metadata_annotation_id(
    source_dataset_id: str,
    image_rel_path: str,
    annotation_format: str,
    position: int,
    canonical_label: str,
    instance_id: int,
    geometry: Dict[str, object],
) -> str:
    """Return the stable annotation id used by the METADATA exporter.

    ``position`` is zero based and is used only when there is no positive
    instance id.
    """
    rel_path = str(image_rel_path or "").replace("\\", "/").strip()
    image_gid = f"img_{_stable_hex(f'{source_dataset_id}::{rel_path}')[:16]}"
    fmt = "bbox" if str(annotation_format).strip().lower() == "bbox" else "polygon"
    try:
        parsed_instance_id = int(instance_id)
    except (TypeError, ValueError):
        parsed_instance_id = 0
    discriminator = parsed_instance_id if parsed_instance_id > 0 else int(position) + 1
    geometry_hash = _stable_hex(json.dumps(geometry, sort_keys=True))[:16]
    key = f"{image_gid}::{fmt}::{discriminator}::{str(canonical_label or '').strip()}::{geometry_hash}"
    return f"ann_{_stable_hex(key)[:20]}"
