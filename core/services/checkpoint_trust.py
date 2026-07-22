"""Source classification and acknowledgement policy for model checkpoints.

This module deliberately does not inspect or deserialize checkpoint contents.
It classifies the source selected by the application so callers can require an
explicit trusted-source acknowledgement before invoking an existing loader.
"""

from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import Any, Optional


class CheckpointSource(str, Enum):
    BUILT_IN = "built_in"
    REPOSITORY = "repository"
    MANAGED_UPLOAD = "managed_upload"
    EXTERNAL_LOCAL = "external_local"


class CheckpointLoaderPolicy(str, Enum):
    RESTRICTED = "restricted"
    TRUSTED_LEGACY = "trusted_legacy"
    FRAMEWORK_MANAGED = "framework_managed"


TRUST_ACK_REQUIRED_CODE = "CHECKPOINT_TRUST_ACK_REQUIRED"
CHECKPOINT_TRUST_WARNING = (
    "PyTorch .pt and .pth checkpoint files may contain serialized Python "
    "objects that can execute code when loaded. Only continue if this "
    "checkpoint came from a source you trust. Crack to Label has not "
    "verified the checkpoint's contents."
)


def classify_checkpoint_source(
    *,
    weights: str,
    custom_path: Optional[str],
    descriptor: Any = None,
) -> CheckpointSource:
    """Derive source type from authoritative configuration fields."""
    if str(weights or "").strip().lower() == "custom":
        reference = str(custom_path or "").strip()
        if reference.lower().startswith("managed:"):
            return CheckpointSource.MANAGED_UPLOAD
        return CheckpointSource.EXTERNAL_LOCAL

    backend = str(getattr(descriptor, "backend", "") or "").strip().lower()
    repository_id = str(
        getattr(descriptor, "repository_id", "") or ""
    ).strip()
    if backend == "hf" or repository_id:
        return CheckpointSource.REPOSITORY
    return CheckpointSource.BUILT_IN


def checkpoint_requires_trust_acknowledgement(
    source_type: CheckpointSource,
    custom_path: Optional[str],
) -> bool:
    """Return whether the selected custom PyTorch checkpoint needs consent."""
    if source_type not in {
        CheckpointSource.MANAGED_UPLOAD,
        CheckpointSource.EXTERNAL_LOCAL,
    }:
        return False
    reference = str(custom_path or "").strip()
    if source_type is CheckpointSource.MANAGED_UPLOAD:
        reference = reference[len("managed:") :]
    return Path(reference).suffix.lower() in {".pt", ".pth"}


def classify_checkpoint_loader_policy(descriptor: Any) -> CheckpointLoaderPolicy:
    """Describe the active adapter's checkpoint deserialization boundary."""
    backend = str(getattr(descriptor, "backend", "") or "").strip().lower()
    name = str(getattr(descriptor, "name", "") or "").strip().lower()
    if backend in {"ultralytics", "roboflow"}:
        return CheckpointLoaderPolicy.TRUSTED_LEGACY
    if backend == "torchvision" or name in {"sam", "sam 2.1", "sam 3"}:
        return CheckpointLoaderPolicy.RESTRICTED
    return CheckpointLoaderPolicy.FRAMEWORK_MANAGED
