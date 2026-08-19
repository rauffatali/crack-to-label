"""Offline allowlisted YOLO11 segmentation checkpoint references.

This is deliberately separate from the proven detection acquisition service
until segmentation execution reaches parity.  It accepts only stable registry
IDs mapped to fixed filenames below the application weights root, performs
containment and SHA-256 validation, and never downloads or deserializes model
bytes.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
import threading

from .checkpoints import (
    APPLICATION_GENERATED,
    BaseCheckpointReference,
    CHECKPOINT_KIND,
    CHECKPOINT_REFERENCE_SCHEMA_VERSION,
    FRAMEWORK_ID,
    USER_PROVIDED_AND_LOCALLY_HASHED,
    CheckpointReferenceError,
)

SEGMENTATION_FAMILY_ID = "yolo11-segmentation"
SEGMENTATION_TASK_ID = "instance_segmentation"

_MODEL_SIZE_FILENAMES = {
    "nano": "yolo11n-seg.pt",
    "small": "yolo11s-seg.pt",
    "medium": "yolo11m-seg.pt",
}
_MODEL_SIZE_LABELS = {
    "nano": "YOLO11 Nano Segmentation",
    "small": "YOLO11 Small Segmentation",
    "medium": "YOLO11 Medium Segmentation",
}
_checksum_lock = threading.RLock()
_checksum_cache: dict[tuple[str, int, int], str] = {}


def segmentation_checkpoint_registry_id(model_size: str) -> str:
    if model_size not in _MODEL_SIZE_FILENAMES:
        raise CheckpointReferenceError("The YOLO11 segmentation model size is unsupported.")
    return f"builtin:{SEGMENTATION_FAMILY_ID}:{model_size}"


def segmentation_checkpoint_catalog_entry(model_size: str) -> dict[str, str]:
    if model_size not in _MODEL_SIZE_FILENAMES:
        raise CheckpointReferenceError("The YOLO11 segmentation model size is unsupported.")
    return {
        "registry_id": segmentation_checkpoint_registry_id(model_size),
        "model_size": model_size,
        "filename": _MODEL_SIZE_FILENAMES[model_size],
        "display_name": _MODEL_SIZE_LABELS[model_size],
    }


def _catalog_entry(registry_id: str) -> tuple[str, str]:
    for model_size, filename in _MODEL_SIZE_FILENAMES.items():
        if registry_id == segmentation_checkpoint_registry_id(model_size):
            return model_size, filename
    raise CheckpointReferenceError("The segmentation base-checkpoint registry ID is unknown.")


def _contained_file(weights_root: Path, filename: str) -> Path:
    root = Path(weights_root).resolve()
    candidate = (root / filename).resolve()
    if candidate.parent != root:
        raise CheckpointReferenceError("The segmentation checkpoint registry entry is unsafe.")
    return candidate


def _sha256_file(path: Path) -> tuple[str, bool]:
    stat = path.stat()
    key = (str(path.resolve()), int(stat.st_size), int(stat.st_mtime_ns))
    with _checksum_lock:
        cached = _checksum_cache.get(key)
    if cached:
        return cached, True
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    value = digest.hexdigest()
    with _checksum_lock:
        for existing in tuple(_checksum_cache):
            if existing[0] == key[0] and existing != key:
                _checksum_cache.pop(existing, None)
        _checksum_cache[key] = value
    return value, False


def validate_segmentation_checkpoint_reference(
    *,
    weights_root: Path,
    registry_id: str | None,
    family_id: str,
    model_size: str,
    pretrained: bool,
) -> BaseCheckpointReference:
    if family_id != SEGMENTATION_FAMILY_ID:
        raise CheckpointReferenceError("The segmentation checkpoint family is unsupported.")
    if model_size not in _MODEL_SIZE_FILENAMES:
        raise CheckpointReferenceError("The YOLO11 segmentation model size is unsupported.")
    display = f"{_MODEL_SIZE_LABELS[model_size]} — local"
    if not pretrained:
        if registry_id not in {None, "", "from_scratch"}:
            raise CheckpointReferenceError(
                "A checkpoint cannot be selected when pretrained training is disabled."
            )
        return BaseCheckpointReference(
            schema_version=CHECKPOINT_REFERENCE_SCHEMA_VERSION,
            registry_id=None,
            display_name="YOLO11 Segmentation — from scratch",
            checkpoint_kind=None,
            framework=FRAMEWORK_ID,
            task=SEGMENTATION_TASK_ID,
            family_id=family_id,
            model_size=model_size,
            file_size_bytes=0,
            sha256=None,
            trust_category="not_applicable",
            availability_status="not_required",
            compatibility_status="compatible",
            checksum_status="not_required",
            from_scratch=True,
        )
    if not registry_id:
        return BaseCheckpointReference(
            schema_version=CHECKPOINT_REFERENCE_SCHEMA_VERSION,
            registry_id=None,
            display_name=display,
            checkpoint_kind=CHECKPOINT_KIND,
            framework=FRAMEWORK_ID,
            task=SEGMENTATION_TASK_ID,
            family_id=family_id,
            model_size=model_size,
            file_size_bytes=0,
            sha256=None,
            trust_category="UNCLASSIFIED",
            availability_status="missing",
            compatibility_status="unknown",
            checksum_status="not_checked",
            from_scratch=False,
            blocking_reasons=("BASE_CHECKPOINT_REQUIRED",),
        )
    registered_size, filename = _catalog_entry(str(registry_id))
    path = _contained_file(weights_root, filename)
    if registered_size != model_size:
        return BaseCheckpointReference(
            schema_version=CHECKPOINT_REFERENCE_SCHEMA_VERSION,
            registry_id=str(registry_id),
            display_name=f"{_MODEL_SIZE_LABELS[registered_size]} — local",
            checkpoint_kind=CHECKPOINT_KIND,
            framework=FRAMEWORK_ID,
            task=SEGMENTATION_TASK_ID,
            family_id=family_id,
            model_size=registered_size,
            file_size_bytes=path.stat().st_size if path.is_file() else 0,
            sha256=None,
            trust_category="UNCLASSIFIED",
            availability_status="available" if path.is_file() else "missing",
            compatibility_status="incompatible",
            checksum_status="not_checked",
            from_scratch=False,
            blocking_reasons=("BASE_CHECKPOINT_MODEL_SIZE_MISMATCH",),
        )
    if not path.is_file():
        return BaseCheckpointReference(
            schema_version=CHECKPOINT_REFERENCE_SCHEMA_VERSION,
            registry_id=str(registry_id),
            display_name=display,
            checkpoint_kind=CHECKPOINT_KIND,
            framework=FRAMEWORK_ID,
            task=SEGMENTATION_TASK_ID,
            family_id=family_id,
            model_size=model_size,
            file_size_bytes=0,
            sha256=None,
            trust_category="UNCLASSIFIED",
            availability_status="missing",
            compatibility_status="compatible",
            checksum_status="not_checked",
            from_scratch=False,
            blocking_reasons=("BASE_CHECKPOINT_MISSING",),
        )
    try:
        size = path.stat().st_size
        if size <= 0:
            raise OSError("empty checkpoint")
        checksum, cached = _sha256_file(path)
    except OSError:
        return BaseCheckpointReference(
            schema_version=CHECKPOINT_REFERENCE_SCHEMA_VERSION,
            registry_id=str(registry_id),
            display_name=display,
            checkpoint_kind=CHECKPOINT_KIND,
            framework=FRAMEWORK_ID,
            task=SEGMENTATION_TASK_ID,
            family_id=family_id,
            model_size=model_size,
            file_size_bytes=0,
            sha256=None,
            trust_category="UNCLASSIFIED",
            availability_status="unreadable",
            compatibility_status="compatible",
            checksum_status="failed",
            from_scratch=False,
            blocking_reasons=("BASE_CHECKPOINT_UNREADABLE",),
        )
    return BaseCheckpointReference(
        schema_version=CHECKPOINT_REFERENCE_SCHEMA_VERSION,
        registry_id=str(registry_id),
        display_name=display,
        checkpoint_kind=CHECKPOINT_KIND,
        framework=FRAMEWORK_ID,
        task=SEGMENTATION_TASK_ID,
        family_id=family_id,
        model_size=model_size,
        file_size_bytes=size,
        sha256=checksum,
        trust_category=USER_PROVIDED_AND_LOCALLY_HASHED,
        availability_status="available",
        compatibility_status="compatible",
        checksum_status="local_hash_cached" if cached else "local_hash_calculated",
        from_scratch=False,
        verification_method="local_sha256",
    )


def list_local_segmentation_checkpoints(
    *, weights_root: Path, family_id: str = SEGMENTATION_FAMILY_ID
) -> tuple[BaseCheckpointReference, ...]:
    if family_id != SEGMENTATION_FAMILY_ID:
        return ()
    entries: list[BaseCheckpointReference] = []
    for model_size, filename in _MODEL_SIZE_FILENAMES.items():
        if not _contained_file(weights_root, filename).is_file():
            continue
        entries.append(
            validate_segmentation_checkpoint_reference(
                weights_root=weights_root,
                registry_id=segmentation_checkpoint_registry_id(model_size),
                family_id=family_id,
                model_size=model_size,
                pretrained=True,
            )
        )
    return tuple(entries)


def resolve_trusted_segmentation_checkpoint_path(
    *, weights_root: Path, registry_id: str, expected_sha256: str
) -> Path:
    _model_size, filename = _catalog_entry(str(registry_id))
    path = _contained_file(weights_root, filename)
    if not path.is_file() or path.stat().st_size <= 0:
        raise CheckpointReferenceError("The policy-approved local segmentation checkpoint is unavailable.")
    actual, _cached = _sha256_file(path)
    normalized = str(expected_sha256 or "").removeprefix("sha256:")
    if not normalized or actual != normalized:
        raise CheckpointReferenceError("The policy-approved segmentation checkpoint checksum changed.")
    return path
