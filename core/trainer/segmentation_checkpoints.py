"""Offline allowlisted YOLO11 segmentation checkpoint references.

Besides the fixed built-in YOLO11 segmentation checkpoints, Trainer can hold
an integrity-addressed copy of an active MIIRAG parent checkpoint.  This gives
the Human Loop a safe hand-off into the *same* Trainer execution pipeline
without teaching Trainer to accept arbitrary client paths.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import shutil
import threading
import uuid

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
MIIRAG_PARENT_PREFIX = f"miirag-parent:{SEGMENTATION_FAMILY_ID}:"
MIIRAG_PARENT_DIRECTORY = ".miirag-parent-checkpoints"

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


def miirag_parent_checkpoint_registry_id(model_size: str, sha256: str) -> str:
    """Return the stable registry identity for an app-managed MIIRAG parent."""
    normalized = str(sha256 or "").removeprefix("sha256:").casefold()
    if model_size not in _MODEL_SIZE_FILENAMES:
        raise CheckpointReferenceError("The YOLO11 segmentation model size is unsupported.")
    if len(normalized) != 64 or any(char not in "0123456789abcdef" for char in normalized):
        raise CheckpointReferenceError("The MIIRAG parent checkpoint digest is invalid.")
    return f"{MIIRAG_PARENT_PREFIX}{model_size}:{normalized}"


def segmentation_checkpoint_catalog_entry(model_size: str) -> dict[str, str]:
    if model_size not in _MODEL_SIZE_FILENAMES:
        raise CheckpointReferenceError("The YOLO11 segmentation model size is unsupported.")
    return {
        "registry_id": segmentation_checkpoint_registry_id(model_size),
        "model_size": model_size,
        "filename": _MODEL_SIZE_FILENAMES[model_size],
        "display_name": _MODEL_SIZE_LABELS[model_size],
    }


def _miirag_parent_entry(registry_id: str) -> tuple[str, Path, str] | None:
    if not str(registry_id).startswith(MIIRAG_PARENT_PREFIX):
        return None
    suffix = str(registry_id)[len(MIIRAG_PARENT_PREFIX):]
    pieces = suffix.split(":")
    if len(pieces) != 2:
        raise CheckpointReferenceError("The MIIRAG parent checkpoint registry ID is invalid.")
    model_size, digest = pieces
    normalized = digest.casefold()
    if model_size not in _MODEL_SIZE_FILENAMES:
        raise CheckpointReferenceError("The MIIRAG parent checkpoint model size is unsupported.")
    if len(normalized) != 64 or any(char not in "0123456789abcdef" for char in normalized):
        raise CheckpointReferenceError("The MIIRAG parent checkpoint registry digest is invalid.")
    return (
        model_size,
        Path(MIIRAG_PARENT_DIRECTORY) / f"{model_size}-{normalized}.pt",
        normalized,
    )


def _catalog_entry(registry_id: str) -> tuple[str, Path, str | None]:
    for model_size, filename in _MODEL_SIZE_FILENAMES.items():
        if registry_id == segmentation_checkpoint_registry_id(model_size):
            return model_size, Path(filename), None
    dynamic = _miirag_parent_entry(registry_id)
    if dynamic is not None:
        return dynamic
    raise CheckpointReferenceError("The segmentation base-checkpoint registry ID is unknown.")


def _contained_file(weights_root: Path, filename: str | Path) -> Path:
    root = Path(weights_root).resolve()
    relative = Path(filename)
    if relative.is_absolute() or ".." in relative.parts:
        raise CheckpointReferenceError("The segmentation checkpoint registry entry is unsafe.")
    candidate = (root / relative).resolve()
    try:
        candidate.relative_to(root)
    except ValueError as exc:
        raise CheckpointReferenceError("The segmentation checkpoint registry entry is unsafe.") from exc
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


def install_miirag_parent_checkpoint(
    *,
    weights_root: Path,
    source_path: Path,
    model_size: str,
) -> BaseCheckpointReference:
    """Copy a verified MIIRAG parent into Trainer-owned, content-addressed storage.

    The source path is supplied only by trusted backend code after resolving an
    active MIIRAG registry entry.  The public Trainer API still accepts registry
    identities only; an ordinary client can never submit an arbitrary path.
    """
    if model_size not in _MODEL_SIZE_FILENAMES:
        raise CheckpointReferenceError("The YOLO11 segmentation model size is unsupported.")
    source = Path(source_path).expanduser().resolve()
    if not source.is_file() or source.stat().st_size <= 0:
        raise CheckpointReferenceError("The active MIIRAG parent checkpoint is unavailable.")
    digest, _cached = _sha256_file(source)
    registry_id = miirag_parent_checkpoint_registry_id(model_size, digest)
    _registered_size, relative, expected = _catalog_entry(registry_id)
    destination = _contained_file(weights_root, relative)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        existing, _ = _sha256_file(destination)
        if existing != expected:
            raise CheckpointReferenceError("The stored MIIRAG parent checkpoint failed integrity validation.")
    else:
        temporary = destination.with_name(f".{destination.name}.{uuid.uuid4().hex[:8]}.tmp")
        try:
            with source.open("rb") as read_handle, temporary.open("xb") as write_handle:
                shutil.copyfileobj(read_handle, write_handle, length=1024 * 1024)
                write_handle.flush()
                os.fsync(write_handle.fileno())
            copied, _ = _sha256_file(temporary)
            if copied != expected:
                raise CheckpointReferenceError("The MIIRAG parent checkpoint copy failed integrity validation.")
            os.replace(temporary, destination)
        finally:
            temporary.unlink(missing_ok=True)
    return validate_segmentation_checkpoint_reference(
        weights_root=weights_root,
        registry_id=registry_id,
        family_id=SEGMENTATION_FAMILY_ID,
        model_size=model_size,
        pretrained=True,
    )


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
    default_display = f"{_MODEL_SIZE_LABELS[model_size]} — local"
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
            display_name=default_display,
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
    registered_size, relative, expected_digest = _catalog_entry(str(registry_id))
    path = _contained_file(weights_root, relative)
    dynamic = expected_digest is not None
    display = (
        f"MIIRAG parent — {_MODEL_SIZE_LABELS[registered_size]} ({expected_digest[:8]})"
        if dynamic
        else f"{_MODEL_SIZE_LABELS[registered_size]} — local"
    )
    if registered_size != model_size:
        return BaseCheckpointReference(
            schema_version=CHECKPOINT_REFERENCE_SCHEMA_VERSION,
            registry_id=str(registry_id),
            display_name=display,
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
    if expected_digest is not None and checksum != expected_digest:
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
            trust_category="UNCLASSIFIED",
            availability_status="conflicted",
            compatibility_status="compatible",
            checksum_status="digest_mismatch",
            from_scratch=False,
            blocking_reasons=("BASE_CHECKPOINT_PROVENANCE_CONFLICT",),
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
        trust_category=APPLICATION_GENERATED if dynamic else USER_PROVIDED_AND_LOCALLY_HASHED,
        availability_status="available",
        compatibility_status="compatible",
        checksum_status="local_hash_cached" if cached else "local_hash_calculated",
        from_scratch=False,
        verification_method="content_addressed_copy" if dynamic else "local_sha256",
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
    dynamic_root = _contained_file(weights_root, MIIRAG_PARENT_DIRECTORY)
    if dynamic_root.is_dir():
        for path in sorted(dynamic_root.glob("*.pt"), key=lambda item: item.name):
            stem = path.stem
            try:
                model_size, digest = stem.split("-", 1)
                registry_id = miirag_parent_checkpoint_registry_id(model_size, digest)
                entries.append(
                    validate_segmentation_checkpoint_reference(
                        weights_root=weights_root,
                        registry_id=registry_id,
                        family_id=family_id,
                        model_size=model_size,
                        pretrained=True,
                    )
                )
            except (ValueError, CheckpointReferenceError):
                continue
    return tuple(entries)


def resolve_trusted_segmentation_checkpoint_path(
    *, weights_root: Path, registry_id: str, expected_sha256: str
) -> Path:
    _model_size, relative, registry_digest = _catalog_entry(str(registry_id))
    path = _contained_file(weights_root, relative)
    if not path.is_file() or path.stat().st_size <= 0:
        raise CheckpointReferenceError("The policy-approved local segmentation checkpoint is unavailable.")
    actual, _cached = _sha256_file(path)
    normalized = str(expected_sha256 or "").removeprefix("sha256:")
    if not normalized or actual != normalized:
        raise CheckpointReferenceError("The policy-approved segmentation checkpoint checksum changed.")
    if registry_digest is not None and actual != registry_digest:
        raise CheckpointReferenceError("The MIIRAG parent checkpoint registry identity no longer matches its bytes.")
    return path
