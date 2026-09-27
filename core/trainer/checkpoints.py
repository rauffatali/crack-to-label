"""Offline, file-only validation for Trainer base-checkpoint references.

The registry in this module is intentionally narrow.  It exposes stable IDs
for known YOLO11 detection filenames below the application's trusted weights
root.  It never accepts a client path, creates the root, downloads a file, or
deserializes a checkpoint.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import threading
from typing import Any


CHECKPOINT_REFERENCE_SCHEMA_VERSION = 1
CHECKPOINT_REGISTRY_VERSION = 1
CHECKPOINT_KIND = "pytorch_checkpoint"
FRAMEWORK_ID = "ultralytics"
TASK_ID = "object_detection"
FAMILY_ID = "yolo11-detection"
AUTHORITY_CHECKSUM_VERIFIED = "AUTHORITY_CHECKSUM_VERIFIED"
DOWNLOADED_AND_LOCALLY_HASHED = "DOWNLOADED_AND_LOCALLY_HASHED"
USER_PROVIDED_AND_LOCALLY_HASHED = "USER_PROVIDED_AND_LOCALLY_HASHED"
APPLICATION_GENERATED = "APPLICATION_GENERATED"
ACQUISITION_PROVENANCE_SCHEMA_VERSION = 1
_PROVENANCE_DIRECTORY = ".checkpoint-provenance"

_MODEL_SIZE_FILENAMES = {
    "nano": "yolo11n.pt",
    "small": "yolo11s.pt",
    "medium": "yolo11m.pt",
}
_MODEL_SIZE_LABELS = {
    "nano": "YOLO11 Nano",
    "small": "YOLO11 Small",
    "medium": "YOLO11 Medium",
}
_checksum_lock = threading.RLock()
_checksum_cache: dict[tuple[str, int, int], str] = {}


class CheckpointReferenceError(ValueError):
    """A checkpoint registry reference is invalid or incompatible."""


@dataclass(frozen=True)
class BaseCheckpointReference:
    schema_version: int
    registry_id: str | None
    display_name: str
    checkpoint_kind: str | None
    framework: str
    task: str
    family_id: str
    model_size: str
    file_size_bytes: int
    sha256: str | None
    trust_category: str
    availability_status: str
    compatibility_status: str
    checksum_status: str
    from_scratch: bool
    blocking_reasons: tuple[str, ...] = ()
    asset_version: str | None = None
    expected_sha256: str | None = None
    verification_method: str | None = None
    provenance_schema_version: int | None = None
    acquisition_provenance: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def checkpoint_registry_id(model_size: str) -> str:
    if model_size not in _MODEL_SIZE_FILENAMES:
        raise CheckpointReferenceError("The YOLO11 model size is unsupported.")
    return f"builtin:yolo11-detection:{model_size}"


def checkpoint_catalog_entry(model_size: str) -> dict[str, str]:
    """Return inert metadata for one allowlisted YOLO11 checkpoint.

    The catalog contains identities and filenames only.  Network source
    selection remains outside this file-only validation module.
    """
    if model_size not in _MODEL_SIZE_FILENAMES:
        raise CheckpointReferenceError("The YOLO11 model size is unsupported.")
    return {
        "registry_id": checkpoint_registry_id(model_size),
        "model_size": model_size,
        "filename": _MODEL_SIZE_FILENAMES[model_size],
        "display_name": _MODEL_SIZE_LABELS[model_size],
    }


def checkpoint_provenance_path(weights_root: Path, model_size: str) -> Path:
    """Return the app-owned sidecar path for one fixed catalog entry."""
    metadata = checkpoint_catalog_entry(model_size)
    root = Path(weights_root).resolve()
    directory = (root / _PROVENANCE_DIRECTORY).resolve()
    if directory.parent != root:
        raise CheckpointReferenceError("The checkpoint provenance directory is unsafe.")
    candidate = (directory / f"{metadata['filename']}.json").resolve()
    if candidate.parent != directory:
        raise CheckpointReferenceError("The checkpoint provenance entry is unsafe.")
    return candidate


def _catalog_entry(registry_id: str) -> tuple[str, str]:
    for model_size, filename in _MODEL_SIZE_FILENAMES.items():
        if registry_id == checkpoint_registry_id(model_size):
            return model_size, filename
    raise CheckpointReferenceError("The base-checkpoint registry ID is unknown.")


def _contained_file(weights_root: Path, filename: str) -> Path:
    root = Path(weights_root).resolve()
    candidate = (root / filename).resolve()
    if candidate.parent != root:
        raise CheckpointReferenceError("The base-checkpoint registry entry is unsafe.")
    return candidate


def resolve_trusted_checkpoint_path(
    *, weights_root: Path, registry_id: str, expected_sha256: str
) -> Path:
    """Resolve a sealed catalog identity to a locally integrity-verified file.

    This is intentionally a worker-facing primitive.  It never accepts a
    path, never creates the weights directory, and never downloads.
    """
    _model_size, filename = _catalog_entry(str(registry_id))
    path = _contained_file(weights_root, filename)
    if not path.is_file() or path.stat().st_size <= 0:
        raise CheckpointReferenceError("The policy-approved local checkpoint is unavailable.")
    actual, _cached = _sha256_file(path)
    normalized = str(expected_sha256 or "").removeprefix("sha256:")
    if not normalized or actual != normalized:
        raise CheckpointReferenceError("The policy-approved local checkpoint checksum changed.")
    return path


def _validated_acquisition_provenance(
    *,
    weights_root: Path,
    model_size: str,
    registry_id: str,
    actual_sha256: str,
    actual_size: int,
) -> tuple[dict[str, Any] | None, str | None]:
    """Read safe acquisition metadata and reject disagreement with local bytes."""
    path = checkpoint_provenance_path(weights_root, model_size)
    if not path.exists():
        return None, None
    try:
        if not path.is_file() or path.stat().st_size <= 0 or path.stat().st_size > 64 * 1024:
            raise ValueError("invalid provenance file")
        payload = json.loads(path.read_text(encoding="utf-8"))
        required = {
            "acquisition_schema_version",
            "registry_id",
            "model_family",
            "model_size",
            "asset_version",
            "requested_source_identity",
            "final_approved_host",
            "final_approved_url_identity",
            "redirect_count",
            "content_type",
            "content_length",
            "downloaded_byte_count",
            "download_completed_at",
            "actual_sha256",
            "expected_sha256",
            "verification_method",
            "trust_category",
        }
        if not isinstance(payload, dict) or set(payload) != required:
            raise ValueError("unexpected provenance schema")
        if (
            payload["acquisition_schema_version"] != ACQUISITION_PROVENANCE_SCHEMA_VERSION
            or payload["registry_id"] != registry_id
            or payload["model_family"] != FAMILY_ID
            or payload["model_size"] != model_size
            or payload["actual_sha256"] != actual_sha256
            or payload["downloaded_byte_count"] != actual_size
            or payload["trust_category"]
            not in {AUTHORITY_CHECKSUM_VERIFIED, DOWNLOADED_AND_LOCALLY_HASHED}
            or payload["verification_method"]
            not in {"authority_manifest_sha256", "post_download_sha256"}
        ):
            raise ValueError("provenance does not match checkpoint")
        expected = payload["expected_sha256"]
        if payload["trust_category"] == AUTHORITY_CHECKSUM_VERIFIED:
            if not isinstance(expected, str) or expected != actual_sha256:
                raise ValueError("authority digest mismatch")
        elif expected is not None:
            raise ValueError("unexpected digest for local-hash trust")
        safe_strings = (
            "asset_version",
            "requested_source_identity",
            "final_approved_host",
            "final_approved_url_identity",
            "content_type",
            "download_completed_at",
        )
        if any(not isinstance(payload[key], str) or not payload[key] for key in safe_strings):
            raise ValueError("invalid provenance identity")
        if (
            not isinstance(payload["redirect_count"], int)
            or payload["redirect_count"] < 0
            or payload["redirect_count"] > 10
            or payload["content_length"] is not None
            and (
                not isinstance(payload["content_length"], int)
                or payload["content_length"] <= 0
            )
        ):
            raise ValueError("invalid provenance transfer metadata")
        return payload, None
    except (OSError, UnicodeError, ValueError, json.JSONDecodeError, TypeError):
        return None, "BASE_CHECKPOINT_PROVENANCE_CONFLICT"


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
        # Size and nanosecond mtime are part of the cache key.  Remove older
        # entries for this exact path so the process cache remains bounded.
        for existing in tuple(_checksum_cache):
            if existing[0] == key[0] and existing != key:
                _checksum_cache.pop(existing, None)
        _checksum_cache[key] = value
    return value, False


def validate_base_checkpoint_reference(
    *,
    weights_root: Path,
    registry_id: str | None,
    family_id: str,
    model_size: str,
    pretrained: bool,
    expected_framework: str = FRAMEWORK_ID,
    expected_task: str = TASK_ID,
) -> BaseCheckpointReference:
    """Validate one policy-approved local registry reference without loading it."""
    if family_id != FAMILY_ID:
        raise CheckpointReferenceError("The checkpoint family is unsupported.")
    if model_size not in _MODEL_SIZE_FILENAMES:
        raise CheckpointReferenceError("The YOLO11 model size is unsupported.")
    compatibility_errors: list[str] = []
    if expected_framework != FRAMEWORK_ID:
        compatibility_errors.append("BASE_CHECKPOINT_FRAMEWORK_MISMATCH")
    if expected_task != TASK_ID:
        compatibility_errors.append("BASE_CHECKPOINT_TASK_MISMATCH")
    if compatibility_errors:
        return BaseCheckpointReference(
            schema_version=CHECKPOINT_REFERENCE_SCHEMA_VERSION,
            registry_id=str(registry_id) if registry_id else None,
            display_name=f"{_MODEL_SIZE_LABELS[model_size]} — local",
            checkpoint_kind=CHECKPOINT_KIND,
            framework=FRAMEWORK_ID,
            task=TASK_ID,
            family_id=family_id,
            model_size=model_size,
            file_size_bytes=0,
            sha256=None,
            trust_category="UNCLASSIFIED",
            availability_status="not_checked",
            compatibility_status="incompatible",
            checksum_status="not_checked",
            from_scratch=False,
            blocking_reasons=tuple(compatibility_errors),
        )
    if not pretrained:
        if registry_id not in {None, "", "from_scratch"}:
            raise CheckpointReferenceError(
                "A checkpoint cannot be selected when pretrained training is disabled."
            )
        return BaseCheckpointReference(
            schema_version=CHECKPOINT_REFERENCE_SCHEMA_VERSION,
            registry_id=None,
            display_name="From scratch",
            checkpoint_kind=None,
            framework=FRAMEWORK_ID,
            task=TASK_ID,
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
            display_name=f"{_MODEL_SIZE_LABELS[model_size]} — local",
            checkpoint_kind=CHECKPOINT_KIND,
            framework=FRAMEWORK_ID,
            task=TASK_ID,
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
    compatible = registered_size == model_size
    path = _contained_file(weights_root, filename)
    if not compatible:
        return BaseCheckpointReference(
            schema_version=CHECKPOINT_REFERENCE_SCHEMA_VERSION,
            registry_id=str(registry_id),
            display_name=f"{_MODEL_SIZE_LABELS[registered_size]} — local",
            checkpoint_kind=CHECKPOINT_KIND,
            framework=FRAMEWORK_ID,
            task=TASK_ID,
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
            display_name=f"{_MODEL_SIZE_LABELS[model_size]} — local",
            checkpoint_kind=CHECKPOINT_KIND,
            framework=FRAMEWORK_ID,
            task=TASK_ID,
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
            raise OSError("empty")
        checksum, cached = _sha256_file(path)
    except OSError:
        return BaseCheckpointReference(
            schema_version=CHECKPOINT_REFERENCE_SCHEMA_VERSION,
            registry_id=str(registry_id),
            display_name=f"{_MODEL_SIZE_LABELS[model_size]} — local",
            checkpoint_kind=CHECKPOINT_KIND,
            framework=FRAMEWORK_ID,
            task=TASK_ID,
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
    provenance, provenance_error = _validated_acquisition_provenance(
        weights_root=weights_root,
        model_size=model_size,
        registry_id=str(registry_id),
        actual_sha256=checksum,
        actual_size=size,
    )
    if provenance_error:
        return BaseCheckpointReference(
            schema_version=CHECKPOINT_REFERENCE_SCHEMA_VERSION,
            registry_id=str(registry_id),
            display_name=f"{_MODEL_SIZE_LABELS[model_size]} — local",
            checkpoint_kind=CHECKPOINT_KIND,
            framework=FRAMEWORK_ID,
            task=TASK_ID,
            family_id=family_id,
            model_size=model_size,
            file_size_bytes=size,
            sha256=checksum,
            trust_category="UNCLASSIFIED",
            availability_status="conflicted",
            compatibility_status="compatible",
            checksum_status="provenance_conflict",
            from_scratch=False,
            blocking_reasons=(provenance_error,),
        )
    trust_category = (
        str(provenance["trust_category"])
        if provenance is not None
        else USER_PROVIDED_AND_LOCALLY_HASHED
    )
    verification_method = (
        str(provenance["verification_method"])
        if provenance is not None
        else "local_sha256"
    )
    authority_verified = trust_category == AUTHORITY_CHECKSUM_VERIFIED
    return BaseCheckpointReference(
        schema_version=CHECKPOINT_REFERENCE_SCHEMA_VERSION,
        registry_id=str(registry_id),
        display_name=f"{_MODEL_SIZE_LABELS[model_size]} — local",
        checkpoint_kind=CHECKPOINT_KIND,
        framework=FRAMEWORK_ID,
        task=TASK_ID,
        family_id=family_id,
        model_size=model_size,
        file_size_bytes=size,
        sha256=checksum,
        trust_category=trust_category,
        availability_status="available",
        compatibility_status="compatible",
        checksum_status=(
            "authority_checksum_verified_cached"
            if authority_verified and cached
            else "authority_checksum_verified"
            if authority_verified
            else "local_hash_cached"
            if cached
            else "local_hash_calculated"
        ),
        from_scratch=False,
        asset_version=(
            str(provenance["asset_version"]) if provenance is not None else None
        ),
        expected_sha256=(
            provenance["expected_sha256"] if provenance is not None else None
        ),
        verification_method=verification_method,
        provenance_schema_version=(
            int(provenance["acquisition_schema_version"])
            if provenance is not None
            else None
        ),
        acquisition_provenance=provenance,
    )


def list_local_base_checkpoints(
    *, weights_root: Path, family_id: str = FAMILY_ID
) -> tuple[BaseCheckpointReference, ...]:
    """List only compatible, currently available local catalog checkpoints."""
    if family_id != FAMILY_ID:
        return ()
    entries: list[BaseCheckpointReference] = []
    for model_size in _MODEL_SIZE_FILENAMES:
        candidate = _contained_file(weights_root, _MODEL_SIZE_FILENAMES[model_size])
        if not candidate.is_file():
            continue
        entries.append(
            validate_base_checkpoint_reference(
                weights_root=weights_root,
                registry_id=checkpoint_registry_id(model_size),
                family_id=family_id,
                model_size=model_size,
                pretrained=True,
            )
        )
    return tuple(entries)
