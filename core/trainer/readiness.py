"""Identity-bound app-output adoption, approval, and readiness state."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
import threading
from typing import Any, Iterator, Mapping, Sequence

from core.io.utils import resolve_dataset_export_dir
from .output_identity import (
    RawAppOutputIdentity,
    RawOutputValidationError,
    class_map_digest,
    compute_raw_app_output_identity,
    normalize_rel_path,
    _assert_safe_path,
)


CONTENT_RECORD_SCHEMA_VERSION = 2
APPROVAL_MANIFEST_SCHEMA_VERSION = 2
APPROVED_FOR_TRAINING = "approved_for_training"
CONFIRMED_EMPTY = "confirmed_empty"
APPROVAL_STATES = {APPROVED_FOR_TRAINING, CONFIRMED_EMPTY}
_DIGEST_RE = re.compile(r"^[0-9a-f]{64}$")
_MAX_METADATA_BYTES = 8 * 1024 * 1024

_lock_guard = threading.Lock()
_dataset_locks: dict[str, tuple[threading.RLock, int]] = {}


class LifecycleError(RuntimeError):
    """Lifecycle metadata cannot be safely read or written."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


class LifecycleConflictError(LifecycleError):
    """The caller's expected raw identity is no longer current."""

    def __init__(self, message: str = "App output changed after it was reviewed."):
        super().__init__("identity_conflict", message)


@dataclass(frozen=True)
class LifecycleStatus:
    stable_image_id: str
    normalized_rel_path: str
    current_raw_identity: str | None
    adopted_identity: str | None
    approved_identity: str | None
    state: str
    reason_code: str | None
    eligible: bool
    annotation_count: int | None
    class_map_digest: str | None
    approval_state: str | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "stable_image_id": self.stable_image_id,
            "normalized_rel_path": self.normalized_rel_path,
            "current_raw_identity": self.current_raw_identity,
            "adopted_identity": self.adopted_identity,
            "approved_identity": self.approved_identity,
            "state": self.state,
            "reason_code": self.reason_code,
            "eligible": self.eligible,
            "annotation_count": self.annotation_count,
            "class_map_digest": self.class_map_digest,
            "approval_state": self.approval_state,
        }


def _dataset_key(dataset_root: str | os.PathLike[str]) -> str:
    return os.path.normcase(os.path.realpath(os.path.abspath(str(dataset_root))))


@contextmanager
def dataset_lifecycle_lock(dataset_root: str | os.PathLike[str]) -> Iterator[None]:
    """Serialize cooperating lifecycle and producer operations in this process."""
    key = _dataset_key(dataset_root)
    with _lock_guard:
        entry = _dataset_locks.get(key)
        lock, users = entry if entry is not None else (threading.RLock(), 0)
        _dataset_locks[key] = (lock, users + 1)
    acquired = False
    try:
        lock.acquire()
        acquired = True
        yield
    finally:
        if acquired:
            lock.release()
        with _lock_guard:
            current = _dataset_locks.get(key)
            if current is not None and current[0] is lock:
                remaining = current[1] - 1
                if remaining <= 0:
                    _dataset_locks.pop(key, None)
                else:
                    _dataset_locks[key] = (lock, remaining)


def content_record_key(rel_path: str) -> str:
    normalized = normalize_rel_path(rel_path)
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def canonical_output_root(
    dataset_root: str | os.PathLike[str],
    rel_path: str,
    read_context: Any = None,
) -> Path:
    normalized = normalize_rel_path(rel_path)
    if read_context is not None:
        return Path(read_context.output_roots(normalized)[0])
    return Path(
        resolve_dataset_export_dir(
            str(dataset_root), normalized, "output", use_split_dirs=True
        )
    )


def content_record_path(
    dataset_root: str | os.PathLike[str], rel_path: str, read_context: Any = None
) -> Path:
    return (
        canonical_output_root(dataset_root, rel_path, read_context)
        / "trainer"
        / "content"
        / f"{content_record_key(rel_path)}.json"
    )


def approval_manifest_path(
    dataset_root: str | os.PathLike[str], rel_path: str, read_context: Any = None
) -> Path:
    return canonical_output_root(dataset_root, rel_path, read_context) / "trainer" / "approvals.json"


def _safe_create_parent(dataset_root: Path, parent: Path) -> None:
    root = Path(os.path.abspath(dataset_root))
    target = Path(os.path.abspath(parent))
    _assert_safe_path(root, target)
    cursor = root
    for part in target.relative_to(root).parts:
        cursor = cursor / part
        try:
            cursor.mkdir()
        except FileExistsError:
            if not cursor.is_dir():
                raise LifecycleError("repair_required", "Trainer metadata directory is unsafe.")
        except OSError as exc:
            raise LifecycleError("metadata_write_failed", "Trainer metadata directory could not be created.") from exc
        _assert_safe_path(root, cursor)


def _read_json(
    path: Path, dataset_root: Path, read_context: Any = None
) -> dict[str, Any] | None:
    if read_context is not None:
        try:
            payload = read_context.json_document(
                path, dataset_root, max_bytes=_MAX_METADATA_BYTES
            )
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise LifecycleError("repair_required", "Trainer metadata is malformed.") from exc
        if payload is not None and not isinstance(payload, dict):
            raise LifecycleError("repair_required", "Trainer metadata has an invalid structure.")
        return payload
    _assert_safe_path(dataset_root, path)
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise LifecycleError("repair_required", "Trainer metadata cannot be inspected.") from exc
    if not path.is_file():
        raise LifecycleError("repair_required", "Trainer metadata is not a regular file.")
    if info.st_size > _MAX_METADATA_BYTES:
        raise LifecycleError("repair_required", "Trainer metadata exceeds the supported size.")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise LifecycleError("repair_required", "Trainer metadata is malformed.") from exc
    if not isinstance(payload, dict):
        raise LifecycleError("repair_required", "Trainer metadata has an invalid structure.")
    return payload


def _write_json_atomic(path: Path, payload: Mapping[str, Any], dataset_root: Path) -> None:
    _safe_create_parent(dataset_root, path.parent)
    _assert_safe_path(dataset_root, path)
    descriptor, name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    temporary = Path(name)
    try:
        _assert_safe_path(dataset_root, temporary)
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            descriptor = -1
            json.dump(payload, handle, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        _assert_safe_path(dataset_root, temporary)
        _assert_safe_path(dataset_root, path)
        os.replace(temporary, path)
    except Exception as exc:
        if descriptor >= 0:
            os.close(descriptor)
        if isinstance(exc, LifecycleError):
            raise
        if isinstance(exc, RawOutputValidationError):
            raise LifecycleError(exc.code, str(exc)) from exc
        raise LifecycleError("metadata_write_failed", "Trainer metadata could not be written atomically.") from exc
    finally:
        try:
            _assert_safe_path(dataset_root, temporary)
            temporary.unlink(missing_ok=True)
        except (OSError, LifecycleError, RawOutputValidationError):
            pass


def _is_original_pr_content(payload: Mapping[str, Any], rel_path: str) -> bool:
    """Recognize the original v1 producer record, never as an authority.

    v1 summaries do not bind image bytes or current raw semantics. Only a
    fresh, explicitly requested adoption may replace this known format.
    Unknown, mixed-schema, malformed and misbound records remain blocked.
    """
    fields = {
        "schema_version", "rel_path", "annotation_digest", "class_map_digest",
        "annotation_count", "box_count", "polygon_count", "class_count",
        "class_instance_counts", "has_unresolved_review", "invalid_labels",
    }
    if set(payload) != fields or type(payload.get("schema_version")) is not int or payload["schema_version"] != 1:
        return False
    if payload["rel_path"] != rel_path:
        return False
    for field in ("annotation_digest", "class_map_digest"):
        if not isinstance(payload[field], str) or not _DIGEST_RE.fullmatch(payload[field]):
            return False
    for field in ("annotation_count", "box_count", "polygon_count", "class_count"):
        if type(payload[field]) is not int or payload[field] < 0:
            return False
    counts = payload["class_instance_counts"]
    invalid = payload["invalid_labels"]
    return (
        isinstance(counts, dict)
        and all(isinstance(k, str) and bool(k.strip()) and type(v) is int and v > 0
                for k, v in counts.items())
        and payload["annotation_count"] == payload["box_count"] + payload["polygon_count"]
        and payload["class_count"] == len(counts)
        and sum(counts.values()) <= payload["annotation_count"]
        and type(payload["has_unresolved_review"]) is bool
        and isinstance(invalid, list)
        and all(isinstance(label, str) for label in invalid)
    )


def _read_content(
    dataset_root: Path, rel_path: str, read_context: Any = None, *, allow_legacy: bool = False
) -> dict[str, Any] | None:
    payload = _read_json(
        content_record_path(dataset_root, rel_path, read_context),
        dataset_root,
        read_context,
    )
    if payload is None:
        return None
    if payload.get("schema_version") != CONTENT_RECORD_SCHEMA_VERSION:
        if allow_legacy and _is_original_pr_content(payload, rel_path):
            return payload
        raise LifecycleError("repair_required", "Trainer content metadata requires safe recovery.")
    if payload.get("normalized_rel_path") != rel_path:
        raise LifecycleError("repair_required", "Trainer content metadata is inconsistent.")
    for field in ("raw_identity_digest", "annotation_digest", "class_map_digest"):
        if not isinstance(payload.get(field), str) or not _DIGEST_RE.fullmatch(payload[field]):
            raise LifecycleError("repair_required", "Trainer content metadata is inconsistent.")
    count = payload.get("annotation_count")
    if isinstance(count, bool) or not isinstance(count, int) or count < 0:
        raise LifecycleError("repair_required", "Trainer content metadata is inconsistent.")
    return payload


def _valid_approval_record(record: Any) -> bool:
    if not isinstance(record, dict):
        return False
    if record.get("schema_version") != APPROVAL_MANIFEST_SCHEMA_VERSION:
        return False
    if record.get("state") not in APPROVAL_STATES:
        return False
    identity = record.get("approved_identity_digest")
    if not isinstance(identity, str) or not _DIGEST_RE.fullmatch(identity):
        return False
    if not isinstance(record.get("approved_at"), str) or not record["approved_at"].strip():
        return False
    if "reviewer" in record and not isinstance(record["reviewer"], str):
        return False
    if "note" in record and not isinstance(record["note"], str):
        return False
    return True


def _read_approval_manifest(
    dataset_root: Path, rel_path: str, read_context: Any = None
) -> tuple[dict[str, Any], bool]:
    manifest_path = approval_manifest_path(dataset_root, rel_path, read_context)
    if read_context is not None:
        return read_context.cached_annotation_parse(
            manifest_path,
            "approval-validation",
            lambda: _validate_approval_manifest(
                _read_json(manifest_path, dataset_root, read_context)
            ),
        )
    return _validate_approval_manifest(_read_json(manifest_path, dataset_root))


def _validate_approval_manifest(payload):
    if payload is None:
        return {"schema_version": APPROVAL_MANIFEST_SCHEMA_VERSION, "approvals": {}}, False
    version = payload.get("schema_version")
    approvals = payload.get("approvals")
    if version not in {1, APPROVAL_MANIFEST_SCHEMA_VERSION} or not isinstance(approvals, dict):
        raise LifecycleError("repair_required", "Training approval metadata is incompatible.")
    for key, record in approvals.items():
        try:
            normalized = normalize_rel_path(key)
        except RawOutputValidationError as exc:
            raise LifecycleError("repair_required", "Training approval metadata has an unsafe image identity.") from exc
        if normalized != key or not isinstance(record, dict):
            raise LifecycleError("repair_required", "Training approval metadata is inconsistent.")
        record_version = record.get("schema_version")
        if version == APPROVAL_MANIFEST_SCHEMA_VERSION and record_version not in {1, APPROVAL_MANIFEST_SCHEMA_VERSION}:
            raise LifecycleError("repair_required", "Training approval metadata is inconsistent.")
        if record_version == APPROVAL_MANIFEST_SCHEMA_VERSION and not _valid_approval_record(record):
            raise LifecycleError("repair_required", "Training approval metadata is inconsistent.")
        if record_version not in {None, 1, APPROVAL_MANIFEST_SCHEMA_VERSION}:
            raise LifecycleError("repair_required", "Training approval metadata is incompatible.")
    return payload, version != APPROVAL_MANIFEST_SCHEMA_VERSION


def _content_record(raw: RawAppOutputIdentity) -> dict[str, Any]:
    return {
        "schema_version": CONTENT_RECORD_SCHEMA_VERSION,
        "normalized_rel_path": raw.normalized_rel_path,
        "raw_identity_digest": raw.raw_identity_digest,
        "annotation_digest": raw.annotation_digest,
        "class_map_digest": raw.class_map_digest,
        "annotation_count": raw.annotation_count,
    }


def _approval_manifest_without_image(
    dataset_root: Path,
    rel_path: str,
    manifest: Mapping[str, Any],
) -> dict[str, Any]:
    approvals = dict(manifest["approvals"])
    approvals.pop(rel_path, None)
    for key, record in list(approvals.items()):
        if record.get("schema_version") not in {1, APPROVAL_MANIFEST_SCHEMA_VERSION}:
            approvals[key] = {**record, "schema_version": 1}
    payload = {
        "schema_version": APPROVAL_MANIFEST_SCHEMA_VERSION,
        "approvals": {key: approvals[key] for key in sorted(approvals)},
    }
    _write_json_atomic(
        approval_manifest_path(dataset_root, rel_path), payload, dataset_root
    )
    return payload


def _assert_content_current(content: Mapping[str, Any], raw: RawAppOutputIdentity) -> None:
    if content.get("raw_identity_digest") == raw.raw_identity_digest and (
        content.get("annotation_digest") != raw.annotation_digest
        or content.get("class_map_digest") != raw.class_map_digest
        or content.get("annotation_count") != raw.annotation_count
    ):
        raise LifecycleError("repair_required", "Trainer content metadata is internally inconsistent.")


class AppOutputLifecycle:
    """Stateless service whose durable state lives beside canonical app output."""

    def __init__(self, dataset_root: str | os.PathLike[str], class_labels: Sequence[str]):
        self.dataset_root = Path(os.path.abspath(dataset_root))
        self.class_labels = tuple(str(label or "").strip() for label in class_labels)
        self.class_map_digest = class_map_digest(self.class_labels)

    def current_identity(
        self, rel_path: str, *, read_context: Any = None
    ) -> RawAppOutputIdentity:
        return compute_raw_app_output_identity(
            self.dataset_root,
            rel_path,
            self.class_labels,
            read_context=read_context,
        )

    def status(self, rel_path: str, *, read_context: Any = None) -> LifecycleStatus:
        normalized = normalize_rel_path(rel_path)
        with dataset_lifecycle_lock(self.dataset_root):
            try:
                raw = self.current_identity(normalized, read_context=read_context)
            except RawOutputValidationError as exc:
                return LifecycleStatus(
                    stable_image_id=content_record_key(normalized),
                    normalized_rel_path=normalized,
                    current_raw_identity=None,
                    adopted_identity=None,
                    approved_identity=None,
                    state="invalid",
                    reason_code=exc.code,
                    eligible=False,
                    annotation_count=None,
                    class_map_digest=self.class_map_digest,
                    approval_state=None,
                )

            return self._status_from_identity(normalized, raw, read_context=read_context)

    def _status_from_identity(self, normalized, raw, *, read_context):
        """Project fresh identity and approval bytes captured within one operation.

        Only internal callers that have just computed raw from this dataset
        may use this helper; the lifecycle lock must already be held.
        """
        if raw.normalized_rel_path != normalized or raw.class_map_digest != self.class_map_digest:
            raise LifecycleConflictError()
        try:
            content = _read_content(self.dataset_root, normalized, read_context, allow_legacy=True)
            manifest, legacy_manifest = _read_approval_manifest(
                self.dataset_root, normalized, read_context
            )
        except LifecycleError as exc:
            return LifecycleStatus(
                stable_image_id=content_record_key(normalized),
                normalized_rel_path=normalized,
                current_raw_identity=raw.raw_identity_digest,
                adopted_identity=None,
                approved_identity=None,
                state="invalid",
                reason_code=exc.code,
                eligible=False,
                annotation_count=raw.annotation_count,
                class_map_digest=raw.class_map_digest,
                approval_state=None,
            )
        except RawOutputValidationError as exc:
            if read_context is None:
                raise
            return LifecycleStatus(
                stable_image_id=content_record_key(normalized),
                normalized_rel_path=normalized,
                current_raw_identity=raw.raw_identity_digest,
                adopted_identity=None,
                approved_identity=None,
                state="invalid",
                reason_code=exc.code,
                eligible=False,
                annotation_count=raw.annotation_count,
                class_map_digest=raw.class_map_digest,
                approval_state=None,
            )

        legacy_content = content is not None and content["schema_version"] == 1
        if content is None or legacy_content:
            return LifecycleStatus(
                stable_image_id=content_record_key(normalized),
                normalized_rel_path=normalized,
                current_raw_identity=raw.raw_identity_digest,
                adopted_identity=None,
                approved_identity=None,
                state="requires_adoption",
                reason_code=("review_required" if legacy_content and raw.has_unresolved_review
                             else "legacy_content_reapproval_required" if legacy_content
                             else "adoption_required"),
                eligible=False,
                annotation_count=raw.annotation_count,
                class_map_digest=raw.class_map_digest,
                approval_state=None,
            )
        try:
            _assert_content_current(content, raw)
        except LifecycleError as exc:
            return LifecycleStatus(
                stable_image_id=content_record_key(normalized),
                normalized_rel_path=normalized,
                current_raw_identity=raw.raw_identity_digest,
                adopted_identity=content.get("raw_identity_digest"),
                approved_identity=None,
                state="invalid",
                reason_code=exc.code,
                eligible=False,
                annotation_count=raw.annotation_count,
                class_map_digest=raw.class_map_digest,
                approval_state=None,
            )

        adopted = str(content["raw_identity_digest"])
        if adopted != raw.raw_identity_digest:
            return LifecycleStatus(
                stable_image_id=content_record_key(normalized),
                normalized_rel_path=normalized,
                current_raw_identity=raw.raw_identity_digest,
                adopted_identity=adopted,
                approved_identity=_approval_identity(manifest, normalized),
                state="stale",
                reason_code="raw_identity_changed",
                eligible=False,
                annotation_count=raw.annotation_count,
                class_map_digest=raw.class_map_digest,
                approval_state=_approval_state(manifest, normalized),
            )

        approval = manifest["approvals"].get(normalized)
        approved_identity = _approval_identity(manifest, normalized)
        approval_state = _approval_state(manifest, normalized)
        if approval is None:
            state = "awaiting_approval"
            reason = "approval_required"
            eligible = False
        elif legacy_manifest or not _valid_approval_record(approval):
            state = "stale"
            reason = "legacy_approval_stale"
            eligible = False
        elif approved_identity != raw.raw_identity_digest or approved_identity != adopted:
            state = "stale"
            reason = "approval_identity_changed"
            eligible = False
        elif approval_state == APPROVED_FOR_TRAINING and raw.annotation_count == 0:
            state = "invalid"
            reason = "approval_mode_mismatch"
            eligible = False
        elif approval_state == CONFIRMED_EMPTY and raw.annotation_count != 0:
            state = "invalid"
            reason = "approval_mode_mismatch"
            eligible = False
        elif raw.has_unresolved_review:
            state = "awaiting_approval"
            reason = "review_required"
            eligible = False
        else:
            state = "approved"
            reason = None
            eligible = True
        return LifecycleStatus(
            stable_image_id=content_record_key(normalized),
            normalized_rel_path=normalized,
            current_raw_identity=raw.raw_identity_digest,
            adopted_identity=adopted,
            approved_identity=approved_identity,
            state=state,
            reason_code=reason,
            eligible=eligible,
            annotation_count=raw.annotation_count,
            class_map_digest=raw.class_map_digest,
            approval_state=approval_state,
        )

    def adopt(self, rel_path: str, *, expected_raw_identity: str) -> LifecycleStatus:
        normalized = normalize_rel_path(rel_path)
        _require_digest(expected_raw_identity)
        with dataset_lifecycle_lock(self.dataset_root):
            raw = self.current_identity(normalized)
            if raw.raw_identity_digest != expected_raw_identity:
                raise LifecycleConflictError()
            manifest, legacy_manifest = _read_approval_manifest(self.dataset_root, normalized)
            existing = _read_content(self.dataset_root, normalized, allow_legacy=True)
            legacy_content = existing is not None and existing["schema_version"] == 1
            if existing is not None and not legacy_content:
                _assert_content_current(existing, raw)
            next_record = _content_record(raw)

            previous_approval = manifest["approvals"].get(normalized)
            # Clear even a seemingly matching v2 approval before replacing an
            # old/unbound content record. A crash cannot implicitly approve it.
            missing_record_recovery = existing is None or legacy_content
            if missing_record_recovery and (
                legacy_manifest or previous_approval is not None
            ):
                manifest = _approval_manifest_without_image(
                    self.dataset_root, normalized, manifest
                )
                legacy_manifest = False
                previous_approval = None

            if existing != next_record:
                _write_json_atomic(content_record_path(self.dataset_root, normalized), next_record, self.dataset_root)
            if legacy_manifest or (
                previous_approval is not None and not _valid_approval_record(previous_approval)
            ):
                _approval_manifest_without_image(
                    self.dataset_root, normalized, manifest
                )
            return self.status(normalized)

    def approve(
        self,
        rel_path: str,
        *,
        expected_raw_identity: str,
        state: str,
        reviewer: str | None = None,
        note: str | None = None,
    ) -> LifecycleStatus:
        normalized = normalize_rel_path(rel_path)
        _require_digest(expected_raw_identity)
        if state not in APPROVAL_STATES:
            raise LifecycleError("invalid_approval_state", "The requested approval state is invalid.")
        if note is not None and len(str(note)) > 500:
            raise LifecycleError("invalid_approval_note", "Approval notes must be 500 characters or fewer.")
        if reviewer is not None and len(str(reviewer)) > 120:
            raise LifecycleError("invalid_reviewer", "Reviewer names must be 120 characters or fewer.")
        with dataset_lifecycle_lock(self.dataset_root):
            raw = self.current_identity(normalized)
            if raw.raw_identity_digest != expected_raw_identity:
                raise LifecycleConflictError()
            content = _read_content(self.dataset_root, normalized)
            if content is None or content.get("raw_identity_digest") != expected_raw_identity:
                raise LifecycleConflictError("Adopt the current app output before approving it.")
            _assert_content_current(content, raw)
            if state == APPROVED_FOR_TRAINING:
                if raw.annotation_count <= 0:
                    raise LifecycleError("approval_mode_mismatch", "Use confirmed_empty for output with no annotations.")
                if raw.has_unresolved_review:
                    raise LifecycleError("review_required", "Resolve annotations marked for review before approval.")
                if raw.invalid_labels:
                    raise LifecycleError("invalid_labels", "All annotations must resolve through the current class map.")
            elif raw.annotation_count != 0:
                raise LifecycleError("approval_mode_mismatch", "Only valid empty output can be confirmed empty.")

            manifest, legacy_manifest = _read_approval_manifest(self.dataset_root, normalized)
            approvals = dict(manifest["approvals"])
            previous = approvals.get(normalized)
            if legacy_manifest or (previous is not None and not _valid_approval_record(previous)):
                raise LifecycleError(
                    "adoption_required",
                    "Re-adopt this app output before replacing a legacy approval.",
                )
            if (
                _valid_approval_record(previous)
                and previous.get("state") == state
                and previous.get("approved_identity_digest") == raw.raw_identity_digest
            ):
                return self.status(normalized)
            record: dict[str, Any] = {
                "schema_version": APPROVAL_MANIFEST_SCHEMA_VERSION,
                "state": state,
                "approved_identity_digest": raw.raw_identity_digest,
                "approved_at": datetime.now(timezone.utc).isoformat(),
            }
            if reviewer and str(reviewer).strip():
                record["reviewer"] = str(reviewer).strip()
            if note and str(note).strip():
                record["note"] = str(note).strip()
            approvals[normalized] = record
            payload = {
                "schema_version": APPROVAL_MANIFEST_SCHEMA_VERSION,
                "approvals": {key: approvals[key] for key in sorted(approvals)},
            }
            _write_json_atomic(approval_manifest_path(self.dataset_root, normalized), payload, self.dataset_root)
            return self.status(normalized)

    def revoke(self, rel_path: str, *, expected_raw_identity: str) -> LifecycleStatus:
        normalized = normalize_rel_path(rel_path)
        _require_digest(expected_raw_identity)
        with dataset_lifecycle_lock(self.dataset_root):
            try:
                raw = self.current_identity(normalized)
            except RawOutputValidationError:
                raw = None
            manifest, _legacy = _read_approval_manifest(self.dataset_root, normalized)
            content = _read_content(self.dataset_root, normalized)
            expected_bound = content.get("raw_identity_digest") if content else None
            if raw is not None and raw.raw_identity_digest != expected_raw_identity:
                raise LifecycleConflictError()
            if raw is None and expected_bound != expected_raw_identity:
                raise LifecycleConflictError()
            approvals = dict(manifest["approvals"])
            if normalized in approvals:
                approvals.pop(normalized, None)
                payload = {
                    "schema_version": APPROVAL_MANIFEST_SCHEMA_VERSION,
                    "approvals": {key: approvals[key] for key in sorted(approvals)},
                }
                _write_json_atomic(approval_manifest_path(self.dataset_root, normalized), payload, self.dataset_root)
            return self.status(normalized)


def _require_digest(value: str) -> None:
    if not isinstance(value, str) or not _DIGEST_RE.fullmatch(value):
        raise LifecycleError("invalid_expected_identity", "Expected raw identity must be a SHA-256 digest.")


def _approval_identity(manifest: Mapping[str, Any], rel_path: str) -> str | None:
    record = manifest.get("approvals", {}).get(rel_path)
    value = record.get("approved_identity_digest") if isinstance(record, dict) else None
    return value if isinstance(value, str) and _DIGEST_RE.fullmatch(value) else None


def _approval_state(manifest: Mapping[str, Any], rel_path: str) -> str | None:
    record = manifest.get("approvals", {}).get(rel_path)
    state = record.get("state") if isinstance(record, dict) else None
    return state if isinstance(state, str) else None


def synchronize_produced_app_output(
    dataset_root: str | os.PathLike[str],
    rel_path: str,
    class_labels: Sequence[str],
) -> RawAppOutputIdentity:
    """Adopt a successfully persisted producer result without creating approval."""
    root = Path(os.path.abspath(dataset_root))
    normalized = normalize_rel_path(rel_path)
    with dataset_lifecycle_lock(root):
        raw = compute_raw_app_output_identity(root, normalized, class_labels)
        manifest, _legacy_manifest = _read_approval_manifest(root, normalized)
        existing = _read_content(root, normalized)
        if existing is not None:
            _assert_content_current(existing, raw)
        record = _content_record(raw)
        if existing is None and normalized in manifest["approvals"]:
            _approval_manifest_without_image(root, normalized, manifest)
        if existing != record:
            _write_json_atomic(content_record_path(root, normalized), record, root)
        return raw


def get_app_output_lifecycle_status(
    dataset_root: str | os.PathLike[str],
    rel_path: str,
    class_labels: Sequence[str],
) -> LifecycleStatus:
    return AppOutputLifecycle(dataset_root, class_labels).status(rel_path)
