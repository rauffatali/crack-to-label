"""Request-local inventory and selection for reviewed app output."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass, replace
import hashlib
import json
import os
from pathlib import Path
import stat
from typing import Any, Callable, Iterable, Mapping, Sequence, TypeVar

from core.io.utils import (
    DatasetImageLayout,
    dataset_path_context,
    image_output_group,
    resolve_dataset_export_read_dirs,
)
from .output_identity import (
    RawOutputValidationError,
    _assert_safe_path,
    _candidate_outputs,
    _existing_file,
    class_map_digest,
    normalize_rel_path,
)
from .readiness import (
    _MAX_METADATA_BYTES,
    AppOutputLifecycle,
    LifecycleError,
    approval_manifest_path,
    content_record_key,
    content_record_path,
)


INVENTORY_SCHEMA_VERSION = 1
ORDERING_VERSION = "normalized_path_casefold_v1"
LIFECYCLE_STATES = frozenset(
    {"invalid", "requires_adoption", "awaiting_approval", "stale", "approved"}
)
_T = TypeVar("_T")


class InventoryError(ValueError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


class DatasetChangedError(InventoryError):
    def __init__(self):
        super().__init__("dataset_changed", "The active dataset changed while the inventory was built.")


class StaleInventoryError(InventoryError):
    def __init__(self):
        super().__init__("stale_inventory", "The inventory changed; refresh before selecting images.")


@dataclass(frozen=True)
class _FileBytes:
    signature: tuple[int, int, int, int, int, int]
    digest: str
    value: bytes | None
    path: Path


class InventoryReadContext:
    """Validated request-local bytes, parsed documents, and layout indexes."""

    def __init__(self, dataset_root: str | os.PathLike[str]):
        self.dataset_root = Path(os.path.abspath(dataset_root))
        self.directory_cache: dict[str, frozenset[str]] = {}
        self.coco_indices: dict[Any, Any] = {}
        self._file_bytes: dict[str, _FileBytes] = {}
        self._missing_inputs: dict[str, Path] = {}
        self._json_documents: dict[str, Any] = {}
        self._json_errors: dict[str, BaseException] = {}
        self._annotation_parses: dict[tuple[str, str], Any] = {}
        self._annotation_errors: dict[tuple[str, str], BaseException] = {}
        self.output_candidates: dict[tuple[str, str], Any] = {}
        self._safe_output_roots: set[str] = set()
        self._roots: dict[tuple[str, ...], tuple[str, ...]] = {}
        self._class_digests: dict[tuple[str, ...], str] = {}
        self.operation_counts: dict[str, int] = {
            "root_resolutions": 0,
            "directory_scans": 0,
            "metadata_parses": 0,
            "approval_parses": 0,
            "coco_parses": 0,
            "mask_decodes": 0,
            "image_hashes": 0,
            "annotation_parses": 0,
            "content_reads": 0,
            "verification_reads": 0,
        }

    @staticmethod
    def _key(path: str | os.PathLike[str]) -> str:
        return os.path.normcase(os.path.abspath(str(path)))

    def _safe_signature(self, path: str | os.PathLike[str]) -> tuple[int, int, int, int, int, int]:
        from .output_identity import _assert_safe_path

        target = Path(os.path.abspath(path))
        info = _assert_safe_path(self.dataset_root, target)
        if info is None:
            raise FileNotFoundError(target)
        attributes = getattr(info, "st_file_attributes", 0)
        reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
        if not stat.S_ISREG(info.st_mode) or attributes & reparse_flag:
            raise RawOutputValidationError("unsafe_path", "App output must be a regular, unlinked file.")
        return (
            int(info.st_dev),
            int(info.st_ino),
            int(info.st_mode),
            int(info.st_size),
            int(info.st_mtime_ns),
            int(getattr(info, "st_ctime_ns", 0)),
        )

    @staticmethod
    def _input_changed() -> RawOutputValidationError:
        return RawOutputValidationError(
            "input_changed", "An app-output input changed during inventory."
        )

    def _read_current_bytes(
        self,
        path: str | os.PathLike[str],
        *,
        max_bytes: int | None = None,
        check_after_read: bool = True,
    ) -> tuple[tuple[int, int, int, int, int, int], bytes, str]:
        target = Path(os.path.abspath(path))
        before = self._safe_signature(target)
        if max_bytes is not None and before[3] > max_bytes:
            raise RawOutputValidationError(
                "repair_required", "Trainer metadata exceeds the supported size."
            )
        try:
            with target.open("rb") as handle:
                opened = self._stat_signature(os.fstat(handle.fileno()))
                if opened[:5] != before[:5]:
                    raise self._input_changed()
                value = handle.read()
        except OSError as exc:
            raise RawOutputValidationError(
                "unreadable_output", "An app-output file cannot be read."
            ) from exc
        signature = self._safe_signature(target) if check_after_read else before
        if (check_after_read and signature != before) or len(value) != before[3]:
            raise self._input_changed()
        if max_bytes is not None and signature[3] > max_bytes:
            raise RawOutputValidationError(
                "repair_required", "Trainer metadata exceeds the supported size."
            )
        return signature, value, hashlib.sha256(value).hexdigest()

    def _assert_cached_file_unchanged(
        self, path: str | os.PathLike[str]
    ) -> tuple[int, int, int, int, int, int] | None:
        key = self._key(path)
        cached = self._file_bytes.get(key)
        if cached is None:
            missing_path = self._missing_inputs.get(key)
            if missing_path is None:
                return None
            try:
                self._safe_signature(missing_path)
            except FileNotFoundError:
                return None
            except (OSError, RawOutputValidationError) as exc:
                raise self._input_changed() from exc
            raise self._input_changed()
        try:
            signature = self._safe_signature(cached.path)
        except (OSError, RawOutputValidationError) as exc:
            raise self._input_changed() from exc
        if signature == cached.signature:
            return signature
        if signature[3] != cached.signature[3]:
            raise self._input_changed()
        self.operation_counts["verification_reads"] += 1
        try:
            current_signature, value, digest = self._read_current_bytes(cached.path)
        except (OSError, RawOutputValidationError) as exc:
            raise self._input_changed() from exc
        if digest != cached.digest:
            raise self._input_changed()
        self._file_bytes[key] = _FileBytes(
            current_signature, cached.digest, cached.value, cached.path
        )
        return current_signature

    @staticmethod
    def _stat_signature(info: os.stat_result) -> tuple[int, int, int, int, int, int]:
        return (
            int(info.st_dev),
            int(info.st_ino),
            int(info.st_mode),
            int(info.st_size),
            int(info.st_mtime_ns),
            int(getattr(info, "st_ctime_ns", 0)),
        )

    def _safe_directory_signature(
        self, path: Path
    ) -> tuple[int, int, int, int, int, int]:
        from .output_identity import _assert_safe_path, _is_reparse_info

        try:
            info = _assert_safe_path(self.dataset_root, path)
        except (OSError, RawOutputValidationError) as exc:
            raise InventoryError(
                "input_changed", "An app-output input changed during inventory."
            ) from exc
        if info is None or not stat.S_ISDIR(info.st_mode) or _is_reparse_info(info):
            raise InventoryError(
                "input_changed", "An app-output input changed during inventory."
            )
        return self._stat_signature(info)

    @staticmethod
    def _regular_file_signature(path: Path, info: os.stat_result) -> tuple[int, int, int, int, int, int]:
        from .output_identity import _is_reparse_info

        if not stat.S_ISREG(info.st_mode) or _is_reparse_info(info):
            raise InventoryError(
                "input_changed", "An app-output input changed during inventory."
            )
        return InventoryReadContext._stat_signature(info)

    def _read_cached_file_in_verified_parent(
        self, path: Path
    ) -> tuple[tuple[int, int, int, int, int, int], bytes, str]:
        try:
            before_info = path.lstat()
            before = self._regular_file_signature(path, before_info)
            with path.open("rb") as handle:
                opened = self._regular_file_signature(path, os.fstat(handle.fileno()))
                if opened[:5] != before[:5]:
                    raise InventoryError(
                        "input_changed", "An app-output input changed during inventory."
                    )
                value = handle.read()
            after_info = path.lstat()
            after = self._regular_file_signature(path, after_info)
        except InventoryError:
            raise
        except OSError as exc:
            raise InventoryError(
                "input_changed", "An app-output input changed during inventory."
            ) from exc
        if after != before or len(value) != before[3]:
            raise InventoryError(
                "input_changed", "An app-output input changed during inventory."
            )
        return after, value, hashlib.sha256(value).hexdigest()

    def read_bytes(
        self,
        path: str | os.PathLike[str],
        dataset_root=None,
        *,
        max_bytes: int | None = None,
    ) -> bytes:
        if dataset_root is not None and Path(os.path.abspath(dataset_root)) != self.dataset_root:
            raise RawOutputValidationError("unsafe_path", "The read context belongs to another dataset.")
        target = Path(os.path.abspath(path))
        key = self._key(target)
        cached = self._file_bytes.get(key)
        if cached is not None:
            self._assert_cached_file_unchanged(target)
            if max_bytes is not None and cached.signature[3] > max_bytes:
                raise RawOutputValidationError(
                    "repair_required", "Trainer metadata exceeds the supported size."
                )
            if cached.value is None:
                signature, value, digest = self._read_current_bytes(target, max_bytes=max_bytes)
                if digest != cached.digest:
                    raise self._input_changed()
                self._file_bytes[key] = _FileBytes(signature, digest, value, target)
                return value
            return cached.value
        signature, value, digest = self._read_current_bytes(
            target, max_bytes=max_bytes, check_after_read=False
        )
        self._file_bytes[key] = _FileBytes(signature, digest, value, target)
        self._missing_inputs.pop(key, None)
        return value

    def read_bytes_with_digest(self, path, dataset_root=None):
        """Return the digest of the exact byte buffer just verified/read."""
        value = self.read_bytes(path, dataset_root)
        return value, self._file_bytes[self._key(path)].digest

    def release_file_bytes(self, path: str | os.PathLike[str]) -> None:
        """Keep the content proof while releasing a member's image buffer."""
        key = self._key(path)
        if key in self._file_bytes:
            self._file_bytes[key] = replace(self._file_bytes[key], value=None)

    def release_member_buffers(self, rel_path: str) -> None:
        self.release_file_bytes(self.dataset_root / rel_path)
        for root in self.output_roots(rel_path):
            candidate = self.output_candidates.pop((self._key(root), rel_path), None)
            if candidate is None:
                continue
            _discovered, files, _empty = candidate
            for path in files:
                # Shared COCO and metadata documents keep their request-local
                # parse indexes. Large per-image masks and labels do not.
                if path.suffix.lower() == ".json":
                    continue
                self.release_file_bytes(path)
                key = self._key(path)
                for kind in ("mask", "yolo", "voc"):
                    self._annotation_parses.pop((key, kind), None)

    def verify_cached_inputs(self, *, check_cancel=None) -> None:
        if check_cancel is not None:
            check_cancel()
        cached_files = tuple(self._file_bytes.items())
        missing_files = tuple(self._missing_inputs.items())
        parent_paths: dict[str, Path] = {}
        for _key, cached in cached_files:
            parent_paths[self._key(cached.path.parent)] = cached.path.parent
        parent_signatures = {
            key: self._safe_directory_signature(path)
            for key, path in parent_paths.items()
        }

        for key, cached in cached_files:
            if check_cancel is not None:
                check_cancel()
            self.operation_counts["verification_reads"] += 1
            signature, _value, digest = self._read_cached_file_in_verified_parent(
                cached.path
            )
            if digest != cached.digest:
                raise InventoryError(
                    "input_changed", "An app-output input changed during inventory."
                )
            self._file_bytes[key] = _FileBytes(
                signature, cached.digest, cached.value, cached.path
            )
        for _key, path in missing_files:
            if check_cancel is not None:
                check_cancel()
            try:
                self._safe_signature(path)
            except FileNotFoundError:
                continue
            except (OSError, RawOutputValidationError) as exc:
                raise InventoryError(
                    "input_changed", "An app-output input changed during inventory."
                ) from exc
            raise InventoryError(
                "input_changed", "An app-output input changed during inventory."
            )
        for key, path in parent_paths.items():
            if self._safe_directory_signature(path) != parent_signatures[key]:
                raise InventoryError(
                    "input_changed", "An app-output input changed during inventory."
                )

    def json_document(
        self,
        path: str | os.PathLike[str],
        dataset_root=None,
        *,
        max_bytes: int | None = None,
    ) -> Any:
        key = self._key(path)
        if key in self._json_errors:
            signature = self._assert_cached_file_unchanged(path)
            if max_bytes is not None and signature is not None and signature[3] > max_bytes:
                raise RawOutputValidationError("repair_required", "Trainer metadata exceeds the supported size.")
            raise self._json_errors[key]
        if key in self._json_documents:
            signature = self._assert_cached_file_unchanged(path)
            if max_bytes is not None and signature is not None and signature[3] > max_bytes:
                raise RawOutputValidationError("repair_required", "Trainer metadata exceeds the supported size.")
        else:
            try:
                raw = self.read_bytes(path, dataset_root, max_bytes=max_bytes)
            except FileNotFoundError:
                self._missing_inputs[key] = Path(os.path.abspath(path))
                self._json_documents[key] = None
            else:
                name = Path(path).name.lower()
                if name == "metadata.json":
                    self.operation_counts["metadata_parses"] += 1
                elif name == "approvals.json":
                    self.operation_counts["approval_parses"] += 1
                elif "trainer" in {part.lower() for part in Path(path).parts} and Path(path).parent.name.lower() == "content":
                    self.operation_counts["content_reads"] += 1
                try:
                    self._json_documents[key] = json.loads(raw.decode("utf-8"))
                except BaseException as exc:
                    self._json_errors[key] = exc
                    raise
        return self._json_documents[key]

    def cached_annotation_parse(self, path, kind: str, parser):
        key = (self._key(path), str(kind))
        if key in self._annotation_errors:
            self._assert_cached_file_unchanged(path)
            raise self._annotation_errors[key]
        if key in self._annotation_parses:
            self._assert_cached_file_unchanged(path)
            return self._annotation_parses[key]
        if kind in {"yolo", "voc", "coco-document"}:
            self.operation_counts["annotation_parses"] += 1
        if kind == "coco-document":
            self.operation_counts["coco_parses"] += 1
        if kind == "mask":
            self.operation_counts["mask_decodes"] += 1
        try:
            self._annotation_parses[key] = parser()
        except BaseException as exc:
            self._annotation_errors[key] = exc
            raise
        return self._annotation_parses[key]

    def existing_file(self, path: str | os.PathLike[str]) -> bool:
        target = Path(os.path.abspath(path))
        try:
            target.lstat()
        except FileNotFoundError:
            return False
        except OSError as exc:
            raise RawOutputValidationError(
                "unreadable_output", "An app-output file cannot be inspected."
            ) from exc
        try:
            self._safe_signature(target)
            return True
        except FileNotFoundError:
            return False

    def assert_safe_directory(self, path: str | os.PathLike[str]) -> None:
        _assert_safe_path(self.dataset_root, Path(os.path.abspath(path)))

    def assert_safe_output_root(self, path: str | os.PathLike[str]) -> None:
        key = self._key(path)
        if key not in self._safe_output_roots:
            _assert_safe_path(self.dataset_root, Path(os.path.abspath(path)))
            self._safe_output_roots.add(key)

    def file_size(self, path: str | os.PathLike[str]) -> int | None:
        try:
            return self._safe_signature(path)[3]
        except FileNotFoundError:
            return None

    def class_map_digest(self, labels: Sequence[str]) -> str:
        key = tuple(str(value or "").strip() for value in labels)
        if key not in self._class_digests:
            self._class_digests[key] = class_map_digest(key)
        return self._class_digests[key]

    def output_roots(self, rel_path: str) -> tuple[str, ...]:
        context = dataset_path_context(rel_path)
        if context.layout == DatasetImageLayout.IMAGE_FIRST_SPLIT:
            group = tuple(
                os.path.normcase(part)
                for part in (context.layout.value, context.split, context.relative_parent)
            )
        else:
            group = tuple(
                os.path.normcase(part)
                for part in (context.layout.value, image_output_group(rel_path))
            )
        roots = self._roots.get(group)
        if roots is None:
            roots = tuple(
                os.path.normpath(path)
                for path in resolve_dataset_export_read_dirs(
                    str(self.dataset_root), rel_path, "output", use_split_dirs=True
                )
            )
            self._roots[group] = roots
            self.operation_counts["root_resolutions"] += 1
        return roots

    def approval_keys(self, rel_path: str) -> bool:
        try:
            path = approval_manifest_path(self.dataset_root, rel_path, self)
            payload = self.json_document(
                path, self.dataset_root, max_bytes=_MAX_METADATA_BYTES
            )
        except (RawOutputValidationError, OSError, UnicodeError, json.JSONDecodeError):
            return False
        approvals = payload.get("approvals") if isinstance(payload, dict) else None
        return isinstance(approvals, dict) and rel_path in approvals

    def has_content_record(self, rel_path: str) -> bool:
        try:
            path = content_record_path(self.dataset_root, rel_path, self)
            return self.existing_file(path)
        except (RawOutputValidationError, OSError):
            return False


@dataclass(frozen=True)
class _SessionSnapshot:
    dataset_root: Path
    images: tuple[str, ...]
    labels: tuple[str, ...]
    app_state: Any
    normalized_paths: tuple[str, ...]
    binding: str


@dataclass(frozen=True)
class InventoryBuild:
    dataset_binding: str
    inventory_token: str
    class_labels: tuple[str, ...]
    items: tuple[dict[str, Any], ...]
    summary: dict[str, int]
    operation_counts: Mapping[str, int]


def _binding_digest(
    dataset_root: Path,
    paths: Sequence[str],
    labels: Sequence[str],
    app_state: Any,
) -> str:
    payload = {
        "root": os.path.normcase(os.path.realpath(os.path.abspath(dataset_root))),
        "images": list(paths),
        "labels": list(labels),
        "active_session": id(app_state),
    }
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _capture_session(session) -> _SessionSnapshot | None:
    lock = getattr(session, "_lock", None)
    with lock if lock is not None else nullcontext():
        root_value = getattr(session, "dataset_path", None)
        images = tuple(str(value) for value in (getattr(session, "images", None) or ()))
        labels = tuple(str(value or "").strip() for value in (getattr(session, "labels", None) or ()))
        app_state = getattr(session, "app_state", None)
    if root_value is None or not images or app_state is None:
        return None
    try:
        root = Path(os.path.abspath(root_value))
        normalized = tuple(normalize_rel_path(path) for path in images)
    except (TypeError, ValueError, OSError) as exc:
        raise InventoryError("invalid_dataset", "The active dataset paths cannot be inventoried safely.") from exc
    if len(set(normalized)) != len(normalized):
        raise InventoryError("duplicate_image_path", "The active dataset contains duplicate normalized image paths.")
    return _SessionSnapshot(
        dataset_root=root,
        images=images,
        labels=labels,
        app_state=app_state,
        normalized_paths=normalized,
        binding=_binding_digest(root, normalized, labels, app_state),
    )


def _physical_file_identity(dataset_root: Path, rel_path: str) -> tuple[str, int, int] | tuple[str, str] | None:
    path = dataset_root / Path(*rel_path.split("/"))
    try:
        info = _assert_safe_path(dataset_root, path)
    except FileNotFoundError:
        return None
    except RawOutputValidationError:
        return None
    except OSError as exc:
        raise InventoryError(
            "image_identity_unavailable", "An active image path cannot be inspected safely."
        ) from exc
    if info is None or not stat.S_ISREG(info.st_mode):
        return None
    if info.st_ino:
        return ("file_id", int(info.st_dev), int(info.st_ino))
    return ("canonical_path", os.path.normcase(os.path.realpath(path)))


def _assert_no_physical_aliases(dataset_root: Path, paths: Sequence[str]) -> None:
    seen: dict[tuple[Any, ...], str] = {}
    for rel_path in paths:
        identity = _physical_file_identity(dataset_root, rel_path)
        if identity is None:
            continue
        previous = seen.get(identity)
        if previous is not None and previous != rel_path:
            raise InventoryError(
                "physical_image_alias",
                "Two active image paths refer to the same physical file.",
            )
        seen[identity] = rel_path


def _assert_session_unchanged(session, snapshot: _SessionSnapshot) -> None:
    try:
        current = _capture_session(session)
    except InventoryError as exc:
        raise DatasetChangedError() from exc
    if (
        current is None
        or current.binding != snapshot.binding
        or current.images != snapshot.images
        or current.labels != snapshot.labels
        or current.app_state is not snapshot.app_state
    ):
        raise DatasetChangedError()


def capture_session_binding(session):
    return _capture_session(session)


def validate_session_binding(session, binding) -> None:
    _assert_session_unchanged(session, binding)


def validate_image_aliases(binding) -> None:
    for relative in binding.normalized_paths:
        _assert_safe_path(binding.dataset_root, binding.dataset_root / Path(*relative.split("/")))
    _assert_no_physical_aliases(binding.dataset_root, binding.normalized_paths)


def _has_output_evidence(
    snapshot: _SessionSnapshot,
    rel_path: str,
    read_context: InventoryReadContext,
) -> bool:
    for root_string in read_context.output_roots(rel_path):
        root = Path(root_string)
        try:
            _discovered, files, explicit_empty = _candidate_outputs(
                snapshot.dataset_root, root, rel_path, read_context
            )
            if files or explicit_empty:
                return True
        except RawOutputValidationError:
            # A malformed shared output is evidence; status will classify it
            # using the canonical Slice 2A validator.
            for relative in (
                f"bbox/yolo/{Path(rel_path).stem}.txt",
                f"mask/yolo/{Path(rel_path).stem}.txt",
                f"bbox/voc/{Path(rel_path).stem}.xml",
            ):
                try:
                    if _existing_file(snapshot.dataset_root, root / relative):
                        return True
                except RawOutputValidationError:
                    return True
            return True
    return False


def ordered_inventory_rows(items: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(
        items,
        key=lambda row: (
            row["normalized_rel_path"].casefold(),
            row["normalized_rel_path"],
            row["stable_image_id"],
        ),
    )


def _item(image_id: int, rel_path: str, status) -> dict[str, Any]:
    payload = status.to_dict()
    count = payload["annotation_count"]
    payload["annotation_mode"] = (
        "unknown" if count is None else "empty" if count == 0 else "nonempty"
    )
    return {
        "image_id": image_id,
        **payload,
    }


def _token(binding: str, rows: Sequence[Mapping[str, Any]]) -> str:
    candidate_rows = [
        {
            key: row.get(key)
            for key in (
                "stable_image_id",
                "current_raw_identity",
                "adopted_identity",
                "approved_identity",
                "state",
                "eligible",
                "reason_code",
                "annotation_count",
                "approval_state",
            )
        }
        for row in rows
    ]
    payload = {"binding": binding, "candidates": candidate_rows}
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _build_inventory(
    session,
    finalize: Callable[[InventoryBuild], _T] | None = None,
) -> InventoryBuild | _T:
    snapshot = _capture_session(session)
    if snapshot is None:
        raise InventoryError("no_dataset", "No dataset loaded.")
    _assert_no_physical_aliases(snapshot.dataset_root, snapshot.normalized_paths)
    context = InventoryReadContext(snapshot.dataset_root)
    try:
        from core.io.data_loader import annotation_read_context

        service = AppOutputLifecycle(snapshot.dataset_root, snapshot.labels)
        rows = []
        with annotation_read_context(context):
            for image_id, rel_path in enumerate(snapshot.normalized_paths):
                candidate = (
                    _has_output_evidence(snapshot, rel_path, context)
                    or context.approval_keys(rel_path)
                    or context.has_content_record(rel_path)
                )
                if not candidate:
                    continue
                try:
                    status = service.status(rel_path, read_context=context)
                    rows.append(_item(image_id, rel_path, status))
                finally:
                    # Preserve the digest for the final full verification, not
                    # the original compressed image for every dataset member.
                    context.release_member_buffers(rel_path)

        rows = ordered_inventory_rows(rows)
        counts = {state: 0 for state in LIFECYCLE_STATES}
        for row in rows:
            state = row["state"]
            if state not in counts:
                raise InventoryError("invalid_inventory_state", "Slice 2A returned an unknown lifecycle state.")
            counts[state] += 1
        eligible = sum(1 for row in rows if row["eligible"] is True)
        summary = {
            "total_images": len(snapshot.images),
            "candidate_images": len(rows),
            **counts,
            "eligible": eligible,
            "ineligible": len(rows) - eligible,
            "confirmed_empty": sum(
                1 for row in rows if row["eligible"] is True and row["approval_state"] == "confirmed_empty"
            ),
            "nonempty_approved": sum(
                1 for row in rows if row["eligible"] is True and row["approval_state"] == "approved_for_training"
            ),
            "matched_count": len(rows),
        }
        inventory = InventoryBuild(
            dataset_binding=snapshot.binding,
            inventory_token=_token(snapshot.binding, rows),
            class_labels=snapshot.labels,
            items=tuple(rows),
            summary=summary,
            operation_counts=context.operation_counts,
        )
        result = finalize(inventory) if finalize is not None else inventory
        _assert_session_unchanged(session, snapshot)
        context.verify_cached_inputs()
        _assert_session_unchanged(session, snapshot)
    except InventoryError:
        raise
    except (RawOutputValidationError, LifecycleError) as exc:
        raise InventoryError(getattr(exc, "code", "invalid_inventory"), str(exc)) from exc

    if finalize is not None:
        return result
    return InventoryBuild(
        dataset_binding=inventory.dataset_binding,
        inventory_token=inventory.inventory_token,
        class_labels=inventory.class_labels,
        items=inventory.items,
        summary=inventory.summary,
        operation_counts=dict(context.operation_counts),
    )


def build_inventory(session) -> InventoryBuild:
    result = _build_inventory(session)
    assert isinstance(result, InventoryBuild)
    return result


def build_inventory_with(session, finalize: Callable[[InventoryBuild], _T]) -> _T:
    """Build a result from verified rows before the request's final input check."""
    return _build_inventory(session, finalize=finalize)


def filter_and_page(
    inventory: InventoryBuild,
    *,
    page: int,
    page_size: int,
    state: str | None = None,
    eligible: bool | None = None,
    annotation_mode: str | None = None,
    path_contains: str | None = None,
) -> dict[str, Any]:
    matched = list(inventory.items)
    if state is not None:
        matched = [row for row in matched if row["state"] == state]
    if eligible is not None:
        matched = [row for row in matched if row["eligible"] is eligible]
    if annotation_mode is not None:
        matched = [row for row in matched if row["annotation_mode"] == annotation_mode]
    if path_contains:
        needle = path_contains.casefold()
        matched = [row for row in matched if needle in row["normalized_rel_path"].casefold()]
    summary = {**inventory.summary, "matched_count": len(matched)}
    total_pages = (len(matched) + page_size - 1) // page_size if matched else 0
    start = (page - 1) * page_size
    return {
        "schema_version": INVENTORY_SCHEMA_VERSION,
        "dataset_binding": inventory.dataset_binding,
        "inventory_token": inventory.inventory_token,
        "ordering_version": ORDERING_VERSION,
        "summary": summary,
        "matched_count": len(matched),
        "page": page,
        "page_size": page_size,
        "total_pages": total_pages,
        "items": matched[start : start + page_size],
    }


def _selection_row(row: Mapping[str, Any]) -> dict[str, Any]:
    return {
        key: row.get(key)
        for key in (
            "stable_image_id",
            "normalized_rel_path",
            "current_raw_identity",
            "state",
            "eligible",
            "annotation_count",
            "approval_state",
        )
    }


def select_from_inventory(
    session,
    *,
    inventory_token: str,
    mode: str,
    count: int | None = None,
    stable_image_ids: Sequence[str] | None = None,
) -> dict[str, Any]:
    inventory = build_inventory(session)
    if inventory.inventory_token != inventory_token:
        raise StaleInventoryError()
    eligible_rows = [row for row in inventory.items if row["eligible"] is True]
    selected: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    shortfall = None
    if mode == "all_eligible":
        selected = [_selection_row(row) for row in eligible_rows]
    elif mode == "first_n_eligible":
        if count is None or count <= 0:
            raise InventoryError("invalid_selection", "count must be greater than zero for first_n_eligible.")
        selected = [_selection_row(row) for row in eligible_rows[:count]]
        if len(selected) < count:
            shortfall = count - len(selected)
    elif mode == "explicit_ids":
        by_id = {row["stable_image_id"]: row for row in inventory.items}
        seen: set[str] = set()
        for stable_id in stable_image_ids or ():
            if stable_id in seen:
                rejected.append({"stable_image_id": stable_id, "reason_code": "duplicate_id"})
                continue
            seen.add(stable_id)
            row = by_id.get(stable_id)
            if row is None:
                rejected.append({"stable_image_id": stable_id, "reason_code": "not_found"})
            elif row["eligible"] is True:
                selected.append(_selection_row(row))
            else:
                rejected.append(
                    {
                        "stable_image_id": stable_id,
                        "state": row["state"],
                        "reason_code": row["reason_code"],
                    }
                )
    else:
        raise InventoryError("invalid_selection", "The selection mode is unsupported.")
    response = {
        "fresh_inventory_token": inventory.inventory_token,
        "selected": selected,
        "rejected": rejected,
        "available_eligible_count": len(eligible_rows),
        "selected_count": len(selected),
        "rejected_count": len(rejected),
    }
    if shortfall is not None:
        response["shortfall"] = shortfall
    return response
