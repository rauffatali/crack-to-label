"""Transactional, framework-neutral immutable training snapshot materialization.

The materializer consumes a *revalidated* Phase 1D-A specification.  It copies
images, emits canonical detection JSON, verifies every content file, and only
then promotes a staging directory with a same-volume atomic rename.  It never
loads a model, copies a checkpoint, creates a training run, or invokes an
executor.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import stat
import threading
import time
from typing import Any, Callable, Mapping, Sequence
import uuid

from PIL import Image

from core.io.data_loader import (
    find_output_annotation_files,
    find_source_annotation_files,
    load_coco_annotations,
    load_voc_annotations,
    load_yolo_annotations,
)

from .planning import (
    CONFIRMED_EMPTY,
    DERIVED_FROM_POLYGON,
    EXPLICIT_BOX,
    evaluate_candidate,
)
from .readiness import (
    APP_OUTPUT,
    build_readiness_report,
    load_approval_manifest,
    normalize_rel_path,
)
from .snapshot_specification import (
    CANONICAL_SERIALIZATION,
    CONVERSION_POLICY_VERSION,
    SnapshotPlanningError,
    canonical_digest,
    detect_original_split,
    validate_specification_staleness,
)


SNAPSHOT_SCHEMA_VERSION = 1
CANONICAL_ANNOTATION_SCHEMA_VERSION = 1
INTEGRITY_SCHEMA_VERSION = 1
REGISTRY_SCHEMA_VERSION = 1
REGISTRY_FILENAME = "snapshot_registry.json"
STAGING_STATE_FILENAME = ".staging-state.json"
COPY_CHUNK_BYTES = 1024 * 1024
MAX_REGISTRY_BYTES = 32 * 1024 * 1024

QUEUED = "QUEUED"
REVALIDATING = "REVALIDATING"
STAGING = "STAGING"
COPYING_IMAGES = "COPYING_IMAGES"
WRITING_ANNOTATIONS = "WRITING_ANNOTATIONS"
WRITING_MANIFESTS = "WRITING_MANIFESTS"
VERIFYING = "VERIFYING"
PROMOTING = "PROMOTING"
READY = "READY"
CANCELLING = "CANCELLING"
CANCELLED = "CANCELLED"
FAILED = "FAILED"
INTERRUPTED = "INTERRUPTED"
CORRUPT = "CORRUPT"

ACTIVE_STATES = {
    QUEUED,
    REVALIDATING,
    STAGING,
    COPYING_IMAGES,
    WRITING_ANNOTATIONS,
    WRITING_MANIFESTS,
    VERIFYING,
    PROMOTING,
    CANCELLING,
}
TERMINAL_STATES = {READY, CANCELLED, FAILED, INTERRUPTED, CORRUPT}


class SnapshotMaterializationError(RuntimeError):
    """Safe machine-readable materialization failure."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = str(code)
        self.safe_message = str(message)


class SnapshotCancelled(SnapshotMaterializationError):
    def __init__(self):
        super().__init__("SNAPSHOT_CANCELLED", "Snapshot creation was cancelled.")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def snapshot_id_for_digest(specification_digest: str) -> str:
    value = str(specification_digest)
    if (
        not value.startswith("sha256:")
        or len(value) != 71
        or any(character not in "0123456789abcdef" for character in value[7:])
    ):
        raise SnapshotMaterializationError(
            "INVALID_SPECIFICATION_DIGEST",
            "The finalized specification digest is invalid.",
        )
    return f"snapshot-{value[7:]}"


def canonical_json_bytes(value: Any, *, pretty: bool = True) -> bytes:
    if pretty:
        text = json.dumps(
            value,
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            indent=2,
            separators=(",", ": "),
        ) + "\n"
    else:
        text = json.dumps(
            value,
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        )
    return text.encode("utf-8")


def sha256_bytes(value: bytes) -> str:
    return f"sha256:{hashlib.sha256(value).hexdigest()}"


def sha256_file(path: Path, *, chunk_bytes: int = COPY_CHUNK_BYTES) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_bytes), b""):
            digest.update(chunk)
    return f"sha256:{digest.hexdigest()}"


def _is_reparse(path: Path) -> bool:
    try:
        info = path.lstat()
    except OSError:
        return False
    if stat.S_ISLNK(info.st_mode):
        return True
    attributes = int(getattr(info, "st_file_attributes", 0))
    return bool(attributes & int(getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)))


def _assert_no_reparse_chain(path: Path, *, stop_at: Path) -> None:
    current = path
    boundary = stop_at
    while True:
        if current.exists() and _is_reparse(current):
            raise SnapshotMaterializationError(
                "REPARSE_POINT_REJECTED",
                "A storage path contains a symbolic link or reparse point.",
            )
        if current == boundary:
            return
        if current.parent == current:
            raise SnapshotMaterializationError(
                "PATH_OUTSIDE_APPROVED_ROOT",
                "A storage path escapes the approved root.",
            )
        current = current.parent


def contained_path(root: Path, relative: str | Path, *, must_exist: bool = False) -> Path:
    root_absolute = Path(root).absolute()
    if _is_reparse(root_absolute):
        raise SnapshotMaterializationError(
            "REPARSE_POINT_REJECTED",
            "The approved storage root is a symbolic link or reparse point.",
        )
    relative_path = Path(relative)
    if relative_path.is_absolute() or ".." in relative_path.parts:
        raise SnapshotMaterializationError(
            "PATH_TRAVERSAL_REJECTED",
            "A snapshot path is not a safe relative path.",
        )
    candidate = (root_absolute / relative_path).absolute()
    try:
        candidate.relative_to(root_absolute)
    except ValueError as exc:
        raise SnapshotMaterializationError(
            "PATH_OUTSIDE_APPROVED_ROOT",
            "A snapshot path escapes the approved root.",
        ) from exc
    _assert_no_reparse_chain(candidate, stop_at=root_absolute)
    if must_exist and not candidate.exists():
        raise SnapshotMaterializationError(
            "SNAPSHOT_FILE_MISSING",
            "An expected snapshot file is missing.",
        )
    return candidate


def _safe_source_file(dataset_root: Path, rel_path: str) -> Path:
    normalized = normalize_rel_path(rel_path)
    root = Path(dataset_root).absolute()
    candidate = (root / Path(normalized)).absolute()
    try:
        candidate.relative_to(root)
    except ValueError as exc:
        raise SnapshotMaterializationError(
            "SOURCE_PATH_ESCAPE",
            "A selected source image escapes the dataset root.",
        ) from exc
    _assert_no_reparse_chain(candidate, stop_at=root)
    if not candidate.is_file():
        raise SnapshotMaterializationError(
            "SOURCE_IMAGE_MISSING",
            "A selected source image is missing.",
        )
    return candidate


def _atomic_write_json(path: Path, value: Any) -> tuple[int, str]:
    payload = canonical_json_bytes(value)
    # Use shorter uuid fragment to avoid Windows MAX_PATH issues
    temp_path = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.tmp")
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with temp_path.open("xb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, path)
    except Exception:
        temp_path.unlink(missing_ok=True)
        raise
    if path.read_bytes() != payload:
        raise SnapshotMaterializationError(
            "GENERATED_FILE_VERIFICATION_FAILED",
            "A generated snapshot file could not be verified.",
        )
    return len(payload), sha256_bytes(payload)


def _safe_remove_staging(snapshots_root: Path, stage: Path | None) -> bool:
    if stage is None or not stage.exists():
        return True
    try:
        relative = stage.absolute().relative_to(Path(snapshots_root).absolute())
        if not relative.parts or relative.parts[0] != ".staging":
            return False
        _assert_no_reparse_chain(stage, stop_at=Path(snapshots_root).absolute())
        shutil.rmtree(stage)
        return not stage.exists()
    except (OSError, ValueError, SnapshotMaterializationError):
        return False


class SnapshotRegistry:
    """Small durable transactional JSON status index.

    Internal records may contain the bounded planning request needed for retry.
    ``public_record`` removes it and every internal path before API exposure.
    """

    def __init__(self, snapshots_root: Path):
        self.snapshots_root = Path(snapshots_root).absolute()
        self.training_root = self.snapshots_root.parent
        self.path = self.training_root / REGISTRY_FILENAME
        self._lock = threading.RLock()

    def _read(self) -> dict[str, Any]:
        if not self.path.exists():
            return {"schema_version": REGISTRY_SCHEMA_VERSION, "snapshots": {}}
        if self.path.stat().st_size > MAX_REGISTRY_BYTES:
            raise SnapshotMaterializationError(
                "REGISTRY_INVALID", "The snapshot registry is too large."
            )
        try:
            value = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise SnapshotMaterializationError(
                "REGISTRY_UNREADABLE", "The snapshot registry is unreadable."
            ) from exc
        if (
            not isinstance(value, dict)
            or value.get("schema_version") != REGISTRY_SCHEMA_VERSION
            or not isinstance(value.get("snapshots"), dict)
        ):
            raise SnapshotMaterializationError(
                "REGISTRY_INVALID", "The snapshot registry is incompatible."
            )
        return value

    def _write(self, value: Mapping[str, Any]) -> None:
        self.training_root.mkdir(parents=True, exist_ok=True)
        if _is_reparse(self.training_root):
            raise SnapshotMaterializationError(
                "REPARSE_POINT_REJECTED",
                "The app-managed training root is a reparse point.",
            )
        _atomic_write_json(self.path, value)

    def all_internal(self) -> list[dict[str, Any]]:
        with self._lock:
            records = self._read()["snapshots"].values()
            return [dict(item) for item in records if isinstance(item, Mapping)]

    def get_internal(self, snapshot_id: str) -> dict[str, Any] | None:
        with self._lock:
            value = self._read()["snapshots"].get(snapshot_id)
            return dict(value) if isinstance(value, Mapping) else None

    def put(self, record: Mapping[str, Any]) -> dict[str, Any]:
        snapshot_id = str(record.get("snapshot_id", ""))
        if not snapshot_id.startswith("snapshot-"):
            raise SnapshotMaterializationError(
                "INVALID_SNAPSHOT_ID", "The snapshot identity is invalid."
            )
        with self._lock:
            value = self._read()
            value["snapshots"][snapshot_id] = dict(record)
            self._write(value)
            return dict(record)

    def update(self, snapshot_id: str, **changes: Any) -> dict[str, Any]:
        with self._lock:
            value = self._read()
            existing = value["snapshots"].get(snapshot_id)
            if not isinstance(existing, Mapping):
                raise SnapshotMaterializationError(
                    "SNAPSHOT_NOT_FOUND", "The snapshot was not found."
                )
            if existing.get("state") == READY and any(
                key not in {"last_verified_at"} for key in changes
            ):
                raise SnapshotMaterializationError(
                    "READY_SNAPSHOT_IMMUTABLE",
                    "A ready snapshot cannot be modified.",
                )
            updated = {**existing, **changes, "updated_at": utc_now()}
            value["snapshots"][snapshot_id] = updated
            self._write(value)
            return dict(updated)

    @staticmethod
    def public_record(record: Mapping[str, Any]) -> dict[str, Any]:
        hidden = {
            "request",
            "finalized_specification",
            "staging_relative_path",
            "integrity_file_sha256",
        }
        result = {key: value for key, value in record.items() if key not in hidden}
        result["can_start_training"] = False
        result["run_created"] = False
        result["process_started"] = False
        return result

    def list_public(self) -> list[dict[str, Any]]:
        records = self.all_internal()
        records.sort(
            key=lambda item: (str(item.get("created_at", "")), item.get("snapshot_id", "")),
            reverse=True,
        )
        return [self.public_record(item) for item in records]

    def reconcile(self) -> list[dict[str, Any]]:
        """Mark abandoned active attempts interrupted; rediscover promotions."""
        changed: list[dict[str, Any]] = []
        for record in self.all_internal():
            state = str(record.get("state", ""))
            if state not in ACTIVE_STATES:
                continue
            snapshot_id = str(record["snapshot_id"])
            final = contained_path(self.snapshots_root, snapshot_id)
            if final.is_dir():
                verification = verify_snapshot_directory(final)
                if verification["verified"]:
                    updated = self.update(
                        snapshot_id,
                        state=READY,
                        current_stage="ready",
                        integrity_status="verified",
                        content_digest=verification["content_digest"],
                        manifest_relative_path="manifest.json",
                        completed_at=record.get("completed_at") or utc_now(),
                        cancellable=False,
                    )
                else:
                    updated = self.update(
                        snapshot_id,
                        state=CORRUPT,
                        current_stage="corrupt",
                        integrity_status="failed",
                        failure_code="PROMOTED_SNAPSHOT_CORRUPT",
                        failure_message="A promoted snapshot failed integrity verification.",
                        cancellable=False,
                    )
            else:
                updated = self.update(
                    snapshot_id,
                    state=INTERRUPTED,
                    current_stage="interrupted",
                    failure_code="MATERIALIZATION_INTERRUPTED",
                    failure_message="Snapshot creation was interrupted before promotion.",
                    cancellable=False,
                )
            changed.append(updated)
        return changed


def _candidate_integrity_map(specification: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    integrity = specification.get("integrity", {})
    for item in integrity.get("candidate_integrity", []):
        if isinstance(item, Mapping) and item.get("stable_id"):
            result[str(item["stable_id"])] = dict(item)
    return result


def _annotation_files(
    dataset_root: Path, rel_path: str, annotation_source: str
) -> dict[str, tuple[str, str]]:
    if annotation_source == APP_OUTPUT:
        return find_output_annotation_files(rel_path, str(dataset_root))
    return find_source_annotation_files(rel_path, str(dataset_root))


def _chosen_annotation(
    files: Mapping[str, tuple[str, str]], provenance: str
) -> tuple[str | None, Path | None]:
    keys = (
        ("YOLO_BBOX", "VOC", "COCO")
        if provenance == EXPLICIT_BOX
        else ("YOLO_SEG", "COCO_SEG", "VOC_SEG")
    )
    for key in keys:
        if key in files:
            return key, Path(files[key][0])
    return None, None


def _load_geometry(
    *,
    dataset_root: Path,
    rel_path: str,
    annotation_source: str,
    provenance: str,
    class_labels: Sequence[str],
    width: int,
    height: int,
) -> tuple[list[list[float]], list[str], str | None, str | None]:
    if provenance == CONFIRMED_EMPTY:
        return [], [], None, None
    files = _annotation_files(dataset_root, rel_path, annotation_source)
    annotation_kind, annotation_path = _chosen_annotation(files, provenance)
    if annotation_path is None or annotation_kind is None or not annotation_path.is_file():
        raise SnapshotMaterializationError(
            "SOURCE_ANNOTATION_MISSING",
            "A selected source annotation is missing.",
        )
    dataset_absolute = Path(dataset_root).absolute()
    annotation_absolute = annotation_path.absolute()
    try:
        annotation_absolute.relative_to(dataset_absolute)
    except ValueError as exc:
        raise SnapshotMaterializationError(
            "SOURCE_ANNOTATION_ESCAPE",
            "A source annotation escapes the dataset root.",
        ) from exc
    _assert_no_reparse_chain(annotation_absolute, stop_at=dataset_absolute)
    if annotation_kind.startswith("YOLO"):
        boxes, box_labels, polygons, polygon_labels = load_yolo_annotations(
            str(annotation_path), width, height, list(class_labels), True
        )
    elif annotation_kind.startswith("COCO"):
        boxes, box_labels, polygons, polygon_labels = load_coco_annotations(
            str(annotation_path),
            normalize_rel_path(rel_path),
            include_segmentation_bboxes=provenance == EXPLICIT_BOX,
        )
    elif annotation_kind.startswith("VOC"):
        boxes, box_labels, polygons, polygon_labels = load_voc_annotations(
            str(annotation_path)
        )
    else:
        raise SnapshotMaterializationError(
            "CONVERSION_POLICY_UNSUPPORTED",
            "The frozen annotation representation is unsupported.",
        )
    if provenance == EXPLICIT_BOX:
        geometry = [[float(value) for value in box[:4]] for box in boxes]
        labels = [str(value).strip() for value in box_labels]
    else:
        geometry = []
        labels = []
        for polygon, label in zip(polygons, polygon_labels):
            if len(polygon) < 3:
                continue
            xs = [float(point[0]) for point in polygon]
            ys = [float(point[1]) for point in polygon]
            geometry.append([min(xs), min(ys), max(xs), max(ys)])
            labels.append(str(label).strip())
    return geometry, labels, annotation_kind, sha256_file(annotation_path)


def _canonical_annotation(
    *,
    snapshot_image_id: str,
    stable_id: str,
    rel_path: str,
    dataset_root: Path,
    annotation_source: str,
    provenance: str,
    class_labels: Sequence[str],
    class_map: Sequence[Mapping[str, Any]],
    expected_object_count: int,
) -> tuple[dict[str, Any], str | None, str | None]:
    image_path = _safe_source_file(dataset_root, rel_path)
    try:
        with Image.open(image_path) as image:
            width, height = (int(image.width), int(image.height))
    except Exception as exc:
        raise SnapshotMaterializationError(
            "IMAGE_DIMENSIONS_UNAVAILABLE",
            "Image dimensions could not be read for canonical annotation.",
        ) from exc
    geometry, labels, source_format, source_file_digest = _load_geometry(
        dataset_root=dataset_root,
        rel_path=rel_path,
        annotation_source=annotation_source,
        provenance=provenance,
        class_labels=class_labels,
        width=width,
        height=height,
    )
    index_by_name = {
        str(item["name"]): (
            int(item["training_index"]),
            int(item["application_class_id"]),
        )
        for item in class_map
    }
    objects: list[dict[str, Any]] = []
    for position, (box, label) in enumerate(zip(geometry, labels)):
        if label not in index_by_name:
            raise SnapshotMaterializationError(
                "UNRESOLVED_LABEL",
                "A materialized annotation label is not in the frozen class map.",
            )
        x1, y1, x2, y2 = box
        if (
            not all(math.isfinite(value) for value in box)
            or x2 <= x1
            or y2 <= y1
            or x1 < 0
            or y1 < 0
            or x2 > width
            or y2 > height
        ):
            raise SnapshotMaterializationError(
                "INVALID_CANONICAL_BOX",
                "A materialized detection box is invalid.",
            )
        training_index, application_class_id = index_by_name[label]
        source_annotation_id = canonical_digest(
            {
                "stable_id": stable_id,
                "source_format": source_format,
                "source_position": position,
                "provenance": provenance,
            }
        )
        objects.append(
            {
                "class_index": training_index,
                "application_class_id": application_class_id,
                "bbox_xyxy_pixels": [x1, y1, x2, y2],
                "provenance": provenance,
                "source_annotation_id": source_annotation_id,
            }
        )
    objects.sort(
        key=lambda item: (
            item["class_index"],
            item["bbox_xyxy_pixels"],
            item["source_annotation_id"],
        )
    )
    if len(objects) != expected_object_count:
        raise SnapshotMaterializationError(
            "ANNOTATION_COUNT_MISMATCH",
            "Canonical annotation object count differs from the validated candidate.",
        )
    negative = provenance == CONFIRMED_EMPTY
    if negative and objects:
        raise SnapshotMaterializationError(
            "NEGATIVE_ANNOTATION_INVALID",
            "A confirmed-empty image unexpectedly contains objects.",
        )
    return (
        {
            "schema_version": CANONICAL_ANNOTATION_SCHEMA_VERSION,
            "snapshot_image_id": snapshot_image_id,
            "width": width,
            "height": height,
            "negative_example": negative,
            "objects": objects,
        },
        source_format,
        source_file_digest,
    )


def _copy_image_verified(
    source: Path,
    destination: Path,
    expected_digest: str,
    *,
    cancel_event: threading.Event,
    chunk_bytes: int,
    on_chunk: Callable[[int], None],
    chunk_hook: Callable[[Path, int], None] | None = None,
) -> int:
    before = source.stat()
    source_digest = hashlib.sha256()
    copied = 0
    destination.parent.mkdir(parents=True, exist_ok=True)
    with source.open("rb") as reader, destination.open("xb") as writer:
        while True:
            if cancel_event.is_set():
                raise SnapshotCancelled()
            chunk = reader.read(chunk_bytes)
            if not chunk:
                break
            writer.write(chunk)
            source_digest.update(chunk)
            copied += len(chunk)
            on_chunk(len(chunk))
            if chunk_hook:
                chunk_hook(source, copied)
        writer.flush()
        os.fsync(writer.fileno())
    after = source.stat()
    digest = f"sha256:{source_digest.hexdigest()}"
    if (
        before.st_size != after.st_size
        or before.st_mtime_ns != after.st_mtime_ns
        or digest != expected_digest
        or destination.stat().st_size != before.st_size
        or sha256_file(destination, chunk_bytes=chunk_bytes) != expected_digest
    ):
        raise SnapshotMaterializationError(
            "SOURCE_MUTATED_OR_DIGEST_MISMATCH",
            "A source image changed or failed digest verification during copying.",
        )
    # Physical-copy invariant: inode/file-index equality is a hard-link signal.
    source_stat = source.stat()
    destination_stat = destination.stat()
    if (
        getattr(source_stat, "st_ino", 0)
        and getattr(destination_stat, "st_ino", 0)
        and source_stat.st_dev == destination_stat.st_dev
        and source_stat.st_ino == destination_stat.st_ino
    ):
        raise SnapshotMaterializationError(
            "LINKED_IMAGE_REJECTED",
            "A snapshot image was not created as an independent physical copy.",
        )
    if _is_reparse(destination):
        raise SnapshotMaterializationError(
            "LINKED_IMAGE_REJECTED",
            "A snapshot image is a symbolic link or reparse point.",
        )
    return copied


def _content_digest(entries: Sequence[Mapping[str, Any]]) -> str:
    # ``manifest.json`` records this digest and therefore cannot recursively
    # contribute its own byte digest. ``integrity.json`` likewise authenticates
    # the set and is authenticated externally by the durable registry.
    content_entries = [
        item
        for item in entries
        if item["relative_path"] not in {"manifest.json", "integrity.json"}
    ]
    return canonical_digest(
        {
            "snapshot_schema_version": SNAPSHOT_SCHEMA_VERSION,
            "files": [
                {
                    "relative_path": item["relative_path"],
                    "byte_size": item["byte_size"],
                    "sha256": item["sha256"],
                }
                for item in sorted(
                    content_entries, key=lambda row: row["relative_path"]
                )
            ],
        }
    )


def verify_snapshot_directory(snapshot_dir: Path) -> dict[str, Any]:
    try:
        if _is_reparse(snapshot_dir) or not snapshot_dir.is_dir():
            raise SnapshotMaterializationError(
                "SNAPSHOT_CORRUPT", "The snapshot directory is invalid."
            )
        integrity_path = snapshot_dir / "integrity.json"
        integrity = json.loads(integrity_path.read_text(encoding="utf-8"))
        if integrity.get("schema_version") != INTEGRITY_SCHEMA_VERSION:
            raise SnapshotMaterializationError(
                "SNAPSHOT_CORRUPT", "Snapshot integrity metadata is incompatible."
            )
        entries = integrity.get("files", [])
        expected = {str(item["relative_path"]): item for item in entries}
        actual = {
            path.relative_to(snapshot_dir).as_posix()
            for path in snapshot_dir.rglob("*")
            if path.is_file() and path.name != "integrity.json"
        }
        if actual != set(expected):
            raise SnapshotMaterializationError(
                "SNAPSHOT_FILE_SET_MISMATCH",
                "Snapshot files differ from the verified integrity set.",
            )
        for relative, entry in expected.items():
            path = contained_path(snapshot_dir, relative, must_exist=True)
            if _is_reparse(path):
                raise SnapshotMaterializationError(
                    "SNAPSHOT_CORRUPT", "A snapshot file is a link or reparse point."
                )
            if path.stat().st_size != int(entry["byte_size"]):
                raise SnapshotMaterializationError(
                    "SNAPSHOT_SIZE_MISMATCH", "A snapshot file size is invalid."
                )
            if sha256_file(path) != entry["sha256"]:
                raise SnapshotMaterializationError(
                    "SNAPSHOT_DIGEST_MISMATCH", "A snapshot file digest is invalid."
                )
        digest = _content_digest(entries)
        if digest != integrity.get("content_digest"):
            raise SnapshotMaterializationError(
                "SNAPSHOT_CONTENT_DIGEST_MISMATCH",
                "The snapshot content digest is invalid.",
            )
        manifest = json.loads((snapshot_dir / "manifest.json").read_text(encoding="utf-8"))
        if manifest.get("content_digest") != digest:
            raise SnapshotMaterializationError(
                "SNAPSHOT_MANIFEST_MISMATCH",
                "The snapshot manifest content digest is invalid.",
            )
        return {
            "verified": True,
            "content_digest": digest,
            "file_count": len(entries) + 1,
            "total_bytes": sum(int(item["byte_size"]) for item in entries)
            + integrity_path.stat().st_size,
        }
    except Exception as exc:
        return {
            "verified": False,
            "content_digest": None,
            "file_count": 0,
            "total_bytes": 0,
            "error": (
                exc.safe_message
                if isinstance(exc, SnapshotMaterializationError)
                else "Snapshot integrity verification failed."
            ),
        }


def _set_read_only(root: Path) -> None:
    """Best-effort OS defense; application-level immutability is authoritative."""
    for path in sorted(root.rglob("*"), key=lambda item: len(item.parts), reverse=True):
        try:
            if path.is_file():
                path.chmod(stat.S_IREAD)
        except OSError:
            pass


class SnapshotMaterializationService:
    """Bounded in-process workers with durable registry progress."""

    def __init__(
        self,
        snapshots_root: Path,
        *,
        max_workers: int = 2,
        chunk_bytes: int = COPY_CHUNK_BYTES,
        chunk_hook: Callable[[Path, int], None] | None = None,
    ):
        self.snapshots_root = Path(snapshots_root).absolute()
        self.registry = SnapshotRegistry(self.snapshots_root)
        self.chunk_bytes = max(64 * 1024, int(chunk_bytes))
        self.chunk_hook = chunk_hook
        self._executor = ThreadPoolExecutor(
            max_workers=max(1, min(4, int(max_workers))),
            thread_name_prefix="snapshot-materializer",
        )
        self._lock = threading.RLock()
        self._cancel: dict[str, threading.Event] = {}
        self._futures: dict[str, Any] = {}
        self.registry.reconcile()

    def close(self, *, wait: bool = True) -> None:
        self._executor.shutdown(wait=wait, cancel_futures=False)

    def submit(
        self,
        *,
        finalized_specification: Mapping[str, Any],
        planning_request: Mapping[str, Any],
        context_provider: Callable[[], Mapping[str, Any]],
        revalidate: Callable[[], Mapping[str, Any]],
    ) -> dict[str, Any]:
        integrity = finalized_specification.get("integrity", {})
        specification_digest = str(integrity.get("specification_digest", ""))
        snapshot_id = snapshot_id_for_digest(specification_digest)
        with self._lock:
            existing = self.registry.get_internal(snapshot_id)
            if existing:
                if existing.get("state") == READY:
                    final = contained_path(self.snapshots_root, snapshot_id)
                    verification = verify_snapshot_directory(final)
                    if not verification["verified"]:
                        # READY is immutable through update(); corruption is a
                        # reconciliation transition written as a complete record.
                        existing = {
                            **existing,
                            "state": CORRUPT,
                            "integrity_status": "failed",
                            "failure_code": "READY_SNAPSHOT_CORRUPT",
                            "failure_message": "The existing snapshot failed integrity verification.",
                            "cancellable": False,
                            "updated_at": utc_now(),
                        }
                        self.registry.put(existing)
                    else:
                        return self.registry.public_record(existing)
                elif existing.get("state") in ACTIVE_STATES:
                    return self.registry.public_record(existing)
                elif existing.get("state") == CORRUPT:
                    raise SnapshotMaterializationError(
                        "SNAPSHOT_ID_CONFLICT",
                        "A snapshot directory with this identity is corrupt or conflicts.",
                    )
                else:
                    prior_relative = existing.get("staging_relative_path")
                    if prior_relative:
                        prior_stage = contained_path(
                            self.snapshots_root, str(prior_relative)
                        )
                        if prior_stage.exists() and not _safe_remove_staging(
                            self.snapshots_root, prior_stage
                        ):
                            raise SnapshotMaterializationError(
                                "STAGING_CLEANUP_FAILED",
                                "Matching interrupted staging data could not be cleaned safely.",
                            )
            attempt_id = uuid.uuid4().hex
            # Shorten staging paths to avoid Windows MAX_PATH issues
            stage_relative = f".staging/{snapshot_id[:24]}-{attempt_id[:8]}"
            now = utc_now()
            spec = dict(finalized_specification)
            counts = spec.get("representation_summary", {})
            record = {
                "snapshot_id": snapshot_id,
                "specification_id": spec.get("specification_id"),
                "specification_digest": specification_digest,
                "dataset_id": spec.get("dataset_id"),
                "model_family_id": spec.get("model_family_id"),
                "training_adapter_id": spec.get("training_adapter_id"),
                "annotation_source": spec.get("annotation_source"),
                "state": QUEUED,
                "current_stage": "queued",
                "candidate_count": len(spec.get("included_candidate_ids", [])),
                "train_count": len(spec.get("train_candidate_ids", [])),
                "validation_count": len(spec.get("validation_candidate_ids", [])),
                "confirmed_empty_count": int(counts.get("confirmed_empty_count", 0)),
                "estimated_bytes": int(
                    spec.get("estimated_storage", {}).get("expected_copied_image_bytes", 0)
                    + spec.get("estimated_storage", {}).get("canonical_annotation_bytes", 0)
                ),
                "materialized_bytes": 0,
                "total_files": len(spec.get("included_candidate_ids", [])) * 2,
                "completed_files": 0,
                "total_bytes": int(
                    spec.get("estimated_storage", {}).get("expected_copied_image_bytes", 0)
                ),
                "completed_bytes": 0,
                "current_split": None,
                "current_candidate_display_name": None,
                "created_at": existing.get("created_at") if existing else now,
                "started_at": now,
                "updated_at": now,
                "completed_at": None,
                "elapsed_seconds": 0.0,
                "estimated_remaining_seconds": None,
                "failure_code": None,
                "failure_message": None,
                "manifest_relative_path": None,
                "integrity_status": "pending",
                "content_digest": None,
                "cancellable": True,
                "attempt_id": attempt_id,
                "staging_relative_path": stage_relative,
                "request": dict(planning_request),
                "finalized_specification": spec,
            }
            self.registry.put(record)
            cancel_event = threading.Event()
            self._cancel[snapshot_id] = cancel_event
            self._futures[snapshot_id] = self._executor.submit(
                self._run,
                snapshot_id,
                context_provider,
                revalidate,
                cancel_event,
            )
            return self.registry.public_record(record)

    def cancel(self, snapshot_id: str) -> dict[str, Any]:
        with self._lock:
            record = self.registry.get_internal(snapshot_id)
            if record is None:
                raise SnapshotMaterializationError(
                    "SNAPSHOT_NOT_FOUND", "The snapshot was not found."
                )
            if record.get("state") == READY:
                raise SnapshotMaterializationError(
                    "READY_SNAPSHOT_IMMUTABLE", "A ready snapshot cannot be cancelled."
                )
            if record.get("state") not in ACTIVE_STATES:
                return self.registry.public_record(record)
            event = self._cancel.get(snapshot_id)
            if event:
                event.set()
            updated = self.registry.update(
                snapshot_id,
                state=CANCELLING,
                current_stage="cancelling",
                cancellable=False,
            )
            return self.registry.public_record(updated)

    def _progress(self, snapshot_id: str, started: float, **changes: Any) -> None:
        record = self.registry.get_internal(snapshot_id)
        if not record or record.get("state") in TERMINAL_STATES:
            return
        elapsed = max(0.0, time.monotonic() - started)
        completed = int(changes.get("completed_bytes", record.get("completed_bytes", 0)))
        total = int(record.get("total_bytes", 0))
        remaining = None
        if completed > 0 and total > completed and elapsed > 0:
            remaining = (total - completed) / (completed / elapsed)
        self.registry.update(
            snapshot_id,
            **changes,
            elapsed_seconds=round(elapsed, 3),
            estimated_remaining_seconds=(
                round(remaining, 3) if remaining is not None else None
            ),
        )

    def _run(
        self,
        snapshot_id: str,
        context_provider: Callable[[], Mapping[str, Any]],
        revalidate: Callable[[], Mapping[str, Any]],
        cancel_event: threading.Event,
    ) -> None:
        stage: Path | None = None
        started = time.monotonic()
        timings: dict[str, float] = {}
        try:
            record = self.registry.get_internal(snapshot_id)
            if record is None:
                return
            finalized = record["finalized_specification"]
            self._progress(
                snapshot_id,
                started,
                state=REVALIDATING,
                current_stage="revalidating",
            )
            phase = time.perf_counter()
            preview = dict(revalidate())
            current_spec = preview.get("specification", {})
            stale, reasons = validate_specification_staleness(finalized, current_spec)
            if (
                stale
                or preview.get("specification_state") != "valid"
                or not preview.get("ready_for_materialization")
            ):
                raise SnapshotMaterializationError(
                    "SPECIFICATION_STALE",
                    "The finalized specification is stale: "
                    + ", ".join(reasons or ("SPECIFICATION_INPUTS_CHANGED",)),
                )
            if cancel_event.is_set():
                raise SnapshotCancelled()
            timings["preflight_revalidation_ms"] = (time.perf_counter() - phase) * 1000
            context = dict(context_provider())
            dataset_root = Path(context["dataset_root"])
            images = list(context["images"])
            class_labels = list(context["class_labels"])
            spec = dict(current_spec)
            estimated = spec.get("estimated_storage", {})
            if not estimated.get("sufficient", False):
                raise SnapshotMaterializationError(
                    "INSUFFICIENT_DISK_SPACE",
                    "Available disk space is below the finalized requirement.",
                )
            self.snapshots_root.mkdir(parents=True, exist_ok=True)
            if _is_reparse(self.snapshots_root):
                raise SnapshotMaterializationError(
                    "REPARSE_POINT_REJECTED",
                    "The approved snapshots root is a reparse point.",
                )
            if not os.access(self.snapshots_root, os.W_OK):
                raise SnapshotMaterializationError(
                    "SNAPSHOT_ROOT_NOT_WRITABLE",
                    "The approved snapshots root is not writable.",
                )
            stage = contained_path(
                self.snapshots_root, str(record["staging_relative_path"])
            )
            final = contained_path(self.snapshots_root, snapshot_id)
            if final.exists():
                raise SnapshotMaterializationError(
                    "SNAPSHOT_ID_CONFLICT",
                    "A snapshot directory with this identity already exists.",
                )
            if stage.exists():
                if not _safe_remove_staging(self.snapshots_root, stage):
                    raise SnapshotMaterializationError(
                        "STAGING_CONFLICT",
                        "Matching interrupted staging data could not be cleaned safely.",
                    )
            phase = time.perf_counter()
            stage.mkdir(parents=True, exist_ok=False)
            _atomic_write_json(
                stage / STAGING_STATE_FILENAME,
                {
                    "schema_version": 1,
                    "snapshot_id": snapshot_id,
                    "attempt_id": record["attempt_id"],
                    "state": STAGING,
                    "created_at": utc_now(),
                },
            )
            timings["staging_startup_ms"] = (time.perf_counter() - phase) * 1000
            self._progress(
                snapshot_id, started, state=STAGING, current_stage="staging"
            )

            report = build_readiness_report(
                dataset_root,
                images,
                class_labels,
                annotation_source=str(spec["annotation_source"]),
                page=1,
                page_size=max(1, len(images)),
            )
            inventory = {item.stable_id: item for item in report.items}
            candidate_integrity = _candidate_integrity_map(spec)
            train_ids = set(spec["train_candidate_ids"])
            validation_ids = set(spec["validation_candidate_ids"])
            ordered = [
                ("train", stable_id)
                for stable_id in sorted(train_ids)
            ] + [
                ("validation", stable_id)
                for stable_id in sorted(validation_ids)
            ]
            local_rows: list[dict[str, Any]] = []
            source_rows: list[dict[str, Any]] = []
            emitted: list[dict[str, Any]] = []
            completed_bytes = 0
            completed_files = 0
            last_progress_at = 0.0
            last_progress_bytes = 0
            copy_started = time.perf_counter()

            for split, stable_id in ordered:
                if cancel_event.is_set():
                    raise SnapshotCancelled()
                item = inventory.get(stable_id)
                compatibility = evaluate_candidate(dataset_root, item, stable_id)
                if item is None or compatibility.provenance is None:
                    raise SnapshotMaterializationError(
                        "CANDIDATE_CHANGED",
                        "A selected candidate is no longer materializable.",
                    )
                split_position = (
                    sorted(train_ids).index(stable_id) + 1
                    if split == "train"
                    else sorted(validation_ids).index(stable_id) + 1
                )
                local_id = f"{split}-{split_position:06d}"
                source = _safe_source_file(dataset_root, item.rel_path)
                suffix = source.suffix.casefold()
                if not suffix or len(suffix) > 10 or not suffix[1:].isalnum():
                    suffix = ".image"
                image_rel = f"data/{split}/images/{local_id}{suffix}"
                annotation_rel = f"data/{split}/annotations/{local_id}.json"
                destination = contained_path(stage, image_rel)
                expected = candidate_integrity.get(stable_id)
                if expected is None:
                    raise SnapshotMaterializationError(
                        "CANDIDATE_INTEGRITY_MISSING",
                        "Candidate integrity metadata is missing.",
                    )
                self._progress(
                    snapshot_id,
                    started,
                    state=COPYING_IMAGES,
                    current_stage="copying_images",
                    current_split=split,
                    current_candidate_display_name=local_id,
                    completed_files=completed_files,
                    completed_bytes=completed_bytes,
                )

                def on_chunk(amount: int) -> None:
                    nonlocal completed_bytes, last_progress_at, last_progress_bytes
                    completed_bytes += amount
                    now = time.monotonic()
                    if (
                        now - last_progress_at >= 0.25
                        or completed_bytes - last_progress_bytes >= 8 * 1024 * 1024
                    ):
                        self._progress(
                            snapshot_id,
                            started,
                            state=COPYING_IMAGES,
                            current_stage="copying_images",
                            completed_bytes=completed_bytes,
                        )
                        last_progress_at = now
                        last_progress_bytes = completed_bytes

                copied = _copy_image_verified(
                    source,
                    destination,
                    str(expected["image_content_digest"]),
                    cancel_event=cancel_event,
                    chunk_bytes=self.chunk_bytes,
                    on_chunk=on_chunk,
                    chunk_hook=self.chunk_hook,
                )
                completed_files += 1
                emitted.append(
                    {
                        "relative_path": image_rel,
                        "file_type": "image",
                        "byte_size": copied,
                        "sha256": str(expected["image_content_digest"]),
                    }
                )
                self._progress(
                    snapshot_id,
                    started,
                    state=WRITING_ANNOTATIONS,
                    current_stage="writing_annotations",
                    completed_files=completed_files,
                )
                annotation, source_format, source_file_digest = _canonical_annotation(
                    snapshot_image_id=local_id,
                    stable_id=stable_id,
                    rel_path=item.rel_path,
                    dataset_root=dataset_root,
                    annotation_source=str(spec["annotation_source"]),
                    provenance=str(compatibility.provenance),
                    class_labels=class_labels,
                    class_map=spec["class_map"],
                    expected_object_count=int(compatibility.proposed_box_count),
                )
                annotation_size, annotation_digest = _atomic_write_json(
                    contained_path(stage, annotation_rel), annotation
                )
                completed_files += 1
                emitted.append(
                    {
                        "relative_path": annotation_rel,
                        "file_type": "canonical_detection_annotation",
                        "byte_size": annotation_size,
                        "sha256": annotation_digest,
                    }
                )
                approval = (
                    load_approval_manifest(dataset_root, item.rel_path)
                    .get("approvals", {})
                    .get(normalize_rel_path(item.rel_path))
                    if spec["annotation_source"] == APP_OUTPUT
                    else None
                )
                row = {
                    "snapshot_image_id": local_id,
                    "stable_candidate_id": stable_id,
                    "original_normalized_relative_identity": normalize_rel_path(item.rel_path),
                    "split": split,
                    "image_filename": Path(image_rel).name,
                    "annotation_filename": Path(annotation_rel).name,
                    "image_relative_path": image_rel,
                    "annotation_relative_path": annotation_rel,
                    "annotation_source": spec["annotation_source"],
                    "provenance": compatibility.provenance,
                    "image_digest": expected["image_content_digest"],
                    "annotation_digest": annotation_digest,
                    "source_annotation_digest": expected["annotation_digest"],
                    "confirmed_empty": compatibility.provenance == CONFIRMED_EMPTY,
                    "original_recognized_split": detect_original_split(item.rel_path),
                    "membership_source": (
                        "preserved"
                        if spec["split_policy"]["policy"] == "respect_existing"
                        else "generated"
                    ),
                }
                local_rows.append(row)
                source_rows.append(
                    {
                        "snapshot_image_id": local_id,
                        "stable_candidate_id": stable_id,
                        "source_domain": spec["annotation_source"],
                        "source_format": source_format,
                        "source_annotation_file_digest": source_file_digest,
                        "finalized_annotation_digest": expected["annotation_digest"],
                        "readiness_digest": expected["readiness_digest"],
                        "approval_digest": expected.get("approval_digest"),
                        "approval_state": (
                            approval.get("state") if isinstance(approval, Mapping) else None
                        ),
                        "object_count": len(annotation["objects"]),
                        "negative_example": annotation["negative_example"],
                        "conversion_provenance": compatibility.provenance,
                    }
                )
            timings["image_copy_and_annotation_ms"] = (
                time.perf_counter() - copy_started
            ) * 1000

            if cancel_event.is_set():
                raise SnapshotCancelled()
            self._progress(
                snapshot_id,
                started,
                state=WRITING_MANIFESTS,
                current_stage="writing_manifests",
                completed_files=completed_files,
                completed_bytes=completed_bytes,
                current_candidate_display_name=None,
                current_split=None,
            )
            manifests_started = time.perf_counter()
            class_map_payload = {
                "schema_version": 1,
                "ordering_policy": "application_class_id_ascending_v1",
                "class_map_digest": spec["integrity"]["class_map_digest"],
                "items": spec["class_map"],
            }
            split_payload = {
                "schema_version": 1,
                "split_policy": spec["split_policy"],
                "split_manifest_digest": spec["integrity"]["split_manifest_digest"],
                "train_candidate_ids": spec["train_candidate_ids"],
                "validation_candidate_ids": spec["validation_candidate_ids"],
                "excluded_candidates": spec["excluded_candidates"],
                "membership": local_rows,
            }
            conversion_payload = {
                "schema_version": 1,
                **spec["conversion_policy"],
                "supported_provenance": [
                    EXPLICIT_BOX,
                    DERIVED_FROM_POLYGON,
                    CONFIRMED_EMPTY,
                ],
                "geometry_canonicalization": "xyxy_pixels_ordered_no_zero_area_v1",
                "object_ordering": "class_index_bbox_source_identity_v1",
            }
            parameters_payload = {
                "schema_version": 1,
                "adapter_id": spec["training_adapter_id"],
                "parameter_digest": spec["integrity"]["parameter_digest"],
                "parameters": spec["parameters"],
            }
            checkpoint_payload = {
                "schema_version": 1,
                **spec["base_checkpoint_reference"],
                "checkpoint_bytes_copied": False,
            }
            provenance_payload = {
                "schema_version": 1,
                "annotation_source": spec["annotation_source"],
                "conversion_policy_version": spec["conversion_policy"]["version"],
                "candidates": source_rows,
            }
            source_manifest_payload = {
                "schema_version": 1,
                "dataset_id": spec["dataset_id"],
                "source_paths_exposed": False,
                "physical_copy_policy": "byte_for_byte_no_links_v1",
                "candidates": source_rows,
            }
            metadata_payloads = {
                "class_map.json": ("class_map", class_map_payload),
                "split_manifest.json": ("split_manifest", split_payload),
                "conversion_policy.json": ("conversion_policy", conversion_payload),
                "parameters.json": ("parameters", parameters_payload),
                "checkpoint_reference.json": ("checkpoint_reference", checkpoint_payload),
                "provenance.json": ("provenance", provenance_payload),
                "source_manifest.json": ("source_manifest", source_manifest_payload),
            }
            for relative, (file_type, payload) in metadata_payloads.items():
                size, digest = _atomic_write_json(contained_path(stage, relative), payload)
                emitted.append(
                    {
                        "relative_path": relative,
                        "file_type": file_type,
                        "byte_size": size,
                        "sha256": digest,
                    }
                )

            # Revalidate authoritative live inputs immediately before the
            # integrity boundary and promotion.  This catches approval,
            # annotation, class-map, split, checkpoint, and image changes.
            final_preview = dict(revalidate())
            final_spec = final_preview.get("specification", {})
            stale, reasons = validate_specification_staleness(finalized, final_spec)
            if stale or final_preview.get("specification_state") != "valid":
                raise SnapshotMaterializationError(
                    "SPECIFICATION_CHANGED_DURING_MATERIALIZATION",
                    "Authoritative inputs changed during snapshot creation: "
                    + ", ".join(reasons or ("SPECIFICATION_INPUTS_CHANGED",)),
                )

            final_content_digest = _content_digest(emitted)
            manifest_payload = {
                "schema_version": SNAPSHOT_SCHEMA_VERSION,
                "snapshot_id": snapshot_id,
                "specification_id": spec["specification_id"],
                "specification_digest": spec["integrity"]["specification_digest"],
                "content_digest": final_content_digest,
                "dataset_id": spec["dataset_id"],
                "model_family_id": spec["model_family_id"],
                "training_adapter_id": spec["training_adapter_id"],
                "annotation_source": spec["annotation_source"],
                "candidate_count": len(local_rows),
                "train_count": len(train_ids),
                "validation_count": len(validation_ids),
                "confirmed_empty_count": sum(row["confirmed_empty"] for row in local_rows),
                "canonical_serialization": CANONICAL_SERIALIZATION,
                "canonical_annotation_schema_version": CANONICAL_ANNOTATION_SCHEMA_VERSION,
                "conversion_policy_version": CONVERSION_POLICY_VERSION,
                "warnings_accepted": spec.get("warnings", []),
                "base_checkpoint_reference": checkpoint_payload,
            }
            manifest_size, manifest_digest = _atomic_write_json(
                contained_path(stage, "manifest.json"), manifest_payload
            )
            emitted.append(
                {
                    "relative_path": "manifest.json",
                    "file_type": "snapshot_manifest",
                    "byte_size": manifest_size,
                    "sha256": manifest_digest,
                }
            )
            integrity_payload = {
                "schema_version": INTEGRITY_SCHEMA_VERSION,
                "verification_result": "verified",
                "verification_timestamp": utc_now(),
                "files": sorted(emitted, key=lambda item: item["relative_path"]),
                "aggregate_file_count": len(emitted) + 1,
                "aggregate_content_bytes": sum(item["byte_size"] for item in emitted),
                "expected_candidate_count": len(spec["included_candidate_ids"]),
                "actual_candidate_count": len(local_rows),
                "expected_train_count": len(spec["train_candidate_ids"]),
                "actual_train_count": len(train_ids),
                "expected_validation_count": len(spec["validation_candidate_ids"]),
                "actual_validation_count": len(validation_ids),
                "manifest_digest": manifest_digest,
                "specification_digest": spec["integrity"]["specification_digest"],
                "content_digest": final_content_digest,
                "integrity_self_description": "registry_sha256_of_final_integrity_file",
            }
            integrity_size, integrity_digest = _atomic_write_json(
                contained_path(stage, "integrity.json"), integrity_payload
            )
            timings["manifest_generation_ms"] = (
                time.perf_counter() - manifests_started
            ) * 1000

            self._progress(
                snapshot_id,
                started,
                state=VERIFYING,
                current_stage="verifying",
                cancellable=True,
            )
            verify_started = time.perf_counter()
            (stage / STAGING_STATE_FILENAME).unlink()
            verification = verify_snapshot_directory(stage)
            if not verification["verified"]:
                raise SnapshotMaterializationError(
                    "INTEGRITY_VERIFICATION_FAILED",
                    str(verification.get("error") or "Snapshot integrity verification failed."),
                )
            if cancel_event.is_set():
                raise SnapshotCancelled()
            timings["integrity_verification_ms"] = (
                time.perf_counter() - verify_started
            ) * 1000

            self._progress(
                snapshot_id,
                started,
                state=PROMOTING,
                current_stage="promoting",
                cancellable=False,
            )
            promote_started = time.perf_counter()
            with self._lock:
                if cancel_event.is_set():
                    raise SnapshotCancelled()
                if final.exists():
                    raise SnapshotMaterializationError(
                        "SNAPSHOT_ID_CONFLICT",
                        "The final snapshot destination appeared concurrently.",
                    )
                os.replace(stage, final)
                stage = None
            post = verify_snapshot_directory(final)
            if not post["verified"]:
                raise SnapshotMaterializationError(
                    "PROMOTED_SNAPSHOT_VERIFICATION_FAILED",
                    "The promoted snapshot could not be verified.",
                )
            _set_read_only(final)
            timings["promotion_ms"] = (time.perf_counter() - promote_started) * 1000
            timings["total_ms"] = (time.monotonic() - started) * 1000
            ready = {
                **record,
                "state": READY,
                "current_stage": "ready",
                "materialized_bytes": int(post["total_bytes"]),
                "completed_bytes": int(record.get("total_bytes", 0)),
                "completed_files": int(record.get("total_files", 0)),
                "completed_at": utc_now(),
                "updated_at": utc_now(),
                "elapsed_seconds": round(time.monotonic() - started, 3),
                "estimated_remaining_seconds": 0.0,
                "failure_code": None,
                "failure_message": None,
                "manifest_relative_path": "manifest.json",
                "integrity_status": "verified",
                "content_digest": post["content_digest"],
                "integrity_file_sha256": integrity_digest,
                "cancellable": False,
                "current_split": None,
                "current_candidate_display_name": None,
                "performance_metrics_ms": {
                    key: round(value, 3) for key, value in timings.items()
                },
            }
            # READY is written as a whole record after atomic promotion.  Later
            # mutations are rejected by SnapshotRegistry.update.
            self.registry.put(ready)
        except SnapshotCancelled:
            cleaned = _safe_remove_staging(self.snapshots_root, stage)
            current = self.registry.get_internal(snapshot_id)
            if current and current.get("state") != READY:
                self.registry.update(
                    snapshot_id,
                    state=CANCELLED,
                    current_stage="cancelled",
                    failure_code=None,
                    failure_message=None,
                    cancellable=False,
                    residual_staging=not cleaned,
                )
        except Exception as exc:
            cleaned = _safe_remove_staging(self.snapshots_root, stage)
            code = (
                exc.code
                if isinstance(exc, SnapshotMaterializationError)
                else "SNAPSHOT_MATERIALIZATION_FAILED"
            )
            message = (
                exc.safe_message
                if isinstance(exc, SnapshotMaterializationError)
                else "Snapshot materialization failed safely."
            )
            current = self.registry.get_internal(snapshot_id)
            if current and current.get("state") != READY:
                self.registry.update(
                    snapshot_id,
                    state=FAILED,
                    current_stage="failed",
                    failure_code=code,
                    failure_message=message,
                    integrity_status="failed",
                    cancellable=False,
                    residual_staging=not cleaned,
                )
        finally:
            with self._lock:
                self._cancel.pop(snapshot_id, None)
                self._futures.pop(snapshot_id, None)
