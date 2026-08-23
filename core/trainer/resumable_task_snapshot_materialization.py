"""Durable, resumable task-aware snapshot materialization.

This module deliberately extends the proven task-aware materializer instead of
changing its final READY contract.  Segmentation snapshots gain an internal
append-only resume journal.  A journal entry is committed only after one image
and its canonical annotation are both safely written, so an interruption can
redo at most the current candidate while preserving every prior safe boundary.

READY snapshots remain immutable and continue to use the existing full
integrity verification and atomic promotion boundary.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import threading
import time
from typing import Any, Callable, Mapping
import uuid

from .planning import CONFIRMED_EMPTY, SEGMENTATION_FAMILY_ID, evaluate_candidate
from .readiness import APP_OUTPUT, build_readiness_report, load_approval_manifest, normalize_rel_path
from .snapshot_materialization import (
    CANCELLED,
    COPYING_IMAGES,
    CORRUPT,
    FAILED,
    INTERRUPTED,
    PROMOTING,
    QUEUED,
    READY,
    REVALIDATING,
    STAGING,
    STAGING_STATE_FILENAME,
    VERIFYING,
    WRITING_ANNOTATIONS,
    WRITING_MANIFESTS,
    SnapshotCancelled,
    SnapshotMaterializationError,
    _atomic_write_json,
    _candidate_integrity_map,
    _content_digest,
    _copy_image_verified,
    _is_reparse,
    _safe_remove_staging,
    _safe_source_file,
    _set_read_only,
    canonical_json_bytes,
    contained_path,
    sha256_file,
    snapshot_id_for_digest,
    utc_now,
    verify_snapshot_directory,
)
from .snapshot_specification import CANONICAL_SERIALIZATION, canonical_digest, detect_original_split, validate_specification_staleness
from .task_snapshot_materialization import (
    SEGMENTATION_CANONICAL_ANNOTATION_SCHEMA_VERSION,
    TaskAwareSnapshotMaterializationService,
    _canonical_segmentation_annotation,
)


RESUME_SCHEMA_VERSION = 1
RESUME_ROOT_NAME = ".resume"
RESUME_STATE_FILENAME = "state.json"
RESUME_CANDIDATES_FILENAME = "candidates.jsonl"
RESUMABLE_TERMINAL_STATES = frozenset({INTERRUPTED, FAILED})
_NON_RESUMABLE_FAILURE_CODES = frozenset({
    "SPECIFICATION_STALE",
    "SPECIFICATION_CHANGED_DURING_MATERIALIZATION",
    "SOURCE_MUTATED_OR_DIGEST_MISMATCH",
    "SOURCE_ANNOTATION_DIGEST_MISMATCH",
    "CANDIDATE_CHANGED",
    "CANDIDATE_INTEGRITY_MISSING",
    "SEGMENTATION_GEOMETRY_INVALID",
    "UNRESOLVED_LABEL",
    "SNAPSHOT_ID_CONFLICT",
    "REPARSE_POINT_REJECTED",
    "RESUME_JOURNAL_INVALID",
    "RESUME_SPECIFICATION_MISMATCH",
})


def _resume_dir(snapshots_root: Path, snapshot_id: str) -> Path:
    root = contained_path(snapshots_root, RESUME_ROOT_NAME)
    return contained_path(root, snapshot_id)


def _resume_state_path(snapshots_root: Path, snapshot_id: str) -> Path:
    return _resume_dir(snapshots_root, snapshot_id) / RESUME_STATE_FILENAME


def _candidate_journal_path(snapshots_root: Path, snapshot_id: str) -> Path:
    return _resume_dir(snapshots_root, snapshot_id) / RESUME_CANDIDATES_FILENAME


def _remove_resume_state(snapshots_root: Path, snapshot_id: str) -> None:
    directory = _resume_dir(snapshots_root, snapshot_id)
    if not directory.exists():
        return
    try:
        relative = directory.absolute().relative_to(Path(snapshots_root).absolute())
        if len(relative.parts) != 2 or relative.parts[0] != RESUME_ROOT_NAME:
            raise SnapshotMaterializationError(
                "RESUME_PATH_INVALID", "Snapshot resume storage is invalid."
            )
        shutil.rmtree(directory)
    except FileNotFoundError:
        return


def _write_resume_state(
    snapshots_root: Path,
    snapshot_id: str,
    *,
    specification_digest: str,
    staging_relative_path: str,
    phase: str,
    completed_candidates: int,
    completed_files: int,
    completed_bytes: int,
) -> None:
    directory = _resume_dir(snapshots_root, snapshot_id)
    directory.mkdir(parents=True, exist_ok=True)
    _atomic_write_json(
        directory / RESUME_STATE_FILENAME,
        {
            "schema_version": RESUME_SCHEMA_VERSION,
            "snapshot_id": snapshot_id,
            "specification_digest": specification_digest,
            "staging_relative_path": staging_relative_path,
            "phase": phase,
            "completed_candidates": int(completed_candidates),
            "completed_files": int(completed_files),
            "completed_bytes": int(completed_bytes),
            "updated_at": utc_now(),
        },
    )


def _append_candidate_journal(
    snapshots_root: Path,
    snapshot_id: str,
    payload: Mapping[str, Any],
) -> None:
    directory = _resume_dir(snapshots_root, snapshot_id)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / RESUME_CANDIDATES_FILENAME
    line = canonical_json_bytes(dict(payload), pretty=False) + b"\n"
    with path.open("ab") as handle:
        handle.write(line)
        handle.flush()
        os.fsync(handle.fileno())


def _read_resume_state(snapshots_root: Path, snapshot_id: str) -> dict[str, Any] | None:
    path = _resume_state_path(snapshots_root, snapshot_id)
    if not path.is_file():
        return None
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise SnapshotMaterializationError(
            "RESUME_JOURNAL_INVALID", "Snapshot resume metadata is unreadable."
        ) from exc
    if (
        not isinstance(value, dict)
        or value.get("schema_version") != RESUME_SCHEMA_VERSION
        or value.get("snapshot_id") != snapshot_id
    ):
        raise SnapshotMaterializationError(
            "RESUME_JOURNAL_INVALID", "Snapshot resume metadata is incompatible."
        )
    return value


def _read_candidate_journal(
    snapshots_root: Path,
    snapshot_id: str,
) -> list[dict[str, Any]]:
    path = _candidate_journal_path(snapshots_root, snapshot_id)
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    try:
        with path.open("rb") as handle:
            for raw in handle:
                if not raw.strip():
                    continue
                try:
                    value = json.loads(raw.decode("utf-8"))
                except (UnicodeError, json.JSONDecodeError):
                    # A power loss may leave only the final append incomplete.
                    # That candidate was never durably committed, so ignore the
                    # tail and safely redo it.
                    break
                if not isinstance(value, dict) or value.get("schema_version") != 1:
                    raise SnapshotMaterializationError(
                        "RESUME_JOURNAL_INVALID", "Snapshot candidate resume metadata is invalid."
                    )
                rows.append(value)
    except SnapshotMaterializationError:
        raise
    except OSError as exc:
        raise SnapshotMaterializationError(
            "RESUME_JOURNAL_INVALID", "Snapshot candidate resume metadata is unreadable."
        ) from exc
    return rows


def _verify_resumed_file(stage: Path, entry: Mapping[str, Any]) -> None:
    path = contained_path(stage, str(entry["relative_path"]), must_exist=True)
    if path.stat().st_size != int(entry["byte_size"]):
        raise SnapshotMaterializationError(
            "RESUME_JOURNAL_INVALID", "A previously completed snapshot file changed size."
        )
    if sha256_file(path) != str(entry["sha256"]):
        raise SnapshotMaterializationError(
            "RESUME_JOURNAL_INVALID", "A previously completed snapshot file changed content."
        )


def _restore_candidate_progress(
    *,
    snapshots_root: Path,
    snapshot_id: str,
    stage: Path,
    specification_digest: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], set[str], int, int]:
    state = _read_resume_state(snapshots_root, snapshot_id)
    if state is None:
        return [], [], [], set(), 0, 0
    if state.get("specification_digest") != specification_digest:
        raise SnapshotMaterializationError(
            "RESUME_SPECIFICATION_MISMATCH",
            "The saved snapshot progress belongs to a different finalized specification.",
        )
    entries = _read_candidate_journal(snapshots_root, snapshot_id)
    local_rows: list[dict[str, Any]] = []
    source_rows: list[dict[str, Any]] = []
    emitted: list[dict[str, Any]] = []
    completed_ids: set[str] = set()
    completed_bytes = 0
    for entry in entries:
        stable_id = str(entry.get("stable_id") or "")
        if not stable_id or stable_id in completed_ids:
            raise SnapshotMaterializationError(
                "RESUME_JOURNAL_INVALID", "Snapshot candidate resume ordering is invalid."
            )
        file_entries = list(entry.get("emitted") or [])
        if len(file_entries) != 2:
            raise SnapshotMaterializationError(
                "RESUME_JOURNAL_INVALID", "A completed snapshot candidate is incomplete."
            )
        for file_entry in file_entries:
            _verify_resumed_file(stage, file_entry)
            emitted.append(dict(file_entry))
        row = entry.get("local_row")
        source_row = entry.get("source_row")
        if not isinstance(row, Mapping) or not isinstance(source_row, Mapping):
            raise SnapshotMaterializationError(
                "RESUME_JOURNAL_INVALID", "Snapshot candidate resume rows are invalid."
            )
        local_rows.append(dict(row))
        source_rows.append(dict(source_row))
        completed_ids.add(stable_id)
        completed_bytes += int(file_entries[0]["byte_size"])
    return local_rows, source_rows, emitted, completed_ids, completed_bytes, len(emitted)


def _remove_uncommitted_candidate_files(stage: Path, emitted: list[Mapping[str, Any]]) -> None:
    keep = {str(item["relative_path"]) for item in emitted}
    data_root = stage / "data"
    if not data_root.exists():
        return
    for path in sorted(data_root.rglob("*"), reverse=True):
        if path.is_file():
            relative = path.relative_to(stage).as_posix()
            if relative not in keep:
                path.unlink(missing_ok=True)
        elif path.is_dir():
            try:
                path.rmdir()
            except OSError:
                pass


def resumable_snapshot_metadata(
    snapshots_root: Path,
    record: Mapping[str, Any],
) -> dict[str, Any]:
    snapshot_id = str(record.get("snapshot_id") or "")
    state = str(record.get("state") or "")
    resume_state: dict[str, Any] | None = None
    try:
        resume_state = _read_resume_state(snapshots_root, snapshot_id) if snapshot_id else None
    except SnapshotMaterializationError:
        resume_state = None
    stage_exists = False
    staging_relative = record.get("staging_relative_path")
    if staging_relative:
        try:
            stage_exists = contained_path(snapshots_root, str(staging_relative)).is_dir()
        except SnapshotMaterializationError:
            stage_exists = False
    resumable = bool(
        state in RESUMABLE_TERMINAL_STATES
        and resume_state
        and stage_exists
        and str(record.get("failure_code") or "") not in _NON_RESUMABLE_FAILURE_CODES
    )
    return {
        "resumable": resumable,
        "resume_phase": resume_state.get("phase") if resume_state else None,
        "completed_candidates": int(resume_state.get("completed_candidates", 0)) if resume_state else 0,
    }


class ResumableTaskAwareSnapshotMaterializationService(TaskAwareSnapshotMaterializationService):
    """Task-aware materializer with durable segmentation resume checkpoints."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self._pause_requested: set[str] = set()
        super().__init__(*args, **kwargs)
        # Base reconciliation converts abandoned active jobs to INTERRUPTED.
        # Keep their staging/resume evidence available for an explicit resume.
        for record in self.registry.all_internal():
            metadata = resumable_snapshot_metadata(self.snapshots_root, record)
            if metadata["resumable"]:
                self.registry.update(
                    str(record["snapshot_id"]),
                    current_stage="interrupted",
                    cancellable=False,
                    residual_staging=True,
                )

    def submit(self, **kwargs: Any) -> dict[str, Any]:
        finalized = dict(kwargs.get("finalized_specification") or {})
        digest = str((finalized.get("integrity") or {}).get("specification_digest") or "")
        if digest:
            snapshot_id = snapshot_id_for_digest(digest)
            with self._lock:
                existing = self.registry.get_internal(snapshot_id)
                if existing and resumable_snapshot_metadata(self.snapshots_root, existing)["resumable"]:
                    # Do not silently destroy recoverable work. The user can
                    # explicitly resume it from the Snapshot Library.
                    return self.registry.public_record(existing)
        return super().submit(**kwargs)

    def pause(self, snapshot_id: str) -> dict[str, Any]:
        with self._lock:
            record = self.registry.get_internal(snapshot_id)
            if record is None:
                raise SnapshotMaterializationError("SNAPSHOT_NOT_FOUND", "The snapshot was not found.")
            if record.get("state") == READY:
                raise SnapshotMaterializationError(
                    "READY_SNAPSHOT_IMMUTABLE", "A ready snapshot cannot be paused."
                )
            event = self._cancel.get(snapshot_id)
            if event is None:
                return self.registry.public_record(record)
            self._pause_requested.add(snapshot_id)
            event.set()
            updated = self.registry.update(
                snapshot_id,
                current_stage="pausing",
                cancellable=False,
            )
            return self.registry.public_record(updated)

    def resume(
        self,
        snapshot_id: str,
        *,
        context_provider: Callable[[], Mapping[str, Any]],
        revalidate: Callable[[], Mapping[str, Any]],
    ) -> dict[str, Any]:
        with self._lock:
            record = self.registry.get_internal(snapshot_id)
            if record is None:
                raise SnapshotMaterializationError("SNAPSHOT_NOT_FOUND", "The snapshot was not found.")
            metadata = resumable_snapshot_metadata(self.snapshots_root, record)
            if not metadata["resumable"]:
                raise SnapshotMaterializationError(
                    "SNAPSHOT_NOT_RESUMABLE", "This snapshot has no safe resumable preparation state."
                )
            future = self._futures.get(snapshot_id)
            if future is not None and not future.done():
                return self.registry.public_record(record)
            attempt_id = uuid.uuid4().hex
            updated = self.registry.update(
                snapshot_id,
                state=QUEUED,
                current_stage="queued_for_resume",
                started_at=utc_now(),
                completed_at=None,
                attempt_id=attempt_id,
                failure_code=None,
                failure_message=None,
                integrity_status="pending",
                cancellable=True,
                residual_staging=True,
            )
            cancel_event = threading.Event()
            self._cancel[snapshot_id] = cancel_event
            self._futures[snapshot_id] = self._executor.submit(
                self._run,
                snapshot_id,
                context_provider,
                revalidate,
                cancel_event,
            )
            return self.registry.public_record(updated)

    def _run_segmentation(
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
            specification_digest = str(finalized["integrity"]["specification_digest"])
            self._progress(snapshot_id, started, state=REVALIDATING, current_stage="revalidating")
            phase = time.perf_counter()
            preview = dict(revalidate())
            current_spec = preview.get("specification", {})
            stale, reasons = validate_specification_staleness(finalized, current_spec)
            if stale or preview.get("specification_state") != "valid" or not preview.get("ready_for_materialization"):
                raise SnapshotMaterializationError(
                    "SPECIFICATION_STALE",
                    "The finalized segmentation specification is stale: "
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
                    "INSUFFICIENT_DISK_SPACE", "Available disk space is below the finalized requirement."
                )
            self.snapshots_root.mkdir(parents=True, exist_ok=True)
            if _is_reparse(self.snapshots_root):
                raise SnapshotMaterializationError(
                    "REPARSE_POINT_REJECTED", "The approved snapshots root is a reparse point."
                )
            if not os.access(self.snapshots_root, os.W_OK):
                raise SnapshotMaterializationError(
                    "SNAPSHOT_ROOT_NOT_WRITABLE", "The approved snapshots root is not writable."
                )

            stage = contained_path(self.snapshots_root, str(record["staging_relative_path"]))
            final = contained_path(self.snapshots_root, snapshot_id)
            if final.exists():
                verification = verify_snapshot_directory(final)
                if verification["verified"]:
                    ready = {
                        **record,
                        "state": READY,
                        "current_stage": "ready",
                        "completed_at": utc_now(),
                        "updated_at": utc_now(),
                        "integrity_status": "verified",
                        "content_digest": verification["content_digest"],
                        "cancellable": False,
                    }
                    self.registry.put(ready)
                    _remove_resume_state(self.snapshots_root, snapshot_id)
                    return
                raise SnapshotMaterializationError(
                    "SNAPSHOT_ID_CONFLICT", "A snapshot directory with this identity already exists."
                )

            resume_state = _read_resume_state(self.snapshots_root, snapshot_id)
            if resume_state is None:
                if stage.exists() and not _safe_remove_staging(self.snapshots_root, stage):
                    raise SnapshotMaterializationError(
                        "STAGING_CONFLICT", "Existing staging data could not be cleaned safely."
                    )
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
                _write_resume_state(
                    self.snapshots_root,
                    snapshot_id,
                    specification_digest=specification_digest,
                    staging_relative_path=str(record["staging_relative_path"]),
                    phase="staging",
                    completed_candidates=0,
                    completed_files=0,
                    completed_bytes=0,
                )
            elif not stage.is_dir():
                raise SnapshotMaterializationError(
                    "RESUME_JOURNAL_INVALID", "Saved snapshot progress has no staging directory."
                )
            self._progress(snapshot_id, started, state=STAGING, current_stage="staging")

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
            ordered = [("train", stable_id) for stable_id in sorted(train_ids)] + [
                ("validation", stable_id) for stable_id in sorted(validation_ids)
            ]

            local_rows, source_rows, emitted, completed_ids, completed_bytes, completed_files = _restore_candidate_progress(
                snapshots_root=self.snapshots_root,
                snapshot_id=snapshot_id,
                stage=stage,
                specification_digest=specification_digest,
            )
            _remove_uncommitted_candidate_files(stage, emitted)
            copy_started = time.perf_counter()

            for split, stable_id in ordered:
                if stable_id in completed_ids:
                    continue
                if cancel_event.is_set():
                    raise SnapshotCancelled()
                item = inventory.get(stable_id)
                compatibility = evaluate_candidate(
                    dataset_root,
                    item,
                    stable_id,
                    family_id=SEGMENTATION_FAMILY_ID,
                    class_labels=class_labels,
                )
                if item is None or compatibility.provenance is None:
                    raise SnapshotMaterializationError(
                        "CANDIDATE_CHANGED", "A selected segmentation candidate is no longer materializable."
                    )
                split_ids = sorted(train_ids if split == "train" else validation_ids)
                local_id = f"{split}-{split_ids.index(stable_id) + 1:06d}"
                source = _safe_source_file(dataset_root, item.rel_path)
                suffix = source.suffix.casefold()
                if not suffix or len(suffix) > 10 or not suffix[1:].isalnum():
                    suffix = ".image"
                image_rel = f"data/{split}/images/{local_id}{suffix}"
                annotation_rel = f"data/{split}/annotations/{local_id}.json"
                expected = candidate_integrity.get(stable_id)
                if expected is None:
                    raise SnapshotMaterializationError(
                        "CANDIDATE_INTEGRITY_MISSING", "Candidate integrity metadata is missing."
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

                # Remove only an uncommitted interrupted pair before redoing it.
                contained_path(stage, image_rel).unlink(missing_ok=True)
                contained_path(stage, annotation_rel).unlink(missing_ok=True)

                def on_chunk(amount: int) -> None:
                    nonlocal completed_bytes
                    completed_bytes += amount

                copied = _copy_image_verified(
                    source,
                    contained_path(stage, image_rel),
                    str(expected["image_content_digest"]),
                    cancel_event=cancel_event,
                    chunk_bytes=self.chunk_bytes,
                    on_chunk=on_chunk,
                    chunk_hook=self.chunk_hook,
                )
                image_entry = {
                    "relative_path": image_rel,
                    "file_type": "image",
                    "byte_size": copied,
                    "sha256": str(expected["image_content_digest"]),
                }
                self._progress(
                    snapshot_id,
                    started,
                    state=WRITING_ANNOTATIONS,
                    current_stage="writing_annotations",
                    completed_files=completed_files + 1,
                    completed_bytes=completed_bytes,
                )
                annotation, source_format, source_file_digest = _canonical_segmentation_annotation(
                    snapshot_image_id=local_id,
                    stable_id=stable_id,
                    rel_path=item.rel_path,
                    dataset_root=dataset_root,
                    annotation_source=str(spec["annotation_source"]),
                    provenance=str(compatibility.provenance),
                    class_labels=class_labels,
                    class_map=list(spec["class_map"]),
                )
                if compatibility.provenance != CONFIRMED_EMPTY and source_file_digest != expected["annotation_digest"]:
                    raise SnapshotMaterializationError(
                        "SOURCE_ANNOTATION_DIGEST_MISMATCH",
                        "A segmentation source annotation changed during materialization.",
                    )
                annotation_size, annotation_digest = _atomic_write_json(
                    contained_path(stage, annotation_rel), annotation
                )
                annotation_entry = {
                    "relative_path": annotation_rel,
                    "file_type": "canonical_segmentation_annotation",
                    "byte_size": annotation_size,
                    "sha256": annotation_digest,
                }
                approval = (
                    load_approval_manifest(dataset_root, item.rel_path)
                    .get("approvals", {})
                    .get(normalize_rel_path(item.rel_path))
                    if spec["annotation_source"] == APP_OUTPUT
                    else None
                )
                local_row = {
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
                    "membership_source": "preserved" if spec["split_policy"]["policy"] == "respect_existing" else "generated",
                }
                source_row = {
                    "snapshot_image_id": local_id,
                    "stable_candidate_id": stable_id,
                    "source_domain": spec["annotation_source"],
                    "source_format": source_format,
                    "source_annotation_file_digest": source_file_digest,
                    "finalized_annotation_digest": expected["annotation_digest"],
                    "readiness_digest": expected["readiness_digest"],
                    "approval_digest": expected.get("approval_digest"),
                    "approval_state": approval.get("state") if isinstance(approval, Mapping) else None,
                    "object_count": len(annotation["objects"]),
                    "negative_example": annotation["negative_example"],
                    "conversion_provenance": compatibility.provenance,
                }

                # This append is the durable candidate boundary. Nothing after
                # it is needed to decide that this pair can be safely reused.
                _append_candidate_journal(
                    self.snapshots_root,
                    snapshot_id,
                    {
                        "schema_version": 1,
                        "stable_id": stable_id,
                        "local_row": local_row,
                        "source_row": source_row,
                        "emitted": [image_entry, annotation_entry],
                    },
                )
                local_rows.append(local_row)
                source_rows.append(source_row)
                emitted.extend([image_entry, annotation_entry])
                completed_ids.add(stable_id)
                completed_files += 2
                _write_resume_state(
                    self.snapshots_root,
                    snapshot_id,
                    specification_digest=specification_digest,
                    staging_relative_path=str(record["staging_relative_path"]),
                    phase="candidates",
                    completed_candidates=len(completed_ids),
                    completed_files=completed_files,
                    completed_bytes=completed_bytes,
                )
                self._progress(
                    snapshot_id,
                    started,
                    state=WRITING_ANNOTATIONS,
                    current_stage="candidate_committed",
                    completed_files=completed_files,
                    completed_bytes=completed_bytes,
                )

            timings["image_copy_and_annotation_ms"] = (time.perf_counter() - copy_started) * 1000
            _write_resume_state(
                self.snapshots_root,
                snapshot_id,
                specification_digest=specification_digest,
                staging_relative_path=str(record["staging_relative_path"]),
                phase="candidates_complete",
                completed_candidates=len(completed_ids),
                completed_files=completed_files,
                completed_bytes=completed_bytes,
            )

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
            metadata_payloads = {
                "class_map.json": ("class_map", {
                    "schema_version": 1,
                    "ordering_policy": "application_class_id_ascending_v1",
                    "class_map_digest": spec["integrity"]["class_map_digest"],
                    "items": spec["class_map"],
                }),
                "split_manifest.json": ("split_manifest", {
                    "schema_version": 1,
                    "split_policy": spec["split_policy"],
                    "split_manifest_digest": spec["integrity"]["split_manifest_digest"],
                    "train_candidate_ids": spec["train_candidate_ids"],
                    "validation_candidate_ids": spec["validation_candidate_ids"],
                    "excluded_candidates": spec["excluded_candidates"],
                    "membership": local_rows,
                }),
                "conversion_policy.json": ("conversion_policy", {
                    "schema_version": 1,
                    **spec["conversion_policy"],
                    "geometry_canonicalization": "polygon_xy_pixels_winding_start_normalized_v1",
                    "object_ordering": "class_index_polygon_source_identity_v1",
                }),
                "parameters.json": ("parameters", {
                    "schema_version": 1,
                    "adapter_id": spec["training_adapter_id"],
                    "parameter_digest": spec["integrity"]["parameter_digest"],
                    "parameters": spec["parameters"],
                }),
                "checkpoint_reference.json": ("checkpoint_reference", {
                    "schema_version": 1,
                    **spec["base_checkpoint_reference"],
                    "checkpoint_bytes_copied": False,
                }),
                "provenance.json": ("provenance", {
                    "schema_version": 1,
                    "annotation_source": spec["annotation_source"],
                    "conversion_policy_version": spec["conversion_policy"]["version"],
                    "candidates": source_rows,
                }),
                "source_manifest.json": ("source_manifest", {
                    "schema_version": 1,
                    "dataset_id": spec["dataset_id"],
                    "source_paths_exposed": False,
                    "physical_copy_policy": "byte_for_byte_no_links_v1",
                    "candidates": source_rows,
                }),
            }
            # Candidate journal entries contain only image/annotation entries;
            # metadata can be regenerated deterministically and cheaply.
            emitted = [item for item in emitted if str(item["relative_path"]).startswith("data/")]
            for relative, (file_type, payload) in metadata_payloads.items():
                size, digest = _atomic_write_json(contained_path(stage, relative), payload)
                emitted.append({
                    "relative_path": relative,
                    "file_type": file_type,
                    "byte_size": size,
                    "sha256": digest,
                })

            final_preview = dict(revalidate())
            final_spec = final_preview.get("specification", {})
            stale, reasons = validate_specification_staleness(finalized, final_spec)
            if stale or final_preview.get("specification_state") != "valid":
                raise SnapshotMaterializationError(
                    "SPECIFICATION_CHANGED_DURING_MATERIALIZATION",
                    "Authoritative segmentation inputs changed during snapshot creation: "
                    + ", ".join(reasons or ("SPECIFICATION_INPUTS_CHANGED",)),
                )

            final_content_digest = _content_digest(emitted)
            checkpoint_payload = metadata_payloads["checkpoint_reference.json"][1]
            manifest_payload = {
                "schema_version": 1,
                "snapshot_id": snapshot_id,
                "specification_id": spec["specification_id"],
                "specification_digest": specification_digest,
                "content_digest": final_content_digest,
                "dataset_id": spec["dataset_id"],
                "model_family_id": spec["model_family_id"],
                "training_adapter_id": spec["training_adapter_id"],
                "task": "instance_segmentation",
                "annotation_source": spec["annotation_source"],
                "candidate_count": len(local_rows),
                "train_count": len(train_ids),
                "validation_count": len(validation_ids),
                "confirmed_empty_count": sum(row["confirmed_empty"] for row in local_rows),
                "canonical_serialization": CANONICAL_SERIALIZATION,
                "canonical_annotation_schema_version": SEGMENTATION_CANONICAL_ANNOTATION_SCHEMA_VERSION,
                "conversion_policy_version": spec["conversion_policy"]["version"],
                "warnings_accepted": spec.get("warnings", []),
                "base_checkpoint_reference": checkpoint_payload,
            }
            manifest_size, manifest_digest = _atomic_write_json(contained_path(stage, "manifest.json"), manifest_payload)
            emitted.append({
                "relative_path": "manifest.json",
                "file_type": "snapshot_manifest",
                "byte_size": manifest_size,
                "sha256": manifest_digest,
            })
            integrity_payload = {
                "schema_version": 1,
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
                "specification_digest": specification_digest,
                "content_digest": final_content_digest,
                "integrity_self_description": "registry_sha256_of_final_integrity_file",
            }
            _integrity_size, integrity_digest = _atomic_write_json(contained_path(stage, "integrity.json"), integrity_payload)
            timings["manifest_generation_ms"] = (time.perf_counter() - manifests_started) * 1000
            _write_resume_state(
                self.snapshots_root,
                snapshot_id,
                specification_digest=specification_digest,
                staging_relative_path=str(record["staging_relative_path"]),
                phase="verifying",
                completed_candidates=len(completed_ids),
                completed_files=completed_files,
                completed_bytes=completed_bytes,
            )

            self._progress(snapshot_id, started, state=VERIFYING, current_stage="verifying", cancellable=True)
            verify_started = time.perf_counter()
            (stage / STAGING_STATE_FILENAME).unlink(missing_ok=True)
            verification = verify_snapshot_directory(stage)
            if not verification["verified"]:
                raise SnapshotMaterializationError(
                    "INTEGRITY_VERIFICATION_FAILED",
                    str(verification.get("error") or "Snapshot integrity verification failed."),
                )
            if cancel_event.is_set():
                raise SnapshotCancelled()
            timings["integrity_verification_ms"] = (time.perf_counter() - verify_started) * 1000

            self._progress(snapshot_id, started, state=PROMOTING, current_stage="promoting", cancellable=False)
            _write_resume_state(
                self.snapshots_root,
                snapshot_id,
                specification_digest=specification_digest,
                staging_relative_path=str(record["staging_relative_path"]),
                phase="promoting",
                completed_candidates=len(completed_ids),
                completed_files=completed_files,
                completed_bytes=completed_bytes,
            )
            promote_started = time.perf_counter()
            with self._lock:
                if cancel_event.is_set():
                    raise SnapshotCancelled()
                if final.exists():
                    raise SnapshotMaterializationError(
                        "SNAPSHOT_ID_CONFLICT", "The final snapshot destination appeared concurrently."
                    )
                os.replace(stage, final)
                stage = None
            post = verify_snapshot_directory(final)
            if not post["verified"]:
                raise SnapshotMaterializationError(
                    "PROMOTED_SNAPSHOT_VERIFICATION_FAILED",
                    "The promoted segmentation snapshot could not be verified.",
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
                "residual_staging": False,
                "performance_metrics_ms": {key: round(value, 3) for key, value in timings.items()},
            }
            self.registry.put(ready)
            _remove_resume_state(self.snapshots_root, snapshot_id)
        except SnapshotCancelled:
            current = self.registry.get_internal(snapshot_id)
            paused = snapshot_id in self._pause_requested
            self._pause_requested.discard(snapshot_id)
            if current and current.get("state") != READY:
                if paused and stage is not None and stage.exists() and _read_resume_state(self.snapshots_root, snapshot_id):
                    self.registry.update(
                        snapshot_id,
                        state=INTERRUPTED,
                        current_stage="paused",
                        failure_code="SNAPSHOT_PAUSED",
                        failure_message="Snapshot preparation was paused at a safe resumable boundary.",
                        cancellable=False,
                        residual_staging=True,
                    )
                else:
                    cleaned = _safe_remove_staging(self.snapshots_root, stage)
                    _remove_resume_state(self.snapshots_root, snapshot_id)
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
            code = exc.code if isinstance(exc, SnapshotMaterializationError) else "SEGMENTATION_SNAPSHOT_MATERIALIZATION_FAILED"
            message = exc.safe_message if isinstance(exc, SnapshotMaterializationError) else "Segmentation snapshot materialization failed safely."
            current = self.registry.get_internal(snapshot_id)
            can_resume = bool(
                current
                and current.get("state") != READY
                and stage is not None
                and stage.exists()
                and code not in _NON_RESUMABLE_FAILURE_CODES
                and _read_resume_state(self.snapshots_root, snapshot_id)
            )
            if current and current.get("state") != READY:
                if can_resume:
                    self.registry.update(
                        snapshot_id,
                        state=FAILED,
                        current_stage="failed_resumable",
                        failure_code=code,
                        failure_message=message,
                        integrity_status="pending",
                        cancellable=False,
                        residual_staging=True,
                    )
                else:
                    cleaned = _safe_remove_staging(self.snapshots_root, stage)
                    _remove_resume_state(self.snapshots_root, snapshot_id)
                    self.registry.update(
                        snapshot_id,
                        state=FAILED if code != "PROMOTED_SNAPSHOT_VERIFICATION_FAILED" else CORRUPT,
                        current_stage="failed",
                        failure_code=code,
                        failure_message=message,
                        integrity_status="failed",
                        cancellable=False,
                        residual_staging=not cleaned,
                    )
        finally:
            self._pause_requested.discard(snapshot_id)
            with self._lock:
                self._cancel.pop(snapshot_id, None)
                self._futures.pop(snapshot_id, None)
