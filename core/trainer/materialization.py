"""Selected-source capture and coordinated atomic snapshot publication."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, replace
import hashlib
import logging
import os
from pathlib import Path
import shutil
import stat
import tempfile
import threading
import time

from .materialized_snapshot import (
    MaterializationError, MaterializedFileDescriptor, MaterializedSnapshotMember,
    build_manifest, canonical_annotation, canonical_json, sha256, verify_snapshot_directory,
)
from .output_identity import RawOutputValidationError, capture_app_output, class_map_digest
from .output_inventory import (
    InventoryError, InventoryReadContext, capture_session_binding,
    validate_image_aliases, validate_session_binding,
)
from .paths import (
    TrainerPathError, ensure_directory, inspect_path, resolve_training_root, snapshot_base, validate_training_root,
    validate_source_components, prepare_training_project, snapshot_publication_lock,
)
from core.storage import StorageError, ProjectStorage
from .readiness import AppOutputLifecycle, dataset_lifecycle_lock
from .snapshot_spec import SnapshotSpec, SnapshotSpecError, validate_snapshot_spec


@dataclass(frozen=True)
class MaterializationRequest:
    spec: SnapshotSpec
    binding: object


_ROOT_LOCKS = {}
_ROOT_LOCKS_GUARD = threading.Lock()


@contextmanager
def _root_lock(root):
    key = os.path.normcase(os.path.realpath(root))
    with _ROOT_LOCKS_GUARD:
        lock, count = _ROOT_LOCKS.get(key, (threading.RLock(), 0))
        _ROOT_LOCKS[key] = (lock, count + 1)
    try:
        with lock:
            yield
    finally:
        with _ROOT_LOCKS_GUARD:
            current, count = _ROOT_LOCKS[key]
            if count == 1:
                del _ROOT_LOCKS[key]
            else:
                _ROOT_LOCKS[key] = (current, count - 1)


def _check_binding(session, binding, spec):
    current = capture_session_binding(session)
    if current is not None and current.labels != tuple(item.label for item in spec.class_map):
        raise MaterializationError("class_map_changed", "The current class map differs from the frozen spec.")
    validate_session_binding(session, binding)


def _capture_selected(session, request):
    binding, spec = request.binding, request.spec
    _check_binding(session, binding, spec)
    inspect_path(binding.dataset_root)
    for relative in binding.normalized_paths:
        validate_source_components(relative)
    validate_image_aliases(binding)
    active = set(binding.normalized_paths)
    if any(member.normalized_rel_path not in active for member in spec.members):
        raise MaterializationError("source_member_missing", "A selected source member is not active.")
    if class_map_digest(binding.labels) != spec.class_map_digest:
        raise MaterializationError("class_map_changed", "The current class-map digest differs.")
    context = InventoryReadContext(binding.dataset_root)
    service = AppOutputLifecycle(binding.dataset_root, binding.labels)
    captured = []
    for member in spec.members:
        try:
            with dataset_lifecycle_lock(binding.dataset_root):
                evidence = capture_app_output(binding.dataset_root, member.normalized_rel_path,
                                              binding.labels, read_context=context)
                status = service._status_from_identity(member.normalized_rel_path, evidence.identity,
                                                       read_context=context)
        except RawOutputValidationError as exc:
            code = "unsafe_path" if exc.code == "unsafe_path" else (
                "source_member_missing" if exc.code == "missing_image" else "source_changed"
            )
            raise MaterializationError(code, "Selected source evidence cannot be validated.") from exc
        raw = evidence.identity
        if (raw.raw_identity_digest != member.current_raw_identity
                or raw.annotation_count != member.annotation_count
                or raw.class_map_digest != spec.class_map_digest):
            raise MaterializationError("source_changed", "Selected source evidence differs from the spec.")
        if (not status.eligible or status.state != "approved"
                or status.current_raw_identity != member.current_raw_identity
                or status.adopted_identity != member.adopted_identity
                or status.approved_identity != member.approved_identity
                or status.approval_state != member.approval_state
                or status.annotation_count != member.annotation_count
                or status.class_map_digest != spec.class_map_digest):
            raise MaterializationError("approval_changed", "Current approval or eligibility differs from the spec.")
        captured.append(evidence)
        context.release_member_buffers(member.normalized_rel_path)
    context.verify_cached_inputs()
    _check_binding(session, binding, spec)
    return tuple(captured), context


def _write_file(path: Path, encoded: bytes):
    ensure_directory(path.parent)
    if inspect_path(path) is not None:
        raise MaterializationError("snapshot_write_failed", "Staged payload unexpectedly exists.")
    with path.open("xb") as handle:
        handle.write(encoded)
        handle.flush()
        os.fsync(handle.fileno())


def _copy_image(binding, member, evidence, destination):
    source = binding.dataset_root / member.normalized_rel_path
    before = inspect_path(source)
    if before is None or not stat.S_ISREG(before.st_mode) or before.st_nlink != 1:
        raise MaterializationError("source_changed", "Selected image changed before copying.")
    signature = InventoryReadContext._stat_signature
    expected = signature(before)
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
    digest = hashlib.sha256()
    ensure_directory(destination.parent)
    if inspect_path(destination) is not None:
        raise MaterializationError("snapshot_write_failed", "Staged image unexpectedly exists.")
    with os.fdopen(os.open(source, flags), "rb") as incoming:
        opened = os.fstat(incoming.fileno())
        if signature(opened)[:5] != expected[:5] or opened.st_nlink != 1:
            raise MaterializationError("source_changed", "Selected image changed before copying.")
        remaining = opened.st_size
        with destination.open("xb") as outgoing:
            while remaining:
                block = incoming.read(min(remaining, 65536))
                if not block:
                    raise MaterializationError("source_changed", "Selected image changed during copying.")
                digest.update(block)
                outgoing.write(block)
                remaining -= len(block)
            if incoming.read(1) or signature(os.fstat(incoming.fileno())) != signature(opened):
                raise MaterializationError("source_changed", "Selected image changed during copying.")
            outgoing.flush()
            os.fsync(outgoing.fileno())
    after = inspect_path(source)
    if after is None or signature(after) != expected or digest.hexdigest() != evidence.image_sha256:
        raise MaterializationError("source_changed", "Selected image changed before copying.")


def _descriptor(stage, relative):
    from .materialized_snapshot import _read_file

    try:
        encoded = _read_file(stage / relative)
    except MaterializationError as exc:
        raise MaterializationError("snapshot_verification_failed", "Produced file verification failed.") from exc
    return MaterializedFileDescriptor(relative, len(encoded), sha256(encoded))


def _cleanup_stage(stage, owner) -> bool:
    """Remove only the unchanged, unlinked directory owned by this attempt."""
    try:
        info = inspect_path(stage)
        if info is None:
            return True
        if (info.st_dev, info.st_ino) != owner or not stat.S_ISDIR(info.st_mode):
            return False
        from .materialized_snapshot import _inventory

        _inventory(stage)
        shutil.rmtree(stage)
        return True
    except (OSError, TrainerPathError, MaterializationError):
        return False


def _publish_stage(stage, final, owner):
    # On Windows, an open descendant can make a directory rename return
    # ERROR_ACCESS_DENIED as well as a sharing violation.
    backoff = iter((0.02, 0.04, 0.08, 0.16))
    first_refusal = None
    while True:
        current = inspect_path(stage)
        if current is None or not stat.S_ISDIR(current.st_mode) or (current.st_dev, current.st_ino) != owner:
            raise MaterializationError("snapshot_write_failed", "Staging ownership changed before publication.")
        if inspect_path(final) is not None:
            raise MaterializationError("snapshot_conflict", "The snapshot path became occupied during publication.")
        try:
            os.rename(stage, final)
        except OSError as exc:
            if os.name != "nt" or getattr(exc, "winerror", None) not in {5, 32, 33}:
                raise
            delay = next(backoff, None)
            if first_refusal is None:
                first_refusal = exc.winerror
            if delay is None:
                raise
            time.sleep(delay)
        else:
            if first_refusal is not None:
                logging.getLogger(__name__).info("Snapshot rename recovered after Windows error %d", first_refusal)
            return


def _verify_produced(path, snapshot_id):
    try:
        return verify_snapshot_directory(path, snapshot_id)
    except MaterializationError as exc:
        raise MaterializationError("snapshot_verification_failed", "Produced snapshot verification failed.") from exc


def materialize_snapshot(session, spec: SnapshotSpec, *, root=None, project=None, publication_guard=None, expected_binding=None):
    """Realize an inert spec; publication_guard must coordinate backend writers.

    Default writes register project storage. An explicit root remains a low-level
    realization locator for fixtures and callers deliberately choosing that root.
    Final snapshots are never replaced.
    """
    return _realize(session, spec, root=root, project=project,
                    publication_guard=publication_guard, expected_binding=expected_binding)


def materialize_held_out_selection(session, *, dataset_binding, members, root=None, project=None,
                                   publication_guard=None):
    """Freeze a bounded explicit test selection without a redundant spec read."""
    if type(members) not in (list, tuple) or not 1 <= len(members) <= 95:
        raise MaterializationError("invalid_spec", "Select between 1 and 95 held-out members.")
    return _realize(session, None, root=root, project=project, publication_guard=publication_guard,
                    expected_binding=dataset_binding, selection=members)


def _realize(session, spec, *, root, project, publication_guard, expected_binding, selection=None):
    try:
        if selection is None:
            validate_snapshot_spec(spec)
        binding = capture_session_binding(session)
        if binding is None:
            raise MaterializationError("no_dataset", "No dataset loaded.")
        if expected_binding is not None and binding.binding != expected_binding:
            raise MaterializationError("dataset_changed", "The active source context changed.")
        if root is not None and project is not None:
            raise MaterializationError("unsafe_path", "Trainer storage selectors conflict.")
        if root is None:
            project = prepare_training_project(binding.dataset_root) if project is None else project
            if type(project) is not ProjectStorage:
                raise MaterializationError("unsafe_path", "Trainer project storage is invalid.")
            from core.storage import paths
            source = paths.canonical_directory(binding.dataset_root)
            if source != project.project_root:
                raise MaterializationError("unsafe_path", "Trainer project storage does not match the selected source.")
            root = resolve_training_root(project=project, dataset_root=binding.dataset_root)
        else:
            root = validate_training_root(root, dataset_root=binding.dataset_root)
        with _root_lock(root):
            if selection is not None:
                from .snapshot_spec import _selected_spec
                spec, captured = _selected_spec(session, dataset_binding=expected_binding,
                                                members=selection, binding=binding, capture=True)
                validate_snapshot_spec(spec)
                request = MaterializationRequest(spec, binding)
            else:
                request = MaterializationRequest(spec, binding)
                captured = _capture_selected(session, request)
            with snapshot_publication_lock(root):
                return _materialize(session, request, root, publication_guard, captured)
    except MaterializationError:
        raise
    except StorageError as exc:
        if exc.code == "storage_unavailable":
            logging.getLogger(__name__).exception("Snapshot storage operation failed")
        code = (exc.code if exc.code in {"storage_busy", "legacy_training_root_conflict"} else
                "snapshot_write_failed" if exc.code == "storage_unavailable" else "unsafe_path")
        raise MaterializationError(code, "Trainer project storage is unavailable, conflicting or unsafe.") from None
    except SnapshotSpecError as exc:
        code = ("unsupported_spec_schema" if exc.code in {"unknown_schema", "unknown_raw_identity_schema"}
                else "spec_digest_mismatch" if exc.code == "digest_mismatch" else "invalid_spec")
        raise MaterializationError(code, "The snapshot specification is invalid.") from exc
    except TrainerPathError as exc:
        raise MaterializationError("unsafe_path", "Trainer storage is unsafe or unsupported.") from exc
    except RawOutputValidationError as exc:
        raise MaterializationError("unsafe_path" if exc.code == "unsafe_path" else "source_changed",
                                   "Selected source evidence changed or is unsafe.") from exc
    except InventoryError as exc:
        code = "dataset_changed" if exc.code == "dataset_changed" else (
            "unsafe_path" if exc.code in {"physical_image_alias", "duplicate_image_path", "invalid_dataset"} else "source_changed"
        )
        raise MaterializationError(code, "The active source context changed or is unsafe.") from exc
    except OSError as exc:
        logging.getLogger(__name__).exception("Snapshot storage operation failed")
        raise MaterializationError("snapshot_write_failed", "Snapshot storage operation failed.") from exc


def _materialize(session, request, root, publication_guard, captured):
    evidence, initial_context = captured
    base = snapshot_base(root)
    ensure_directory(base / ".staging")
    stage = Path(tempfile.mkdtemp(prefix="s-", dir=base / ".staging"))
    owner_info = inspect_path(stage)
    if owner_info is None or not stat.S_ISDIR(owner_info.st_mode):
        raise MaterializationError("snapshot_write_failed", "Staging ownership could not be established.")
    owner = (owner_info.st_dev, owner_info.st_ino)
    try:
        def stage_member(pair):
            selected, captured = pair
            prefix = "m/" + selected.stable_image_id
            image_path, annotation_path = prefix + "/image.bin", prefix + "/annotation.json"
            _copy_image(request.binding, selected, captured, stage / image_path)
            image_descriptor = _descriptor(stage, image_path)
            if image_descriptor.sha256 != captured.image_sha256:
                raise MaterializationError("snapshot_verification_failed", "Copied image integrity mismatch.")
            _write_file(stage / annotation_path, canonical_json(canonical_annotation(request.spec, selected, captured)))
            return (image_descriptor, _descriptor(stage, annotation_path)), MaterializedSnapshotMember(
                selected.stable_image_id, selected.normalized_rel_path, selected.current_raw_identity,
                captured.identity.source_layout, selected.approval_state, selected.annotation_count,
                captured.identity.annotation_digest, image_path, annotation_path,
            )

        pairs = tuple(zip(request.spec.members, evidence))
        # Allocate the common staging directory before starting disjoint writes.
        # The pool joins all workers before any verification, rename or cleanup.
        ensure_directory(stage / "m")
        if len(pairs) >= 8:
            with ThreadPoolExecutor(max_workers=4) as pool:
                staged = tuple(pool.map(stage_member, pairs))
        else:
            staged = tuple(map(stage_member, pairs))
        files = [descriptor for descriptors, _ in staged for descriptor in descriptors]
        members = [member for _, member in staged]
        _write_file(stage / "spec.json", canonical_json(request.spec.to_dict()))
        files.append(_descriptor(stage, "spec.json"))
        manifest = build_manifest(request.spec, members, files)
        _write_file(stage / "manifest.json", canonical_json(manifest.to_dict()))
        _verify_produced(stage, manifest.snapshot_id)
        guard = publication_guard(request.binding.dataset_root) if publication_guard else nullcontext()
        with guard:
            with dataset_lifecycle_lock(request.binding.dataset_root):
                # Recheck mutable approval and source evidence before publication.
                _capture_selected(session, request)
                initial_context.verify_cached_inputs()
                with getattr(session, "_lock", nullcontext()):
                    _check_binding(session, request.binding, request.spec)
                    final = base / manifest.snapshot_id
                    try:
                        final_info = inspect_path(final)
                    except TrainerPathError as exc:
                        raise MaterializationError("snapshot_conflict", "The existing snapshot path is unsafe.") from exc
                    if final_info is not None:
                        try:
                            existing = verify_snapshot_directory(final, manifest.snapshot_id)
                            if existing.manifest != manifest or existing.spec != request.spec:
                                raise MaterializationError("snapshot_conflict", "The existing realization differs.")
                        except MaterializationError as exc:
                            raise MaterializationError("snapshot_conflict", "An existing snapshot conflicts or is corrupt.") from exc
                        return replace(existing, reused=True)
                    _publish_stage(stage, final, owner)
                    stage = None
        return _verify_produced(final, manifest.snapshot_id)
    finally:
        if stage is not None and not _cleanup_stage(stage, owner):
            raise MaterializationError("snapshot_write_failed", "Owned staging could not be removed safely.")
