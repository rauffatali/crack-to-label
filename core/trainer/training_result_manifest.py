"""Advisory index of the exact inventory committed by a successful run.

The stored rows have no independent authority. Their canonical digest must
match the durable output commitment, and every metadata file actually read
is hashed through the pinned workspace. This index is never used for
checkpoint custody, export, execution, or destructive operations.
"""
from contextlib import contextmanager
import hashlib
import logging
import os

from core.storage import StorageError, ownership, paths
from . import training_run as domain, training_runtime as native, training_workspace as workspace
from .training_history_archive import assert_retained
from .training_workspace_reclamation import MARKERS, _validate_rows, proof_metadata, preserves_weights, _redundant
from .training_verified_output import VerifiedRunOutput, verify_workspace_owner, verify_parent_evidence

NAME = "result-manifests-v1"
LIMIT = workspace.LOCAL_METADATA_BYTES
MAX_ENTRIES = 256
_LOG = logging.getLogger(__name__)


@contextmanager
def _directory(project, *, create=False):
    project.trainer_root
    with native._pin(project.root) as parent:
        if workspace._read(parent, "project.json", 8192) != project.to_json().encode("utf-8"):
            domain._fail("ownership_unverified")
        if not create and paths.inspect_path(project.root / NAME) is None:
            yield None
            return
        with parent.child(NAME, create=create, existing=True) as directory:
            if directory.identity["device"] != parent.identity["device"]:
                domain._fail("unsafe_path")
            with ownership.initialization_lock(project.root / NAME, create=create, passive=not create):
                directory.check()
                yield directory
                directory.check()


def _rows(run, encoded):
    from .storage_resources import StorageResourceError
    domain._uuid(run["run_id"])
    if run["state"] != "SUCCEEDED" or run["execution_kind"] != domain.PROVIDER_KIND:
        domain._fail("run_not_found")
    rows = domain._decode(encoded, limit=LIMIT, depth=6)
    if domain._canonical(rows) != encoded or hashlib.sha256(encoded).hexdigest() != run["result"]["output_sha256"]:
        domain._fail("provider_output_invalid")
    try:
        values = _validate_rows(rows, limits=(workspace.LOCAL_WORKSPACE_BYTES,
                                               workspace.LOCAL_MAX_FILES, workspace.LOCAL_MAX_OBJECTS))
    except StorageResourceError as error:
        domain._fail("provider_output_invalid")
    if "owner.json" not in values:
        domain._fail("provider_output_invalid")
    return tuple(values.values())


def _load(project, run):
    try:
        with _directory(project) as directory:
            if directory is None:
                return None
            name = run["run_id"] + ".json"
            if paths.inspect_path(directory.path / name) is None:
                return None
            return _rows(run, workspace._read(directory, name, LIMIT))
    except (StorageError, domain.TrainingRunError, OSError, ValueError, KeyError, TypeError):
        return None


def remember(project, run, rows):
    """Best-effort bounded cache publication; never changes the committed run."""
    from .model_lake import _file_operation, _publish_windows, _remove_pending
    if rows is None:
        return
    try:
        encoded = domain._canonical([list(row) for row in rows])
        _rows(run, encoded)
        with _directory(project, create=True) as directory:
            name = run["run_id"] + ".json"
            pending = "." + run["run_id"] + ".pending"
            names = workspace._names(directory)
            if name in names:
                try:
                    if workspace._read(directory, name, LIMIT) == encoded:
                        return
                except (domain.TrainingRunError, OSError):
                    return
            elif len(names) >= MAX_ENTRIES + 1:
                return
            _remove_pending(directory, pending)
            workspace._write(directory, pending, encoded)
            if workspace._read(directory, pending, LIMIT) != encoded:
                domain._fail("provider_output_invalid")
            if os.name == "nt":
                with directory.file(pending, os.O_RDONLY) as fd:
                    info = os.fstat(fd)
                _publish_windows(directory, pending, name, info, replace=True)
            else:
                _file_operation(directory, os.replace, pending, name)
    except (StorageError, domain.TrainingRunError, OSError, ValueError, KeyError, TypeError):
        _LOG.debug("Trainer result inventory index could not be published")


@contextmanager
def open_recorded_output(store, run):
    """Verify the committed index and only the evidence needed by a summary.

    A missing or invalid index is a cache miss. Reclaimed workspaces require
    their existing proof and are not represented by an unreclaimed index.
    """
    assert_retained(store, run_id=run["run_id"])
    with _open_recorded_output(store, run) as output:
        yield output


@contextmanager
def _open_recorded_output(store, run):
    rows = _load(store._project, run)
    # The cleanup marker commits the original inventory just as the index
    # does. Keep cheap display reads after input-only cleanup, but never use
    # this projection for checkpoint custody or further destructive work.
    try:
        if rows is None and not any(paths.inspect_path(store._root / "work" / run["run_id"] / name)
                                    is not None for name in MARKERS):
            yield None
            return
    except (OSError, StorageError):
        yield None
        return
    with native._pin(store._root) as root, root.child("work") as work, work.child(run["run_id"]) as directory:
        verify_workspace_owner(directory, run)
        cleanup_state = None
        if workspace._names(directory) & MARKERS:
            from .storage_resources import StorageResourceError
            try:
                metadata = proof_metadata(directory, run)
                if metadata is None or not preserves_weights(metadata[1]):
                    yield None
                    return
            except StorageResourceError:
                domain._fail("provider_output_invalid")
            if rows is not None and rows != metadata[2]:
                domain._fail("provider_output_invalid")
            cleanup_state = "cleared" if metadata[0] == "reclaimed" else "interrupted"
            rows = tuple(row for row in metadata[2] if not _redundant(
                row[0], preserve_weights=True, evaluation="evaluation" in run))
        if rows is None:
            yield None
            return
        output = VerifiedRunOutput(directory, rows, artifact_cleanup_state=cleanup_state)
        verify_parent_evidence(output, run)
        yield output


@contextmanager
def _recorded_batch(store, archive_state):
    """Share the verified initial archive snapshot for one display response.

    The caller obtained archive_state under the project archive authority.
    Check every requested identity against it, then freshly verify the
    archive before any accumulated display rows can leave the backend.
    This does not grant custody or authorize any mutation.
    """
    from . import training_history_archive as archive

    removed, _ = archive.deleted_ids(archive_state)
    touched = set()

    @contextmanager
    def reader(run):
        run_id = run["run_id"]
        if run_id in removed:
            domain._fail("run_not_found")
        touched.add(run_id)
        with _open_recorded_output(store, run) as output:
            yield output

    yield reader
    if touched:
        current, _ = archive.deleted_ids(archive.snapshot(store._project, store=store))
        if current & touched:
            domain._fail("run_conflict")
