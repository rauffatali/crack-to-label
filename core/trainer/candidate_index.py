"""Session-local, advisory Trainer readiness index.

File signatures are an optimization hint, NOT a content proof. Only fresh
lifecycle and selected-snapshot validation may authorize training. The old
inventory and snapshot APIs remain fully content-verified.
"""
from contextlib import nullcontext
from dataclasses import dataclass
import os
from pathlib import Path

from . import output_inventory as inv
from .output_identity import RawOutputValidationError, _candidate_outputs
from .readiness import AppOutputLifecycle
from .candidate_read_context import CandidateReadContext


@dataclass(frozen=True)
class CandidateResult:
    dataset_binding: str
    items: tuple
    reused: int
    total: int
    workers: int = 1


class ScanCancelled(Exception):
    pass


def validate_scan_session(session, snapshot):
    """Cheap polling guard; full binding validation is still required at finish."""
    lock = getattr(session, "_lock", None)
    with lock if lock is not None else nullcontext():
        root = getattr(session, "dataset_path", None)
        if (root is None or Path(os.path.abspath(root)) != snapshot.dataset_root
                or getattr(session, "app_state", None) is not snapshot.app_state
                or tuple(str(value) for value in (getattr(session, "images", None) or ())) != snapshot.images
                or tuple(str(value or "").strip() for value in (getattr(session, "labels", None) or ())) != snapshot.labels):
            raise inv.DatasetChangedError()


class _IndexedLifecycle(AppOutputLifecycle):
    def __init__(self, snapshot, previous, pending):
        super().__init__(snapshot.dataset_root, snapshot.labels)
        self.previous = previous
        self.pending = pending
        self.reused = 0

    def _fingerprint(self, rel_path, context):
        # Resolve all canonical/legacy output candidates; the complete discovered
        # set is part of the key, so newly added formats cannot be ignored.
        root = self.dataset_root
        paths = {root / rel_path, root / "output" / "METADATA.json"}
        layout = []
        for output in context.output_roots(rel_path):
            directory = Path(output)
            discovered, files, empty = _candidate_outputs(root, directory, rel_path, context)
            paths.update(files)
            paths.add(directory / "METADATA.json")
            layout.append((str(directory), tuple(sorted(discovered.items())), bool(empty)))
        signatures = []
        for path in sorted(paths, key=str):
            cached = context._file_bytes.get(context._key(path))
            if cached is not None:
                signature = cached.signature
            else:
                try:
                    signature = context._safe_signature(path)
                except FileNotFoundError:
                    signature = None
            signatures.append((str(path), signature))
        return (tuple(layout), tuple(signatures))

    def current_identity(self, rel_path, *, read_context=None):
        # Use the cache only in this advisory subclass. Lifecycle write endpoints
        # and snapshot creation never instantiate it.
        key = None
        try:
            key = self._fingerprint(rel_path, read_context)
        except (OSError, RawOutputValidationError):
            pass
        old = self.previous.get(rel_path)
        if key is not None and old is not None and key == old[0]:
            self.reused += 1
            self.pending[rel_path] = old
            return old[1]
        raw = super().current_identity(rel_path, read_context=read_context)
        if key is not None:
            self.pending[rel_path] = (key, raw)
        return raw


@dataclass
class BatchResult:
    rows: list
    entries: dict
    directories: dict
    files: dict
    reused: int


def scan_batch(snapshot, ordered, previous, context, *, check_cancel, progress=None, stop_after=None):
    """Shared serial/worker algorithm, with original image IDs and order."""
    from core.io.data_loader import annotation_read_context

    pending = {}
    service = _IndexedLifecycle(snapshot, previous, pending)
    rows = []
    with annotation_read_context(context):
        for image_id, path in ordered:
            check_cancel()
            row = None
            before = service.reused
            if context.has_possible_output(path) and (inv._has_output_evidence(snapshot, path, context)
                    or context.approval_keys(path) or context.has_content_record(path)):
                try:
                    status = service.status(path, read_context=context)
                    row = inv._item(image_id, path, status)
                finally:
                    context.release_member_buffers(path)
            cached = service.reused > before
            rows.append((row, cached))
            if progress is not None:
                progress(row, cached, pending)
            if stop_after is not None and stop_after():
                break
    check_cancel()
    context.verify_cached_inputs(check_cancel=check_cancel)
    check_cancel()
    return BatchResult(rows, pending, context.directory_witnesses(),
                       context.file_witnesses(), service.reused)


class CandidateIndex:
    """Bounded to the current dataset binding, with no writes to the dataset."""
    def __init__(self):
        self._binding = None
        self._entries = {}

    def _begin(self, session, expected_binding, force):
        snapshot = inv.capture_session_binding(session)
        if snapshot is None:
            raise inv.InventoryError("no_dataset", "No dataset loaded.")
        if expected_binding is not None and snapshot.binding != expected_binding:
            raise inv.DatasetChangedError()
        if self._binding != snapshot.binding:
            self._entries = {}
            self._binding = None
        previous = self._entries if self._binding == snapshot.binding and not force else {}
        ordered = sorted(enumerate(snapshot.normalized_paths), key=lambda x: (x[1].casefold(), x[1]))
        return snapshot, previous, ordered

    def scan(self, session, *, expected_binding=None, progress=None, cancel=None, force=False):
        snapshot, previous, ordered = self._begin(session, expected_binding, force)
        context = CandidateReadContext(snapshot.dataset_root)
        pending = {}
        rows = []
        processed = reused = 0

        def check_cancel():
            if cancel is not None and cancel.is_set():
                raise ScanCancelled()

        def report(row, cached, entries):
            nonlocal processed, reused, pending
            pending = entries
            processed += 1
            reused += int(cached)
            if row is not None:
                rows.append(row)
            if processed % 128 == 0:
                validate_scan_session(session, snapshot)
            if progress is not None:
                progress(processed, len(ordered), row, reused)

        try:
            result = scan_batch(snapshot, ordered, previous, context,
                                check_cancel=check_cancel, progress=report)
            inv.validate_session_binding(session, snapshot)
            check_cancel()
        except ScanCancelled:
            # Partial results remain advisory and can accelerate a later scan.
            self._entries = {**previous, **pending}
            self._binding = snapshot.binding
            raise
        self._entries = result.entries
        self._binding = snapshot.binding
        return CandidateResult(snapshot.binding, tuple(rows), reused, len(ordered))
