"""Bounded multiprocessing for advisory Trainer browsing, never training writes."""
from collections import deque
from concurrent.futures import ProcessPoolExecutor, TimeoutError
from concurrent.futures.process import BrokenProcessPool
import logging
import multiprocessing
import os
import time
from types import SimpleNamespace
import uuid

from . import output_inventory as inv
from .candidate_index import CandidateIndex, CandidateResult, ScanCancelled, scan_batch, validate_scan_session
from .candidate_read_context import CandidateReadContext, verify_batch_witnesses
from .output_identity import RawOutputValidationError
from .readiness import LifecycleError

logger = logging.getLogger(__name__)
_MIB = 1024 * 1024
_worker_cancel = None
_worker_context = None
_worker_key = None
_worker_progress = None


def adaptive_batch_size(prefix_count, elapsed, maximum):
    """Target about two seconds of member work rather than a fixed heavy batch."""
    if prefix_count <= 0:
        return min(maximum, 16)
    return min(maximum, max(2, int(2.0 * prefix_count / max(.001, elapsed))))


class WorkerStalled(RuntimeError):
    pass


def worker_count(total, *, shared_bytes=0):
    """Leave resources for the Annotator and training; use physical cores."""
    try:
        import psutil
    except ImportError:
        return 1
    try:
        physical = psutil.cpu_count(logical=False) or max(1, (os.cpu_count() or 2) // 2)
        available = psutil.virtual_memory().available
        if hasattr(psutil.Process(), "cpu_affinity"):
            physical = min(physical, len(psutil.Process().cpu_affinity()))
        budget = max(0, available - max(2048 * _MIB, available // 4))
        per_worker = max(768 * _MIB, 256 * _MIB + 8 * shared_bytes)
        return max(1, min(6 if total >= 2000 else 4, max(1, physical - 2),
                          budget // per_worker))
    except (psutil.Error, OSError, ValueError, RuntimeError):
        return 1


def _initialize_worker(cancel_event, progress):
    global _worker_cancel, _worker_progress
    _worker_cancel, _worker_progress = cancel_event, progress
    _worker_progress[0] = time.monotonic()
    # Native geometry/image processing must not multiply its own thread pools
    # by the number of Python processes.
    try:
        import cv2
        cv2.setNumThreads(1)
    except ImportError:
        pass


def _clear_worker():
    global _worker_context, _worker_key
    _worker_context = None
    _worker_key = None


def _worker_batch(key, root, labels, members, previous):
    global _worker_context, _worker_key

    def check_cancel():
        _worker_progress[0] = time.monotonic()
        if _worker_cancel.is_set():
            raise ScanCancelled()

    def report(_row, _cached, _pending):
        _worker_progress[1] += 1
        check_cancel()

    try:
        check_cancel()
        if _worker_key != key:
            _worker_context = CandidateReadContext(root, defer_directory_verification=True)
            _worker_key = key
        else:
            _worker_context.next_batch()
        snapshot = SimpleNamespace(dataset_root=_worker_context.dataset_root, labels=labels)
        result = scan_batch(snapshot, members, previous, _worker_context, check_cancel=check_cancel, progress=report)
        return "ok", result
    except ScanCancelled:
        return "cancelled", None
    except (inv.InventoryError, RawOutputValidationError, LifecycleError) as exc:
        # Custom exception constructors are not all pickle-compatible.
        return "error", exc.code
    except Exception:
        logger.exception("Trainer candidate worker failed")
        return "error", "scan_failed"


def _merge_witnesses(directories, files, result):
    for path, witness in result.directories.items():
        if path in directories and directories[path] != witness:
            raise inv.InventoryError("input_changed", "Dataset directories changed during scanning.")
        directories[path] = witness
    for path, witness in result.files.items():
        old = files.get(path)
        if old is not None:
            if old[0] != witness[0] or (old[1] is not None and witness[1] is not None and old[1] != witness[1]):
                raise inv.InventoryError("input_changed", "Dataset inputs changed during scanning.")
            if witness[1] is None:
                continue
        files[path] = witness


class ParallelCandidateIndex(CandidateIndex):
    """One coordinator; small, ordered batches; reusable, isolated workers.

    A single-process executor per slot keeps shared COCO/review/approval
    indexes local to that slot across its batches. After each scan every slot
    explicitly discards its dataset context; the coordinator alone retains
    the advisory per-image identity index. No worker receives a session,
    application store, training token, or mutable approval authority.
    """
    def __init__(self, *, max_workers=None, parallel_threshold=128, batch_size=96, first_batch=25, worker_idle_seconds=90, prefix_seconds=1.0):
        super().__init__()
        self._max_workers = max_workers
        self._parallel_threshold = parallel_threshold
        self._batch_size = max(1, batch_size)
        self._first_batch = max(0, first_batch)
        self._prefix_seconds = max(.001, float(prefix_seconds))
        self._slots = []
        self._slot_progress = {}
        self._worker_idle_seconds = max(.1, float(worker_idle_seconds))
        self._process_cancel = None
        self.active_workers = 1

    def _abort_pool(self):
        """Stop only this index's read-only worker processes before joining.

        Python 3.12 has no public terminate_workers method. Limit the
        compatibility shim to processes owned by our private executors.
        """
        if self._process_cancel is not None:
            self._process_cancel.set()
        for slot in self._slots:
            processes = tuple((getattr(slot, "_processes", None) or {}).values())
            for process in processes:
                try:
                    if process.is_alive():
                        process.terminate()
                except (OSError, ValueError):
                    pass
        self.close()

    def close(self):
        if self._process_cancel is not None:
            self._process_cancel.set()
        slots, self._slots = self._slots, []
        self._slot_progress = {}
        for slot in slots:
            slot.shutdown(wait=True, cancel_futures=True)
        self._process_cancel = None

    def _ensure_pool(self, count):
        if len(self._slots) == count:
            self._process_cancel.clear()
            return
        self.close()
        ctx = multiprocessing.get_context("spawn")
        self._process_cancel = ctx.Event()
        try:
            for _ in range(count):
                # Single writer per slot. The two lock-free fields are only
                # advisory diagnostics; a killed worker cannot hold a lock.
                progress = ctx.RawArray("d", 2)
                slot = ProcessPoolExecutor(max_workers=1, mp_context=ctx,
                                           initializer=_initialize_worker,
                                           initargs=(self._process_cancel, progress))
                self._slots.append(slot)
                self._slot_progress[slot] = progress
        except BaseException:
            self._abort_pool()
            raise

    def _parallel_batches(self, snapshot, ordered, previous, count, size, check_cancel, on_pending):
        self._ensure_pool(count)
        key = uuid.uuid4().hex
        # The first wave is short to minimize ordered-publication latency;
        # subsequent waves use the measured per-member batch size.
        offset = 0
        pending = deque()
        failed_pool = False

        def submit(slot, first=False):
            nonlocal offset
            length = min(size, 8) if first else size
            members = ordered[offset:offset + length]
            offset += len(members)
            if members:
                prior = {path: previous[path] for _, path in members if path in previous}
                stats = self._slot_progress[slot]
                stats[1] = 0
                stats[0] = time.monotonic()
                future = slot.submit(_worker_batch, key, str(snapshot.dataset_root),
                                     snapshot.labels, members, prior)
                pending.append((slot, future, len(members)))

        def report_pending():
            checked = 0
            now = time.monotonic()
            for slot, future, length in pending:
                stats = self._slot_progress[slot]
                checked += min(length, max(0, int(stats[1])))
                if not future.done() and now - stats[0] > self._worker_idle_seconds:
                    raise WorkerStalled("candidate worker stopped reporting progress")
            on_pending(checked)

        try:
            for slot in self._slots:
                submit(slot, first=True)
            while pending:
                check_cancel()
                report_pending()
                slot, future, _ = pending[0]
                try:
                    state, payload = future.result(timeout=.1)
                except TimeoutError:
                    continue
                pending.popleft()
                if state == "cancelled":
                    raise ScanCancelled()
                if state != "ok":
                    raise inv.InventoryError(payload, "Dataset candidate worker could not finish.")
                # Keep at most one submitted batch per slot. Publish in
                # global path order even when later slots finish sooner.
                yield payload
                check_cancel()
                submit(slot)
        except (BrokenProcessPool, WorkerStalled):
            failed_pool = True
            raise
        finally:
            self._process_cancel.set()
            for _, future, _ in pending:
                future.cancel()
            # Bounded cooperative drain: cancellation and error handling
            # must not wait forever on a native decoder or dead worker.
            deadline = time.monotonic() + 3
            if not failed_pool:
                for _, future, _ in pending:
                    try:
                        future.result(timeout=max(0, deadline - time.monotonic()))
                    except TimeoutError:
                        failed_pool = True
                        break
                    except Exception:
                        pass
            if failed_pool:
                self._abort_pool()
            else:
                try:
                    resets = [slot.submit(_clear_worker) for slot in self._slots]
                    deadline = time.monotonic() + 3
                    for future in resets:
                        future.result(timeout=max(0, deadline - time.monotonic()))
                except (BrokenProcessPool, RuntimeError, TimeoutError):
                    self._abort_pool()

    def scan(self, session, *, expected_binding=None, progress=None, cancel=None, force=False, status=None):
        self.active_workers = 1
        snapshot, previous, ordered = self._begin(session, expected_binding, force)
        total = len(ordered)
        requested = self._max_workers if self._max_workers is not None else worker_count(total)
        if status is not None:
            status("serial", 1, 0)
        if total < self._parallel_threshold or requested < 2 or total <= self._first_batch:
            self.close()
            return super().scan(session, expected_binding=expected_binding, progress=progress,
                                cancel=cancel, force=force)

        rows, entries, directories, files = [], {}, {}, {}
        processed = reused = 0
        partial_entries = {}

        def check_cancel():
            if cancel is not None and cancel.is_set():
                raise ScanCancelled()

        def report(row, cached, _pending=None):
            nonlocal processed, reused, partial_entries
            if _pending is not None:
                partial_entries = _pending
            check_cancel()
            processed += 1
            reused += int(cached)
            if row is not None:
                rows.append(row)
            if processed % 128 == 0:
                validate_scan_session(session, snapshot)
            if progress is not None:
                progress(processed, total, row, reused)

        def merge(result, *, report_rows=True):
            _merge_witnesses(directories, files, result)
            entries.update(result.entries)
            if report_rows:
                for row, cached in result.rows:
                    report(row, cached)

        try:
            # Show first-page candidates without paying Windows spawn startup.
            prefix = ordered[:self._first_batch]
            context = CandidateReadContext(snapshot.dataset_root, defer_directory_verification=True)
            prefix_start = time.monotonic()
            if prefix:
                merge(scan_batch(snapshot, prefix, previous, context, check_cancel=check_cancel,
                                 progress=report,
                                 stop_after=lambda: time.monotonic() - prefix_start >= self._prefix_seconds),
                      report_rows=False)
            prefix_elapsed = time.monotonic() - prefix_start

            remaining = ordered[processed:]
            shared_bytes = sum(signature[3] for path, (signature, _digest) in files.items()
                               if CandidateReadContext._shared(path))
            count = requested if self._max_workers is not None else worker_count(total, shared_bytes=shared_bytes)
            count = min(max(1, count), 6, len(remaining))
            # A source-only dataset should not pay process startup for work that
            # can be skipped via the directory index.
            has_output = False
            for _, path in remaining:
                check_cancel()
                if context.has_possible_output(path):
                    has_output = True
                    break
            if count > 1 and has_output:
                self.active_workers = count
                size = adaptive_batch_size(processed, prefix_elapsed, self._batch_size)
                # Do not spawn idle slots for a dataset only just above the
                # parallel threshold. Preserve bounded batches on larger sets.
                size = min(size, max(1, (len(remaining) + count - 1) // count))
                count = min(count, (len(remaining) + min(size, 8) - 1) // min(size, 8))
                self.active_workers = count
                try:
                    # Explicitly close the generator if cancellation occurs in
                    # the result merger, so workers drain before another scan.
                    from contextlib import closing
                    if status is not None:
                        status("parallel", count, processed)
                    def pending_status(checked):
                        if status is not None:
                            status("parallel", count, processed + checked)
                    with closing(self._parallel_batches(snapshot, remaining, previous,
                                                       count, size, check_cancel, pending_status)) as batches:
                        for result in batches:
                            validate_scan_session(session, snapshot)
                            merge(result)
                except (BrokenProcessPool, OSError, RuntimeError) as exc:
                    logger.warning("Candidate process pool unavailable; using serial fallback (%s)", type(exc).__name__)
                    self.close()
                    self.active_workers = 1
                    if status is not None:
                        status("serial_fallback", 1, processed)
                    # All merged rows are a deterministic prefix; never replay
                    # already published members.
                    context = CandidateReadContext(snapshot.dataset_root, defer_directory_verification=True)
            else:
                self.close()
                self.active_workers = 1
                if status is not None:
                    status("serial", 1, processed)
            if processed < total:
                if context._file_bytes:
                    context.next_batch()
                result = scan_batch(snapshot, ordered[processed:], previous, context,
                                    check_cancel=check_cancel, progress=report)
                merge(result, report_rows=False)

            check_cancel()
            if status is not None:
                status("finalizing", self.active_workers, processed)
            verify_batch_witnesses(snapshot.dataset_root, directories, files, check_cancel)
            inv.validate_session_binding(session, snapshot)
            check_cancel()
        except ScanCancelled:
            self._entries = {**previous, **entries, **partial_entries}
            self._binding = snapshot.binding
            raise
        self._entries = entries
        self._binding = snapshot.binding
        return CandidateResult(snapshot.binding, tuple(rows), reused, total, self.active_workers)
