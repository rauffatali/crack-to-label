"""Single-flight, cancellable advisory candidate scans for one active project."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass, field
import logging
import threading
import uuid

from core.trainer.candidate_index import ScanCancelled, validate_scan_session
from core.trainer.candidate_parallel import ParallelCandidateIndex
from core.trainer.output_inventory import (capture_session_binding, DatasetChangedError, InventoryError)
from core.trainer.output_identity import RawOutputValidationError
from core.trainer.readiness import LifecycleError

logger = logging.getLogger(__name__)
BATCH_SIZE = 200


@dataclass
class _Scan:
    scope: str
    binding: str
    total: int
    snapshot: object
    workers: int = 1
    id: str = field(default_factory=lambda: uuid.uuid4().hex)
    cancel: threading.Event = field(default_factory=threading.Event)
    items: list = field(default_factory=list)
    processed: int = 0
    checked: int = 0
    phase: str = "serial"
    reused: int = 0
    state: str = "running"
    error: str | None = None
    future: object = None


class CandidateScans:
    def __init__(self):
        self._lock = threading.RLock()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="trainer-inventory")
        self._index = ParallelCandidateIndex()
        self._current = None
        self._closed = False

    @staticmethod
    def _binding(session):
        binding = capture_session_binding(session)
        if binding is None:
            raise InventoryError("no_dataset", "No dataset loaded.")
        return binding

    def _stop(self, job):
        if job is not None and job.state == "running":
            job.cancel.set()
            job.state = "cancelled"
            if job.future is not None:
                job.future.cancel()

    def start(self, session, scope, *, force=False):
        binding = self._binding(session)
        with self._lock:
            if self._closed:
                raise InventoryError("scan_unavailable", "Dataset scanning is unavailable.")
            current = self._current
            if (current is not None and current.state == "running"
                    and current.binding == binding.binding and current.scope == scope):
                return {"scan_id": current.id, "dataset_binding": current.binding}
            self._stop(current)
            job = _Scan(scope, binding.binding, len(binding.normalized_paths), binding)
            self._current = job
            job.future = self._executor.submit(self._run, job, session, force)
            return {"scan_id": job.id, "dataset_binding": job.binding}

    def _run(self, job, session, force):
        def progress(processed, total, row, reused):
            with self._lock:
                if job.cancel.is_set():
                    raise ScanCancelled()
                cached = reused > job.reused
                job.processed, job.total, job.reused = processed, total, reused
                job.workers = self._index.active_workers
                job.checked = max(job.checked, processed)
                if row is not None:
                    job.items.append({**row, "readiness_cached": cached})
        def status(phase, workers, checked):
            with self._lock:
                if job.cancel.is_set():
                    raise ScanCancelled()
                job.phase, job.workers = phase, workers
                job.checked = max(job.processed, min(job.total, checked))
        try:
            result = self._index.scan(session, expected_binding=job.binding,
                                      progress=progress, cancel=job.cancel, force=force, status=status)
            with self._lock:
                if not job.cancel.is_set():
                    job.state = "complete"
                    job.phase = "complete"
                    job.checked = job.total
                    job.reused = result.reused
                    job.workers = result.workers
        except ScanCancelled:
            with self._lock:
                job.state = "cancelled"
        except (InventoryError, RawOutputValidationError, LifecycleError) as exc:
            with self._lock:
                if not job.cancel.is_set():
                    job.state = "failed"
                    job.error = exc.code
        except Exception:
            logger.exception("Trainer candidate scan failed")
            with self._lock:
                if not job.cancel.is_set():
                    job.state = "failed"
                    job.error = "scan_failed"

    def _matching(self, session, scope, scan_id):
        job = self._current
        if job is None or job.id != scan_id or job.scope != scope:
            raise DatasetChangedError()
        try:
            validate_scan_session(session, job.snapshot)
        except DatasetChangedError:
            self._stop(job)
            raise
        return job

    def read(self, session, scope, scan_id, after):
        # Always acquire session before coordinator lock, as the API does.
        # Avoid normalizing and hashing every image path on each 300ms poll.
        lock = getattr(session, "_lock", None)
        with lock if lock is not None else nullcontext(), self._lock:
            job = self._matching(session, scope, scan_id)
            if type(after) is not int or after < 0 or after > len(job.items):
                raise InventoryError("invalid_scan_cursor", "Invalid dataset scan cursor.")
            end = min(len(job.items), after + BATCH_SIZE)
            return {"scan_id": job.id, "dataset_binding": job.binding,
                    "state": job.state, "processed": job.processed, "total": job.total,
                    "candidate_count": len(job.items), "reused": job.reused,
                    "workers": job.workers, "phase": job.phase, "checked": job.checked,
                    "items": list(job.items[after:end]), "next_after": end,
                    "error": job.error}

    def cancel(self, session, scope, scan_id):
        lock = getattr(session, "_lock", None)
        with lock if lock is not None else nullcontext(), self._lock:
            self._stop(self._matching(session, scope, scan_id))

    def close(self):
        with self._lock:
            self._closed = True
            self._stop(self._current)
        self._executor.shutdown(wait=True, cancel_futures=True)
        self._index.close()
