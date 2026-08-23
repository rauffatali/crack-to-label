"""Runtime policy that keeps clean completed Trainer reads completely passive.

TaskAwareLocalRunService intentionally contains a repair path for historical
bookkeeping races where a parent run is COMPLETED but its current attempt was
left FAILED with exit code zero. That repair is valuable, but ordinary polling
of a clean COMPLETED/COMPLETED pair must not append diagnostics, fsync files, or
reverify artifacts.

The policy is installed once by the FastAPI entry point before any run service
is constructed. Contradictory completed attempts still fall through to the
existing durable repair implementation.
"""

from __future__ import annotations

from typing import Any, Callable

from .local_execution import COMPLETED, LocalExecutionError
from .task_local_execution import TaskAwareLocalRunService


_POLICY_MARKER = "_passive_completed_read_policy_v1"


def install_passive_completed_run_policy() -> None:
    """Install an idempotent fast path for clean completed run reads."""

    current: Callable[..., dict[str, Any]] = TaskAwareLocalRunService.reconcile
    if bool(getattr(current, _POLICY_MARKER, False)):
        return

    original = current

    def reconcile(self: TaskAwareLocalRunService, run_id: str) -> dict[str, Any]:
        with self._lock:
            run = self.registry.get_run(run_id)
            if run.get("status") != COMPLETED:
                return original(self, run_id)

            attempt_id = str(run.get("current_attempt_id") or "")
            if not attempt_id:
                return run
            try:
                attempt = self.registry.get_attempt(attempt_id)
            except LocalExecutionError:
                # Preserve the established repair/error behavior for malformed
                # durable state instead of hiding it behind the read fast path.
                return original(self, run_id)

            if attempt.get("status") == COMPLETED:
                return run

            # A genuine non-zero terminal failure is historical evidence and
            # must never be rewritten simply because the parent is completed.
            if attempt.get("exit_code") not in (None, 0):
                return run

        # Only the contradictory exit-zero/unknown attempt reaches the proven
        # artifact-verification repair path.
        return original(self, run_id)

    setattr(reconcile, _POLICY_MARKER, True)
    TaskAwareLocalRunService.reconcile = reconcile  # type: ignore[method-assign]
