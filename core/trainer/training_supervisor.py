"""Explicit caller-thread supervision of the fixed inert contract probe."""

from contextlib import ExitStack
from dataclasses import dataclass, field
import sys
import threading
import time
import uuid

from core.trainer import training_executor as executor
from core.trainer import training_executor_protocol as protocol
from core.trainer import training_plan as plans
from core.trainer import training_plan_builder as builder
from core.trainer import training_process as process
from core.trainer import training_run as d
from core.trainer import training_runtime as runtime
from core.trainer.training_run_store import TrainingRunStore


CLOSE_SECONDS = 30.0
_RETAINED_OWNERS = {}
_RETAINED_LOCK = threading.Lock()


@dataclass(frozen=True, slots=True)
class ProbeAvailability:
    probe_available: bool = False
    code: str | None = "executor_unavailable"
    execution_enabled: bool = field(default=False, init=False)
    can_start_training: bool = field(default=False, init=False)


@dataclass(frozen=True, slots=True)
class Reconciliation:
    run: d.TrainingRun
    status: str
    code: str | None = None
    requires_intervention: bool = False


class _Cancelled(Exception):
    pass


class _Owner:
    def __init__(self, supervisor):
        self.supervisor = supervisor
        self.thread = threading.current_thread()
        self.stack = ExitStack()
        self.done = threading.Event()
        self.shutdown = threading.Event()
        self.running = True
        self.lease = self.capability = self.child = None
        self.nonce, self.controller = uuid.uuid4().hex, uuid.uuid4().hex
        self.run_id = None
        self.uncertain = False

    def check_thread(self):
        if threading.current_thread() is not self.thread:
            d._fail("cancellation_requires_intervention")

    def stop(self):
        self.check_thread()
        cap = self.capability
        child = self.child or (cap.child if cap is not None else None)
        native = child._native if child is not None else cap.native if cap is not None else None
        if (cap is not None and cap._used and not cap._pending and native is None
                and not executor._creation_absent(cap)):
            self.uncertain = True
        if self.uncertain:
            d._fail("cancellation_requires_intervention")
        if child is not None:
            child.close()
            if not child._closed:
                d._fail("cancellation_requires_intervention")
        elif native is not None:
            native.close()
        if native is not None and not native.closed:
            d._fail("cancellation_requires_intervention")
        return native.exit_code if native is not None else None


def _effect(event, kind, payload):
    if event["kind"] != kind:
        return False
    if kind == "process_exit_observed":
        return event["payload"]["process_exit"]["exit_code"] == payload["process_exit"]["exit_code"]
    return event["payload"] == payload


def _mutate(store, before, method, kind, payload, **keywords):
    """Resolve only this attempted fact; never adopt a competing revision."""
    def write():
        return getattr(store, method)(before.run_id, expected_revision=before.revision, **keywords)

    try:
        return write(), before.revision + 1
    except d.TrainingRunError as original:
        if original.code not in ("run_store_unavailable", "run_store_busy"):
            raise
        error = original
    for _ in range(3):
        try:
            current = store.get(before.run_id)
            events = store.events(before.run_id, after_sequence=before.revision, limit=1)
            if events:
                event = events[0].to_dict()
                if event["sequence"] == before.revision + 1 and _effect(event, kind, payload):
                    # A later history snapshot cannot certify an earlier projection.
                    if current.revision < event["sequence"]:
                        continue
                    return current, event["sequence"]
                d._fail("run_conflict")
            if current != before:
                d._fail("run_conflict")
            return write(), before.revision + 1
        except d.TrainingRunError as observed:
            if observed.code not in ("run_store_unavailable", "run_store_busy"):
                raise
            error = observed
    error._supervisor_readback_exhausted = True
    raise error


class TrainingRunSupervisor:
    def __init__(self, store):
        if type(store) is not TrainingRunStore:
            d._fail()
        if not store._writable:
            d._fail("run_store_read_only")
        self._store = store
        self._guard = threading.Lock()
        self._owner = None
        self._closed = False

    def availability(self):
        try:
            executor._worker_command()
            if sys.platform == "linux":
                from core.trainer import training_launch_linux
                training_launch_linux._spawn_api()
                supported = process.availability().native_identity_available
            elif sys.platform == "win32":
                from core.trainer import training_launch_windows
                training_launch_windows._api()
                supported = process.availability().native_identity_available
            else:
                supported = False
            return ProbeAvailability(True, None) if supported else ProbeAvailability()
        except (OSError, ValueError, d.TrainingRunError):
            return ProbeAvailability()

    def _read(self, run_id, expected_revision):
        d._uuid(run_id)
        d._integer(expected_revision, 1, 65535)
        run = self._store.get(run_id)
        if run.revision != expected_revision:
            d._fail("run_conflict")
        return run

    def _plan(self, run):
        try:
            plan = plans.training_plan_from_dict(run.to_dict()["plan"])
            fresh = builder.revalidate_training_plan(plan, root=self._store._root.parent.parent)
            if fresh.to_dict() != run.to_dict()["plan"]:
                d._fail("plan_revalidation_failed")
        except plans.TrainingPlanError:
            d._fail("plan_revalidation_failed")

    def _current(self, owner, *, check_cancel=True):
        owner.check_thread()
        current = self._store.get(owner.run_id)
        launch = current.to_dict()["launch"]
        if launch is None or (launch["nonce"], launch["controller_id"]) != (owner.nonce, owner.controller):
            d._fail("run_conflict")
        if owner.shutdown.is_set() and current.state not in d.TERMINAL | {"CANCEL_REQUESTED"}:
            current, _ = _mutate(self._store, current, "request_cancel", "cancel_requested", {})
        if check_cancel and current.state == "CANCEL_REQUESTED":
            raise _Cancelled()
        return current

    @staticmethod
    def _credentials(owner, run):
        result = {"nonce": owner.nonce, "controller_id": owner.controller}
        worker = run.to_dict()["launch"]["worker_identity"]
        if worker is not None:
            result["worker_identity"] = worker
        return result

    def _exit(self, owner, run, exit_code):
        launch = run.to_dict()["launch"]
        if exit_code is None or launch["worker_identity"] is None:
            return run
        return _mutate(self._store, run, "_observe_exit", "process_exit_observed",
                       {"process_exit": {"exit_code": exit_code}}, exit_code=exit_code,
                       **self._credentials(owner, run))[0]

    def _drive(self, owner, run):
        owner.run_id = run.run_id
        self._plan(run)
        if not self.availability().probe_available:
            d._fail("executor_unavailable")
        prepared = owner.stack.enter_context(runtime._prepare_lease(self._store))
        owner.lease = owner.stack.enter_context(prepared.acquire())
        run = self._read(run.run_id, run.revision)
        self._plan(run)
        if owner.shutdown.is_set():
            d._fail("run_not_startable")
        claim = {"nonce": owner.nonce, "controller_id": owner.controller}
        run, _ = _mutate(self._store, run, "_claim_launch", "launch_claimed", claim, **claim)
        run = self._current(owner)
        binding = runtime._provision(self._store, run.run_id, nonce=owner.nonce, lease=owner.lease)
        run = self._current(owner)
        identity = binding.to_dict()["directory_identity"]
        run, _ = _mutate(self._store, run, "_register_runtime", "runtime_registered",
                         {"runtime_identity": identity}, runtime_identity=identity, **claim)
        run = self._current(owner)
        owner.capability = owner.stack.enter_context(runtime._hold_runtime(
            self._store, run.run_id, nonce=owner.nonce, lease=owner.lease))
        bootstrap = protocol.Bootstrap.create(store_id=run.to_dict()["store_id"],
            scope_id=run.to_dict()["scope_id"], run_id=run.run_id,
            launch_nonce=owner.nonce, controller_id=owner.controller)
        self._current(owner)
        owner.child = executor._spawn_verified(runtime=owner.capability, bootstrap=bootstrap,
                                               deadline=time.monotonic() + executor.READY_SECONDS)
        run = self._current(owner)
        worker = owner.child.identity.copy()
        run, _ = _mutate(self._store, run, "_worker_ready", "worker_ready",
                         {"worker_identity": worker}, worker_identity=worker, **claim)
        run = self._current(owner)
        run, admission = _mutate(self._store, run, "_admit_worker", "worker_admitted", {},
                                  worker_identity=worker, **claim)
        self._current(owner)
        owner.child._admit(admission_revision=admission,
                           deadline=time.monotonic() + executor.RESULT_SECONDS)
        self._current(owner)
        owner.child._result(deadline=time.monotonic() + executor.RESULT_SECONDS)
        exit_code = owner.stop()
        if exit_code != 0:
            d._fail("worker_exit_nonzero")
        run = self._current(owner)
        progress = d.TrainingRunProgress(completed=1)
        run, _ = _mutate(self._store, run, "_progress", "progress_updated",
                         {"progress": progress.to_dict()}, progress=progress,
                         **self._credentials(owner, run))
        run = self._current(owner)
        result = {"kind": "contract_probe", "passed": True, "worker_protocol_version": 1}
        run, _ = _mutate(self._store, run, "_terminal", "execution_terminal",
                         {"state": "SUCCEEDED", "result": result, "error": None},
                         state="SUCCEEDED", result=result, **self._credentials(owner, run))
        return self._exit(owner, run, exit_code)

    def _abort(self, owner, error):
        stopped, exit_code = True, None
        try:
            exit_code = owner.stop()
        except BaseException:
            stopped = False
        if getattr(error, "_supervisor_readback_exhausted", False):
            if not stopped:
                d._fail("cancellation_requires_intervention")
            raise error
        current = self._store.get(owner.run_id)
        launch = current.to_dict()["launch"]
        if launch is None or (launch["nonce"], launch["controller_id"]) != (owner.nonce, owner.controller):
            raise error
        if owner.shutdown.is_set() and current.state not in d.TERMINAL | {"CANCEL_REQUESTED"}:
            current, _ = _mutate(self._store, current, "request_cancel", "cancel_requested", {})
        if current.state not in d.TERMINAL:
            if not stopped:
                state, code = "INTERRUPTED", "cancellation_requires_intervention"
            elif current.state == "CANCEL_REQUESTED":
                state, code = "CANCELLED", None
            elif isinstance(error, d.TrainingRunError):
                code = error.code
                if code not in d.FAILURE_CODES | d.INTERRUPTION_CODES:
                    raise error
                state = "FAILED" if code in d.FAILURE_CODES else "INTERRUPTED"
            else:
                state = "FAILED"
                code = ("worker_start_timeout" if isinstance(error, TimeoutError)
                        else "worker_terminal_missing" if isinstance(error, EOFError)
                        else "worker_start_failed")
            payload = {"state": state, "result": None, "error": {"code": code} if code else None}
            try:
                current, _ = _mutate(self._store, current, "_terminal", "execution_terminal",
                                     payload, **payload, **self._credentials(owner, current))
            except d.TrainingRunError as conflict:
                # A concurrent cancel can win the terminal CAS; decide from its durable state.
                if conflict.code != "run_conflict":
                    raise
                current = self._current(owner, check_cancel=False)
                if not stopped or current.state != "CANCEL_REQUESTED":
                    raise
                current, _ = _mutate(self._store, current, "_terminal", "execution_terminal",
                    {"state": "CANCELLED", "result": None, "error": None}, state="CANCELLED",
                    **self._credentials(owner, current))
        if not stopped:
            d._fail("cancellation_requires_intervention")
        return self._exit(owner, current, exit_code)

    def _release(self, owner):
        owner.stop()
        owner.stack.close()
        with _RETAINED_LOCK:
            _RETAINED_OWNERS.pop(id(owner), None)
        with self._guard:
            self._owner = None

    def start(self, run_id, *, expected_revision):
        with self._guard:
            if self._closed:
                d._fail("executor_unavailable")
            if self._owner is not None:
                d._fail("run_store_busy")
            owner = _Owner(self)
            self._owner = owner
        with _RETAINED_LOCK:
            _RETAINED_OWNERS[id(owner)] = owner
        try:
            run = self._read(run_id, expected_revision)
            if run.state != "CREATED":
                d._fail("run_not_startable")
            try:
                return self._drive(owner, run)
            except BaseException as error:
                result = self._abort(owner, error)
                if not isinstance(error, Exception):
                    raise
                return result
        finally:
            try:
                self._release(owner)
            except BaseException as error:
                raise d.TrainingRunError("cancellation_requires_intervention") from error
            finally:
                owner.running = False
                owner.done.set()

    def cancel(self, run_id, *, expected_revision):
        # Public stale CAS remains an error, even if cancellation is already durable.
        before = self._read(run_id, expected_revision)
        return _mutate(self._store, before, "request_cancel", "cancel_requested", {})[0]

    def reconcile(self, run_id, *, expected_revision):
        run = self._read(run_id, expected_revision)
        if run.state == "CREATED":
            return Reconciliation(run, "not_started")
        if run.state in d.TERMINAL:
            return Reconciliation(run, "terminal")
        try:
            with runtime._prepare_lease(self._store, create=False) as prepared:
                with prepared.acquire(timeout=0):
                    run = self._read(run_id, expected_revision)
                    launch = run.to_dict()["launch"]
                    runtime._verify_runtime(self._store, run_id, nonce=launch["nonce"])
                    worker = launch["worker_identity"]
                    if worker is None:
                        return Reconciliation(run, "unverified", "ownership_unverified", True)
                    with process.verify_live_identity(process.ClaimedIdentity.from_dict(worker)) as observed:
                        if observed.still_alive():
                            return Reconciliation(run, "alive_unowned", "ownership_unverified", True)
                        return Reconciliation(run, "cessation_observed", "cancellation_requires_intervention", True)
        except d.TrainingRunError as error:
            if error.code == "run_store_busy":
                return Reconciliation(run, "busy", error.code)
            if error.code in ("runtime_missing", "runtime_conflict", "ownership_unverified"):
                status = "unverified" if error.code == "ownership_unverified" else "requires_intervention"
                return Reconciliation(run, status, error.code, True)
            raise

    def close(self):
        with self._guard:
            self._closed = True
            owner = self._owner
            if owner is None:
                return
            owner.shutdown.set()
        if threading.current_thread() is owner.thread:
            if owner.running:
                d._fail("cancellation_requires_intervention")
            self._release(owner)
            return
        if not owner.done.wait(CLOSE_SECONDS):
            d._fail("cancellation_requires_intervention")
        with self._guard:
            if self._owner is not None:
                d._fail("cancellation_requires_intervention")
