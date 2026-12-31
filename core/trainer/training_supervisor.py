"""Explicit caller-thread supervision of the fixed inert contract probe."""

from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import dataclass, field
import logging
import os
import sys
import threading
import time
import uuid

from core.trainer import training_executor as executor
from core.trainer import training_executor_protocol as protocol
from core.trainer.training_capacity import PRODUCTION_TIMING, production_timing
from core.trainer import training_plan as plans
from core.trainer import training_plan_builder as builder
from core.trainer import training_process as process
from core.trainer import training_run as d
from core.trainer import training_runtime as runtime
from core.trainer.training_run_store import TrainingRunStore


CLOSE_SECONDS = 30.0
_RETAINED_OWNERS = {}
_RETAINED_LOCK = threading.Lock()
_LOG = logging.getLogger(__name__)


def _intervention_diagnostic(stage, error, original):
    _LOG.warning(
        "Training supervisor intervention stage=%s exception=%s errno=%s winerror=%s original=%s",
        stage, type(error).__name__, getattr(error, "errno", None), getattr(error, "winerror", None),
        original.code if isinstance(original, d.TrainingRunError) else type(original).__name__,
    )


@contextmanager
def _timed_phase(run_id, phase):
    start = time.monotonic()
    outcome = "ok"
    try:
        yield
    except BaseException as error:
        outcome = error.code if isinstance(error, d.TrainingRunError) else type(error).__name__
        raise
    finally:
        _LOG.log(logging.INFO if outcome == "ok" else logging.WARNING,
                 "Trainer phase run=%s phase=%s seconds=%.3f outcome=%s",
                 run_id, phase, time.monotonic() - start, outcome)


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
        self.namespace = None
        self.timing = PRODUCTION_TIMING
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

    def _current(self, owner, *, check_cancel=True, observed=None):
        owner.check_thread()
        current = self._store.get(owner.run_id) if observed is None else observed
        launch = current.to_dict()["launch"]
        if (current.run_id != owner.run_id or launch is None
                or (launch["nonce"], launch["controller_id"]) != (owner.nonce, owner.controller)):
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
        provider = run.to_dict()["execution_kind"] == d.PROVIDER_KIND
        writable = trusted = False
        if provider:
            from core.trainer import training_workspace as workspace
            if type(owner.request) is not workspace.ExecutionRequest:
                d._fail("provider_preflight_failed")
            execution = owner.request.to_dict()
            wire = run.to_dict()
            if (owner.request.sha256 != wire["executor_identity"]["request_sha256"]
                    or execution["plan"] != wire["plan"] or execution.get("evaluation") != wire.get("evaluation")):
                d._fail("provider_preflight_failed")
            if "submission_admission" in wire:
                from .training_submission_intent import admission_from_request

                admission = admission_from_request(owner.request, wire, wire["submission"]["publication_id"])
                if admission != wire["submission_admission"]:
                    d._fail("provider_preflight_failed")
            from .training_trusted_local import is_trusted_local, preflight as trusted_preflight
            trusted = is_trusted_local(execution)
            if sys.platform != "linux" and not (trusted and sys.platform == "win32"):
                d._fail("executor_unavailable")
            if trusted:
                trusted_preflight(owner.request)
            if "accelerator" in execution:
                from .training_gpu import driver_files, preflight, verify_device
                if not trusted:
                    preflight(execution)
                    verify_device()
                    driver_files()
                owner.gpu = execution["accelerator"]
            from .training_producer_staging import prepare
            writable = prepare(owner.request, run.to_dict()["executor_identity"]["request_sha256"])
            if "accelerator" in execution and not writable:
                d._fail("executor_unavailable")
        if not self.availability().probe_available:
            d._fail("executor_unavailable")
        if provider:
            if not trusted:
                from .training_linux_containment import probe, ContainmentUnavailable
                try:
                    probe()
                except ContainmentUnavailable:
                    d._fail("executor_unavailable")
            from models.ultralytics.train.execution_adapter import validate_execution_request
            validate_execution_request(owner.request, project=self._store._project)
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
        binding = {"store_id": run.to_dict()["store_id"], "scope_id": run.to_dict()["scope_id"],
                   "run_id": run.run_id, "launch_nonce": owner.nonce, "controller_id": owner.controller}
        if provider:
            validate_execution_request(owner.request, project=self._store._project)
            from .training_capacity import RESEARCH_RECIPES, local_research
            research = execution.get("recipe_profile") in RESEARCH_RECIPES
            owner.workspace = owner.stack.enter_context(workspace.provision(owner.capability,
                request_sha256=owner.request.sha256, inputs=owner.request.inputs, research=research,local=local_research(execution)))
            stage = {}
            if writable:
                owner.timing = production_timing(owner.request.to_dict())
                if trusted:
                    from .training_trusted_local import hold_stage
                    owner.namespace = owner.stack.enter_context(hold_stage(owner, owner.request))
                    stage["trusted_stage"] = owner.namespace.descriptor()
                else:
                    from .training_namespace_owner import hold_production_namespace
                    owner.namespace = owner.stack.enter_context(hold_production_namespace(
                        owner.request, run, owner.workspace, deadline=time.monotonic() + owner.timing.startup,
                        runtime_seconds=owner.timing.namespace))
            from .training_interruption import admitted as recovery_admitted, enabled as recovery_enabled
            if recovery_enabled(execution) and recovery_admitted(run.to_dict()):
                stage["recovery_enabled"] = True
            bootstrap = protocol.ProviderBootstrap.create(**binding, request={**stage,
                "binding": binding, "request_sha256": owner.request.sha256,
                "epochs": d.provider_total(run.to_dict()),
                "duration_seconds": owner.timing.training if writable else 60,
                "workspace": owner.workspace.descriptor(),
                "execution": owner.request.to_dict()})
        else:
            bootstrap = protocol.Bootstrap.create(**binding)
        self._current(owner)
        startup = owner.timing.startup if writable else executor.READY_SECONDS
        ready_phase = admission_phase = nullcontext()
        if writable and not trusted:
            from .training_namespace_owner import _Stage, _startup_phase
            ready_phase = _startup_phase(_Stage.WORKER_READY)
            admission_phase = _startup_phase(_Stage.WORKER_ADMISSION)
        with ready_phase:
            owner.child = executor._spawn_verified(runtime=owner.capability, bootstrap=bootstrap,
                                                   deadline=time.monotonic() + startup)
        with admission_phase:
            run = self._current(owner)
            worker = owner.child.identity.copy()
            run, _ = _mutate(self._store, run, "_worker_ready", "worker_ready",
                             {"worker_identity": worker}, worker_identity=worker, **claim)
            run = self._current(owner)
            if provider and stage.get("recovery_enabled") and d.provider_total(run.to_dict()) > 1:
                from .training_recovery_watch import register
                watch = register(owner, run)
                run = self._current(owner)
                run, _ = _mutate(self._store, run, "_register_recovery_watch", "recovery_watch_registered",
                                 {"watch": watch}, watch=watch, worker_identity=worker, **claim)
                run = self._current(owner)
            run, admission = _mutate(self._store, run, "_admit_worker", "worker_admitted", {},
                                      worker_identity=worker, **claim)
            self._current(owner)
            if provider and not writable:
                from .training_output_broker import OutputBroker
                owner.broker = owner.stack.enter_context(OutputBroker(owner.workspace, owner.request, run, admission))
            owner.child._admit(admission_revision=admission,
                               deadline=time.monotonic() + executor.RESULT_SECONDS)
        self._current(owner)
        if provider:
            from .training_live_monitor import enabled, observe_run
            if enabled(execution):
                with observe_run(self._current(owner)) as monitor:
                    owner.live_monitor = monitor
                    return self._provider_result(owner, admission=admission)
            return self._provider_result(owner, admission=admission)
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

    def _provider_result(self, owner, *, admission=None):
        retained = getattr(owner, "namespace", None) is not None
        timing = getattr(owner, "timing", PRODUCTION_TIMING)
        heartbeat = time.monotonic() + timing.heartbeat
        staged_result = False
        accelerator = getattr(owner, "gpu", None)
        from .training_gpu import uses_local_cuda_policy
        relaxed_cuda=accelerator is not None and uses_local_cuda_policy(owner.request.to_dict())
        next_sample = time.monotonic() + 2
        next_stage_sample = time.monotonic()
        from .training_trusted_local import TrustedStage

        def observe(kind, payload):
            nonlocal heartbeat, next_sample, next_stage_sample, staged_result
            run = self._current(owner)
            if type(owner.namespace) is TrustedStage and kind == "poll" and time.monotonic() >= next_stage_sample:
                owner.namespace.sample()
                next_stage_sample = time.monotonic() + .5
            if accelerator is not None and kind == "poll" and time.monotonic() >= next_sample:
                from .training_gpu import sample
                sample(accelerator["device_uuid"], minimum_free=0 if relaxed_cuda else 512,
                       **({"minimum_total":1} if relaxed_cuda else {}))
                next_sample = time.monotonic() + 2
            if retained and kind == "poll" and time.monotonic() >= heartbeat:
                d._fail("provider_heartbeat_timeout")
            if kind in {"progress", "heartbeat", "recovery_checkpoint"}:
                heartbeat = time.monotonic() + timing.heartbeat
            elif kind == "staged_result":
                staged_result = True
                heartbeat = float("inf")  # Native exit is governed by the training deadline.
            monitor = getattr(owner, "live_monitor", None)
            if monitor is not None:
                if kind == "heartbeat" and "live" in payload:
                    monitor.publish(payload["live"], run.revision)
            if kind == "recovery_checkpoint":
                from .training_interruption import admitted, copy_checkpoint, discard_previous, filename, latest, enabled
                execution = owner.request.to_dict()
                if (type(owner.namespace) is not TrustedStage or not enabled(execution)
                        or not admitted(run.to_dict())):
                    d._fail("provider_preflight_failed")
                owner.capability._check()
                owner.namespace.directory.check()
                previous = latest(run.to_dict())
                from .training_workspace import _names
                with owner.namespace.directory.child("framework") as folder, folder.child("weights") as weights, owner.workspace._directory.child("cache") as cache:
                    if _names(cache) != ({filename(previous)} if previous else set()):
                        d._fail("provider_output_invalid")
                    copy_checkpoint(weights, cache, payload, limit=execution["artifact_policy"]["roles"]["resume"])
                    current = self._current(owner)
                    if current != run:
                        d._fail("run_conflict")
                    _mutate(self._store, run, "_commit_recovery_checkpoint", "recovery_checkpoint_committed",
                            {"recovery_checkpoint": payload}, recovery_checkpoint=payload, **self._credentials(owner, run))
                    if previous is not None:
                        discard_previous(cache, previous)
                heartbeat = time.monotonic() + timing.heartbeat
            if kind == "progress":
                progress = d.ProviderProgress(payload["completed"], payload["total"])
                _mutate(self._store, run, "_progress", "progress_updated", {"progress": progress.to_dict()},
                        progress=progress, **self._credentials(owner, run))
        def output(payload):
            self._current(owner)
            return owner.broker.accept(payload)

        seconds = timing.training if retained else 60
        with _timed_phase(owner.run_id, "framework_and_native_exit"):
            try:
                result = owner.child._provider_result(deadline=time.monotonic() + seconds, observe=observe,
                                                      output=None if retained else output, retained=retained)
            except TimeoutError:
                if retained:
                    d._fail("provider_native_exit_timeout" if staged_result else "provider_training_timeout")
                raise
        with _timed_phase(owner.run_id, "native_cessation"):
            exit_code = owner.stop()
        if exit_code != 0:
            d._fail("worker_exit_nonzero")
        run = self._current(owner)
        if retained:
            run = self._exit(owner, run, exit_code)
            monitor = getattr(owner, "live_monitor", None)
            if monitor is not None:
                monitor.verifying(run)
            result = self._publish_retained(owner, run, admission, result)
            with _timed_phase(owner.run_id, "staging_cleanup"):
                owner.namespace.close()
            if self._current(owner) != run:
                d._fail("run_conflict")
            with _timed_phase(owner.run_id, "registry_publication"):
                completed = _mutate(self._store, run, "_terminal", "execution_terminal",
                               {"state": "SUCCEEDED", "result": result, "error": None},
                               state="SUCCEEDED", result=result, **self._credentials(owner, run))[0]
            self._remember_result(owner, completed)
            return completed
        owner.broker._current()
        if (not owner.broker.sealed or result["request_sha256"] != owner.request.sha256
                or result["output_sha256"] != owner.workspace.output_digest()):
            d._fail("provider_output_invalid")
        observed = self._exit(owner, run, exit_code)
        run = self._current(owner)
        if run != observed:
            d._fail("run_conflict")
        run, _ = _mutate(self._store, run, "_terminal", "execution_terminal",
            {"state": "SUCCEEDED", "result": result, "error": None}, state="SUCCEEDED", result=result,
            **self._credentials(owner, run))
        self._remember_result(owner, run)
        return run

    def _remember_result(self, owner, run):
        from .training_result_manifest import remember

        rows = getattr(owner.workspace, "_output_rows", None)
        if type(rows) is tuple:
            try:
                remember(self._store._project, run.to_dict(), rows)
            except Exception:
                # The completed run is already committed. An optional display
                # index must not turn a successful execution into a failure.
                _LOG.warning("Trainer result inventory index publication failed")

    def _publish_retained(self, owner, run, admission, result):
        from .training_capacity import authorize_retained_production
        from .training_output_broker import OutputBroker
        from models.ultralytics.train.staged_output import open_staged_output

        namespace, request, workspace = owner.namespace, owner.request, owner.workspace
        with _timed_phase(run.run_id, "writer_revocation"):
            namespace.revoke()
        deadline = time.monotonic() + owner.timing.transfer

        def check_budget(phase, code, observed=None):
            current = self._current(owner, observed=observed)
            if current != run:
                d._fail("run_conflict")
            if time.monotonic() >= deadline:
                _LOG.warning("Trainer deadline run=%s phase=%s", run.run_id, phase)
                d._fail(code)

        def check_transfer(observed=None):
            check_budget("broker_transfer", "cancellation_requires_intervention", observed)

        with _timed_phase(run.run_id, "staging_seal"):
            capacity = authorize_retained_production(namespace, request, run, workspace, admission)
        limits = capacity.to_dict()["limits"]["roles"]
        from .training_trusted_local import TrustedStage
        from .training_workspace import _names
        execution = request.to_dict()
        task = None
        if execution["artifact_policy"]["schema_version"] in (4, 5):
            from models.ultralytics.train.model_support import resolve_model_target
            task = resolve_model_target(plans.training_plan_from_dict(execution["plan"]).model_identity).task
        with namespace.retained_directory() as directory:
            if not {"framework"} <= _names(directory) <= {"framework", "private"}:
                d._fail("provider_output_invalid")
            with directory.child("framework") as framework, ExitStack() as staged:
                with _timed_phase(run.run_id, "staging_verification"):
                    if "evaluation" in execution:
                        from models.ultralytics.train.evaluation_output import staged_evaluation
                        output = staged_evaluation(framework, execution=execution, limits=limits, task=task,
                                                   assets=dict(request.inputs))
                    else:
                        from .training_initialization import weight_parent
                        from .training_continuation import continuation_of
                        from models.ultralytics.train.evaluation_population import read_population

                        output = staged.enter_context(open_staged_output(
                            framework, epochs=result["completed_epochs"], role_limits=limits,
                            trusted_local=type(namespace) is TrustedStage, task=task, parent=weight_parent(execution["plan"]),
                            research_settings=execution["plan"].get("research_settings"),
                            continuation=continuation_of(execution["plan"]), class_plan=execution["plan"],
                            class_population=lambda: read_population(execution, dict(request.inputs).__getitem__,
                                                                    segmentation=task == "segment")))
                    check_budget("staging_verification", "provider_staging_verification_timeout")
                with (_timed_phase(run.run_id, "broker_transfer"),
                      OutputBroker(workspace, request, run, admission, capacity=capacity) as broker):
                    for checkpoint in output.checkpoints:
                        broker._ingest_retained(checkpoint.role, checkpoint.fd, check=check_transfer)
                    for role, content in (("metrics", output.metrics), ("summary", output.summary)):
                        broker._ingest_retained_bytes(role, content, check=check_transfer)
                    check_transfer()
                    sealed = broker.accept({"transaction": broker.sequence + 1, "operation": "seal", "value": {}})
                    broker._current()
                    check_transfer()
        return {**result, "kind": d.PROVIDER_KIND, "worker_protocol_version": 2,
                "output_sha256": sealed["output_sha256"]}

    def _abort(self, owner, error):
        stopped, exit_code = True, None
        cleanup_error = None
        try:
            exit_code = owner.stop()
        except BaseException as exc:
            stopped = False
            _intervention_diagnostic("native-stop", exc, error)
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
        from .training_trusted_local import TrustedStage
        if stopped and type(owner.namespace) is TrustedStage:
            try:
                owner.namespace.close(require_zero=False)
            except (OSError, d.TrainingRunError) as exc:
                cleanup_error = exc
                _intervention_diagnostic("owned-stage-removal", exc, error)
        if current.state not in d.TERMINAL:
            if not stopped or cleanup_error is not None:
                state, code = "INTERRUPTED", "cancellation_requires_intervention"
            elif current.state == "CANCEL_REQUESTED":
                state, code = "CANCELLED", None
            elif isinstance(error, d.TrainingRunError):
                code = error.code
                failures = d.FAILURE_CODES | (d.PROVIDER_FAILURES if
                    current.to_dict()["execution_kind"] == d.PROVIDER_KIND else frozenset())
                if code not in failures | d.INTERRUPTION_CODES:
                    raise error
                state = "FAILED" if code in failures else "INTERRUPTED"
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
                state = "INTERRUPTED" if cleanup_error is not None else "CANCELLED"
                outcome = {"code": "cancellation_requires_intervention"} if cleanup_error is not None else None
                payload = {"state": state, "result": None, "error": outcome}
                current, _ = _mutate(self._store, current, "_terminal", "execution_terminal",
                    payload, **payload, **self._credentials(owner, current))
        if not stopped:
            d._fail("cancellation_requires_intervention")
        current = self._exit(owner, current, exit_code)
        if cleanup_error is not None:
            raise d.TrainingRunError("cancellation_requires_intervention") from cleanup_error
        return current

    def _release(self, owner):
        try:
            owner.stop()
        except BaseException as error:
            if owner.namespace is not None:
                try:
                    owner.namespace.close(require_zero=False)
                except BaseException as cleanup:
                    error.add_note("namespace cleanup: " + repr(cleanup))
            raise
        owner.stack.close()
        with _RETAINED_LOCK:
            _RETAINED_OWNERS.pop(id(owner), None)
        with self._guard:
            self._owner = None

    def start(self, run_id, *, expected_revision, request=None):
        with self._guard:
            if self._closed:
                d._fail("executor_unavailable")
            if self._owner is not None:
                d._fail("run_store_busy")
            owner = _Owner(self)
            owner.request = request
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
        provider = run.to_dict()["execution_kind"] == d.PROVIDER_KIND
        if run.state in d.TERMINAL and (not provider or run.to_dict()["launch"] is None):
            return Reconciliation(run, "terminal")
        try:
            with runtime._prepare_lease(self._store, create=False) as prepared:
                with prepared.acquire(timeout=0) as lease:
                    run = self._read(run_id, expected_revision)
                    launch = run.to_dict()["launch"]
                    runtime._verify_runtime(self._store, run_id, nonce=launch["nonce"])
                    if provider:
                        from .training_workspace import broker_requires_intervention
                        from .training_interruption import latest, eligible, recovery_id, verify_retained_checkpoint
                        from .training_recovery_watch import observe, watch_digest
                        wire = run.to_dict()
                        if eligible(wire):
                            if broker_requires_intervention(self._store, run, allow_empty=True):
                                return Reconciliation(run, "requires_intervention", "cancellation_requires_intervention", True)
                            try:
                                if (launch.get("recovery_cessation") is not None
                                        and launch["recovery_watch"]["method"] == "windows_job"
                                        and not observe(self._store, run)):
                                    return Reconciliation(run, "requires_intervention", "ownership_unverified", True)
                                verify_retained_checkpoint(self._store, wire)
                            except (OSError, d.TrainingRunError):
                                return Reconciliation(run, "requires_intervention", "ownership_unverified", True)
                            return Reconciliation(run, "terminal")
                        if (run.state in ("RUNNING", "CANCEL_REQUESTED") and latest(wire) is not None
                                and launch.get("recovery_watch") is not None and launch.get("process_exit") is None):
                            if broker_requires_intervention(self._store, run, allow_empty=True):
                                return Reconciliation(run, "requires_intervention", "cancellation_requires_intervention", True)
                            try:
                                if not observe(self._store, run):
                                    return Reconciliation(run, "unverified", "ownership_unverified", True)
                                verify_retained_checkpoint(self._store, wire)
                            except (OSError, d.TrainingRunError):
                                return Reconciliation(run, "requires_intervention", "ownership_unverified", True)
                            payload = {"watch_sha256": watch_digest(wire), "recovery_sha256": recovery_id(wire)}
                            run, _ = _mutate(self._store, run, "_record_recovery_cessation",
                                "recovery_cessation_observed", payload, lease=lease, **payload,
                                nonce=launch["nonce"], controller_id=launch["controller_id"],
                                worker_identity=launch["worker_identity"])
                            return Reconciliation(run, "cessation_observed")
                        if broker_requires_intervention(self._store, run):
                            return Reconciliation(run, "requires_intervention", "cancellation_requires_intervention", True)
                        if run.state in d.TERMINAL:
                            return Reconciliation(run, "terminal")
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
