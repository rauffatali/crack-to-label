"""Internal synthetic completion using existing pinned authority and durable facts.

No launcher or public admission path calls this coordinator. A sealed broker journal
is private output, not a completed run; uncertain outcomes require reconciliation.
"""

from dataclasses import dataclass
import hashlib
import math
import os
import threading
import time

from core.trainer import training_run as d, training_runtime as runtime
from core.trainer import training_staging_seal as sealing, training_workspace as w
from core.trainer.training_output_broker import ROLES, _verify_file
from core.trainer.training_run_store import TrainingRunStore
from core.trainer.training_supervisor import _mutate


_TOKEN = object()


@dataclass(frozen=True, slots=True)
class FinalizationOutcome:
    encoded: bytes

    def to_dict(self):
        return d._decode(self.encoded, limit=16384, depth=12)


def prepare_synthetic(store, bridge, *, deadline):
    """Bind an existing test-owned lease/run; never provision or launch a worker."""
    return _Finalization(_TOKEN, store, bridge, deadline)


class _Finalization:
    def __init__(self, token, store, bridge, deadline):
        if token is not _TOKEN:
            raise TypeError("synthetic finalization authority required")
        if (type(store) is not TrainingRunStore or not store._writable
                or type(bridge) is not sealing.StagingSeal
                or type(deadline) not in (int, float) or not math.isfinite(deadline)):
            d._fail("provider_preflight_failed")
        self._owner = os.getpid(), threading.get_ident()
        self.store, self.bridge, self.deadline = store, bridge, deadline
        self.before = bridge._run
        self.workspace = bridge._workspace
        cap = self.workspace._runtime
        if type(cap) is not runtime.VerifiedRuntime or cap._store is not store:
            d._fail("run_conflict")
        if self.workspace._directory.path != store._root / "work" / self.before.run_id:
            d._fail("run_conflict")
        self._current(exact=True)
        bridge._validate()
        if bridge._state != "STAGED":
            d._fail("run_conflict")
        self.events = []

    def _owned(self):
        if self._owner != (os.getpid(), threading.get_ident()):
            d._fail("run_conflict")

    def _current(self, *, exact=False):
        self._owned()
        self.workspace._runtime._check()
        current = self.store.get(self.before.run_id)
        old, wire = self.before.to_dict(), current.to_dict()
        if (wire["executor_identity"] != d.provider_executor(self.bridge._digest)
                or wire["plan"] != self.bridge._request.to_dict()["plan"]
                or any(wire[key] != old[key] for key in ("store_id", "scope_id", "run_id"))
                or any(wire["launch"][key] != old["launch"][key]
                       for key in ("nonce", "controller_id", "worker_identity", "runtime_identity"))):
            d._fail("run_conflict")
        if exact and current != self.before:
            d._fail("run_conflict")
        return current

    @staticmethod
    def _credentials(run):
        launch = run.to_dict()["launch"]
        return {"nonce": launch["nonce"], "controller_id": launch["controller_id"],
                "worker_identity": launch["worker_identity"]}

    def _deadline(self):
        if time.monotonic() >= self.deadline:
            raise TimeoutError("synthetic finalization deadline")

    def _verify(self, receipt):
        bridge = self.bridge
        if (type(receipt) is not sealing.SealReceipt or bridge._state != "SEALED"
                or not bridge._resource._revoked or not bridge._resource._closed
                or not bridge._broker.sealed or not bridge._broker.closed):
            d._fail("provider_output_invalid")
        value = receipt.to_dict()
        d._fields(value, ("run_id", "request_sha256", "output_sha256", "artifacts"))
        if value["run_id"] != self.before.run_id or value["request_sha256"] != bridge._digest:
            d._fail("run_conflict")
        policy = bridge._policy.to_dict()
        rows = value["artifacts"]
        if (type(rows) is not list or len(rows) != len(policy["roles"])
                or {row["role"] for row in rows} != set(policy["roles"])):
            d._fail("provider_output_invalid")
        total = 0
        with self.workspace._directory.child("artifacts") as directory:
            for row in rows:
                d._fields(row, ("role", "name", "byte_count", "sha256"))
                name = ROLES[row["role"]][0]
                maximum = bridge._limits["roles"][row["role"]]
                if row["name"] != name:
                    d._fail("provider_output_invalid")
                d._integer(row["byte_count"], 0, min(maximum, policy["roles"][row["role"]]))
                if bridge._framework_identity is not None:
                    _verify_file(directory, name, row["byte_count"], row["sha256"])
                else:
                    content = w._read(directory, name, row["byte_count"])
                    if len(content) != row["byte_count"] or hashlib.sha256(content).hexdigest() != row["sha256"]:
                        d._fail("provider_output_invalid")
                total += row["byte_count"]
        if total > policy["aggregate_bytes"] or self.workspace.output_digest() != value["output_sha256"]:
            d._fail("provider_output_invalid")
        value["policy_sha256"] = hashlib.sha256(d._canonical(policy)).hexdigest()
        value["workspace_identity"] = self.workspace._directory.identity
        value["admission_revision"] = bridge._revision
        self.events.append({"event": "final_readback_verified", **value})
        return value

    def _terminal(self, run, state, *, result=None, code=None):
        payload = {"state": state, "result": result, "error": {"code": code} if code else None}
        return _mutate(self.store, run, "_terminal", "execution_terminal", payload,
                       **payload, **self._credentials(run))[0]

    @staticmethod
    def _error(error):
        return {"type": type(error).__name__, "code": getattr(error, "code", None),
                "notes": list(getattr(error, "__notes__", ()))}

    def complete(self):
        self._owned()
        # A durable competing revision or prior completion cannot reuse this claim.
        current = self._current()
        if current.state != "RUNNING" or self.bridge._state != "STAGED":
            if current.state != "CANCEL_REQUESTED" or self.bridge._state != "STAGED":
                d._fail("run_conflict")
        evidence = None
        try:
            if current != self.before:
                d._fail("run_conflict")
            observed = current.to_dict()["launch"]["process_exit"]
            if observed is None or observed["exit_code"] != 0:
                d._fail("ownership_unverified")
            self._deadline()
            receipt = self.bridge.finish()
            self._deadline()
            evidence = self._verify(receipt)
            current = self._current(exact=True)
            self._deadline()
            result = {"kind": d.PROVIDER_KIND, "worker_protocol_version": 2,
                      "completed_epochs": current.to_dict()["progress"]["total"],
                      "request_sha256": self.bridge._digest,
                      "output_sha256": evidence["output_sha256"]}
            current = self._terminal(current, "SUCCEEDED", result=result)
            self.events.append({"event": "terminal_persisted", "revision": current.revision,
                                "state": current.state})
            return self._outcome(current, evidence, None, [], False)
        except BaseException as primary:
            cleanup_errors = []
            reconciliation_error = None
            try:
                self.bridge.close()
            except BaseException as error:
                cleanup_errors.append(self._error(error))
            if any(note.startswith("staging cleanup:") for note in getattr(primary, "__notes__", ())):
                cleanup_errors.append({"type": "PriorCleanupFailure", "code": None})
            if not isinstance(primary, Exception):
                raise
            try:
                current = self._current()
                # An ambiguous durable write must be read back, never overwritten.
                if getattr(primary, "_supervisor_readback_exhausted", False) or current.state in d.TERMINAL:
                    return self._outcome(current, evidence, primary, cleanup_errors, True)
                if current != self.before and current.state != "CANCEL_REQUESTED":
                    d._fail("run_conflict")
                closed = (self.bridge._resource is not None and self.bridge._resource._closed
                          and not cleanup_errors)
                if not closed or getattr(primary, "code", None) in d.INTERRUPTION_CODES:
                    state, code = "INTERRUPTED", "cancellation_requires_intervention"
                elif current.state == "CANCEL_REQUESTED":
                    state, code = "CANCELLED", None
                else:
                    state = "FAILED"
                    code = getattr(primary, "code", None)
                    if code not in d.FAILURE_CODES | d.PROVIDER_FAILURES:
                        code = "provider_execution_failed"
                current = self._terminal(current, state, code=code)
            except BaseException as error:
                reconciliation_error = error
                current = None
            return self._outcome(current, evidence, primary, cleanup_errors, True, reconciliation_error)

    def _outcome(self, run, evidence, primary, cleanup, intervention, reconciliation=None):
        wire = {"run_id": self.before.run_id, "request_sha256": self.bridge._digest,
                "state": run.state if run is not None else None,
                "revision": run.revision if run is not None else None,
                "success": primary is None and run is not None and run.state == "SUCCEEDED",
                "requires_intervention": intervention, "verified_seal": evidence,
                "primary_error": self._error(primary) if primary is not None else None,
                "cleanup_errors": cleanup,
                "reconciliation_error": self._error(reconciliation) if reconciliation is not None else None}
        return FinalizationOutcome(d._canonical(wire))
