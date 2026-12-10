"""Supervisor-owned output transactions; incomplete journals require intervention."""

from contextlib import ExitStack
import hashlib
import os
import stat
import sys
import threading
import time

from core.trainer import training_run as d
from core.trainer import training_workspace as w


JOURNAL = ".broker.jsonl"
METADATA_RESERVATION = 65536
TRANSFER_BLOCK = 65536
ROLES = {role: (name, limit) for role, name, limit in w.ARTIFACT_ROLES}
PUBLISHED_NAMES = {role: name for role, name, _ in (*w.ARTIFACT_ROLES, *w.SCIENTIFIC_CHECKPOINT_ROLES, w.RESUME_ARTIFACT_ROLE)}


def _verify_file(directory, name, size, digest, *, identity=None):
    """Verify through one retained descriptor with bounded scratch memory."""
    with directory.file(name, os.O_RDONLY) as fd:
        before = os.fstat(fd)
        if (before.st_size != size or (identity is not None
                and (str(before.st_dev), str(before.st_ino), size) != identity)):
            d._fail("cancellation_requires_intervention")
        measured = hashlib.sha256()
        remaining = size
        while remaining:
            chunk = os.read(fd, min(remaining, 65536))
            if not chunk:
                d._fail("cancellation_requires_intervention")
            remaining -= len(chunk)
            measured.update(chunk)
        after = directory.same_file(name, fd)
        if ((after.st_size, after.st_mtime_ns, after.st_ctime_ns)
                != (before.st_size, before.st_mtime_ns, before.st_ctime_ns)
                or measured.hexdigest() != digest):
            d._fail("cancellation_requires_intervention")


def _admitted_policy(request, request_sha256):
    """The admitted request digest covers the optional policy and every input."""
    d._sha(request_sha256)
    if type(request) is not w.ExecutionRequest or request.sha256 != request_sha256:
        d._fail("provider_preflight_failed")
    execution = request.to_dict()
    if "artifact_policy" not in execution:
        return None
    return w.ArtifactPolicy.from_dict(execution["artifact_policy"])


class OutputBroker:
    def __init__(self, workspace, request, run, admission_revision, *, byte_limit=None, capacity=None):
        if type(workspace) is not w.Workspace or type(request) is not w.ExecutionRequest:
            d._fail("executor_unavailable")
        wire, execution = run.to_dict(), request.to_dict()
        from .training_trusted_local import is_trusted_local, base_context, trusted_context
        if sys.platform != "linux" and not (sys.platform == "win32" and is_trusted_local(execution)
                and capacity is not None and trusted_context(capacity.to_dict()["context"])):
            d._fail("executor_unavailable")
        from .training_capacity import PRODUCTION_PROFILES, resolve
        self._capacity = capacity
        self._limits = resolve(request, run, workspace, capacity)
        if byte_limit is None:byte_limit = self._limits["aggregate_bytes"]
        d._integer(byte_limit, 0, self._limits["aggregate_bytes"])
        d._integer(admission_revision, 1, 65535)
        runtime = workspace._runtime
        record = capacity.to_dict() if capacity is not None else None
        admitted = (record["binding"]["admission_revision"]
                    if record is not None and base_context(record["context"]) in PRODUCTION_PROFILES.values() else wire["revision"])
        if (wire["state"] != "RUNNING" or admitted != admission_revision
                or wire["execution_kind"] != d.PROVIDER_KIND
                or execution["plan"] != wire["plan"] or request.sha256 != runtime.request_sha256
                or wire["run_id"] != runtime._binding["run_id"]):
            d._fail("run_conflict")
        self._policy_request = request
        self._artifact_policy = _admitted_policy(request, runtime.request_sha256)
        self.workspace, self.runtime = workspace, runtime
        self.admission = admission_revision
        self.worker = wire["launch"]["worker_identity"]
        from .evaluation import checkpoint_binding
        self.binding = {**runtime._binding, "admission_revision": admission_revision,
            "request_sha256": request.sha256, "plan_sha256": wire["plan"]["plan_digest"],
            "publication_sha256": execution["manifest_sha256"],
            "checkpoint_sha256": checkpoint_binding(execution)[1],
            "workspace_identity": workspace._directory.identity}
        if record is not None:
            self.binding["capacity"] = record
        rows = workspace.check()
        self.initial = {row[0]: row for row in rows}
        retained_production = record is not None and base_context(record["context"]) in PRODUCTION_PROFILES.values()
        # Production reserves tmpfs separately at namespace creation. This limit covers the disk workspace.
        staged_charge = self._limits["staging_bytes"] if capacity is not None and not retained_production else 0
        byte_ceiling,file_ceiling,object_ceiling=w.workspace_limits(workspace._directory)
        self.metadata_limit=self._limits["metadata_bytes"]
        self.limit = min(byte_limit, byte_ceiling - sum(row[1] for row in rows) - self.metadata_limit - staged_charge)
        if self._artifact_policy is not None:
            self.limit = min(self.limit, self._artifact_policy.to_dict()["aggregate_bytes"])
        if self.limit < 0 or len(rows) + 5 > file_ceiling or len(rows) + len(w.DIRECTORIES) + 6 > object_ceiling:
            d._fail("provider_quota_exceeded")
        self.used = self.reserved = self.sequence = self.journal_bytes = 0
        self._journal_hash = hashlib.sha256()
        self.pending = None
        self.outputs = {}
        self.sealed = self.closed = False
        self._thread, self._lock, self._stack = threading.get_ident(), threading.Lock(), ExitStack()
        try:
            root = workspace._directory
            self.artifacts = self._stack.enter_context(root.child("artifacts"))
            self.config = self._stack.enter_context(root.child("config"))
            if w._names(self.artifacts) or w._names(self.config):
                d._fail("cancellation_requires_intervention")
            self.journal = self._stack.enter_context(self.config.file(JOURNAL, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_APPEND))
            self._record("open", {"binding": self.binding, "limit": self.limit, "execution": execution})
        except BaseException:
            self._stack.close()
            raise

    def _record(self, event, payload):
        encoded = d._canonical({"event": event, "payload": payload}) + b"\n"
        if self.journal_bytes + len(encoded) > self.metadata_limit:
            d._fail("provider_quota_exceeded")
        view = memoryview(encoded)
        while view:
            count = os.write(self.journal, view)
            if count <= 0:
                d._fail("cancellation_requires_intervention")
            view = view[count:]
        os.fsync(self.journal)
        if self.config.fd is not None:
            os.fsync(self.config.fd)
        self.journal_bytes += len(encoded)
        self._journal_hash.update(encoded)

    def _check_policy(self):
        from .training_capacity import resolve
        limits = (self._capacity.to_dict()["limits"] if self._capacity is not None else
                  resolve(self._policy_request, None, self.workspace))
        if limits != self._limits:
            d._fail("provider_preflight_failed")
        policy = _admitted_policy(self._policy_request, self.runtime.request_sha256)
        if type(self._artifact_policy) is not type(policy) or self._artifact_policy != policy:
            d._fail("provider_preflight_failed")

    def _current(self):
        if self.closed or threading.get_ident() != self._thread:
            d._fail("run_conflict")
        self._check_policy()
        self.runtime._check()
        self.artifacts.check(); self.config.check()
        self.config.same_file(JOURNAL, self.journal)
        journal = w._read(self.config, JOURNAL, self.metadata_limit)
        if len(journal) != self.journal_bytes or hashlib.sha256(journal).digest() != self._journal_hash.digest():
            d._fail("cancellation_requires_intervention")
        run = self.runtime._store.get(self.runtime._binding["run_id"])
        if self._capacity is not None:
            if self._capacity.check_transaction(self._policy_request, run, self.workspace) != self._limits:
                d._fail("provider_preflight_failed")
        wire = run.to_dict()
        launch = wire["launch"]
        if (wire["state"] != "RUNNING" or wire["revision"] < self.admission
                or launch["nonce"] != self.binding["launch_nonce"]
                or launch["controller_id"] != self.binding["controller_id"]
                or launch["worker_identity"] != self.worker):
            d._fail("run_conflict")
        expected = {row["name"] for row in self.outputs.values()}
        if self.pending is not None:
            expected.add(self.pending["stage"])
        if w._names(self.artifacts) != expected or w._names(self.config) != {JOURNAL}:
            d._fail("cancellation_requires_intervention")
        if self.pending is not None:
            pending = self.pending
            self.artifacts.same_file(pending["stage"], pending["fd"])
            _verify_file(self.artifacts, pending["stage"], pending["written"], pending["digest"].hexdigest())
        for row in self.outputs.values():
            _verify_file(self.artifacts, row["name"], row["identity"][2], row["sha256"], identity=row["identity"])
        return wire

    def _ingest_retained(self, role, fd, *, check=None):
        """Copy a quiescent supervisor-held descriptor without worker frames."""
        if sys.platform == "linux":
            import fcntl
        elif sys.platform != "win32":
            d._fail("executor_unavailable")

        if self.closed or self.sealed or threading.get_ident() != self._thread:
            d._fail("run_conflict")
        if type(role) is not str or role not in self._limits["roles"] or type(fd) is not int:
            d._fail("provider_output_invalid")
        if getattr(self, "_retained_failed", False) or self.pending is not None:
            d._fail("cancellation_requires_intervention")
        current = self._current()
        store = self.runtime._store
        run_id = self.runtime._binding["run_id"]

        def stamp(info):
            return (info.st_dev, info.st_ino, info.st_mode, info.st_nlink, info.st_size,
                    info.st_mtime_ns, info.st_ctime_ns)

        try:
            before = os.fstat(fd)
            if (not stat.S_ISREG(before.st_mode) or before.st_nlink != 1
                    or sys.platform == "linux" and fcntl.fcntl(fd, fcntl.F_GETFL) & os.O_ACCMODE != os.O_RDONLY):
                d._fail("provider_output_invalid")
            policy = self._artifact_policy.to_dict() if self._artifact_policy is not None else None
            maximum = self._limits["roles"][role]
            if policy is not None:
                if role not in policy["roles"]:
                    d._fail("provider_output_invalid")
                maximum = min(maximum, policy["roles"][role])
            size = before.st_size
            if size > maximum or size > self.limit - self.used:
                d._fail("provider_quota_exceeded")

            def scan(copy):
                digest = hashlib.sha256()
                offset = 0
                next_poll = time.monotonic()
                while offset < size:
                    if time.monotonic() >= next_poll:
                        self.runtime._check()
                        observed = store.get(run_id)
                        if check is not None:
                            check(observed)
                        if observed.run_id != run_id or observed.revision != current["revision"]:
                            d._fail("run_conflict")
                        next_poll = time.monotonic() + .1
                    if sys.platform == "win32":
                        # Exclusive supervisor-held descriptor opened O_RDONLY by the pinned adapter.
                        os.lseek(fd, offset, os.SEEK_SET)
                        block = os.read(fd, min(TRANSFER_BLOCK, size - offset))
                    else:
                        block = os.pread(fd, min(TRANSFER_BLOCK, size - offset), offset)
                    if not block:
                        d._fail("provider_output_invalid")
                    offset += len(block)
                    digest.update(block)
                    if copy:
                        self._write_pending(block)
                if stamp(os.fstat(fd)) != stamp(before):
                    d._fail("provider_output_invalid")
                return digest.hexdigest()

            expected = scan(False)
            self.accept({"transaction": self.sequence + 1, "operation": "begin",
                         "value": {"role": role, "byte_count": size, "sha256": expected}})
            with self._lock:
                if scan(True) != expected:
                    d._fail("provider_output_invalid")
                os.fsync(self.pending["fd"])
            return self.accept({"transaction": self.sequence + 1, "operation": "commit", "value": {}})
        except BaseException as error:
            self._retained_failed = True
            if isinstance(error, OSError):
                d._fail("cancellation_requires_intervention")
            raise

    def _ingest_retained_bytes(self, role, content, *, check):
        """Publish supervisor-produced metadata using one durable broker transaction per boundary."""
        if role not in {"metrics", "summary"} or type(content) is not bytes:
            d._fail("provider_output_invalid")
        check()
        try:
            self.accept({"transaction": self.sequence + 1, "operation": "begin",
                         "value": {"role": role, "byte_count": len(content),
                                   "sha256": hashlib.sha256(content).hexdigest()}})
            with self._lock:
                # The commit verifies the complete pending digest and pinned identity.
                for offset in range(0, len(content), TRANSFER_BLOCK):
                    check()
                    self._write_pending(memoryview(content)[offset:offset + TRANSFER_BLOCK])
                os.fsync(self.pending["fd"])
            check()
            return self.accept({"transaction": self.sequence + 1, "operation": "commit", "value": {}})
        except BaseException as error:
            self._retained_failed = True
            if isinstance(error, OSError):
                d._fail("cancellation_requires_intervention")
            raise

    def _write_pending(self, data):
        pending = self.pending
        if len(data) > self.reserved - pending["written"]:
            d._fail("provider_quota_exceeded")
        view = memoryview(data)
        while view:
            count = os.write(pending["fd"], view)
            if count <= 0:
                d._fail("cancellation_requires_intervention")
            view = view[count:]
        pending["written"] += len(data)
        pending["digest"].update(data)

    def accept(self, payload):
        """Called only after OwnedChild authenticates its version-two output frame."""
        try:
            return self._accept(payload)
        except d.TrainingRunError as error:
            if error.code == "invalid_training_run":
                d._fail("provider_output_invalid")
            raise
        except OSError:
            d._fail("cancellation_requires_intervention")

    def _accept(self, payload):
        with self._lock:
            if getattr(self, "_retained_failed", False):
                d._fail("cancellation_requires_intervention")
            wire = self._current()
            if self.sealed:
                d._fail("provider_output_invalid")
            d._fields(payload, ("transaction", "operation", "value"))
            d._integer(payload["transaction"], self.sequence + 1, self.sequence + 1)
            operation, value = payload["operation"], payload["value"]
            policy = self._artifact_policy.to_dict() if self._artifact_policy is not None else None
            if operation == "begin":
                d._fields(value, ("role", "byte_count", "sha256"))
                if (self.pending is not None or type(value["role"]) is not str
                        or value["role"] not in self._limits["roles"] or value["role"] in self.outputs):
                    d._fail("provider_output_invalid")
                name = PUBLISHED_NAMES[value["role"]]
                maximum = self._limits["roles"].get(value["role"], 0)
                if policy is not None:
                    if value["role"] not in policy["roles"]:
                        d._fail("provider_output_invalid")
                    maximum = min(maximum, policy["roles"][value["role"]])
                d._integer(value["byte_count"], 0, maximum)
                d._sha(value["sha256"])
                if self.used + self.reserved + value["byte_count"] > self.limit:
                    d._fail("provider_quota_exceeded")
                count_limit = policy["max_artifacts"] if policy is not None else len(ROLES)
                if len(self.outputs) >= count_limit:
                    d._fail("provider_quota_exceeded")
                stage = ".broker-" + str(payload["transaction"])
                pending = {**value, "name": name, "stage": stage, "written": 0,
                           "digest": hashlib.sha256(), "context": None, "fd": None}
                self._record("reserved", {"transaction": payload["transaction"], **value, "stage": stage})
                self.reserved = value["byte_count"]
                self.pending = pending
                context = self.artifacts.file(stage, os.O_WRONLY | os.O_CREAT | os.O_EXCL)
                pending["fd"] = context.__enter__()
                pending["context"] = context
            elif operation == "chunk":
                d._fields(value, ("hex",))
                if self.pending is None or type(value["hex"]) is not str or len(value["hex"]) > 8192:
                    d._fail("provider_output_invalid")
                try:
                    data = bytes.fromhex(value["hex"])
                except ValueError:
                    d._fail("provider_output_invalid")
                if data.hex() != value["hex"] or not data or self.pending["written"] + len(data) > self.reserved:
                    d._fail("provider_quota_exceeded")
                self._write_pending(data)
                os.fsync(self.pending["fd"])
            elif operation == "commit":
                d._fields(value, ())
                pending = self.pending
                if (pending is None or pending["written"] != self.reserved
                        or pending["digest"].hexdigest() != pending["sha256"]):
                    d._fail("provider_output_invalid")
                info = self.artifacts.same_file(pending["stage"], pending["fd"])
                if info.st_size != self.reserved or not stat.S_ISREG(info.st_mode):
                    d._fail("provider_output_invalid")
                identity = {"device": str(info.st_dev), "inode": str(info.st_ino)}
                pending["context"].__exit__(None, None, None)
                pending["context"] = None
                self.artifacts.publish(pending["stage"], pending["name"], identity=identity)
                self._record("committed", {"role": pending["role"], "name": pending["name"],
                    "byte_count": self.reserved, "sha256": pending["sha256"]})
                self.outputs[pending["role"]] = {"name": pending["name"],
                    "sha256": pending["sha256"],
                    "identity": (str(info.st_dev), str(info.st_ino), info.st_size)}
                self.used += self.reserved
                self.reserved, self.pending = 0, None
            elif operation == "seal":
                d._fields(value, ())
                if self.pending is not None or wire["progress"]["completed"] != wire["progress"]["total"]:
                    d._fail("provider_output_invalid")
                if policy is not None:
                    if (not set(policy["required_roles"]) <= self.outputs.keys()
                            or not self.outputs.keys() <= policy["roles"].keys()
                            or len(self.outputs) > policy["max_artifacts"]):
                        d._fail("provider_output_invalid")
                    if (policy["checkpoint_selection"] == "framework_roles" and not any(
                            self.outputs[role]["identity"][2] > 0
                            for role in self.outputs.keys() & {"best", "last"})):
                        d._fail("provider_output_invalid")
                    if policy["schema_version"] == 5 and any(
                            self.outputs[role]["identity"][2] <= 0 for role in ("last", "resume")):
                        d._fail("provider_output_invalid")
                    try:
                        sizes = []
                        for role, row in self.outputs.items():
                            size = row["identity"][2]
                            d._integer(size, 0, min(policy["roles"][role], self._limits["roles"][role]))
                            sizes.append(size)
                    except (KeyError, IndexError, TypeError):
                        d._fail("provider_output_invalid")
                    if sum(sizes) != self.used or self.used > min(self.limit, policy["aggregate_bytes"]):
                        d._fail("provider_output_invalid")
                from .training_interruption import latest, read_checkpoint
                recovery = latest(wire)
                if recovery is not None:
                    if policy is None or policy["schema_version"] != 5:
                        d._fail("provider_output_invalid")
                    with self.workspace._directory.child("cache") as cache:
                        read_checkpoint(cache, recovery, limit=policy["roles"]["resume"], contents=False)
                self._record("sealed", {"used": self.used, "roles": sorted(self.outputs)})
                self.sealed = True
            else:
                d._fail("provider_output_invalid")
            self.sequence = payload["transaction"]
            if operation in ("commit", "seal"):
                self.workspace.check()
            return {"transaction": self.sequence,
                    "output_sha256": self.workspace.output_digest() if self.sealed else None}

    def close(self):
        if self.closed:
            return
        self.closed = True
        try:
            if self.pending is not None and self.pending["context"] is not None:
                context, self.pending["context"] = self.pending["context"], None
                context.__exit__(None, None, None)
        finally:
            self._stack.close()

    def __enter__(self):
        return self

    def __exit__(self, *error):
        self.close()


def requires_intervention(directory, run):
    """No restart adoption or cleanup: an unsealed or malformed owned journal quarantines."""
    with directory.child("config") as config:
        if JOURNAL not in w._names(config):
            return True
        with config.file(JOURNAL, os.O_RDONLY) as fd:
            before = os.fstat(fd)
            metadata_limit = w.LOCAL_METADATA_BYTES if w.workspace_limits(directory)[0] == w.LOCAL_WORKSPACE_BYTES else METADATA_RESERVATION
            value = os.read(fd, metadata_limit + 1)
            after = os.fstat(fd)
        if (before.st_size != len(value) or (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns)):
            return True
        if len(value) > metadata_limit or not value.endswith(b"\n"):
            return True
        try:
            lines = value.splitlines()
            rows = [d._decode(line, limit=metadata_limit) for line in lines]
            if not rows or any(d._canonical(row) != line for row, line in zip(rows, lines)):
                return True
            first, last = rows[0], rows[-1]
            if first.get("event") != "open" or last.get("event") != "sealed":
                return True
            wire, payload = run.to_dict(), first["payload"]
            binding, execution = payload["binding"], payload["execution"]
            from .evaluation import checkpoint_binding
            expected = {"store_id": wire["store_id"], "scope_id": wire["scope_id"],
                "run_id": wire["run_id"], "launch_nonce": wire["launch"]["nonce"],
                "controller_id": wire["launch"]["controller_id"],
                "request_sha256": wire["executor_identity"]["request_sha256"],
                "plan_sha256": wire["plan"]["plan_digest"],
                "checkpoint_sha256": checkpoint_binding(execution)[1],
                "publication_sha256": execution["manifest_sha256"], "workspace_identity": directory.identity}
            if "capacity" in binding:
                from .training_capacity import PRODUCTION_PROFILES, validate_record
                record = validate_record(binding["capacity"])
                expected_capacity = {"store_id": wire["store_id"], "scope_id": wire["scope_id"],
                    "run_id": wire["run_id"], "launch_nonce": wire["launch"]["nonce"],
                    "controller_id": wire["launch"]["controller_id"],
                    "worker_identity": wire["launch"]["worker_identity"],
                    "request_sha256": expected["request_sha256"], "plan_digest": expected["plan_sha256"],
                    "admission_revision": binding["admission_revision"], "workspace_identity": directory.identity}
                policy, limits = execution.get("artifact_policy", {}), record["limits"]
                stage = execution.get("producer_staging", {})
                resource = execution["model"]["resource_name"]
                from .training_trusted_local import capacity_context
                profile = capacity_context(execution, PRODUCTION_PROFILES.get(resource))
                synthetic = record["context"] == "controlled_synthetic_v1"
                versions = (2,) if synthetic else w.RETAINED_POLICY_VERSIONS
                if (record["binding"] != expected_capacity or policy.get("schema_version") not in versions
                        or not synthetic and record["context"] != profile
                        or policy.get("roles") != limits["roles"]
                        or policy.get("aggregate_bytes") != limits["aggregate_bytes"]
                        or stage.get("capacity_bytes") != limits["staging_bytes"]
                        or stage.get("inode_limit") != limits["staging_inodes"]):
                    return True
                expected["capacity"] = record
            if (set(binding) != {*expected, "admission_revision"}
                    or any(binding[key] != val for key, val in expected.items())
                    or execution["plan"] != wire["plan"]
                    or execution.get("evaluation") != wire.get("evaluation")
                    or hashlib.sha256(d._canonical(execution)).hexdigest() != expected["request_sha256"]):
                return True
            d._integer(binding["admission_revision"], 1, wire["revision"])
            if (wire["state"] != "SUCCEEDED" or wire["launch"]["process_exit"] is None
                    or wire["launch"]["process_exit"]["exit_code"] != 0):
                return True
            digest = hashlib.sha256(d._canonical([list(row) for row in w.inventory(directory)])).hexdigest()
            return wire["result"]["output_sha256"] != digest
        except (d.TrainingRunError, KeyError, TypeError, ValueError):
            return True
