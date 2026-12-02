"""Trusted, explicitly invoked staging-to-broker transfer; no worker admission."""

from dataclasses import dataclass
import hashlib
import os
import stat
import threading
import time

from core.trainer import training_run as d
from core.trainer import training_workspace as w
from core.trainer import training_producer_staging as staging
from core.trainer.training_output_broker import OutputBroker, ROLES, _verify_file


_TOKEN = object()


@dataclass(frozen=True, slots=True)
class SealReceipt:
    encoded: bytes

    def to_dict(self):
        return d._decode(self.encoded, limit=8192, depth=8)


def prepare(request, admitted_sha256, run, admission_revision, workspace, *, capacity=None):
    """Validate trusted authority without creating storage or a broker journal."""
    return StagingSeal(_TOKEN, request, admitted_sha256, run, admission_revision, workspace, capacity=capacity)


class StagingSeal:
    def __init__(self, token, request, digest, run, revision, workspace, *, capacity=None):
        if token is not _TOKEN:
            raise TypeError("supervisor seal authority required")
        self._owner = os.getpid(), threading.get_ident()
        self._request, self._digest, self._run = request, digest, run
        self._revision, self._workspace = revision, workspace
        self._capacity = capacity
        self._resource = self._broker = None
        self._pins = {}
        self._framework_identity = None
        self._state = "PREPARED"
        self.events = []
        self.cleanup = []
        self._validate()
        self._roles = tuple(sorted(self._policy.to_dict()["roles"]))
        self.events.append({"stage": "authority_validated", "request_sha256": digest,
                            "run_id": run.run_id, "roles": list(self._roles)})

    def _owned(self):
        if self._owner != (os.getpid(), threading.get_ident()):
            d._fail("run_conflict")

    def _validate(self):
        self._owned()
        d._sha(self._digest)
        d._integer(self._revision, 1, 65535)
        if (type(self._request) is not w.ExecutionRequest or self._request.sha256 != self._digest
                or type(self._run) is not d.TrainingRun or type(self._workspace) is not w.Workspace):
            d._fail("provider_preflight_failed")
        wire, execution = self._run.to_dict(), self._request.to_dict()
        runtime = self._workspace._runtime
        expected = {"store_id": wire["store_id"], "scope_id": wire["scope_id"],
                    "run_id": wire["run_id"], "launch_nonce": wire["launch"]["nonce"],
                    "controller_id": wire["launch"]["controller_id"]}
        if (wire["execution_kind"] != d.PROVIDER_KIND or wire["state"] != "RUNNING"
                or wire["revision"] != self._revision or runtime._binding != expected
                or runtime.request_sha256 != self._digest or wire["plan"] != execution["plan"]
                or wire["executor_identity"] != d.provider_executor(self._digest)
                or "artifact_policy" not in execution or "producer_staging" not in execution):
            d._fail("run_conflict")
        current = runtime._store.get(wire["run_id"])
        if current != self._run:
            d._fail("run_conflict")
        policy = w.ArtifactPolicy.from_dict(execution["artifact_policy"])
        if hasattr(self, "_policy") and self._policy != policy:
            d._fail("provider_preflight_failed")
        self._policy = policy
        from .training_capacity import resolve
        limits = resolve(self._request, self._run, self._workspace, self._capacity)
        if hasattr(self, "_limits") and self._limits != limits:d._fail("provider_preflight_failed")
        self._limits = limits
        self._workspace.check()

    def create_staging(self, parent, *, framework_output=False):
        """Prepare flat role handles or an owned framework output directory."""
        self._validate()
        if self._state != "PREPARED":
            d._fail("run_conflict")
        if (type(framework_output) is not bool or framework_output
                and (self._capacity is None or set(self._roles) != set(ROLES))):
            d._fail("provider_preflight_failed")
        try:
            keywords = {"capacity": self._capacity} if self._capacity is not None else {}
            self._resource = staging.disposable_test_resource(self._request, self._digest, parent,
                                                             disposable_process=True, **keywords)
            if framework_output:
                resource = self._resource
                os.mkdir("framework", mode=0o700, dir_fd=resource._mount_fd)
                self._framework_identity = resource._identity(
                    os.stat("framework", dir_fd=resource._mount_fd, follow_symlinks=False))
            else:
                for role in self._roles:
                    self._resource.create_artifact(role)
                    fd, identity = self._resource._artifacts[role]
                    self._pins[role] = fd, identity
            self._state = "STAGED"
            self.events.append({"stage": "staging_created"})
            return self._resource
        except BaseException as error:
            self._failed(error)
            raise

    def _source(self, role, maximum):
        import fcntl
        self._owned()
        resource = self._resource
        if (type(resource) is not staging._DisposableResource or resource._closed
                or resource.request_sha256 != self._digest or not resource._revoked
                or getattr(resource, "_capacity", None) is not self._capacity
                or not resource._family_admitted
                or not all(resource._terminal(fd, 0) for fd in resource._writers)
                or role not in self._pins or resource._artifacts.get(role) != self._pins[role]):
            d._fail("provider_output_invalid")
        fd, identity = self._pins[role]
        before = os.fstat(fd)
        named = os.stat(role, dir_fd=resource._mount_fd, follow_symlinks=False)
        if (not stat.S_ISREG(before.st_mode) or not stat.S_ISREG(named.st_mode)
                or before.st_nlink != 1 or named.st_nlink != 1
                or (before.st_dev, before.st_ino) != identity
                or (named.st_dev, named.st_ino) != identity
                or before.st_dev != resource._mount_identity[0]
                or fcntl.fcntl(fd, fcntl.F_GETFL) & os.O_ACCMODE != os.O_RDONLY
                or before.st_size > maximum):
            d._fail("provider_output_invalid")
        data = resource.read_artifact(role)
        after = os.fstat(fd)
        state = lambda info: (info.st_dev, info.st_ino, info.st_size,
                              info.st_mtime_ns, info.st_ctime_ns, info.st_nlink)
        if state(before) != state(after) or len(data) != before.st_size:
            d._fail("provider_output_invalid")
        return data, state(after)

    def _measure(self):
        policy = self._policy.to_dict()
        if tuple(sorted(self._pins)) != self._roles or not set(policy["required_roles"]) <= self._pins.keys():
            d._fail("provider_output_invalid")
        limits = {role: min(policy["roles"][role], self._limits["roles"][role]) for role in self._roles}
        # Measure all roles before opening the broker; no partial reservations on bad custody.
        first = {role: self._source(role, limits[role]) for role in self._roles}
        if sum(len(row[0]) for row in first.values()) > policy["aggregate_bytes"]:
            d._fail("provider_quota_exceeded")
        time.sleep(.2)
        second = {role: self._source(role, limits[role]) for role in self._roles}
        if first != second:
            d._fail("provider_output_invalid")
        for role, (data, identity) in second.items():
            self.events.append({"stage": "source_verified", "role": role, "bytes": len(data),
                                "sha256": hashlib.sha256(data).hexdigest(),
                                "device": identity[0], "inode": identity[1]})
        return {role: row[0] for role, row in second.items()}

    def _accept(self, operation, value):
        number = self._broker.sequence + 1
        result = self._broker.accept({"transaction": number, "operation": operation, "value": value})
        self.events.append({"stage": "broker_" + operation, "transaction": number})
        return result

    def _open_broker(self):
        self._validate()
        keywords = {"capacity": self._capacity} if self._capacity is not None else {}
        self._broker = OutputBroker(self._workspace, self._request, self._run, self._revision, **keywords)
        self.events.append({"stage": "broker_open"})

    def _send_bytes(self, role, content):
        self._accept("begin", {"role": role, "byte_count": len(content),
                               "sha256": hashlib.sha256(content).hexdigest()})
        for offset in range(0, len(content), 4096):
            self._accept("chunk", {"hex": content[offset:offset + 4096].hex()})
        self._accept("commit", {})

    def _framework_transfer(self):
        from core.trainer import training_runtime as runtime
        from models.ultralytics.train.staged_output import open_staged_output

        resource = self._resource
        resource._verify_root()
        if (not resource._revoked or not resource._family_admitted
                or resource.request_sha256 != self._digest or resource._capacity is not self._capacity
                or not all(resource._terminal(fd, 0) for fd in resource._writers)):
            d._fail("provider_output_invalid")
        info = os.fstat(resource._mount_fd)
        if resource._identity(info) != resource._mount_identity:
            d._fail("provider_output_invalid")
        # Borrow the owned mount pin rather than retaining another ancestor stack.
        mount = runtime._Directory(resource.path, resource._mount_fd, runtime._identity(info))
        try:
            with mount.child("framework") as directory:
                if resource._identity(os.fstat(directory.fd)) != self._framework_identity:
                    d._fail("provider_output_invalid")
                limits = self._policy.to_dict()["roles"]
                epochs = self._run.to_dict()["progress"]["total"]
                with open_staged_output(directory, epochs=epochs, role_limits=limits) as output:
                    self._open_broker()
                    self._broker._ingest_retained("checkpoint", output.checkpoint_fd)
                    self._send_bytes("metrics", output.metrics)
                    self._send_bytes("summary", output.summary)
        finally:
            mount.active = False

    def finish(self):
        """Return a receipt only after revocation, real broker sealing and cleanup."""
        self._owned()
        if self._state != "STAGED":
            d._fail("run_conflict")
        self._state = "TRANSFERRING"
        try:
            self._validate()
            self._resource.revoke()
            self.events.append({"stage": "writers_revoked"})
            if self._framework_identity is None:
                data = self._measure()
                self._open_broker()
                for role in self._roles:
                    self._send_bytes(role, data[role])
            else:
                data = None
                self._framework_transfer()
            ack = self._accept("seal", {})
            rows = []
            for role in self._roles:
                row = self._broker.outputs[role]
                if data is None:
                    size = row["identity"][2]
                    digest = row["sha256"]
                    _verify_file(self._broker.artifacts, row["name"], size, digest, identity=row["identity"])
                else:
                    content = w._read(self._broker.artifacts, row["name"], self._policy.to_dict()["roles"][role])
                    digest = hashlib.sha256(content).hexdigest()
                    size = len(content)
                    if content != data[role] or digest != row["sha256"]:
                        d._fail("provider_output_invalid")
                rows.append({"role": role, "name": row["name"], "byte_count": size, "sha256": digest})
            digest = self._workspace.output_digest()
            if not self._broker.sealed or ack["output_sha256"] != digest:
                d._fail("provider_output_invalid")
            self.events.append({"stage": "sealed_readback_verified", "output_sha256": digest})
            result = {"run_id": self._run.run_id, "request_sha256": self._digest,
                      "output_sha256": digest, "artifacts": rows}
            self.close()
            self._state = "SEALED"
            return SealReceipt(d._canonical(result))
        except BaseException as error:
            self._failed(error)
            raise

    def _failed(self, error):
        self._state = "FAILED"
        try:
            self.close()
        except BaseException as cleanup:
            error.add_note("staging cleanup: " + repr(cleanup))

    def close(self):
        self._owned()
        errors = []
        if self._broker is not None and not self._broker.closed:
            try:
                self._broker.close()
            except BaseException as error:
                errors.append(error)
        if self._resource is not None and not self._resource._closed:
            resource = self._resource
            owned = [fd for fd in [resource._directory_fd, resource._mount_fd, resource._init_fd,
                     *resource._writers, *[row[0] for row in resource._artifacts.values()]] if fd is not None]
            try:
                resource.close()
                import errno
                for fd in owned:
                    try:
                        os.fstat(fd)
                    except OSError as error:
                        if error.errno != errno.EBADF:
                            raise
                        self.cleanup.append({"fd": fd, "errno": error.errno})
                    else:
                        raise RuntimeError("staging authority still open")
            except BaseException as error:
                errors.append(error)
        if errors:
            for other in errors[1:]:
                errors[0].add_note(repr(other))
            raise errors[0]

    def __enter__(self):
        self._owned()
        return self

    def __exit__(self, kind, value, traceback):
        try:
            self.close()
        except BaseException as cleanup:
            if value is None:
                raise
            value.add_note("staging cleanup: " + repr(cleanup))
