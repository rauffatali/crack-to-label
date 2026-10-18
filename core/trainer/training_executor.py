"""Private capability-bound fixed probe launcher; no lifecycle mutation authority."""

from contextlib import contextmanager
from functools import wraps
import math
import os
from pathlib import Path
import sys
import tempfile
import threading
import time

from core.trainer import training_executor_protocol as p
from core.trainer import training_run as d


_TOKEN = object()
READY_SECONDS = 10.0
ADMISSION_SECONDS = 30.0
RESULT_SECONDS = 5.0
LIFETIME_SECONDS = 60.0
STDERR_LIMIT = 16384


def _deadline(value):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError("invalid deadline")
    if value <= time.monotonic():
        raise TimeoutError("probe deadline")
    return value


def _cleanup_on_failure(method):
    @wraps(method)
    def guarded(self, *args, **kwargs):
        try:
            return method(self, *args, **kwargs)
        except BaseException:
            if self._thread == threading.get_ident():
                self.close()
            raise
    return guarded


class _FixtureCapability:
    def __init__(self, token):
        if token is not _TOKEN:
            raise TypeError("private disposable capability required")
        self.active = True
        self.used = False
        self.thread = threading.get_ident()
        self.child = None
        self.native = None
        self.pending_creation = False

    def _consume(self):
        if not self.active or self.used or self.thread != threading.get_ident():
            raise TypeError("inactive disposable capability")
        self.used = True
        self.pending_creation = True


class _CreationBoundary:
    def __init__(self, runtime, deadline):
        self.runtime, self.deadline = runtime, deadline
        self.rejected = self.attempted = False
        self.token = object()

    def enter(self):
        try:
            _deadline(self.deadline)
        except TimeoutError:
            self.rejected = True
            raise
        self.attempted = True


def _creation_absent(runtime):
    boundary = getattr(runtime, "_creation_boundary", None)
    return (type(boundary) is _CreationBoundary and boundary.runtime is runtime
            and boundary.rejected and not boundary.attempted
            and runtime.native is None and runtime.child is None)


def _authorize_creation(runtime):
    from core.trainer.training_runtime import VerifiedRuntime
    if type(runtime) is VerifiedRuntime:
        runtime._authorize_creation()
        boundary = getattr(runtime, "_creation_boundary", None)
        if type(boundary) is _CreationBoundary and boundary.runtime is runtime:
            # Both backends call this before allocating any native resources.
            boundary.enter()
        return
    if (type(runtime) is not _FixtureCapability or not runtime.active or not runtime.used
            or not runtime.pending_creation or runtime.thread != threading.get_ident()):
        raise TypeError("single-use disposable creation authority required")
    runtime.pending_creation = False


@contextmanager
def _disposable_fixture():
    """Mint authority only for one inert worker in an owned, pinned test scope."""
    with tempfile.TemporaryDirectory(prefix="ctl-probe-") as root:
        if sys.platform == "win32":
            from core.trainer.training_process_windows import _pin_directory
            pin = _pin_directory(Path(root))
        elif sys.platform == "linux":
            @contextmanager
            def pin_directory():
                fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
                try:
                    yield fd
                finally:
                    os.close(fd)
            pin = pin_directory()
        else:
            d._fail("executor_unavailable")
        with pin:
            cap = _FixtureCapability(_TOKEN)
            try:
                yield cap
            finally:
                cap.active = False
                if cap.child is not None:
                    cap.child.close()
                elif cap.native is not None:
                    cap.native.close()


def _worker_command():
    worker = Path(__file__).with_name("training_probe_worker.py").resolve(strict=True)
    executable = Path(sys.executable).resolve(strict=True)
    if not worker.is_file() or not executable.is_file():
        d._fail("executor_unavailable")
    return [str(executable), "-I", "-S", "-B", "-u", str(worker)]


def _spawn(*, runtime, bootstrap, deadline):
    """Create in a positively owned disposable fixture only."""
    if type(runtime) is not _FixtureCapability:
        raise TypeError("disposable capability required")
    return _launch(runtime, bootstrap, deadline, verified=False)


def _spawn_verified(*, runtime, bootstrap, deadline):
    from core.trainer.training_runtime import VerifiedRuntime
    if type(runtime) is not VerifiedRuntime:
        raise TypeError("VerifiedRuntime required")
    return _launch(runtime, bootstrap, deadline, verified=True)


def _launch(runtime, bootstrap, deadline, *, verified):
    if type(bootstrap) is not p.Bootstrap:
        raise TypeError("Bootstrap required")
    p.Bootstrap.decode(bootstrap._encoded)
    deadline = min(_deadline(deadline), time.monotonic() + READY_SECONDS)
    command = _worker_command()
    if verified:
        runtime._consume(bootstrap)
        runtime._creation_boundary = _CreationBoundary(runtime, deadline)
    else:
        runtime._consume()
    if sys.platform == "win32":
        from core.trainer import training_launch_windows as native
    elif sys.platform == "linux":
        from core.trainer import training_launch_linux as native
    else:
        d._fail("executor_unavailable")
    if verified:
        boundary = runtime._creation_boundary
        try:
            created = native._create(command, deadline, runtime=runtime,
                                     _creation_token=boundary.token)
        except TimeoutError as error:
            verify = getattr(native, "_is_preallocation_deadline", None)
            if verify is not None and verify(error, runtime, deadline, boundary.token):
                boundary.rejected, boundary.attempted = True, False
            raise
    else:
        created = native._create(command, deadline, runtime=runtime)
    try:
        child = OwnedChild(_TOKEN, created, bootstrap)
    except BaseException:
        created.close()
        raise
    runtime.child = child
    try:
        child._native.write(bootstrap.frame(), deadline)
        child.receive(deadline=deadline, expected="ready")
        return child
    except BaseException:
        child.close()
        raise


class OwnedChild:
    """Owns only references returned by creation, never an observed PID claim."""

    def __init__(self, token, native, bootstrap):
        if token is not _TOKEN:
            raise TypeError("native creation required")
        self._native = native
        self._protocol = p.Protocol(bootstrap)
        self._decoder = p.FrameDecoder()
        self._queue = []
        self._hard = time.monotonic() + LIFETIME_SECONDS
        self._phase_deadline = min(self._hard, time.monotonic() + ADMISSION_SECONDS)
        self._closed = False
        self._thread = threading.get_ident()
        self.creation_identity = native.identity.copy()
        self.identity = native.identity.copy()
        self.exit_code = None

    def _limit(self, deadline):
        if self._thread != threading.get_ident():
            raise RuntimeError("child belongs to its creation thread")
        if self._closed:
            raise ValueError("closed child")
        return _deadline(min(_deadline(deadline), self._hard, self._phase_deadline))

    @_cleanup_on_failure
    def receive(self, *, deadline, expected):
        deadline = self._limit(deadline)
        while not self._queue:
            chunk = self._native.read(4096, deadline)
            if not chunk:
                self._decoder.eof()
                self._protocol.eof()
                raise EOFError("probe EOF")
            self._queue.extend(self._decoder.feed(chunk))
        value = self._queue.pop(0)
        payload = self._protocol.accept(p.WORKER, d._canonical(value))
        if value["kind"] != expected:
            d._fail("worker_protocol_mismatch")
        if expected == "ready":
            self._native.verify_worker(payload["worker_identity"])
            self.identity = payload["worker_identity"].copy()
        return payload

    def _send(self, kind, payload, deadline):
        self._native.write(self._protocol.encode(p.CONTROLLER, kind, payload), self._limit(deadline))

    @_cleanup_on_failure
    def _admit(self, *, admission_revision, deadline):
        self._send("admit", {"admission_revision": admission_revision}, deadline)
        self._phase_deadline = min(self._hard, time.monotonic() + RESULT_SECONDS)
        return self.receive(deadline=deadline, expected="admitted_ack")

    @_cleanup_on_failure
    def _result(self, *, deadline):
        self.receive(deadline=deadline, expected="progress")
        result = self.receive(deadline=deadline, expected="result")
        self._finish(deadline)
        return result

    def _finish(self, deadline):
        deadline = self._limit(deadline)
        if self._queue or self._native.read(4096, deadline):
            d._fail("worker_protocol_mismatch")
        self._decoder.eof()
        self._protocol.eof()
        self.exit_code = self._native.wait(deadline)
        if self.exit_code != 0:
            d._fail("worker_exit_nonzero")

    def close(self):
        if self._thread != threading.get_ident():
            raise RuntimeError("child belongs to its creation thread")
        if self._closed:
            return
        if self._native.closed:
            self._closed = True
            self.exit_code = self._native.exit_code
            return
        try:
            if self._native.alive():
                try:
                    end = min(self._hard, time.monotonic() + 1)
                    self._send("cancel", {}, end)
                    # Cancellation may cross an in-flight result. Cessation is native proof.
                    self._native.wait(end)
                except Exception:
                    pass
            self._native.close()
            self.exit_code = self._native.exit_code
        finally:
            self._closed = self._native.closed

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
