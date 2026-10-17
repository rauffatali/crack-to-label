"""OS observation capabilities never imply application ownership or permission to stop."""

from dataclasses import dataclass, field
import sys

from core.trainer import training_run as d


@dataclass(frozen=True, slots=True)
class ExecutorAvailability:
    native_identity_available: bool = False
    execution_enabled: bool = field(default=False, init=False)
    can_start_training: bool = field(default=False, init=False)
    launch_containment_verified: bool = field(default=False, init=False)


@dataclass(frozen=True, slots=True, repr=False)
class ClaimedIdentity:
    _encoded: bytes

    @classmethod
    def from_dict(cls, value):
        d._guard(value)
        d._worker(value)
        return cls(d._canonical(value))

    def to_dict(self):
        value = d._decode(self._encoded)
        d._worker(value)
        return value


def _backend():
    if sys.platform == "win32":
        from . import training_process_windows
        return training_process_windows
    if sys.platform == "linux":
        from . import training_process_linux
        return training_process_linux
    d._fail("executor_unavailable")


def availability():
    try:
        return ExecutorAvailability(native_identity_available=_backend()._supported())
    except (OSError, d.TrainingRunError):
        return ExecutorAvailability()


_TOKEN = object()


class VerifiedLiveIdentity:
    """Retains a stable native reference, deliberately exposing no signal method."""

    def __init__(self, token, backend, handle, identity):
        if token is not _TOKEN:
            d._fail("ownership_unverified")
        self._backend, self._handle, self._identity = backend, handle, identity

    def still_alive(self):
        if self._handle is None:
            d._fail("ownership_unverified")
        return self._backend._alive(self._handle)

    def close(self):
        if self._handle is not None:
            handle, self._handle = self._handle, None
            self._backend._close(handle)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def verify_live_identity(claim):
    if type(claim) is not ClaimedIdentity:
        d._fail("ownership_unverified")
    value = claim.to_dict()
    backend = _backend()
    expected_platform = "windows" if sys.platform == "win32" else "linux"
    if value["platform"] != expected_platform:
        d._fail("ownership_unverified")
    try:
        handle = backend._open_verified(value)
    except d.TrainingRunError:
        raise
    except (OSError, ValueError, UnicodeError):
        d._fail("ownership_unverified")
    return VerifiedLiveIdentity(_TOKEN, backend, handle, claim)
