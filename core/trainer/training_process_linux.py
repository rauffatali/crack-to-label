"""Linux birth identities and retained pidfds; no PID-based signaling or launch."""

import os
import select
import signal
import sys

from core.trainer import training_run as d


def _parse_stat(encoded, pid):
    if type(encoded) is not bytes or len(encoded) > 8192:
        d._fail("ownership_unverified")
    try:
        prefix, rest = encoded.rsplit(b")", 1)
        actual, comm = prefix.split(b" (", 1)
        fields = rest.split()
        if int(actual) != pid or not comm or len(fields) < 20:
            d._fail("ownership_unverified")
        ticks = fields[19].decode("ascii")
        d._decimal(ticks, 1, 2 ** 64 - 1)
        return ticks
    except (ValueError, UnicodeError, d.TrainingRunError):
        d._fail("ownership_unverified")


def _read(path, limit):
    with open(path, "rb") as stream:
        value = stream.read(limit + 1)
    if len(value) > limit:
        d._fail("ownership_unverified")
    return value


def _identity(pid):
    value = {"platform": "linux", "pid": pid,
        "boot_id": _read("/proc/sys/kernel/random/boot_id", 64).decode("ascii").strip(),
        "start_ticks": _parse_stat(_read(f"/proc/{pid}/stat", 8192), pid)}
    d._worker(value)
    return value


def _alive(fd):
    poll = select.poll()
    poll.register(fd, select.POLLIN)
    return not poll.poll(0)


def _supported():
    return (sys.platform == "linux" and callable(getattr(os, "pidfd_open", None))
            and callable(getattr(signal, "pidfd_send_signal", None)))


def _open_verified(expected):
    if not _supported():
        d._fail("executor_unavailable")
    fd = os.pidfd_open(expected["pid"], 0)
    try:
        if _identity(expected["pid"]) != expected or not _alive(fd):
            d._fail("ownership_unverified")
        if _identity(expected["pid"]) != expected or not _alive(fd):
            d._fail("ownership_unverified")
        return fd
    except BaseException:
        os.close(fd)
        raise


def _close(fd):
    os.close(fd)
