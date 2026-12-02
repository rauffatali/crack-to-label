"""Map a quiescent, supervisor-pinned Ultralytics output tree to broker roles."""

from contextlib import ExitStack, contextmanager
import csv
from dataclasses import dataclass
import io
import math
import os

from core.trainer import training_run as d
from core.trainer import training_runtime as runtime
from core.trainer import training_workspace as w


@dataclass(frozen=True, slots=True)
class StagedOutput:
    checkpoint_name: str
    checkpoint_fd: int
    checkpoint_bytes: int
    metrics: bytes
    summary: bytes


def _metrics(raw, epochs, limit):
    rows = csv.reader(io.StringIO(raw.decode("utf-8"), newline=""), strict=True)
    fields = [field.strip() for field in next(rows, [])]
    if (not fields or fields[0] != "epoch" or len(fields) < 2 or len(fields) > 64
            or any(not field or len(field) > 100 for field in fields) or len(set(fields)) != len(fields)):
        d._fail("provider_output_invalid")
    encoded = bytearray()
    completed = 0
    for expected, row in enumerate(rows, 1):
        if expected > epochs or len(row) != len(fields):
            d._fail("provider_output_invalid")
        values = [float(value) for value in row]
        if values[0] != expected or not all(math.isfinite(value) for value in values):
            d._fail("provider_output_invalid")
        record = d._canonical(dict(zip(fields, [expected, *values[1:]]))) + b"\n"
        if len(encoded) + len(record) > limit:
            d._fail("provider_quota_exceeded")
        encoded.extend(record)
        completed = expected
    if completed != epochs:
        d._fail("provider_output_invalid")
    return bytes(encoded)


@contextmanager
def open_staged_output(directory, *, epochs, role_limits, trusted_local=False):
    """Inspect fixed leaves after writer revocation, keeping the chosen file pinned.

    The caller owns quiescence and capacity admission. This function only reads.
    """
    if type(directory) is not runtime._Directory or (directory.fd is None and not trusted_local):
        d._fail("provider_preflight_failed")
    d._integer(epochs, 1, 500)
    d._fields(role_limits, ("checkpoint", "metrics", "summary"))
    for limit in role_limits.values():
        d._integer(limit, 1, w.MAX_BYTES)
    with ExitStack() as stack:
        try:
            allowed = {"args.yaml", "results.csv", "weights"}
            if w._names(directory) != allowed:
                d._fail("provider_output_invalid")
            # Validate generated configuration as an ordinary bounded file without parsing it.
            with directory.file("args.yaml", os.O_RDONLY) as config_fd:
                if os.fstat(config_fd).st_size > 65536:
                    d._fail("provider_quota_exceeded")
            weights = stack.enter_context(directory.child("weights"))
            device = int(directory.identity["device"])
            if int(weights.identity["device"]) != device:
                d._fail("provider_output_invalid")
            names = w._names(weights)
            if "last.pt" not in names or not names <= {"last.pt", "best.pt"}:
                d._fail("provider_output_invalid")
            selected = "best.pt" if "best.pt" in names else "last.pt"
            observed = {}
            for name in sorted(names):
                fd = stack.enter_context(weights.file(name, os.O_RDONLY))
                info = os.fstat(fd)
                if info.st_dev != device:
                    d._fail("provider_output_invalid")
                if not 0 < info.st_size <= role_limits["checkpoint"]:
                    d._fail("provider_quota_exceeded")
                observed[name] = (fd, info)
            metrics = _metrics(w._read(directory, "results.csv", role_limits["metrics"]),
                               epochs, role_limits["metrics"])
            summary = d._canonical({"schema_version": 1, "completed_epochs": epochs,
                                    "checkpoint_selection": selected}) + b"\n"
            if len(summary) > role_limits["summary"]:
                d._fail("provider_quota_exceeded")
        except (OSError, UnicodeError, csv.Error, ValueError) as error:
            if isinstance(error, d.TrainingRunError):
                raise
            d._fail("provider_output_invalid")
        checkpoint, info = observed[selected]
        yield StagedOutput(selected, checkpoint, info.st_size, metrics, summary)
        for name, (fd, before) in observed.items():
            after = weights.same_file(name, fd)
            if (after.st_size, after.st_mtime_ns, after.st_ctime_ns) != (
                    before.st_size, before.st_mtime_ns, before.st_ctime_ns):
                d._fail("provider_output_invalid")
        if w._names(weights) != names or w._names(directory) != allowed:
            d._fail("provider_output_invalid")
