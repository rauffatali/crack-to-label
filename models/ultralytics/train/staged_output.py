"""Map a quiescent, supervisor-pinned Ultralytics output tree to broker roles."""

from contextlib import ExitStack, contextmanager
import csv
from dataclasses import dataclass
import io
import json
import math
import os
import re

from core.trainer import training_run as d
from core.trainer import training_runtime as runtime
from core.trainer import training_workspace as w
from .metric_consistency import verify_ap_mean


@dataclass(frozen=True, slots=True)
class StagedCheckpoint:
    role: str
    name: str
    fd: int


@dataclass(frozen=True, slots=True)
class StagedOutput:
    checkpoints: tuple[StagedCheckpoint, ...]
    metrics: bytes
    summary: bytes

    @property
    def checkpoint_name(self):
        return self.checkpoints[0].name

    @property
    def checkpoint_fd(self):
        return self.checkpoints[0].fd


METRIC_FIELD = re.compile(
    r"time|(?:train|val)/(?:box|cls|dfl|seg|sem)_loss|lr/pg[0-9]+|metrics/(?:precision|recall|mAP50(?:-95)?)\([BM]\)"
)


def _validate_observation(row, previous_time):
    for key, value in row.items():
        if key == "epoch" or value is None:
            continue
        if type(value) not in (int, float) or not 0 <= value < float("inf"):
            d._fail("provider_output_invalid")
        if key.startswith("metrics/") and value > 1:
            d._fail("provider_output_invalid")
    for task in ("B", "M"):
        # Training validation rounds to five decimal places before the six-significant-digit CSV write.
        verify_ap_mean(row.get(f"metrics/mAP50({task})"), row.get(f"metrics/mAP50-95({task})"),
                       tolerance=6e-6)
    elapsed = row.get("time")
    if elapsed is None:
        return previous_time
    if elapsed < previous_time:
        d._fail("provider_output_invalid")
    return elapsed


def read_epoch_metrics(data, epochs, *, historical=False):
    """Decode canonical rows while preserving unavailable observations."""
    rows = []
    previous_time = 0
    columns = None
    for epoch, encoded in enumerate(data.splitlines(keepends=True), 1):
        try:
            row = json.loads(encoded)
            if type(row) is not dict or d._canonical(row) + b"\n" != encoded:
                d._fail("provider_output_invalid")
        except (ValueError, RecursionError, UnicodeError):
            d._fail("provider_output_invalid")
        d._integer(row.get("epoch"), epoch, epoch)
        if columns is None:
            columns = row.keys()
        if row.keys() != columns or not 2 <= len(row) <= 64:
            d._fail("provider_output_invalid")
        accepted = {key: value for key, value in row.items() if key == "epoch" or METRIC_FIELD.fullmatch(key)}
        if not historical and accepted.keys() != row.keys():
            d._fail("provider_output_invalid")
        previous_time = _validate_observation(accepted, previous_time)
        rows.append(accepted)
    if len(rows) != epochs:
        d._fail("provider_output_invalid")
    return rows


def _metric_value(value):
    try:
        number = float(value)
    except ValueError:
        return None
    return number if math.isfinite(number) else None


def _metrics(raw, epochs, limit, *, scientific=False, epoch_offset=0):
    rows = csv.reader(io.StringIO(raw.decode("utf-8"), newline=""), strict=True)
    fields = [field.strip() for field in next(rows, [])]
    if (not fields or fields[0] != "epoch" or len(fields) < 2 or len(fields) > 64
            or any(not field or len(field) > 100 for field in fields) or len(set(fields)) != len(fields)):
        d._fail("provider_output_invalid")
    if scientific and any(not METRIC_FIELD.fullmatch(field) for field in fields[1:]):
        d._fail("provider_output_invalid")
    encoded = bytearray()
    completed = 0
    previous_time = 0
    for expected, row in enumerate(rows, 1):
        if expected > epochs or len(row) != len(fields):
            d._fail("provider_output_invalid")
        values = [float(row[0]), *(_metric_value(value) for value in row[1:])]
        if values[0] != expected + epoch_offset or (not scientific and any(value is None for value in values)):
            d._fail("provider_output_invalid")
        values_by_key = dict(zip(fields, [expected, *values[1:]]))
        if scientific:
            if row[0] != str(expected + epoch_offset):
                d._fail("provider_output_invalid")
            previous_time = _validate_observation(values_by_key, previous_time)
        record = d._canonical(values_by_key) + b"\n"
        if len(encoded) + len(record) > limit:
            d._fail("provider_quota_exceeded")
        encoded.extend(record)
        completed = expected
    if completed != epochs:
        d._fail("provider_output_invalid")
    return bytes(encoded)


@contextmanager
def open_staged_output(directory, *, epochs, role_limits, trusted_local=False, task=None, parent=None,
                       research_settings=None, continuation=None, class_plan=None, class_population=None):
    """Inspect fixed leaves after writer revocation, keeping the chosen file pinned.

    The caller owns quiescence and capacity admission. This function only reads.
    """
    if type(directory) is not runtime._Directory or (directory.fd is None and not trusted_local):
        d._fail("provider_preflight_failed")
    d._integer(epochs, 1, 500)
    scientific = task is not None
    resume = "resume" in role_limits
    if continuation is not None and (not resume or parent is not None):
        d._fail("provider_preflight_failed")
    if resume and (not scientific or not trusted_local):
        d._fail("provider_preflight_failed")
    roles = (("best", "last", "resume") if resume else ("best", "last")) if scientific else ("checkpoint",)
    d._fields(role_limits, (*roles, "metrics", "summary"))
    if scientific and task not in ("detect", "segment"):
        d._fail("provider_output_invalid")
    for limit in role_limits.values():
        d._integer(limit, 1, w.MAX_BYTES)
    with ExitStack() as stack:
        try:
            allowed = {"args.yaml", "results.csv", "weights"}
            if scientific and "training-result.json" in w._names(directory):
                allowed.add("training-result.json")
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
            allowed_weights = {"last.pt", "best.pt", "resume.pt"} if resume else {"last.pt", "best.pt"}
            if (not names or (not scientific and "last.pt" not in names) or not names <= allowed_weights
                    or resume and not {"last.pt", "resume.pt"} <= names):
                d._fail("provider_output_invalid")
            selected = "best.pt" if "best.pt" in names else "last.pt"
            observed = {}
            for name in sorted(names):
                fd = stack.enter_context(weights.file(name, os.O_RDONLY))
                info = os.fstat(fd)
                if info.st_dev != device:
                    d._fail("provider_output_invalid")
                role = name.removesuffix(".pt") if scientific else "checkpoint"
                if not 0 < info.st_size <= role_limits[role]:
                    d._fail("provider_quota_exceeded")
                observed[name] = (fd, info)
            metrics = _metrics(w._read(directory, "results.csv", role_limits["metrics"]),
                               epochs, role_limits["metrics"], scientific=scientific,
                               epoch_offset=continuation["source_epoch"] if continuation else 0)
            if scientific:
                summary = _summary(directory, allowed, names, epochs, task, parent, research_settings,
                                   resume=resume, continuation=continuation, summary_limit=role_limits["summary"],
                                   metrics=metrics, class_plan=class_plan, class_population=class_population)
                checkpoints = tuple(StagedCheckpoint(name.removesuffix(".pt"), name, observed[name][0])
                                    for name in sorted(names))
            else:
                summary = {"schema_version": 1, "completed_epochs": epochs, "checkpoint_selection": selected}
                checkpoints = (StagedCheckpoint("checkpoint", selected, observed[selected][0]),)
            summary = d._canonical(summary) + b"\n"
            if len(summary) > role_limits["summary"]:
                d._fail("provider_quota_exceeded")
        except (OSError, UnicodeError, csv.Error, ValueError) as error:
            if isinstance(error, d.TrainingRunError):
                raise
            d._fail("provider_output_invalid")
        yield StagedOutput(checkpoints, metrics, summary)
        for name, (fd, before) in observed.items():
            after = weights.same_file(name, fd)
            if (after.st_size, after.st_mtime_ns, after.st_ctime_ns) != (
                    before.st_size, before.st_mtime_ns, before.st_ctime_ns):
                d._fail("provider_output_invalid")
        if w._names(weights) != names or w._names(directory) != allowed:
            d._fail("provider_output_invalid")

def _summary(directory, allowed, names, epochs, task, parent, research_settings, *, resume=False, continuation=None,
             summary_limit=16384, metrics=None, class_plan=None, class_population=None):
    from core.trainer.training_initialization import validate_parent_output
    from core.trainer.training_research_settings import validate_effective

    observations = {"best": None, "last": None}
    duration = optimizer_steps = None
    settings = None
    evidence = continuation_evidence = None
    class_evidence = None
    from core.trainer.training_continuation import validate_output
    target_epoch = epochs + (continuation["source_epoch"] if continuation else 0)
    if resume and "training-result.json" not in allowed:
        d._fail("provider_output_invalid")
    if "training-result.json" in allowed:
        metadata = d._decode(w._read(directory, "training-result.json", max(2048, summary_limit)))
        if type(metadata) is not dict:
            d._fail("provider_output_invalid")
        if "class_validation" in metadata:
            class_evidence = metadata.pop("class_validation")
            if type(class_evidence) is not dict:
                d._fail("provider_output_invalid")
        if len(d._canonical(metadata)) > 2048:
            d._fail("provider_quota_exceeded")
        fields = ("checkpoint_epochs", "duration_ms", "optimizer_steps", "settings")
        if resume:
            fields += ("resume_epoch",)
        if continuation is not None:
            fields += ("continuation",)
        d._fields(metadata, (*fields, "parent_checkpoint") if parent is not None else fields)
        if resume:
            d._integer(metadata["resume_epoch"], target_epoch, target_epoch)
        continuation_evidence = metadata.get("continuation")
        validate_output(continuation, continuation_evidence, epochs)
        evidence = metadata.get("parent_checkpoint")
        duration, optimizer_steps = metadata["duration_ms"], metadata["optimizer_steps"]
        d._integer(duration, 0, 86400000)
        d._integer(optimizer_steps, 1, 10000000)
        settings = metadata["settings"]
        observations = metadata["checkpoint_epochs"]
    if settings is not None or research_settings is not None:
        validate_effective(settings, research_settings)
    validate_checkpoint_epochs(observations, {name.removesuffix(".pt") for name in names if name != "resume.pt"}, epochs)
    if resume and observations["last"] != epochs:
        d._fail("provider_output_invalid")
    validate_parent_output(parent, evidence, settings=research_settings)
    summary = {"schema_version": 2, "completed_epochs": epochs, "checkpoint_epochs": observations,
            "duration_ms": duration, "optimizer_steps": optimizer_steps, "effective_settings": settings,
            **({"resume_state": {"format": "ultralytics-native-v1", "epoch": target_epoch}} if resume else {}),
            **({"continuation": continuation_evidence} if continuation is not None else {}),
            **({"parent_checkpoint": evidence} if parent is not None else {}),
            "checkpoint_selection": {"framework": "ultralytics", "framework_version": "8.4.2",
                                     "fitness": ["box_map50_95", "mask_map50_95"] if task == "segment"
                                     else ["box_map50_95"], "ties": "latest"}}
    if class_evidence is not None:
        from .training_class_metrics import fit_validation, project_validation
        if class_plan is None or class_population is None:
            d._fail("provider_output_invalid")
        project_validation(class_evidence, plan=class_plan, observations=read_epoch_metrics(metrics, epochs),
                           checkpoint_epochs=observations, segmentation=task == "segment",
                           population=class_population() if "status" not in class_evidence else None)
        summary = fit_validation(summary, class_evidence, summary_limit, newline=True)
    return summary


def validate_checkpoint_epochs(observations, roles, epochs):
    d._fields(observations, ("best", "last"))
    if not roles:
        d._fail("provider_output_invalid")
    for role, epoch in observations.items():
        if epoch is not None:
            d._integer(epoch, 1, epochs)
            if role not in roles or (role == "last" and epoch != epochs):
                d._fail("provider_output_invalid")
