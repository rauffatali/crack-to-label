"""Bounded live observations; never part of the durable run or artifact authority."""

from contextlib import contextmanager
from copy import deepcopy
import threading
import time

from . import training_run as d

METRIC_SCALE = 1_000_000
LOSS_KEYS = frozenset(("box_loss", "cls_loss", "dfl_loss", "seg_loss", "sem_loss"))
SCORE_KEYS = frozenset(f"{task}_{metric}" for task in ("box", "mask")
                       for metric in ("precision", "recall", "map50", "map50_95"))
PHASES = frozenset(("initializing", "training", "validation", "saving",
                    "epoch_complete", "finalizing"))
MAX_BATCHES = 10_000
MAX_LOSS = 1_000_000 * METRIC_SCALE
MAX_ACTIVITY = 60


def enabled(execution):
    """Only the versioned local research training profile emits rich telemetry."""
    from .training_capacity import local_research
    return local_research(execution) and "evaluation" not in execution


def validate_sample(value, *, completed, total, duration_seconds, previous_epoch, previous_elapsed, previous=None):
    d._fields(value, ("phase", "epoch", "batch", "batches", "elapsed_ms", "metrics"))
    phase = value["phase"]
    if type(phase) is not str or phase not in PHASES:
        d._fail("worker_protocol_mismatch")
    d._integer(value["epoch"], 0, total)
    d._integer(value["batches"], 0, MAX_BATCHES)
    d._integer(value["batch"], 0, value["batches"])
    d._integer(value["elapsed_ms"], previous_elapsed, duration_seconds * 1000)
    epoch, batches, metrics = value["epoch"], value["batches"], value["metrics"]
    if type(metrics) is not dict or not set(metrics) <= LOSS_KEYS | SCORE_KEYS:
        d._fail("worker_protocol_mismatch")
    for key, metric in metrics.items():
        d._integer(metric, 0, MAX_LOSS if key in LOSS_KEYS else METRIC_SCALE)
    if phase != "epoch_complete" and metrics:
        d._fail("worker_protocol_mismatch")
    if phase == "training":
        if epoch != completed + 1 or not batches:
            d._fail("worker_protocol_mismatch")
    elif batches:
        d._fail("worker_protocol_mismatch")
    if phase == "initializing" and (epoch != 0 or completed != 0):
        d._fail("worker_protocol_mismatch")
    if phase in ("validation", "saving", "epoch_complete") and (epoch != completed or not epoch):
        d._fail("worker_protocol_mismatch")
    if phase == "epoch_complete" and epoch <= previous_epoch:
        d._fail("worker_protocol_mismatch")
    if phase == "finalizing" and not epoch == completed == total:
        d._fail("worker_protocol_mismatch")
    if previous is not None:
        order = ("initializing", "training", "validation", "saving", "epoch_complete", "finalizing")
        if epoch < previous["epoch"] or (epoch == previous["epoch"] and
                order.index(phase) < order.index(previous["phase"])):
            d._fail("worker_protocol_mismatch")
        if (phase == previous["phase"] == "training" and epoch == previous["epoch"]
                and (batches != previous["batches"] or value["batch"] < previous["batch"])):
            d._fail("worker_protocol_mismatch")


# The key includes the private owner identity. The passive reader must first
# obtain the exact durable run from its scoped store. No credentials leave this module.
_LOCK = threading.Lock()
_ACTIVE = {}


def _key(run):
    value = run.to_dict()
    launch = value["launch"]
    if value["execution_kind"] != d.PROVIDER_KIND or not launch or "evaluation" in value:
        return None
    return (value["store_id"], value["scope_id"], value["run_id"],
            launch["nonce"], launch["controller_id"])


class _Monitor:
    def __init__(self, run):
        self._revision = run.revision
        self._started = self._updated = time.monotonic()
        self._latest = None
        self._epochs = []
        self._activity = []

    def publish(self, sample, revision=None):
        with _LOCK:
            self._record(deepcopy(sample), revision)

    def _record(self, sample, revision):
        if revision is not None:
            self._revision = revision
        self._updated = time.monotonic()
        previous = self._latest
        self._latest = sample
        if sample["phase"] == "epoch_complete":
            self._epochs.append({key: deepcopy(sample[key]) for key in ("epoch", "elapsed_ms", "metrics")})
        if previous is None or (previous["phase"], previous["epoch"]) != (sample["phase"], sample["epoch"]):
            self._activity.append({key: sample[key] for key in ("phase", "epoch", "elapsed_ms")})
            self._activity = self._activity[-MAX_ACTIVITY:]

    def verifying(self, run):
        with _LOCK:
            elapsed = max(self._latest["elapsed_ms"] if self._latest else 0,
                          int((time.monotonic() - self._started) * 1000))
            self._record({"phase": "verifying", "epoch": d.provider_total(run.to_dict()),
                          "batch": 0, "batches": 0, "elapsed_ms": elapsed, "metrics": {}}, run.revision)

    def snapshot(self):
        return {"latest": deepcopy(self._latest), "epochs": deepcopy(self._epochs),
                "activity": deepcopy(self._activity),
                "age_ms": max(0, int((time.monotonic() - self._updated) * 1000))}


@contextmanager
def observe_run(run):
    key = _key(run)
    monitor = _Monitor(run)
    if key is None:
        raise ValueError("Live monitor requires an admitted training run.")
    with _LOCK:
        _ACTIVE[key] = monitor
    try:
        yield monitor
    finally:
        with _LOCK:
            if _ACTIVE.get(key) is monitor:
                del _ACTIVE[key]


def snapshot_for(run):
    if run.state not in ("RUNNING", "CANCEL_REQUESTED"):
        return None
    with _LOCK:
        monitor = _ACTIVE.get(_key(run))
        # A read racing a durable revision must not combine mismatched observations.
        if monitor is None or monitor._revision > run.revision:
            return None
        return monitor.snapshot()
