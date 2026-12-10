"""Translate pinned Ultralytics callbacks into advisory integer observations."""

import math
import time

from core.trainer.training_live_monitor import METRIC_SCALE, MAX_LOSS, LOSS_KEYS, SCORE_KEYS

_KEYS = {f"train/{key}": key for key in LOSS_KEYS}
for suffix, task in (("B", "box"), ("M", "mask")):
    for source, target in (("precision", "precision"), ("recall", "recall"),
                           ("mAP50", "map50"), ("mAP50-95", "map50_95")):
        _KEYS[f"metrics/{source}({suffix})"] = f"{task}_{target}"


def _metrics(trainer):
    try:
        values = {**trainer.label_loss_items(trainer.tloss), **(trainer.metrics or {})}
    except (AttributeError, TypeError, ValueError, OverflowError):
        return {}
    result = {}
    for key, raw in values.items():
        target = _KEYS.get(key)
        if target is None or isinstance(raw, bool):
            continue
        try:
            value = float(raw)
        except (TypeError, ValueError, OverflowError):
            continue
        limit = 1 if target in SCORE_KEYS else MAX_LOSS / METRIC_SCALE
        if math.isfinite(value) and 0 <= value <= limit:
            result[target] = round(value * METRIC_SCALE)
    return result


class TrainingObservations:
    def __init__(self, emit, cancelled, *, clock=time.monotonic, epoch_offset=0):
        self.emit, self.cancelled, self.clock = emit, cancelled, clock
        self.started = clock()
        self.epoch_offset = epoch_offset
        self.epoch = self.batch = self.batches = self.last_epoch = 0
        self.phase = None

    def _record(self, phase, *, force=True, metrics=None):
        self.phase = phase
        self.emit({"phase": phase, "epoch": self.epoch,
                   "batch": self.batch if phase == "training" else 0,
                   "batches": self.batches if phase == "training" else 0,
                   "elapsed_ms": max(0, int((self.clock() - self.started) * 1000)),
                   "metrics": metrics or {}}, force=force)
        self.cancelled()

    def initialize(self):
        self._record("initializing")

    def epoch_start(self, trainer):
        self.epoch = int(trainer.epoch) + 1 - self.epoch_offset
        self.batch, self.batches = 0, len(trainer.train_loader)
        self._record("training")

    def batch_end(self, _trainer):
        self.batch += 1
        self._record("training", force=False)

    def validation_start(self, validator):
        if validator.training:
            self._record("validation")
        else:
            self.finalize()

    def validation_batch_end(self, _validator):
        self.cancelled()

    def validation_end(self, validator):
        if validator.training:
            # Validation is ending; the framework next writes metrics and checkpoints.
            self._record("saving")

    def epoch_end(self, trainer):
        epoch = int(trainer.epoch) + 1 - self.epoch_offset
        if epoch <= self.last_epoch:
            return  # Ultralytics also fires on_fit_epoch_end during final best-checkpoint validation.
        self.last_epoch = epoch
        self._record("epoch_complete", metrics=_metrics(trainer))

    def finalize(self, _trainer=None):
        if self.phase != "finalizing":
            self._record("finalizing")
