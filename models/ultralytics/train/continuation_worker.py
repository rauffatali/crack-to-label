"""Restore admitted Ultralytics 8.4.2 native state without path-based resume."""
import math

from core.trainer import training_run as d
from core.trainer.training_continuation import validate_output


def _matches(actual, expected, torch):
    """Compare the loaded state with the serialized state in its loaded dtype."""
    if torch.is_tensor(expected):
        return (torch.is_tensor(actual) and actual.shape == expected.shape
                and bool(torch.isfinite(expected).all()) and bool(torch.isfinite(actual).all())
                and torch.equal(actual, expected.to(device=actual.device, dtype=actual.dtype)))
    if isinstance(expected, dict):
        return isinstance(actual, dict) and actual.keys() == expected.keys() and all(
            _matches(actual[key], expected[key], torch) for key in expected)
    if type(expected) in (tuple, list):
        return type(actual) is type(expected) and len(actual) == len(expected) and all(
            _matches(a, b, torch) for a, b in zip(actual, expected, strict=True))
    return type(actual) is type(expected) and actual == expected


def continuation_trainer(base, checkpoint, *, source, target_epoch, torch, evidence):
    """Build one task-specific trainer using the already verified in-memory checkpoint.

    Native resume_training restores optimizer/scaler/EMA and the starting epoch.
    Avoid check_resume, which can load arbitrary historical paths and silently
    keep the old epoch target. The scheduler is recreated for the cumulative
    target by the pinned framework. This is not a bitwise-exact restart.
    """
    if (type(checkpoint) is not dict or type(checkpoint.get("epoch")) is not int
            or checkpoint["epoch"] + 1 != source["source_epoch"]
            or checkpoint.get("version") != source["ultralytics_version"]
            or checkpoint.get("ema") is None
            or type(checkpoint.get("updates")) is not int or checkpoint["updates"] <= 0
            or type(checkpoint.get("optimizer")) is not dict
            or not checkpoint["optimizer"].get("state")
            or type(checkpoint.get("scaler")) is not dict
            or type(checkpoint.get("train_args")) is not dict
            or checkpoint["train_args"].get("epochs") != source.get("source_target_epoch", source["source_epoch"])
            or type(checkpoint.get("best_fitness")) not in (int, float)
            or not math.isfinite(checkpoint["best_fitness"])):
        d._fail("provider_preflight_failed")
    saved = checkpoint["train_args"]
    # These are copied as scalars only, never used as file names or callbacks.
    for name in ("lr0", "warmup_bias_lr"):
        if type(saved.get(name)) not in (int, float) or not 0 <= saved[name] <= 1:
            d._fail("provider_preflight_failed")
    if saved.get("augmentations") is not None:
        d._fail("provider_preflight_failed")

    class AdmittedContinuationTrainer(base):
        def resume_training(self, ckpt):
            if ckpt is not None or evidence or self.epochs != target_epoch or self.start_epoch != 0:
                d._fail("provider_preflight_failed")
            # The newly admitted recipe must have the same effective settings.
            # Paths and the new cumulative epoch target are intentionally different.
            ignored = {"model", "data", "project", "name", "save_dir", "epochs", "resume"}
            current = vars(self.args)
            if {key: value for key, value in saved.items() if key not in ignored} != {
                    key: value for key, value in current.items() if key not in ignored}:
                d._fail("provider_preflight_failed")
            self.resume = True
            super().resume_training(checkpoint)
            optimizer = self.optimizer.state_dict()
            if (self.start_epoch != source["source_epoch"] or self.epochs != target_epoch
                    or not _matches(optimizer, checkpoint["optimizer"], torch)
                    or not _matches(self.scaler.state_dict(), checkpoint["scaler"], torch)
                    or self.ema.updates != checkpoint["updates"]
                    or not _matches(self.ema.ema.state_dict(), checkpoint["ema"].state_dict(), torch)
                    or self.best_fitness != checkpoint["best_fitness"]):
                d._fail("provider_output_invalid")
            evidence.update(source_checkpoint_sha256=source["checkpoint_sha256"],
                source_epoch=source["source_epoch"], target_epoch=target_epoch,
                optimizer_entries_restored=len(optimizer["state"]),
                ema_updates_restored=self.ema.updates, scaler_restored=True,
                scheduler_policy="reconstructed_for_total_epochs")
            if "dataset_expansion" in source:
                # The previous best belongs to the old training phase. Preserve
                # its checkpoint and evidence, but select a real best within
                # the new phase using the unchanged validation population.
                self.best_fitness = None
                evidence.update(dataset_policy="expanded_train_frozen_holdout",
                                best_fitness_policy="reset_for_expanded_phase")
            validate_output(source, evidence, target_epoch - source["source_epoch"])

    return AdmittedContinuationTrainer
