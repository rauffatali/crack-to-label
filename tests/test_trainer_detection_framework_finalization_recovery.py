"""Regression tests for late Ultralytics detection checkpoint reload failures."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

from core.models.train.ultralytics.model_loading import (
    install_detection_framework_finalization_recovery,
    recoverable_detection_framework_finalization_failure,
)


class _FakeModel:
    def __init__(self, trainer, exc: BaseException | None = None):
        self.trainer = trainer
        self._exc = exc

    def train(self, *_args, **_kwargs):
        if self._exc is not None:
            raise self._exc
        return {"ok": True}


class DetectionFrameworkFinalizationRecoveryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory()
        self.root = Path(self.tempdir.name)
        self.last = self.root / "last.pt"
        self.best = self.root / "best.pt"
        self.last.write_bytes(b"last-checkpoint")
        self.best.write_bytes(b"best-checkpoint")

    def tearDown(self) -> None:
        self.tempdir.cleanup()

    def _trainer(self, *, epoch: int = 49, epochs: int = 50, metrics=None):
        return SimpleNamespace(
            epoch=epoch,
            args=SimpleNamespace(epochs=epochs),
            last=self.last,
            best=self.best,
            metrics=metrics or {
                "metrics/precision(B)": 0.81,
                "metrics/recall(B)": 0.78,
                "metrics/mAP50(B)": 0.84,
                "metrics/mAP50-95(B)": 0.61,
            },
            validator=None,
        )

    def test_completed_detection_run_recovers_late_file_not_found(self) -> None:
        model = _FakeModel(self._trainer(), FileNotFoundError("late framework reload"))
        install_detection_framework_finalization_recovery(model)

        result = model.train()

        self.assertEqual(result, model.trainer.metrics)
        recovery = getattr(model, "_ctl_framework_finalization_recovery")
        self.assertTrue(recovery["recovered"])
        self.assertEqual(recovery["completed_epochs"], 50)
        self.assertEqual(recovery["expected_epochs"], 50)
        self.assertEqual(recovery["task"], "detect")

    def test_premature_file_not_found_is_not_recovered(self) -> None:
        model = _FakeModel(self._trainer(epoch=20), FileNotFoundError("mid-training"))
        install_detection_framework_finalization_recovery(model)
        with self.assertRaises(FileNotFoundError):
            model.train()

    def test_missing_last_checkpoint_is_not_recovered(self) -> None:
        self.last.unlink()
        trainer = self._trainer()
        self.assertIsNone(
            recoverable_detection_framework_finalization_failure(
                _FakeModel(trainer),
                FileNotFoundError("late reload"),
            )
        )

    def test_missing_required_metrics_is_not_recovered(self) -> None:
        trainer = self._trainer(metrics={"metrics/precision(B)": 0.8})
        self.assertIsNone(
            recoverable_detection_framework_finalization_failure(
                _FakeModel(trainer),
                FileNotFoundError("late reload"),
            )
        )

    def test_unrelated_exception_is_not_recovered(self) -> None:
        trainer = self._trainer()
        self.assertIsNone(
            recoverable_detection_framework_finalization_failure(
                _FakeModel(trainer),
                RuntimeError("not a file error"),
            )
        )


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
