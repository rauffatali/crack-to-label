"""Deterministic runner retirement invariants for bounded resource profiling."""

from __future__ import annotations

import threading
import time
import unittest
from types import SimpleNamespace

import torch

from gui.web.backend.session import SessionState
from models.base import BaseModelRunner, dispose_model_runner
from models.sam import SegmentAnythingModelRunner


class _DisposableRunner(BaseModelRunner):
    def __init__(self):
        descriptor = SimpleNamespace(name="fixture", supported_devices=("cpu",))
        super().__init__(descriptor, device="cpu")
        self._model = object()

    def load_weights(self, *_args):
        return None

    def predict(self, _image):
        return None


class _BlockingRunner:
    def __init__(self):
        self.started = threading.Event()
        self.release = threading.Event()
        self.disposed = 0

    def predict(self):
        self.started.set()
        self.release.wait(2)

    def dispose(self):
        self.disposed += 1


class RunnerResourceLifecycleTests(unittest.TestCase):
    def test_base_disposal_releases_model_reference(self):
        runner = _DisposableRunner()
        self.assertIsNotNone(runner._model)
        dispose_model_runner(runner)
        self.assertIsNone(runner._model)

    def test_sam_disposal_releases_predictors_processors_and_prompt_cache(self):
        runner = object.__new__(SegmentAnythingModelRunner)
        runner._model = object()
        runner._sam1_mask_generator = object()
        runner._sam1_predictor = object()
        runner._sam2_mask_generator = object()
        runner._sam2_predictor = object()
        runner._sam3_processor = object()
        runner._sam3_state = object()
        runner._sam3_state_image_id = "image"
        runner._last_set_image_key = "image"
        runner._pending_prompt_image_key = "image"
        runner._last_interactive_logit = torch.ones(1)
        runner._last_low_res_logits = [torch.ones(1)]

        runner.dispose()

        self.assertIsNone(runner._model)
        self.assertIsNone(runner._sam1_mask_generator)
        self.assertIsNone(runner._sam1_predictor)
        self.assertIsNone(runner._sam2_mask_generator)
        self.assertIsNone(runner._sam2_predictor)
        self.assertIsNone(runner._sam3_processor)
        self.assertIsNone(runner._sam3_state)
        self.assertIsNone(runner._last_interactive_logit)
        self.assertEqual(runner._last_low_res_logits, [])

    def test_dataset_reset_waits_for_active_inference_before_disposal(self):
        session = SessionState()
        runner = _BlockingRunner()
        session.ai_runner = runner
        session.ai_attempt_id = "attempt"
        lock = session.prediction_lock_for(runner)

        inference = threading.Thread(target=self._run_prediction, args=(lock, runner))
        inference.start()
        self.assertTrue(runner.started.wait(1))

        reset_done = threading.Event()
        reset = threading.Thread(target=self._reset, args=(session, reset_done))
        reset.start()
        time.sleep(0.05)
        self.assertFalse(reset_done.is_set())
        self.assertEqual(runner.disposed, 0)
        self.assertIsNone(session.ai_runner)
        self.assertIsNone(session.ai_attempt_id)

        runner.release.set()
        inference.join(1)
        reset.join(1)
        self.assertTrue(reset_done.is_set())
        self.assertEqual(runner.disposed, 1)
        self.assertEqual(session._ai_prediction_locks, {})

    def test_repeated_resets_dispose_each_runner_once_without_registry_growth(self):
        session = SessionState()
        runners = []
        for index in range(20):
            runner = _BlockingRunner()
            runners.append(runner)
            session.ai_runner = runner
            session.ai_attempt_id = f"attempt-{index}"
            session.prediction_lock_for(runner)
            session.reset()
            self.assertEqual(runner.disposed, 1)
            self.assertEqual(session._ai_prediction_locks, {})

    @staticmethod
    def _run_prediction(lock, runner):
        with lock:
            runner.predict()

    @staticmethod
    def _reset(session, done):
        session.reset()
        done.set()


if __name__ == "__main__":
    unittest.main()
