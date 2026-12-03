"""Focused tests for runner-scoped inference serialization and cleanup."""

import gc
import threading
import time
import unittest
import weakref
from types import SimpleNamespace

from gui.web.backend.api import ai as ai_api
from gui.web.backend.api.ai import _dispose_runner, _load_model_thread
from gui.web.backend.session import SessionState


class Runner:
    def __init__(self):
        self.active = 0
        self.maximum = 0
        self.cleaned = 0
        self.started = threading.Event()
        self.release = threading.Event()

    def predict(self, _image):
        self.active += 1
        self.maximum = max(self.maximum, self.active)
        self.started.set()
        self.release.wait(2)
        self.active -= 1
        return object()

    def prompt_predict(self, _image, _prompt):
        return self.predict(_image)

    def close(self):
        self.cleaned += 1


class RunnerConcurrencyTests(unittest.TestCase):
    def test_same_runner_lock_serializes_predictions(self):
        state = SessionState()
        runner = Runner()
        state.ai_runner = runner
        state.ai_attempt_id = "attempt"
        lock = state.prediction_lock_for(runner)
        results = []

        def invoke():
            with lock:
                results.append(runner.predict(None))

        first = threading.Thread(target=invoke)
        second = threading.Thread(target=invoke)
        first.start()
        self.assertTrue(runner.started.wait(1))
        second.start()
        time.sleep(0.05)
        self.assertEqual(runner.maximum, 1)
        runner.release.set()
        first.join(1)
        second.join(1)
        self.assertEqual(len(results), 2)
        self.assertEqual(runner.maximum, 1)

    def test_replacement_cleans_previous_runner(self):
        state = SessionState()
        old = Runner()
        new = Runner()
        state.ai_runner = old
        state.ai_attempt_id = "attempt"
        previous = state.set_ai_runner(new, {})
        previous_lock = state.prediction_lock_for(previous)
        with previous_lock:
            _dispose_runner(previous)
            state.discard_prediction_lock(previous, previous_lock)
        self.assertIs(previous, old)
        self.assertEqual(old.cleaned, 1)
        self.assertEqual(new.cleaned, 0)

    def test_cleanup_failure_is_best_effort(self):
        class Broken:
            def close(self):
                raise RuntimeError("expected")

        _dispose_runner(Broken())

    def test_cleanup_failure_does_not_affect_new_runner(self):
        class Broken(Runner):
            def close(self):
                raise RuntimeError("expected")

        state = SessionState()
        old = Broken()
        new = Runner()
        state.ai_runner = old
        previous = state.set_ai_runner(new, {})
        previous_lock = state.prediction_lock_for(previous)
        with previous_lock:
            _dispose_runner(previous)
            state.discard_prediction_lock(previous, previous_lock)
        self.assertIs(state.ai_runner, new)
        self.assertEqual(new.cleaned, 0)

    def test_stale_waiting_request_does_not_start(self):
        state = SessionState()
        runner = Runner()
        state.ai_runner = runner
        state.ai_attempt_id = "old"
        lock = state.prediction_lock_for(runner)
        lock.acquire()
        started = []

        def queued():
            with lock:
                if state.is_current_runner(runner, "old"):
                    started.append(True)
                    runner.predict(None)

        thread = threading.Thread(target=queued)
        thread.start()
        time.sleep(0.03)
        state.begin_ai_attempt({"model": "new"})
        lock.release()
        thread.join(1)
        self.assertEqual(started, [])

    def test_prediction_exception_releases_lock(self):
        state = SessionState()
        runner = Runner()
        state.ai_runner = runner
        lock = state.prediction_lock_for(runner)
        with self.assertRaises(RuntimeError):
            with lock:
                raise RuntimeError("expected")
        self.assertTrue(lock.acquire(timeout=0.2))
        lock.release()

    def test_detection_and_prompt_share_one_lock(self):
        state = SessionState()
        runner = Runner()
        lock = state.prediction_lock_for(runner)

        detection = threading.Thread(target=lambda: self._invoke(lock, runner.predict))
        prompt = threading.Thread(target=lambda: self._invoke(lock, lambda image: runner.prompt_predict(image, object())))
        detection.start()
        self.assertTrue(runner.started.wait(1))
        prompt.start()
        time.sleep(0.05)
        self.assertEqual(runner.maximum, 1)
        runner.release.set()
        detection.join(1)
        prompt.join(1)
        self.assertEqual(runner.maximum, 1)

    @staticmethod
    def _invoke(lock, operation):
        with lock:
            operation(None)

    def test_stale_result_is_discarded(self):
        state = SessionState()
        runner = Runner()
        state.ai_runner = runner
        state.ai_attempt_id = "old"
        lock = state.prediction_lock_for(runner)
        accepted = []

        def invoke():
            with lock:
                result = runner.predict(None)
            if state.is_current_runner(runner, "old"):
                accepted.append(result)

        thread = threading.Thread(target=invoke)
        thread.start()
        self.assertTrue(runner.started.wait(1))
        state.begin_ai_attempt({"model": "new"})
        runner.release.set()
        thread.join(1)
        self.assertEqual(accepted, [])

    def test_later_prediction_succeeds_after_failure(self):
        state = SessionState()
        lock = state.prediction_lock_for(object_runner := Runner())
        calls = 0

        def operation():
            nonlocal calls
            calls += 1
            if calls == 1:
                raise RuntimeError("expected")
            return "ok"

        with self.assertRaises(RuntimeError):
            with lock:
                operation()
        with lock:
            self.assertEqual(operation(), "ok")
        self.assertIsNotNone(object_runner)

    def test_failed_load_keeps_previous_runner_active(self):
        class LoadFailure(Runner):
            def load_weights(self, *_args):
                raise RuntimeError("load failed")

        state = SessionState()
        previous = Runner()
        failed = LoadFailure()
        state.ai_runner = previous
        state.ai_attempt_id = "current"
        self._run_loader_with_factory(state, failed, "current")
        self.assertIs(state.ai_runner, previous)
        self.assertEqual(failed.cleaned, 1)

    def test_previous_runner_cleanup_waits_for_inference(self):
        state = SessionState()
        old = Runner()
        new = Runner()
        state.ai_runner = old
        state.ai_attempt_id = "old"
        lock = state.prediction_lock_for(old)

        inference = threading.Thread(target=lambda: self._invoke(lock, old.predict))
        inference.start()
        self.assertTrue(old.started.wait(1))
        state.begin_ai_attempt({"model": "new"})
        state.set_ai_runner(new, {})
        cleanup = threading.Thread(target=lambda: self._cleanup_locked(state, old))
        cleanup.start()
        time.sleep(0.05)
        self.assertEqual(old.cleaned, 0)
        old.release.set()
        inference.join(1)
        cleanup.join(1)
        self.assertEqual(old.cleaned, 1)

    @staticmethod
    def _cleanup_locked(state, runner):
        lock = state.prediction_lock_for(runner)
        with lock:
            _dispose_runner(runner)
            state.discard_prediction_lock(runner, lock)

    def test_lock_registry_entry_is_removed_after_runner_collection(self):
        state = SessionState()
        runner = Runner()
        key = id(runner)
        ref = weakref.ref(runner)
        state.prediction_lock_for(runner)
        self.assertIn(key, state._ai_prediction_locks)
        lock = state.prediction_lock_for(runner)
        with lock:
            _dispose_runner(runner)
            state.discard_prediction_lock(runner, lock)
        self.assertNotIn(key, state._ai_prediction_locks)
        del runner
        gc.collect()
        self.assertIsNone(ref())
        self.assertNotIn(key, state._ai_prediction_locks)

    def test_repeated_runner_replacement_does_not_grow_registry(self):
        state = SessionState()
        for _ in range(20):
            runner = Runner()
            state.prediction_lock_for(runner)
            _dispose_runner(runner)
        del runner
        gc.collect()
        self.assertEqual(len(state._ai_prediction_locks), 0)

    def test_stale_loader_disposes_constructed_runner(self):
        state = SessionState()
        state.ai_attempt_id = "old"
        runner = Runner()
        original_factory = ai_api.create_model_runner
        original_registry = ai_api._REGISTRY_OK
        original_token = ai_api.resolve_token
        try:
            ai_api._REGISTRY_OK = True
            def stale_factory(*args, **kwargs):
                value = runner
                state.begin_ai_attempt({"model": "new"})
                return value
            ai_api.create_model_runner = stale_factory
            ai_api.resolve_token = lambda _session: SimpleNamespace(token=None)
            descriptor = SimpleNamespace(name="fake", provider="local")
            _load_model_thread(state, descriptor, "small", "", {}, {}, "old")
        finally:
            ai_api.create_model_runner = original_factory
            ai_api._REGISTRY_OK = original_registry
            ai_api.resolve_token = original_token
        self.assertEqual(runner.cleaned, 1)

    def _run_loader_with_factory(self, state, runner, attempt_id):
        original_factory = ai_api.create_model_runner
        original_registry = ai_api._REGISTRY_OK
        original_token = ai_api.resolve_token
        try:
            ai_api._REGISTRY_OK = True
            ai_api.create_model_runner = lambda *args, **kwargs: runner
            ai_api.resolve_token = lambda _session: SimpleNamespace(token=None)
            descriptor = SimpleNamespace(name="fake", provider="local")
            _load_model_thread(state, descriptor, "small", "", {}, {}, attempt_id)
        finally:
            ai_api.create_model_runner = original_factory
            ai_api._REGISTRY_OK = original_registry
            ai_api.resolve_token = original_token


class SharedIdentityTests(unittest.TestCase):
    def test_pending_replacement_does_not_name_the_existing_runner(self):
        from unittest.mock import patch
        state = SessionState()
        state.begin_ai_attempt({"model": "YOLOv8", "size": "n"})
        state.set_ai_runner(Runner(), state.ai_config)
        state.begin_ai_attempt({"model": "YOLO11 Segmentation", "size": "s"})
        with patch.object(ai_api, "get_session", return_value=state):
            status = ai_api.ai_status()
        self.assertTrue(status.loaded and status.loading)
        self.assertEqual(status.model, "YOLOv8 (n)")
        self.assertEqual(status.requested_model.model, "YOLO11 Segmentation")

    def test_registered_resource_refusal_precedes_deserialization(self):
        from unittest.mock import patch
        from gui.web.backend.services import model_lake_inference as inference
        from core.trainer.model_lake import ModelLakeError
        size = 24 << 20
        host, device = inference.registered_budget(size)
        torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True))
        for available in ((host - 1, device), (host, device - 1)):
            with (self.subTest(available=available), patch.dict("sys.modules", {"torch": torch}),
                  patch.object(inference, "available_memory", return_value=available),
                  patch.object(inference, "_frozen_checkpoint") as frozen):
                with self.assertRaisesRegex(ModelLakeError, "annotation_insufficient_memory"):
                    inference._runner(None, {"source": {"bytes": size}}, None, None, "cuda", {})
                frozen.assert_not_called()


if __name__ == "__main__":
    unittest.main()
