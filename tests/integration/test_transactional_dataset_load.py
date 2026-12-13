"""Disposable fixtures for transactional dataset replacement."""

from __future__ import annotations

import copy
import hashlib
import json
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

from gui.web.backend.session import SessionState

_TRANSACTIONAL_DATASET_REPLACEMENT_AVAILABLE = all(
    callable(getattr(SessionState, name, None))
    for name in ("begin_dataset_load_attempt", "replace_dataset")
)

if _TRANSACTIONAL_DATASET_REPLACEMENT_AVAILABLE:
    from fastapi import FastAPI, HTTPException
    from fastapi.testclient import TestClient
    from PIL import Image

    from core.io import dataset_idx
    from core.io.dataset_idx import CACHE_FILENAME, load_or_build_index
    from core.state.app import AppState, ImageAnnotation
    from gui.web.backend.api import annotations, dataset
    from gui.web.backend.schemas import DatasetLoadRequest, SaveAnnotationRequest
    from gui.web.backend.services.annotation_persistence.save_coordination import (
        advance_dataset_export_generation,
        current_dataset_export_generation,
        dataset_export_lock,
    )


class _Runner:
    def __init__(self):
        self.disposed = 0

    def dispose(self):
        self.disposed += 1


@unittest.skipUnless(
    _TRANSACTIONAL_DATASET_REPLACEMENT_AVAILABLE,
    "Transactional dataset replacement API is not available in this build.",
)
class TransactionalDatasetLoadTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="ctl-transactional-load-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.session = SessionState()
        self.addCleanup(self.session.reset)
        self.patcher = patch.object(dataset, "get_session", return_value=self.session)
        self.patcher.start()
        self.addCleanup(self.patcher.stop)
        self.annotation_patcher = patch.object(annotations, "get_session", return_value=self.session)
        self.annotation_patcher.start()
        self.addCleanup(self.annotation_patcher.stop)
        self.a = self.make_dataset("a", count=2)
        self.b = self.make_dataset("b", count=3)
        self.c = self.make_dataset("c")
        self.load(self.a)
        self.session.app_state.current_index = 1
        self.entry = ImageAnnotation(
            boxes=[[1, 2, 8, 9]], labels=["crack"], box_severity=["high"],
            box_needs_review=[True], box_candidate_classes=[["crack", "spall"]],
            polygons=[[[1, 2], [8, 2], [8, 9]]], polygon_labels=["crack"],
            polygon_instance_ids=[7], polygon_severity=["high"],
        )
        self.entry.ensure_label_lengths()
        self.session.app_state.annotations[str(self.a / self.session.images[1])] = self.entry
        self.runner = _Runner()
        self.session.ai_runner = self.runner
        self.session.ai_attempt_id = "fixture-attempt"
        self.session.ai_config = {"fixture": True}
        self.session.ai_active_config = self.session.ai_config
        self.session.prediction_lock_for(self.runner)
        self.session.settings["ai"]["confidence"] = 0.73
        self.session.set_hf_session("fixture-token", source="test", account="fixture")
        self.session.class_counts_cache = {"fixture": "a"}
        self.session.class_counts_cache_dirty = False
        self.session.review_index_cache = {"fixture": "review"}
        self.session.review_index_cache_dirty = False
        self.session.analytics_cache = {"fixture": {"ts": 9}}
        self.session.annotation_mutation_ts = 9
        self.session.export_jobs = {"fixture": {"done": False}}
        self.session.dataset_jobs = {"fixture": {"done": True}}
        self.session.collector_jobs = {"fixture": {"done": False}}

    def make_dataset(self, name, *, count=1):
        root = self.root / name
        images = root / "images"
        images.mkdir(parents=True)
        for i in range(count):
            Image.new("RGB", (64, 48), "white").save(images / f"{i}.png")
        (root / "data.yaml").write_text("names: [crack, spall]\n", encoding="utf-8")
        return root

    def load(self, path, **kwargs):
        return dataset.load_dataset(DatasetLoadRequest(path=str(path), **kwargs))

    def replace_session(self, path, labels):
        images = [item.name for item in sorted((path / "images").iterdir())]
        images = [f"images/{name}" for name in images]
        app_state = AppState()
        app_state.reset(dataset_path=path, images=images, class_labels=labels)
        with self.session._lock:
            self.session.ai_runner = None
            self.session._ai_prediction_locks = {}
        attempt_id = self.session.begin_dataset_load_attempt()
        return self.session.replace_dataset(
            attempt_id,
            app_state=app_state,
            controller=None,
            source_labels=list(labels),
            label_aliases={},
        )

    def files(self):
        return {
            str(p.relative_to(self.root)): (hashlib.sha256(p.read_bytes()).hexdigest(), p.stat().st_mtime_ns)
            for p in self.root.rglob("*") if p.is_file()
        }

    def snapshot(self):
        fields = {
            key: value for key, value in vars(self.session).items()
            if key not in {"_dataset_load_attempt_id", "_lock"}
        }
        values = {
            key: copy.deepcopy(value) for key, value in fields.items()
            if key not in {"app_state", "controller", "ai_runner", "_ai_prediction_locks"}
        }
        return fields, copy.deepcopy(self.session.app_state), self.files(), values

    def assert_preserved(self, before):
        fields, state, files, values = before
        for key, value in fields.items():
            self.assertIs(getattr(self.session, key), value, key)
        for key, value in values.items():
            self.assertEqual(getattr(self.session, key), value, key)
        self.assertEqual(self.session.app_state, state)
        self.assertTrue(self.session.is_loaded())
        self.assertEqual(self.session.controller.current_image_path(), self.a / "images/1.png")
        reopened = annotations.get_annotations(1)
        self.assertEqual(reopened.boxes, self.entry.boxes)
        self.assertEqual(reopened.polygon_severity, ["high"])
        self.assertEqual(self.files(), files)
        self.assertEqual(self.runner.disposed, 0)

    def test_success_prepares_complete_state_before_commit(self):
        before = self.snapshot()
        original = dataset.AnnotationController

        def construct(state):
            self.assert_preserved(before)
            self.assertEqual(state.dataset_path, self.b)
            self.assertEqual(len(state.images), 3)
            self.assertEqual(state.class_labels, ["crack", "spall"])
            return original(state)

        with patch.object(dataset, "AnnotationController", side_effect=construct):
            response = self.load(self.b)
        self.assertTrue(response.success)
        self.assertEqual(self.session.dataset_path, self.b)
        self.assertEqual(self.session.images, self.session.app_state.images)
        self.assertEqual(self.session.labels, self.session.app_state.class_labels)
        self.assertIs(self.session.controller.state, self.session.app_state)
        self.assertEqual(self.session.app_state.current_index, 0)
        self.assertEqual(self.session.app_state.annotations, {})
        self.assertEqual([i.rel_path for i in response.images], self.session.images)
        self.assertEqual(response.stats.total_images, 3)
        self.assertIsNone(self.session.ai_runner)
        self.assertIsNone(self.session.ai_attempt_id)
        self.assertEqual(self.runner.disposed, 1)
        self.assertEqual(self.session.settings["ai"]["confidence"], 0.73)
        self.assertEqual(self.session.hf_token, "fixture-token")
        self.assertEqual(self.session.export_jobs, {})
        self.assertEqual(self.session.analytics_cache, {})
        after = self.files()
        cache_rel = str((self.b / CACHE_FILENAME).relative_to(self.root))
        self.assertEqual(set(after) - set(before[2]), {cache_rel})
        for rel_path, previous in before[2].items():
            self.assertEqual(after[rel_path], previous)
        self.assertEqual(json.loads((self.b / CACHE_FILENAME).read_text(encoding="utf-8"))["images"], self.session.images)

    def test_invalid_and_empty_validated_replacements_preserve_a(self):
        empty = self.make_dataset("empty", count=0)
        for target in (self.root / "missing", self.b / "data.yaml", empty):
            with self.subTest(target=target.name):
                before = self.snapshot()
                response = self.load(target)
                self.assertFalse(response.success)
                self.assertEqual(response.images, [])
                self.assert_preserved(before)

    def test_invalid_skip_validation_and_blank_paths_preserve_a(self):
        for target in (self.root / "missing", self.b / "data.yaml", "  "):
            with self.subTest(target=str(target)):
                before = self.snapshot()
                with self.assertRaises(HTTPException) as caught:
                    self.load(target, skip_validation=True)
                self.assertEqual(caught.exception.status_code, 400)
                self.assert_preserved(before)

    def test_validation_and_discovery_exceptions_preserve_a(self):
        for name, skip in (("validate_dataset_structure", False), ("load_or_build_index", True)):
            with self.subTest(point=name):
                before = self.snapshot()
                with patch.object(dataset, name, side_effect=RuntimeError("fixture failure")):
                    with self.assertLogs(dataset.logger, level="ERROR"):
                        with self.assertRaises(HTTPException) as caught:
                            self.load(self.b, skip_validation=skip)
                self.assertEqual(caught.exception.status_code, 500)
                self.assert_preserved(before)

    def test_late_app_state_and_controller_failures_preserve_a(self):
        for owner, name in ((dataset, "AppState"), (AppState, "reset"), (dataset, "AnnotationController")):
            with self.subTest(point=name):
                before = self.snapshot()
                with patch.object(owner, name, side_effect=RuntimeError("late fixture failure")):
                    with self.assertLogs(dataset.logger, level="ERROR"):
                        with self.assertRaises(HTTPException) as caught:
                            self.load(self.b)
                self.assertEqual(caught.exception.status_code, 500)
                self.assertTrue(caught.exception.detail.startswith("Session init failed:"))
                self.assert_preserved(before)
                self.assertFalse((self.b / CACHE_FILENAME).exists())

    def test_response_failure_preserves_a_after_controller_preparation(self):
        before = self.snapshot()
        with patch.object(dataset, "_build_image_list", side_effect=RuntimeError("response failure")):
            with self.assertRaisesRegex(RuntimeError, "response failure"):
                self.load(self.b)
        self.assert_preserved(before)

    def test_same_path_failure_does_not_clear_annotations_or_change_labels(self):
        before = self.snapshot()
        with patch.object(dataset, "_build_image_list", side_effect=RuntimeError("response failure")):
            with self.assertRaises(RuntimeError):
                self.load(self.a, labels=["replacement"], reset_annotations=True)
        self.assert_preserved(before)

    def test_same_path_fast_load_retains_and_resets_only_requested_state(self):
        old_state = self.session.app_state
        old_annotations = old_state.annotations
        before = self.snapshot()
        with patch.object(dataset, "load_images", side_effect=AssertionError("must not rescan")):
            self.assertTrue(self.load(self.a).success)
            self.assert_preserved(before)
            response = self.load(self.a, labels=["new"], reset_annotations=True)
        self.assertEqual(response.labels, ["new"])
        self.assertIs(self.session.app_state, old_state)
        self.assertIs(old_state.annotations, old_annotations)
        self.assertEqual(old_state.current_index, 1)
        self.assertEqual(old_state.annotations, {})
        self.assertEqual(old_state.class_labels, ["new"])
        self.assertIs(self.session.ai_runner, self.runner)
        self.assertEqual(self.runner.disposed, 0)

    def test_label_failure_preserves_main_default_fallback(self):
        with patch.object(dataset, "extract_dataset_labels", side_effect=ValueError("bad labels")):
            with self.assertLogs(dataset.logger, level="WARNING"):
                response = self.load(self.b)
        self.assertTrue(response.success)
        self.assertEqual(response.labels, dataset.DEFAULT_LABELS)
        self.assertEqual(response.source_labels, [])

    def test_empty_skip_validation_preserves_main_success_contract(self):
        empty = self.make_dataset("empty", count=0)
        response = self.load(empty, skip_validation=True)
        self.assertTrue(response.success)
        self.assertEqual(response.images, [])
        self.assertEqual(self.session.dataset_path, empty)
        self.assertFalse(self.session.is_loaded())
        self.assertTrue((empty / CACHE_FILENAME).is_file())

    def run_overlapping_load(self, newer, *, fail_older=False):
        entered = threading.Event()
        release = threading.Event()
        original = dataset.AnnotationController

        def blocked(state):
            if state.dataset_path == self.b:
                entered.set()
                if not release.wait(5):
                    raise RuntimeError("test release timed out")
                if fail_older:
                    raise RuntimeError("superseded preparation failed")
            return original(state)

        with patch.object(dataset, "AnnotationController", side_effect=blocked):
            with ThreadPoolExecutor(max_workers=1) as pool:
                older = pool.submit(self.load, self.b)
                try:
                    self.assertTrue(entered.wait(5))
                    newer()
                finally:
                    release.set()
                with self.assertRaises(HTTPException) as caught:
                    older.result(timeout=5)
                self.assertEqual(caught.exception.status_code, 409)
                self.assertEqual(caught.exception.detail, "Dataset load superseded by a newer request.")

    def test_newer_c_commits_and_late_b_is_stale(self):
        self.run_overlapping_load(lambda: self.load(self.c))
        self.assertEqual(self.session.dataset_path, self.c)
        self.assertEqual(self.session.images, ["images/0.png"])
        self.assertEqual(self.runner.disposed, 1)
        self.assertFalse((self.b / CACHE_FILENAME).exists())

    def test_superseded_preparation_failure_is_conflict_without_error_log(self):
        with patch.object(dataset.logger, "exception") as log:
            self.run_overlapping_load(lambda: self.load(self.c), fail_older=True)
        log.assert_not_called()
        self.assertEqual(self.session.dataset_path, self.c)

    def test_failed_newest_request_keeps_a_and_invalidates_pending_b(self):
        before = self.snapshot()

        def newer():
            self.assertFalse(self.load(self.root / "missing").success)

        self.run_overlapping_load(newer)
        self.assert_preserved(before)

    def test_same_path_newest_request_supersedes_pending_replacement(self):
        self.run_overlapping_load(lambda: self.load(self.a, labels=["current"]))
        self.assertEqual(self.session.dataset_path, self.a)
        self.assertEqual(self.session.labels, ["current"])
        self.assertIs(self.session.ai_runner, self.runner)
        self.assertEqual(self.runner.disposed, 0)

    def test_explicit_reset_invalidates_pending_replacement(self):
        self.run_overlapping_load(self.session.reset)
        self.assertIsNone(self.session.dataset_path)
        self.assertIsNone(self.session.app_state)

    def test_stale_same_path_request_cannot_clear_newer_dataset(self):
        entered = threading.Event()
        release = threading.Event()
        original = dataset._build_image_list

        def blocked(images):
            if images == self.session.images and len(images) == 2:
                entered.set()
                if not release.wait(5):
                    raise RuntimeError("test release timed out")
            return original(images)

        with patch.object(dataset, "_build_image_list", side_effect=blocked):
            with ThreadPoolExecutor(max_workers=1) as pool:
                older = pool.submit(self.load, self.a, labels=["obsolete"], reset_annotations=True)
                try:
                    self.assertTrue(entered.wait(5))
                    self.load(self.c)
                    entry = self.session.controller.current_entry()
                    entry.boxes = [[1, 2, 3, 4]]
                    entry.labels = ["spall"]
                finally:
                    release.set()
                with self.assertRaises(HTTPException) as caught:
                    older.result(timeout=5)
                self.assertEqual(caught.exception.status_code, 409)
        self.assertEqual(self.session.dataset_path, self.c)
        self.assertEqual(self.session.controller.current_entry().labels, ["spall"])

    def test_later_load_does_not_retroactively_cancel_committed_replacement(self):
        entered = threading.Event()
        release = threading.Event()

        def dispose():
            entered.set()
            if not release.wait(5):
                raise RuntimeError("test release timed out")
            self.runner.disposed += 1

        self.runner.dispose = dispose
        with ThreadPoolExecutor(max_workers=1) as pool:
            committed = pool.submit(self.load, self.b)
            try:
                self.assertTrue(entered.wait(5))
                self.assertEqual(self.session.dataset_path, self.b)
                self.load(self.a)
                with dataset_export_lock(str(self.a)):
                    expected = advance_dataset_export_generation(str(self.a))
            finally:
                release.set()
            self.assertTrue(committed.result(timeout=5).success)
        self.assertEqual(self.session.dataset_path, self.a)
        self.assertEqual(current_dataset_export_generation(str(self.a)), expected)
        self.assertEqual(self.runner.disposed, 1)
        self.assertFalse((self.b / CACHE_FILENAME).exists())

    def test_post_commit_cleanup_and_cache_failures_do_not_fail_load(self):
        with patch("models.base.dispose_model_runner", side_effect=RuntimeError("cleanup failed")):
            with self.assertLogs("gui.web.backend.session", level="ERROR"):
                response = self.load(self.b)
        self.assertTrue(response.success)
        self.assertEqual(self.session.dataset_path, self.b)

        self.load(self.a)
        with patch("core.io.dataset_idx.open", side_effect=OSError("cache write failed"), create=True):
            response = self.load(self.c)
        self.assertTrue(response.success)
        self.assertEqual(self.session.dataset_path, self.c)
        self.assertFalse((self.c / CACHE_FILENAME).exists())

    def test_read_only_preparation_does_not_rewrite_existing_index_or_metadata(self):
        cache = self.b / CACHE_FILENAME
        cache.write_text('{"version": -1, "label_aliases": {"old": "crack"}}', encoding="utf-8")
        output = self.b / "output"
        output.mkdir()
        (output / "METADATA.json").write_text('{"images": []}', encoding="utf-8")
        before = self.snapshot()
        with patch.object(dataset, "AnnotationController", side_effect=RuntimeError("late failure")):
            with self.assertLogs(dataset.logger, level="ERROR"):
                with self.assertRaises(HTTPException):
                    self.load(self.b)
        self.assert_preserved(before)

    def test_validated_load_uses_one_index_and_existing_cache_remains_supported(self):
        with patch.object(dataset_idx, "build_index", wraps=dataset_idx.build_index) as build:
            self.load(self.b)
        self.assertEqual(build.call_count, 1)
        index = load_or_build_index(str(self.c))
        self.assertTrue((self.c / CACHE_FILENAME).is_file())
        with patch("core.io.dataset_idx.build_index", side_effect=AssertionError("cache must be reused")):
            self.assertEqual(load_or_build_index(str(self.c), write_cache=False).images, index.images)

    def test_mounted_route_keeps_failure_and_success_response_contracts(self):
        app = FastAPI()
        app.include_router(dataset.router)
        with TestClient(app) as client:
            response = client.post("/api/dataset/load", json={"path": str(self.root / "missing")})
            self.assertEqual(response.status_code, 200)
            self.assertFalse(response.json()["success"])
            self.assertEqual(self.session.dataset_path, self.a)
            response = client.post("/api/dataset/load", json={"path": str(self.b)})
            self.assertEqual(response.status_code, 200)
            self.assertTrue(response.json()["success"])
            self.assertEqual(response.json()["review_generation"], self.session.review_generation)
            self.assertEqual(set(response.json()), {"review_generation", "success", "message", "images", "labels", "source_labels", "stats"})

    def test_mounted_route_returns_conflict_for_superseded_load(self):
        app = FastAPI()
        app.include_router(dataset.router)
        original = dataset.AnnotationController

        def newer_request(state):
            if state.dataset_path == self.b:
                self.load(self.c)
            return original(state)

        with TestClient(app) as client:
            with patch.object(dataset, "AnnotationController", side_effect=newer_request):
                response = client.post("/api/dataset/load", json={"path": str(self.b)})
        self.assertEqual(response.status_code, 409)
        self.assertEqual(response.json(), {"detail": "Dataset load superseded by a newer request."})
        self.assertEqual(self.session.dataset_path, self.c)

    def test_successful_replacement_waits_for_inference_without_holding_session_lock(self):
        lock = self.session.prediction_lock_for(self.runner)
        entered = threading.Event()
        original = self.session._dispose_retired_runner

        def cleanup(runner, runner_lock):
            self.assertIs(runner_lock, lock)
            entered.set()
            original(runner, runner_lock)

        lock.acquire()
        with patch.object(self.session, "_dispose_retired_runner", side_effect=cleanup):
            with ThreadPoolExecutor(max_workers=1) as pool:
                result = pool.submit(self.load, self.b)
                try:
                    self.assertTrue(entered.wait(5))
                    acquired = self.session._lock.acquire(timeout=2)
                    try:
                        self.assertTrue(acquired, "retirement must not hold the session lock")
                        self.assertEqual(self.session.dataset_path, self.b)
                        self.assertIsNone(self.session.ai_runner)
                        self.assertTrue(self.session.is_loaded())
                    finally:
                        if acquired:
                            self.session._lock.release()
                    self.assertFalse(result.done())
                    self.assertEqual(self.runner.disposed, 0)
                finally:
                    lock.release()
                self.assertTrue(result.result(timeout=5).success)
        self.assertEqual(self.runner.disposed, 1)

    def test_replacement_reopens_main_metadata_and_grouped_instances(self):
        self.load(self.b)
        parts = [
            [[5, 5], [15, 5], [15, 15], [5, 15]],
            [[20, 5], [30, 5], [30, 15], [20, 15]],
        ]
        body = SaveAnnotationRequest(
            boxes=[[5, 5, 30, 15], [40, 25, 55, 40]],
            box_labels=["crack", "spall"], box_instance_ids=[11, 22],
            box_severity=["high", "low"], box_confidence=["0.87", "0.65"],
            box_needs_review=[False, True], box_candidate_classes=[[], ["crack", "spall"]],
            box_review_status=["reviewed", "not_reviewed"],
            polygons=parts, polygon_labels=["crack", "crack"],
            polygon_instance_ids=[11, 11], polygon_severity=["high", "high"],
            polygon_review_status=["reviewed", "reviewed"],
            export_formats=["coco"], save_severity_annotations=True,
        )
        annotations.put_annotations(0, body)
        self.load(self.a)
        self.load(self.b)
        reopened = annotations.get_annotations(0)
        self.assertEqual(len(reopened.boxes), 2)
        self.assertEqual(len(reopened.polygons), 2)
        self.assertEqual(reopened.box_instance_ids, [11, 22])
        self.assertEqual(reopened.polygon_instance_ids, [11, 11])
        self.assertEqual(reopened.box_severity, ["high", "low"])
        self.assertEqual(reopened.box_confidence, ["0.87", "0.65"])
        self.assertEqual(reopened.box_needs_review, [False, True])
        self.assertEqual(reopened.box_candidate_classes[1], ["crack", "spall"])
        self.assertEqual(reopened.polygon_review_status, ["reviewed", "reviewed"])

    def test_replacement_reopens_mask_derived_classes_without_metadata(self):
        self.load(self.b)
        annotations.put_annotations(0, SaveAnnotationRequest(
            polygons=[[[5, 5], [15, 5], [15, 15], [5, 15]],
                      [[40, 25], [55, 25], [55, 40], [40, 40]]],
            polygon_labels=["crack", "spall"], polygon_instance_ids=[1, 2],
            export_formats=["mask_multiclass"],
        ))
        (self.b / "output" / "METADATA.json").unlink()
        self.load(self.a)
        self.load(self.b)
        reopened = annotations.get_annotations(0)
        self.assertEqual(set(reopened.polygon_labels), {"crack", "spall"})

if __name__ == "__main__":
    unittest.main()
