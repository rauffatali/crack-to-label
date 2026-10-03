"""Deterministic lifecycle checks for process-local jobs, locks, and caches."""

from __future__ import annotations

import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from fastapi import HTTPException

from core.session.annotator import AnnotationSession
from core.state import AppState
from gui.web.backend.api.export import export_status
from gui.web.backend.services.annotation_persistence import save_coordination
from gui.web.backend.services.annotation_persistence.save_coordination import (
    advance_dataset_export_generation,
    clear_dataset_export_generation,
    current_dataset_export_generation,
    dataset_export_lock,
)
from gui.web.backend.session import MAX_RETAINED_TERMINAL_JOBS, SessionState
from gui.ctk.annotation_window import SegmentationAnnotator


class _ClosableImage:
    def __init__(self) -> None:
        self.closed = False

    def close(self) -> None:
        self.closed = True


class JobRetentionTests(unittest.TestCase):
    def _fill_terminal(self, session: SessionState, kind: str, count: int) -> None:
        create = getattr(session, f"create_{kind}_job")
        update = getattr(session, f"update_{kind}_job")
        for index in range(count):
            job_id = f"{kind}-{index:03d}"
            create(job_id, done=False)
            self.assertTrue(update(job_id, done=True, error=None))

    def test_active_and_queued_jobs_are_never_evicted(self):
        for kind in ("export", "dataset", "collector"):
            with self.subTest(kind=kind):
                session = SessionState()
                create = getattr(session, f"create_{kind}_job")
                registry = getattr(session, f"{kind}_jobs")
                create("active", done=False, message="Running")
                create("queued", done=False, message="Queued")
                self._fill_terminal(session, kind, MAX_RETAINED_TERMINAL_JOBS + 5)
                self.assertIn("active", registry)
                self.assertIn("queued", registry)
                self.assertEqual(
                    sum(bool(entry.get("done")) for entry in registry.values()),
                    MAX_RETAINED_TERMINAL_JOBS,
                )

    def test_recent_success_failure_and_superseded_jobs_remain_queryable(self):
        session = SessionState()
        outcomes = {
            "success": {"error": None, "message": "Completed"},
            "failure": {"error": "export_failed", "message": "Failed"},
            "superseded": {"error": None, "message": "Superseded"},
        }
        for job_id, outcome in outcomes.items():
            session.create_dataset_job(job_id, done=False)
            session.update_dataset_job(job_id, done=True, **outcome)
        for job_id, outcome in outcomes.items():
            job = session.get_dataset_job(job_id)
            self.assertIsNotNone(job)
            self.assertTrue(job["done"])
            self.assertEqual(job["error"], outcome["error"])

    def test_capacity_evicts_oldest_terminal_by_completion_order(self):
        session = SessionState()
        session.create_export_job("long-running", done=False)
        self._fill_terminal(session, "export", MAX_RETAINED_TERMINAL_JOBS + 1)
        self.assertNotIn("export-000", session.export_jobs)
        self.assertIn(f"export-{MAX_RETAINED_TERMINAL_JOBS:03d}", session.export_jobs)
        self.assertTrue(session.update_export_job("long-running", done=True))
        self.assertIn("long-running", session.export_jobs)
        self.assertNotIn("export-001", session.export_jobs)

    def test_reset_workers_cannot_recreate_removed_jobs(self):
        session = SessionState()
        for kind in ("export", "dataset", "collector"):
            getattr(session, f"create_{kind}_job")("old", done=False)
        session.reset()
        for kind in ("export", "dataset", "collector"):
            with self.subTest(kind=kind):
                updated = getattr(session, f"update_{kind}_job")(
                    "old", done=True, error=None
                )
                self.assertFalse(updated)
                self.assertNotIn("old", getattr(session, f"{kind}_jobs"))

    def test_repeated_reset_cycles_leave_job_registries_empty(self):
        session = SessionState()
        for cycle in range(20):
            session.create_dataset_job(f"job-{cycle}", done=False)
            session.reset()
            self.assertEqual(session.dataset_jobs, {})
            self.assertFalse(session.update_dataset_job(f"job-{cycle}", done=True))

    def test_same_path_reopen_does_not_revive_expired_job(self):
        session = SessionState(dataset_path=Path("dataset"))
        session.create_dataset_job("old", done=False, dataset_path="dataset")
        session.reset()
        session.dataset_path = Path("dataset")
        session.create_dataset_job("new", done=False, dataset_path="dataset")
        self.assertFalse(session.update_dataset_job("old", done=True))
        self.assertIsNone(session.get_dataset_job("old"))
        self.assertIsNotNone(session.get_dataset_job("new"))

    def test_expired_export_poll_returns_existing_safe_not_found(self):
        session = SessionState()
        self._fill_terminal(session, "export", MAX_RETAINED_TERMINAL_JOBS + 1)
        with patch("gui.web.backend.api.export.get_session", return_value=session):
            with self.assertRaises(HTTPException) as caught:
                export_status("export-000")
        self.assertEqual(caught.exception.status_code, 404)
        self.assertIn("not found", str(caught.exception.detail).lower())

    def test_job_pruning_does_not_touch_unsaved_annotation_state(self):
        session = SessionState()
        state = AppState()
        state.annotations["unsaved"] = Mock(name="unsaved-annotation")
        session.app_state = state
        self._fill_terminal(session, "export", MAX_RETAINED_TERMINAL_JOBS + 3)
        self.assertIn("unsaved", session.app_state.annotations)

    def test_job_payloads_for_different_datasets_remain_isolated(self):
        session = SessionState()
        session.create_dataset_job("a", done=False, dataset_path="dataset-a")
        session.create_dataset_job("b", done=False, dataset_path="dataset-b")
        session.update_dataset_job("a", done=True, stats={"images": 1})
        self.assertEqual(session.get_dataset_job("a")["dataset_path"], "dataset-a")
        self.assertEqual(session.get_dataset_job("b")["dataset_path"], "dataset-b")
        self.assertFalse(session.get_dataset_job("b")["done"])


class DatasetLockLifecycleTests(unittest.TestCase):
    def tearDown(self):
        with save_coordination._locks_guard:
            save_coordination._dataset_locks.clear()
            save_coordination._dataset_generations.clear()

    def test_equivalent_paths_share_one_lock_and_cleanup_after_last_user(self):
        with tempfile.TemporaryDirectory(prefix="ctl-lock-") as tmp:
            root = Path(tmp)
            equivalent = root / "." / "nested" / ".."
            equivalent.mkdir(parents=True, exist_ok=True)
            key = save_coordination._dataset_key(str(root))
            with dataset_export_lock(str(root)):
                first_lock, first_users = save_coordination._dataset_locks[key]
                self.assertEqual(first_users, 1)
                with dataset_export_lock(str(equivalent)):
                    second_lock, second_users = save_coordination._dataset_locks[key]
                    self.assertIs(first_lock, second_lock)
                    self.assertEqual(second_users, 2)
                self.assertIn(key, save_coordination._dataset_locks)
            self.assertNotIn(key, save_coordination._dataset_locks)

    def test_waiter_keeps_lock_entry_alive_until_it_finishes(self):
        with tempfile.TemporaryDirectory(prefix="ctl-lock-waiter-") as tmp:
            root = str(Path(tmp))
            key = save_coordination._dataset_key(root)
            waiter_done = threading.Event()
            with dataset_export_lock(root):
                def wait_and_release():
                    with dataset_export_lock(root):
                        waiter_done.set()

                thread = threading.Thread(target=wait_and_release, daemon=True)
                thread.start()
                for _ in range(1000):
                    with save_coordination._locks_guard:
                        users = save_coordination._dataset_locks.get(key, (None, 0))[1]
                    if users == 2:
                        break
                    threading.Event().wait(0.001)
                self.assertEqual(users, 2)
                self.assertFalse(waiter_done.is_set())
            self.assertTrue(waiter_done.wait(1.0))
            thread.join(1.0)
            self.assertNotIn(key, save_coordination._dataset_locks)

    def test_failed_operation_releases_lock_registry_entry(self):
        with tempfile.TemporaryDirectory(prefix="ctl-lock-fail-") as tmp:
            key = save_coordination._dataset_key(tmp)
            with self.assertRaisesRegex(RuntimeError, "fixture"):
                with dataset_export_lock(tmp):
                    raise RuntimeError("fixture")
            self.assertNotIn(key, save_coordination._dataset_locks)

    def test_different_dataset_generations_remain_independent(self):
        with tempfile.TemporaryDirectory(prefix="ctl-gen-a-") as a, tempfile.TemporaryDirectory(prefix="ctl-gen-b-") as b:
            with dataset_export_lock(a):
                generation_a = advance_dataset_export_generation(a)
            with dataset_export_lock(b):
                generation_b = advance_dataset_export_generation(b)
            self.assertNotEqual(generation_a, generation_b)
            self.assertEqual(current_dataset_export_generation(a), generation_a)
            self.assertEqual(current_dataset_export_generation(b), generation_b)
            clear_dataset_export_generation(a)
            self.assertEqual(current_dataset_export_generation(a), 0)
            self.assertEqual(current_dataset_export_generation(b), generation_b)


class CacheLifecycleTests(unittest.TestCase):
    def test_annotation_session_dataset_switch_clears_prefetch_cache(self):
        session = AnnotationSession(AppState(), Mock())
        try:
            session._prefetch_cache["same.png"] = (object(), object())
            old_generation = session._prefetch_generation
            session.set_dataset("dataset-b", ["images/same.png"], ["damage"])
            self.assertEqual(session._prefetch_cache, {})
            self.assertGreater(session._prefetch_generation, old_generation)
            self.assertEqual(session.state.dataset_path, Path("dataset-b"))
        finally:
            session._prefetch_executor.shutdown(wait=True)

    def test_annotation_session_prefetch_cache_has_a_deterministic_bound(self):
        session = AnnotationSession(AppState(), Mock())
        try:
            with patch("core.session.annotator.find_image_mask_path", return_value=None), patch(
                "core.session.annotator.load_image_and_mask_cached",
                return_value=(object(), None),
            ):
                for index in range(5):
                    session._prefetch_image_and_mask(
                        f"images/{index}.png",
                        session._prefetch_generation,
                        "dataset-a",
                    )
            self.assertEqual(len(session._prefetch_cache), 2)
            self.assertEqual(
                list(session._prefetch_cache),
                ["images/3.png", "images/4.png"],
            )
        finally:
            session._prefetch_executor.shutdown(wait=True)

    def test_stale_prefetch_cannot_repopulate_after_switch(self):
        session = AnnotationSession(AppState(), Mock())
        started = threading.Event()
        release = threading.Event()
        image = _ClosableImage()

        def delayed_load(_image_path, _mask_path):
            started.set()
            self.assertTrue(release.wait(1.0))
            return image, None

        try:
            generation = session._prefetch_generation
            with patch("core.session.annotator.find_image_mask_path", return_value=None), patch(
                "core.session.annotator.load_image_and_mask_cached",
                side_effect=delayed_load,
            ):
                thread = threading.Thread(
                    target=session._prefetch_image_and_mask,
                    args=("images/same.png", generation, "dataset-a"),
                )
                thread.start()
                self.assertTrue(started.wait(1.0))
                session.set_dataset("dataset-b", ["images/same.png"], ["damage"])
                release.set()
                thread.join(1.0)
            self.assertEqual(session._prefetch_cache, {})
            # The session drops its reference. The shared 16-entry loader LRU
            # may still own the image, so this layer must not close it.
            self.assertFalse(image.closed)
        finally:
            release.set()
            session._prefetch_executor.shutdown(wait=True)

    def test_active_ctk_dataset_reset_clears_bounded_image_and_file_caches(self):
        window = SegmentationAnnotator.__new__(SegmentationAnnotator)
        window._image_cache_generation = 4
        window._image_cache = {"images/same.png": {"dataset": "old"}}
        window._image_cache_order = ["images/same.png"]
        window._prefetch_in_progress = {"images/same.png"}
        window._ann_files_cache = {"images/same.png": {"old": True}}
        window._mask_file_cache = {"images/same.png": "old-mask.png"}
        window.session = Mock()
        window._reset_export_format_selection = Mock()
        window._box_scores_by_image = {}
        window._disk_hydrated_images = {"images/same.png"}
        window.box_editor = None
        window._clear_mask_state = Mock()
        window._update_polygon_list = Mock()

        window._reset_after_dataset_load(
            "dataset-b", ["damage"], ["images/same.png"]
        )

        self.assertEqual(window._image_cache_generation, 5)
        self.assertEqual(window._image_cache, {})
        self.assertEqual(window._image_cache_order, [])
        self.assertEqual(window._prefetch_in_progress, set())
        self.assertEqual(window._ann_files_cache, {})
        self.assertEqual(window._mask_file_cache, {})
        window.session.set_dataset.assert_called_once_with(
            "dataset-b", ["images/same.png"], ["damage"]
        )

    def test_orientation_cache_file_count_is_bounded_and_current_survives(self):
        from core.services import mask_orientation

        payload = {
            "schema_version": mask_orientation.CACHE_SCHEMA_VERSION,
            "algorithm_version": mask_orientation.ORIENTATION_ALGORITHM_VERSION,
            "dataset_id": "fixture",
            "pairs": {},
        }
        with tempfile.TemporaryDirectory(prefix="ctl-orientation-retention-") as tmp, patch.object(
            mask_orientation, "MAX_ORIENTATION_CACHE_FILES", 3
        ):
            root = Path(tmp)
            for index in range(6):
                mask_orientation._write_cache(root / f"cache-{index}.json", dict(payload))
            files = sorted(root.glob("*.json"))
            self.assertLessEqual(len(files), 3)
            self.assertTrue((root / "cache-5.json").exists())


if __name__ == "__main__":
    unittest.main()
