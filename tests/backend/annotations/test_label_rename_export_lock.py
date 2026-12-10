"""Focused process-local coordination tests for label-rename regeneration."""

import tempfile
import threading
import time
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from gui.web.backend.api import dataset as dataset_api
from gui.web.backend.api import export as export_api
from gui.web.backend.session import SessionState
from gui.web.backend.services.annotation_persistence import save_coordination
from gui.web.backend.services.annotation_persistence.save_coordination import (
    advance_dataset_export_generation,
    clear_dataset_export_generation,
    current_dataset_export_generation,
    dataset_export_lock,
)


FLAGS = {
    "export_yolo_bbox": False,
    "export_yolo_seg": False,
    "export_coco": True,
    "export_voc_bbox": False,
    "export_voc_seg": False,
}


class LabelRenameExportLockTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.other = self.root / "other"
        self.other.mkdir()

    def tearDown(self):
        clear_dataset_export_generation(str(self.root))
        clear_dataset_export_generation(str(self.other))
        self.temp.cleanup()

    def _rename(self, root: Path):
        return dataset_api._autosave_label_rename_outputs(
            dataset_path=root,
            images=["images/a.jpg"],
            class_labels=["crack"],
            source_labels=["old"],
            assignment_labels=["crack"],
            aliases={"old": "crack"},
            min_area=0,
            simplify_factor=0.0,
        )

    def _generation(self, root: Path) -> int:
        with dataset_export_lock(str(root)):
            return advance_dataset_export_generation(str(root))

    def _rename_generation(self, root: Path, generation: int, superseded=None):
        return dataset_api._autosave_label_rename_outputs(
            dataset_path=root,
            images=["images/a.jpg"],
            class_labels=["crack"],
            source_labels=["old"],
            assignment_labels=["crack"],
            aliases={"old": "crack"},
            min_area=0,
            simplify_factor=0.0,
            generation=generation,
            on_superseded=superseded,
        )

    def _patch_exports(self, exporter):
        return patch.multiple(
            dataset_api,
            _EXPORT_OK=True,
            _detect_existing_output_export_flags=lambda *_args: dict(FLAGS),
            _build_relabel_annotation_map=lambda **_kwargs: {"a": object()},
            sync_dataset_exports=exporter,
        )

    def _run_job(self, session, generation: int):
        return dataset_api._run_label_rename_autosave_job(
            "job",
            str(self.root),
            ["images/a.jpg"],
            ["crack"],
            ["old"],
            ["crack"],
            {"old": "crack"},
            0,
            0.0,
            generation,
        )

    def _assert_waits_for_existing_writer(self):
        entered = threading.Event()
        release = threading.Event()
        called = threading.Event()

        def writer():
            with dataset_export_lock(str(self.root)):
                entered.set()
                release.wait(2)

        def exporter(**_kwargs):
            called.set()
            return [("COCO", True, None)]

        holder = threading.Thread(target=writer)
        holder.start()
        self.assertTrue(entered.wait(1))
        with self._patch_exports(exporter):
            rename = threading.Thread(target=lambda: self._rename(self.root))
            rename.start()
            time.sleep(0.05)
            self.assertFalse(called.is_set())
            release.set()
            rename.join(1)
        holder.join(1)
        self.assertTrue(called.is_set())

    def test_label_rename_waits_for_annotation_save_lock(self):
        self._assert_waits_for_existing_writer()

    def test_label_rename_waits_for_manual_export_lock(self):
        self._assert_waits_for_existing_writer()

    def test_two_label_renames_serialize(self):
        active = 0
        maximum = 0
        guard = threading.Lock()
        first_entered = threading.Event()
        release = threading.Event()

        def exporter(**_kwargs):
            nonlocal active, maximum
            with guard:
                active += 1
                maximum = max(maximum, active)
                first_entered.set()
            release.wait(2)
            with guard:
                active -= 1
            return [("COCO", True, None)]

        with self._patch_exports(exporter):
            first = threading.Thread(target=lambda: self._rename(self.root))
            second = threading.Thread(target=lambda: self._rename(self.root))
            first.start()
            self.assertTrue(first_entered.wait(1))
            second.start()
            time.sleep(0.05)
            self.assertEqual(maximum, 1)
            release.set()
            first.join(1)
            second.join(1)
        self.assertEqual(maximum, 1)

    def test_different_datasets_can_export_concurrently(self):
        active = 0
        maximum = 0
        guard = threading.Lock()
        both_entered = threading.Event()
        release = threading.Event()

        def exporter(**_kwargs):
            nonlocal active, maximum
            with guard:
                active += 1
                maximum = max(maximum, active)
                if active == 2:
                    both_entered.set()
            release.wait(2)
            with guard:
                active -= 1
            return [("COCO", True, None)]

        with self._patch_exports(exporter):
            first = threading.Thread(target=lambda: self._rename(self.root))
            second = threading.Thread(target=lambda: self._rename(self.other))
            first.start()
            second.start()
            self.assertTrue(both_entered.wait(1))
            release.set()
            first.join(1)
            second.join(1)
        self.assertEqual(maximum, 2)

    def test_failure_releases_lock_for_later_writer(self):
        calls = 0

        def exporter(**_kwargs):
            nonlocal calls
            calls += 1
            if calls == 1:
                raise RuntimeError("expected")
            return [("COCO", True, None)]

        with self._patch_exports(exporter):
            with self.assertRaises(RuntimeError):
                self._rename(self.root)
            self.assertEqual(self._rename(self.root), (1, True))

    def test_nested_same_thread_lock_does_not_deadlock(self):
        completed = threading.Event()

        def exporter(**_kwargs):
            return [("COCO", True, None)]

        def nested():
            with dataset_export_lock(str(self.root)):
                self._rename(self.root)
            completed.set()

        with self._patch_exports(exporter):
            thread = threading.Thread(target=nested)
            thread.start()
            thread.join(1)
        self.assertTrue(completed.is_set())

    def test_equivalent_dataset_paths_share_lock(self):
        sub = self.root / "sub"
        sub.mkdir()
        equivalent = sub / ".."
        entered = threading.Event()
        release = threading.Event()
        called = threading.Event()

        def holder():
            with dataset_export_lock(str(self.root)):
                entered.set()
                release.wait(2)

        def exporter(**_kwargs):
            called.set()
            return [("COCO", True, None)]

        thread = threading.Thread(target=holder)
        thread.start()
        self.assertTrue(entered.wait(1))
        with self._patch_exports(exporter):
            rename = threading.Thread(target=lambda: self._rename(equivalent))
            rename.start()
            time.sleep(0.05)
            self.assertFalse(called.is_set())
            release.set()
            rename.join(1)
        thread.join(1)
        self.assertTrue(called.is_set())

    def test_older_generation_is_skipped_before_export(self):
        calls = []
        superseded = []
        old_generation = self._generation(self.root)
        new_generation = self._generation(self.root)

        def exporter(**_kwargs):
            calls.append(True)
            return [("COCO", True, None)]

        with self._patch_exports(exporter):
            result = self._rename_generation(
                self.root, old_generation, lambda: superseded.append(True)
            )
        self.assertEqual(result, (0, True))
        self.assertEqual(calls, [])
        self.assertEqual(superseded, [True])
        self.assertEqual(current_dataset_export_generation(str(self.root)), new_generation)

    def test_three_rapid_generations_only_newest_exports(self):
        calls = []
        generations = [self._generation(self.root) for _ in range(3)]

        def exporter(**_kwargs):
            calls.append(True)
            return [("COCO", True, None)]

        with self._patch_exports(exporter):
            self._rename_generation(self.root, generations[1])
            self._rename_generation(self.root, generations[0])
            self._rename_generation(self.root, generations[2])
        self.assertEqual(len(calls), 1)

    def test_label_mutation_waits_until_active_export_finishes(self):
        export_started = threading.Event()
        release_export = threading.Event()
        mutation_done = threading.Event()
        generation = self._generation(self.root)

        def exporter(**_kwargs):
            export_started.set()
            release_export.wait(2)
            return [("COCO", True, None)]

        def mutate():
            with dataset_export_lock(str(self.root)):
                advance_dataset_export_generation(str(self.root))
                mutation_done.set()

        with self._patch_exports(exporter):
            export_thread = threading.Thread(
                target=lambda: self._rename_generation(self.root, generation)
            )
            export_thread.start()
            self.assertTrue(export_started.wait(1))
            mutation_thread = threading.Thread(target=mutate)
            mutation_thread.start()
            self.assertFalse(mutation_done.wait(0.05))
            release_export.set()
            export_thread.join(1)
            mutation_thread.join(1)
        self.assertTrue(mutation_done.is_set())

    def test_failure_then_new_generation_succeeds(self):
        calls = 0
        old_generation = self._generation(self.root)

        def exporter(**_kwargs):
            nonlocal calls
            calls += 1
            if calls == 1:
                raise RuntimeError("expected")
            return [("COCO", True, None)]

        with self._patch_exports(exporter):
            with self.assertRaises(RuntimeError):
                self._rename_generation(self.root, old_generation)
            new_generation = self._generation(self.root)
            self.assertEqual(
                self._rename_generation(self.root, new_generation), (1, True)
            )

    def _export_waiting_for_dataset_lock(self, change_session, *, scoped=False):
        from gui.web.backend.api.trainer import _dataset_scope

        entered = threading.Event()
        observed = []
        session = SessionState(
            dataset_path=self.root,
            images=["images/old.jpg"],
            labels=["old"],
            app_state=SimpleNamespace(annotations={"images/old.jpg": "old"}),
        )
        session.create_export_job("job")
        export_flags = {
            **FLAGS,
            "export_mask_binary": False,
            "export_mask_multiclass": False,
            "export_mask_instance": False,
            "export_mask_instance_rgb": False,
            "export_metadata_json": False,
        }
        original_lock = export_api.dataset_export_lock

        @contextmanager
        def gated_lock(path):
            entered.set()
            with original_lock(path):
                yield

        def exporter(**kwargs):
            observed.append((kwargs["dataset_path"], list(kwargs["class_labels"]),
                             list(kwargs["image_files"]), dict(kwargs["in_memory_annotations"])))
            return [("COCO", True, None)]

        scope = _dataset_scope(self.root) if scoped else None
        with patch.multiple(
            export_api,
            _EXPORT_OK=True,
            sync_dataset_exports=exporter,
            dataset_export_lock=gated_lock,
        ):
            worker = threading.Thread(
                target=export_api._run_export,
                args=("job", session, export_flags, False, 0, 0.0, None,
                      "mapping", "taxonomy", "protocol", "release", scope),
                daemon=True,
            )
            try:
                with original_lock(str(self.root)):
                    worker.start()
                    self.assertTrue(entered.wait(5), "worker never reached the dataset lock")
                    with session._lock:
                        change_session(session)
                    self.assertEqual(observed, [])
            finally:
                if worker.ident is not None:
                    worker.join(5)
            self.assertFalse(worker.is_alive(), "export worker failed to finish")
        return observed, session.get_export_job("job")

    def test_manual_export_captures_latest_labels_after_lock_acquisition(self):
        def rename(session):
            session.labels = ["new"]
            session.images = ["images/new.jpg"]
            session.app_state.annotations = {"images/new.jpg": "new"}

        for scoped in (False, True):
            with self.subTest(scoped=scoped):
                observed, job = self._export_waiting_for_dataset_lock(rename, scoped=scoped)
                self.assertEqual(observed, [(str(self.root), ["new"], ["images/new.jpg"],
                                            {"images/new.jpg": "new"})])
                self.assertTrue(job["done"])
                self.assertIsNone(job["error"])

    def test_waiting_export_refuses_a_changed_project_before_writes(self):
        def switch(session):
            session.dataset_path = self.other
            session.labels = ["foreign"]
            session.images = ["images/foreign.jpg"]
            session.app_state = SimpleNamespace(annotations={"images/foreign.jpg": "foreign"})

        for scoped in (False, True):
            with self.subTest(scoped=scoped):
                observed, job = self._export_waiting_for_dataset_lock(switch, scoped=scoped)
                self.assertEqual(observed, [])
                self.assertTrue(job["done"])
                self.assertEqual(job["error"], "project_changed")

    def test_superseded_job_is_terminal_without_failure_or_export(self):
        session = SessionState()
        session.dataset_jobs["job"] = {
            "progress": 0.0,
            "message": "Queued",
            "done": False,
            "error": None,
            "stats": None,
            "job_type": "label_rename_autosave",
        }
        old_generation = self._generation(self.root)
        self._generation(self.root)
        calls = []

        def exporter(**_kwargs):
            calls.append(True)
            return [("COCO", True, None)]

        with self._patch_exports(exporter), patch.object(
            dataset_api, "get_session", return_value=session
        ):
            self._run_job(session, old_generation)

        job = session.dataset_jobs["job"]
        self.assertTrue(job["done"])
        self.assertIsNone(job["error"])
        self.assertIn("superseded", job["message"].lower())
        self.assertEqual(calls, [])
        with patch.object(dataset_api, "get_session", return_value=session):
            status = dataset_api.label_rename_status("job")
        self.assertTrue(status.done)
        self.assertIsNone(status.error)
        self.assertIn("superseded", status.message.lower())

    def test_genuine_export_failure_remains_failed(self):
        session = SessionState()
        session.dataset_jobs["job"] = {
            "done": False,
            "error": None,
            "job_type": "label_rename_autosave",
        }
        generation = self._generation(self.root)

        def exporter(**_kwargs):
            return [("COCO", False, RuntimeError("expected"))]

        with self._patch_exports(exporter), patch.object(
            dataset_api, "get_session", return_value=session
        ):
            self._run_job(session, generation)

        job = session.dataset_jobs["job"]
        self.assertTrue(job["done"])
        self.assertEqual(job["error"], "export_failed")

    def test_successful_job_behavior_is_unchanged(self):
        session = SessionState()
        session.dataset_jobs["job"] = {
            "done": False,
            "error": None,
            "job_type": "label_rename_autosave",
        }
        generation = self._generation(self.root)

        def exporter(**_kwargs):
            return [("COCO", True, None)]

        with self._patch_exports(exporter), patch.object(
            dataset_api, "get_session", return_value=session
        ):
            self._run_job(session, generation)

        job = session.dataset_jobs["job"]
        self.assertTrue(job["done"])
        self.assertIsNone(job["error"])
        self.assertIn("completed", job["message"].lower())

    def test_reset_invalidates_waiting_job_without_recreating_job_entry(self):
        session = SessionState(dataset_path=self.root)
        session.dataset_jobs["job"] = {
            "done": False,
            "error": None,
            "job_type": "label_rename_autosave",
        }
        generation = self._generation(self.root)
        waiting = threading.Event()
        calls = []
        original_lock = dataset_api.dataset_export_lock

        @contextmanager
        def gated_lock(path):
            waiting.set()
            with original_lock(path):
                yield

        def exporter(**_kwargs):
            calls.append(True)
            return [("COCO", True, None)]

        with self._patch_exports(exporter), patch.object(
            dataset_api, "get_session", return_value=session
        ), patch.object(dataset_api, "dataset_export_lock", gated_lock):
            with original_lock(str(self.root)):
                worker = threading.Thread(target=lambda: self._run_job(session, generation))
                worker.start()
                self.assertTrue(waiting.wait(1))
                session.reset()
            worker.join(1)

        self.assertFalse(worker.is_alive())
        self.assertEqual(calls, [])
        self.assertNotIn("job", session.dataset_jobs)
        self.assertEqual(current_dataset_export_generation(str(self.root)), 0)

    def test_missing_generation_is_stale_and_cannot_recreate_state(self):
        generation = self._generation(self.root)
        clear_dataset_export_generation(str(self.root))
        calls = []
        superseded = []

        def exporter(**_kwargs):
            calls.append(True)
            return [("COCO", True, None)]

        with self._patch_exports(exporter):
            result = self._rename_generation(
                self.root, generation, lambda: superseded.append(True)
            )

        self.assertEqual(result, (0, True))
        self.assertEqual(calls, [])
        self.assertEqual(superseded, [True])
        self.assertEqual(current_dataset_export_generation(str(self.root)), 0)

    def test_reset_and_reopen_same_path_does_not_revive_old_generation(self):
        session = SessionState(dataset_path=self.root)
        old_generation = self._generation(self.root)
        session.reset()
        new_generation = self._generation(self.root)
        calls = []

        def exporter(**_kwargs):
            calls.append(True)
            return [("COCO", True, None)]

        with self._patch_exports(exporter):
            self._rename_generation(self.root, old_generation)
            self._rename_generation(self.root, new_generation)

        self.assertGreater(new_generation, old_generation)
        self.assertEqual(len(calls), 1)

    def test_switch_does_not_apply_new_dataset_state_to_old_job(self):
        session = SessionState(dataset_path=self.root, labels=["dataset-a"])
        session.dataset_jobs["job"] = {
            "done": False,
            "error": None,
            "job_type": "label_rename_autosave",
        }
        old_generation = self._generation(self.root)
        session.reset()
        session.dataset_path = self.other
        session.labels = ["dataset-b"]
        observed = []

        def exporter(**kwargs):
            observed.append(list(kwargs["class_labels"]))
            return [("COCO", True, None)]

        with self._patch_exports(exporter), patch.object(
            dataset_api, "get_session", return_value=session
        ):
            self._run_job(session, old_generation)

        self.assertEqual(observed, [])
        self.assertEqual(session.labels, ["dataset-b"])
        self.assertEqual(current_dataset_export_generation(str(self.root)), 0)

    def test_generation_registry_is_normalized_independent_and_reset_bounded(self):
        equivalent = self.root / "child" / ".."
        (self.root / "child").mkdir()
        first = self._generation(self.root)
        self.assertEqual(current_dataset_export_generation(str(equivalent)), first)
        other_generation = self._generation(self.other)
        self.assertNotEqual(first, other_generation)

        clear_dataset_export_generation(str(self.root))
        self.assertEqual(current_dataset_export_generation(str(self.root)), 0)
        self.assertEqual(
            current_dataset_export_generation(str(self.other)), other_generation
        )

        cycle_keys = []
        for index in range(10):
            path = self.root / f"cycle-{index}"
            path.mkdir()
            session = SessionState(dataset_path=path)
            with dataset_export_lock(str(path)):
                advance_dataset_export_generation(str(path))
            cycle_keys.append(save_coordination._dataset_key(str(path)))
            session.reset()

        self.assertTrue(
            all(key not in save_coordination._dataset_generations for key in cycle_keys)
        )


if __name__ == "__main__":
    unittest.main()
