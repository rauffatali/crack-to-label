"""Regression tests for resumable snapshots and the Snapshot Library UI contract."""

from __future__ import annotations

from pathlib import Path
import tempfile
import threading
import unittest

from core.trainer.resumable_task_snapshot_materialization import (
    RESUME_CANDIDATES_FILENAME,
    RESUME_ROOT_NAME,
    ResumableTaskAwareSnapshotMaterializationService,
    _append_candidate_journal,
    _read_candidate_journal,
    _write_resume_state,
    resumable_snapshot_metadata,
)
from core.trainer.snapshot_materialization import INTERRUPTED, READY


class SnapshotResumeJournalTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory(prefix="ctl-snapshot-resume-")
        self.root = Path(self.temp.name) / "snapshots"
        self.root.mkdir(parents=True)
        self.snapshot_id = "snapshot-" + "a" * 64
        self.specification_digest = "sha256:" + "b" * 64
        self.stage_relative = f".staging/{self.snapshot_id[:24]}-attempt"
        self.stage = self.root / self.stage_relative
        self.stage.mkdir(parents=True)

    def tearDown(self) -> None:
        self.temp.cleanup()

    def write_state(self, phase: str = "candidates", completed: int = 0) -> None:
        _write_resume_state(
            self.root,
            self.snapshot_id,
            specification_digest=self.specification_digest,
            staging_relative_path=self.stage_relative,
            phase=phase,
            completed_candidates=completed,
            completed_files=completed * 2,
            completed_bytes=completed * 100,
        )

    def test_append_only_candidate_journal_ignores_only_incomplete_tail(self) -> None:
        self.write_state()
        _append_candidate_journal(
            self.root,
            self.snapshot_id,
            {
                "schema_version": 1,
                "stable_id": "candidate-1",
                "local_row": {"snapshot_image_id": "train-000001"},
                "source_row": {"snapshot_image_id": "train-000001"},
                "emitted": [
                    {
                        "relative_path": "data/train/images/train-000001.png",
                        "byte_size": 1,
                        "sha256": "sha256:" + "1" * 64,
                    },
                    {
                        "relative_path": "data/train/annotations/train-000001.json",
                        "byte_size": 1,
                        "sha256": "sha256:" + "2" * 64,
                    },
                ],
            },
        )
        journal_path = (
            self.root / RESUME_ROOT_NAME / self.snapshot_id / RESUME_CANDIDATES_FILENAME
        )
        with journal_path.open("ab") as handle:
            handle.write(b'{"schema_version":1,"stable_id":"unfinished"')
        rows = _read_candidate_journal(self.root, self.snapshot_id)
        self.assertEqual([row["stable_id"] for row in rows], ["candidate-1"])

    def test_interrupted_snapshot_with_stage_and_state_is_resumable(self) -> None:
        self.write_state(phase="verifying", completed=7)
        record = {
            "snapshot_id": self.snapshot_id,
            "state": INTERRUPTED,
            "staging_relative_path": self.stage_relative,
            "failure_code": "MATERIALIZATION_INTERRUPTED",
        }
        metadata = resumable_snapshot_metadata(self.root, record)
        self.assertTrue(metadata["resumable"])
        self.assertEqual(metadata["resume_phase"], "verifying")
        self.assertEqual(metadata["completed_candidates"], 7)

    def test_ready_snapshot_is_never_resumable_even_if_resume_files_exist(self) -> None:
        self.write_state(phase="promoting", completed=9)
        record = {
            "snapshot_id": self.snapshot_id,
            "state": READY,
            "staging_relative_path": self.stage_relative,
            "failure_code": None,
        }
        self.assertFalse(resumable_snapshot_metadata(self.root, record)["resumable"])

    def test_stale_or_digest_failure_is_not_offered_for_resume(self) -> None:
        self.write_state()
        for failure_code in (
            "SPECIFICATION_STALE",
            "SOURCE_MUTATED_OR_DIGEST_MISMATCH",
            "SOURCE_ANNOTATION_DIGEST_MISMATCH",
        ):
            with self.subTest(failure_code=failure_code):
                record = {
                    "snapshot_id": self.snapshot_id,
                    "state": INTERRUPTED,
                    "staging_relative_path": self.stage_relative,
                    "failure_code": failure_code,
                }
                self.assertFalse(
                    resumable_snapshot_metadata(self.root, record)["resumable"]
                )

    def test_pause_is_cooperative_and_does_not_mark_ready_snapshot_mutable(self) -> None:
        service = ResumableTaskAwareSnapshotMaterializationService(
            self.root, max_workers=1
        )
        try:
            active_record = {
                "snapshot_id": self.snapshot_id,
                "specification_id": "snapshot-spec-" + "1" * 24,
                "specification_digest": self.specification_digest,
                "dataset_id": "dataset-test",
                "model_family_id": "yolo11-segmentation",
                "training_adapter_id": "ultralytics-yolo-segmentation",
                "annotation_source": "source_dataset",
                "state": "COPYING_IMAGES",
                "current_stage": "copying_images",
                "candidate_count": 10,
                "train_count": 8,
                "validation_count": 2,
                "confirmed_empty_count": 0,
                "estimated_bytes": 1000,
                "materialized_bytes": 0,
                "total_files": 20,
                "completed_files": 4,
                "total_bytes": 1000,
                "completed_bytes": 200,
                "created_at": "2026-01-01T00:00:00+00:00",
                "started_at": "2026-01-01T00:00:00+00:00",
                "updated_at": "2026-01-01T00:00:00+00:00",
                "integrity_status": "pending",
                "cancellable": True,
                "attempt_id": "attempt",
                "staging_relative_path": self.stage_relative,
                "request": {},
                "finalized_specification": {},
            }
            service.registry.put(active_record)
            event = threading.Event()
            service._cancel[self.snapshot_id] = event
            paused = service.pause(self.snapshot_id)
            self.assertTrue(event.is_set())
            self.assertEqual(paused["current_stage"], "pausing")

            ready_id = "snapshot-" + "c" * 64
            service.registry.put(
                {
                    **active_record,
                    "snapshot_id": ready_id,
                    "state": READY,
                    "current_stage": "ready",
                }
            )
            with self.assertRaisesRegex(Exception, "ready snapshot cannot be paused"):
                service.pause(ready_id)
        finally:
            service.close()


class SnapshotWorkspaceSourceContractTests(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(__file__).resolve().parents[1]

    def test_workspace_keeps_one_scroll_owner_and_mutually_exclusive_actions(self) -> None:
        workspace = (
            self.root
            / "gui/web/frontend/src/components/trainer/SnapshotWorkspace.tsx"
        ).read_text(encoding="utf-8")
        wrapper = (
            self.root / "gui/web/frontend/src/pages/TrainerPageV2Scrollable.tsx"
        ).read_text(encoding="utf-8")

        # Snapshot workspace must not introduce another viewport-sized vertical
        # scroller under the established Trainer scroll frame.
        self.assertNotIn("h-[100dvh]", workspace)
        self.assertNotIn("overflow-y-auto", workspace)
        self.assertIn("overflow-y-auto overflow-x-hidden", wrapper)

        # Cards always open details. Lifecycle actions appear only after the
        # backend-backed details view has resolved the current state.
        self.assertIn("View details →", workspace)
        self.assertIn("details.primary_action === 'train'", workspace)
        self.assertIn("details.primary_action === 'resume'", workspace)
        self.assertIn("details.primary_action === 'pause'", workspace)
        self.assertIn(
            "No split, scan, conversion, or snapshot creation will run again",
            workspace,
        )

    def test_backend_router_is_mounted_before_legacy_trainer(self) -> None:
        main = (self.root / "gui/web/backend/main.py").read_text(encoding="utf-8")
        resume_index = main.index(
            "app.include_router(trainer_snapshot_resume_dispatch.router)"
        )
        legacy_index = main.index("app.include_router(trainer.router)")
        self.assertLess(resume_index, legacy_index)

    def test_pause_transition_has_no_duplicate_action(self) -> None:
        dispatch = (
            self.root
            / "gui/web/backend/api/trainer_snapshot_resume_dispatch.py"
        ).read_text(encoding="utf-8")
        self.assertIn('current_stage == "pausing"', dispatch)
        self.assertIn('primary_action = "none"', dispatch)
        self.assertIn("_safe_restart_from_zero", dispatch)

    def test_fast_snapshot_io_patches_resumable_module_bindings(self) -> None:
        fast_io = (
            self.root / "gui/web/backend/api/trainer_snapshot_fast_io.py"
        ).read_text(encoding="utf-8")
        self.assertIn("resumable_task_snapshot_materialization", fast_io)
        self.assertIn(
            "resumable_materialization._copy_image_verified = _copy_image_verified_fast",
            fast_io,
        )
        self.assertIn(
            "resumable_materialization._atomic_write_json = _staging_atomic_write_json",
            fast_io,
        )


if __name__ == "__main__":
    unittest.main()
