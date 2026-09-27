"""Regression guards for restarting interrupted real training runs."""

from __future__ import annotations

from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]
BACKEND = ROOT / "gui" / "web" / "backend" / "api" / "trainer_run_restart_dispatch.py"
MAIN = ROOT / "gui" / "web" / "backend" / "main.py"
RECOVERY = ROOT / "gui" / "web" / "frontend" / "src" / "components" / "trainer" / "TrainingRecoveryPanel.tsx"
SCROLLABLE = ROOT / "gui" / "web" / "frontend" / "src" / "pages" / "TrainerPageV2Scrollable.tsx"


class TrainerTrainingRestartWorkspaceTests(unittest.TestCase):
    def test_restart_route_preserves_run_and_creates_new_attempt_through_existing_service(self):
        source = BACKEND.read_text(encoding="utf-8")
        self.assertIn('/runs/{run_id}/restart-local-training', source)
        self.assertIn('RETRYABLE_RUN_STATES', source)
        self.assertIn('service.retry(run_id)', source)
        self.assertIn('service.start(', source)
        self.assertNotIn('create_run(', source)
        self.assertIn('current.get("status") == CREATED', source)
        self.assertIn('restart_preflight', source)

    def test_restart_route_is_mounted_before_legacy_trainer_routes(self):
        source = MAIN.read_text(encoding="utf-8")
        restart_index = source.index('app.include_router(trainer_run_restart_dispatch.router)')
        legacy_index = source.index('app.include_router(trainer.router)')
        self.assertLess(restart_index, legacy_index)

    def test_recovery_ui_requires_retryable_real_run_and_ready_verified_snapshot(self):
        source = RECOVERY.read_text(encoding="utf-8")
        self.assertIn('run.execution_mode === REAL_MODE', source)
        self.assertIn('run.retryable', source)
        self.assertIn('RETRYABLE.has(run.status)', source)
        self.assertIn("snapshot.state === 'READY'", source)
        self.assertIn("snapshot.integrity_status === 'verified'", source)
        self.assertIn('api.getTrainingRealPreflight', source)
        self.assertIn('Restart training', source)
        self.assertIn('Previous attempts stay in history.', source)

    def test_recovery_ui_has_no_competing_vertical_scroll_container(self):
        source = RECOVERY.read_text(encoding="utf-8")
        self.assertNotIn('overflow-y-auto', source)
        self.assertNotIn('h-screen', source)
        self.assertNotIn('100vh', source)
        scrollable = SCROLLABLE.read_text(encoding="utf-8")
        self.assertEqual(scrollable.count('trainer-scroll-frame h-full min-h-0 overflow-y-auto'), 1)
        self.assertIn('TrainingRecoveryPanel', scrollable)


if __name__ == "__main__":
    unittest.main()
