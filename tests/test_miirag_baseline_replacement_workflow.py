"""Integration contracts for supported Human Loop baseline replacement."""

from __future__ import annotations

from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]
DISPATCH = ROOT / "gui" / "web" / "backend" / "api" / "miirag_baseline_adoption_dispatch.py"
API = ROOT / "gui" / "web" / "frontend" / "src" / "api" / "miirag.ts"
PAGE = ROOT / "gui" / "web" / "frontend" / "src" / "pages" / "HumanLoopWorkspacePage.tsx"


class BaselineReplacementWorkflowContracts(unittest.TestCase):
    def test_backend_exposes_guarded_verified_trainer_replacement(self) -> None:
        source = DISPATCH.read_text(encoding="utf-8")
        self.assertIn('@router.post("/models/baseline/replace-from-trainer")', source)
        self.assertIn("_ensure_dataset_binding()", source)
        self.assertIn("_verified_training_run(body.run_id)", source)
        self.assertIn("_pending_handoff(service)", source)
        self.assertIn("ModelVersionStatus.CANDIDATE", source)
        self.assertIn("service.replace_active_baseline(entry)", source)

    def test_frontend_uses_supported_replacement_api_not_manual_model_mutation(self) -> None:
        api = API.read_text(encoding="utf-8")
        page = PAGE.read_text(encoding="utf-8")
        self.assertIn("replaceMiiragBaselineFromTrainer", api)
        self.assertIn("/miirag/models/baseline/replace-from-trainer", api)
        self.assertIn("Use as new baseline", page)
        self.assertIn("replaceMiiragBaselineFromTrainer(run.run_id)", page)
        self.assertIn("BASELINE_REPLACEMENT_BLOCKED_STATES", page)
        self.assertIn("Completed feedback and audit evidence are preserved", page)
        self.assertNotIn("terminal commands to switch", page)


if __name__ == "__main__":
    unittest.main()
