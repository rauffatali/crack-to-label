from __future__ import annotations

from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]
INVENTORY = ROOT / "gui" / "web" / "backend" / "api" / "miirag_trainer_inventory.py"
MAIN = ROOT / "gui" / "web" / "backend" / "main.py"


class MiiragTrainerInventoryContractTests(unittest.TestCase):
    def test_inventory_reads_complete_registry_then_filters_completed_segmentation(self) -> None:
        source = INVENTORY.read_text(encoding="utf-8")
        self.assertIn("service.registry.list_runs()", source)
        self.assertIn('raw.get("status") != COMPLETED', source)
        self.assertIn('raw.get("execution_mode") != REAL_EXECUTION_MODE', source)
        self.assertIn('raw.get("model_family_id") != SEGMENTATION_FAMILY_ID', source)
        self.assertIn("service.public_run(raw)", source)
        self.assertNotIn("list_runs([COMPLETED])", source)

    def test_inventory_does_not_require_human_loop_dataset_configuration(self) -> None:
        source = INVENTORY.read_text(encoding="utf-8")
        self.assertIn("def _registered_runs_if_configured", source)
        self.assertIn("except HTTPException as exc", source)
        self.assertIn("if exc.status_code == 409", source)
        self.assertIn("return {}", source)
        self.assertNotIn("human = miirag_trainer_bridge._service()\n    registered =", source)

    def test_inventory_route_precedes_legacy_bridge_route(self) -> None:
        source = MAIN.read_text(encoding="utf-8")
        inventory_mount = source.index("app.include_router(miirag_trainer_inventory.router)")
        bridge_mount = source.index("app.include_router(miirag_trainer_bridge.router)")
        self.assertLess(inventory_mount, bridge_mount)

    def test_adoption_still_owned_by_verified_bridge(self) -> None:
        bridge = (ROOT / "gui" / "web" / "backend" / "api" / "miirag_trainer_bridge.py").read_text(encoding="utf-8")
        inventory = INVENTORY.read_text(encoding="utf-8")
        self.assertIn('@router.post("/models/baseline/from-trainer")', bridge)
        self.assertIn("service.verify_artifacts(run_id, attempt_id)", bridge)
        self.assertNotIn("baseline/from-trainer", inventory)


if __name__ == "__main__":
    unittest.main()
