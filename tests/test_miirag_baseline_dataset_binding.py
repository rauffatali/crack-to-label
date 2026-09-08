from __future__ import annotations

from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]
DISPATCH = ROOT / "gui" / "web" / "backend" / "api" / "miirag_baseline_adoption_dispatch.py"
MAIN = ROOT / "gui" / "web" / "backend" / "main.py"
BRIDGE = ROOT / "gui" / "web" / "backend" / "api" / "miirag_trainer_bridge.py"


class MiiragBaselineDatasetBindingContractTests(unittest.TestCase):
    def test_unconfigured_human_loop_binds_loaded_setup_dataset(self) -> None:
        source = DISPATCH.read_text(encoding="utf-8")
        self.assertIn('loaded_raw = str(getattr(session, "dataset_path", "") or "").strip()', source)
        self.assertIn('update_local_config({"dataset": {"path": str(loaded)}})', source)
        self.assertIn('detail="Load a dataset in Setup before continuing the Human Loop workflow."', source)

    def test_existing_dataset_identity_is_not_silently_overwritten(self) -> None:
        source = DISPATCH.read_text(encoding="utf-8")
        self.assertIn("The dataset loaded in Setup differs from the dataset already bound to Human Loop.", source)
        configured_branch = source.index("if configured_raw:")
        persistence = source.index('update_local_config({"dataset": {"path": str(loaded)}})')
        self.assertLess(configured_branch, persistence)

    def test_dispatch_delegates_to_verified_bridge_and_mounts_first(self) -> None:
        dispatch = DISPATCH.read_text(encoding="utf-8")
        bridge = BRIDGE.read_text(encoding="utf-8")
        main = MAIN.read_text(encoding="utf-8")
        self.assertIn("return miirag_trainer_bridge.adopt_baseline_from_trainer(body)", dispatch)
        self.assertIn("service.verify_artifacts(run_id, attempt_id)", bridge)
        dispatch_mount = main.index("app.include_router(miirag_baseline_adoption_dispatch.router)")
        bridge_mount = main.index("app.include_router(miirag_trainer_bridge.router)")
        self.assertLess(dispatch_mount, bridge_mount)

    def test_adaptation_prepare_binds_dataset_before_legacy_bridge(self) -> None:
        dispatch = DISPATCH.read_text(encoding="utf-8")
        main = MAIN.read_text(encoding="utf-8")
        route = '@router.post("/adaptation/prepare")'
        self.assertIn(route, dispatch)
        route_start = dispatch.index(route)
        binding = dispatch.index("_ensure_dataset_binding()", route_start)
        delegation = dispatch.index(
            "return miirag_trainer_bridge.prepare_trainer_adaptation(body)",
            route_start,
        )
        self.assertLess(binding, delegation)
        dispatch_mount = main.index("app.include_router(miirag_baseline_adoption_dispatch.router)")
        bridge_mount = main.index("app.include_router(miirag_trainer_bridge.router)")
        self.assertLess(dispatch_mount, bridge_mount)


if __name__ == "__main__":
    unittest.main()
