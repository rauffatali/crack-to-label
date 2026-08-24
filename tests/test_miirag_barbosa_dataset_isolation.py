from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import tempfile
import unittest

from gui.web.backend.services import trainer_dataset_context as context_service


ROOT = Path(__file__).resolve().parents[1]


class TrainerDatasetIsolationTests(unittest.TestCase):
    def tearDown(self) -> None:
        context_service.reset_for_tests()

    def test_binding_frozen_batch_does_not_require_annotation_session_mutation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch.object(context_service, "load_images", return_value=["images/a.jpg", "images/b.jpg"]), patch.object(
                context_service, "extract_dataset_labels", return_value=["crack"]
            ):
                bound = context_service.bind_trainer_dataset(
                    root,
                    handoff_id="handoff-123",
                    source_dataset_path=root.parent,
                )
            self.assertEqual(bound.dataset_path, root.resolve())
            self.assertEqual(bound.images, ("images/a.jpg", "images/b.jpg"))
            self.assertEqual(bound.labels, ("crack",))
            self.assertEqual(context_service.current_trainer_dataset(), bound)

    def test_clear_is_handoff_guarded(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(context_service, "load_images", return_value=["images/a.jpg"]), patch.object(
                context_service, "extract_dataset_labels", return_value=[]
            ):
                context_service.bind_trainer_dataset(tmp, handoff_id="handoff-a")
            self.assertFalse(context_service.clear_trainer_dataset(handoff_id="handoff-b"))
            self.assertIsNotNone(context_service.current_trainer_dataset())
            self.assertTrue(context_service.clear_trainer_dataset(handoff_id="handoff-a"))
            self.assertIsNone(context_service.current_trainer_dataset())

    def test_planning_override_uses_context_and_falls_back_when_cleared(self) -> None:
        # Isolate installer globals because this regression intentionally tests the
        # one-time process installation contract.
        previous_installed = context_service._INSTALLED
        previous_original = context_service._ORIGINAL_PLANNING_SESSION
        try:
            context_service._INSTALLED = False
            context_service._ORIGINAL_PLANNING_SESSION = None
            annotation_root = Path("/annotation")
            legacy = SimpleNamespace(
                _planning_session=lambda: (annotation_root, ["images/original.jpg"], ["original"])
            )
            context_service.install_trainer_planning_context(legacy)
            self.assertEqual(legacy._planning_session()[0], annotation_root)
            with tempfile.TemporaryDirectory() as tmp:
                with patch.object(context_service, "load_images", return_value=["images/feedback.jpg"]), patch.object(
                    context_service, "extract_dataset_labels", return_value=["crack"]
                ):
                    context_service.bind_trainer_dataset(tmp, handoff_id="handoff-a")
                root, images, labels = legacy._planning_session()
                self.assertEqual(root, Path(tmp).resolve())
                self.assertEqual(images, ["images/feedback.jpg"])
                self.assertEqual(labels, ["crack"])
                context_service.clear_trainer_dataset(handoff_id="handoff-a")
                self.assertEqual(legacy._planning_session()[0], annotation_root)
        finally:
            context_service._INSTALLED = previous_installed
            context_service._ORIGINAL_PLANNING_SESSION = previous_original

    def test_frontend_no_longer_loads_feedback_batch_as_global_dataset(self) -> None:
        source = (ROOT / "gui" / "web" / "frontend" / "src" / "api" / "miirag.ts").read_text(encoding="utf-8")
        prepare_start = source.index("export async function prepareMiiragAdaptation")
        prepare_end = source.index("export async function clearMiiragTrainerDatasetContext")
        prepare = source[prepare_start:prepare_end]
        self.assertIn("/trainer/dataset-context", prepare)
        self.assertNotIn("/dataset/load", prepare.replace("// /dataset/load", ""))

    def test_context_is_mounted_before_trainer_readiness_routes(self) -> None:
        source = (ROOT / "gui" / "web" / "backend" / "main.py").read_text(encoding="utf-8")
        context_mount = source.index("app.include_router(trainer_dataset_context.router)")
        readiness_mount = source.index("app.include_router(trainer_readiness_dispatch.router)")
        self.assertLess(context_mount, readiness_mount)
        self.assertIn("install_trainer_planning_context(trainer)", source)


if __name__ == "__main__":
    unittest.main()
