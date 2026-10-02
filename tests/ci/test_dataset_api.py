from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image

from core.io.dataset_idx import CACHE_FILENAME
from core.state.app import AppState
from gui.web.backend.api import dataset
from gui.web.backend.schemas import DatasetLoadRequest
from gui.web.backend.session import SessionState


class DatasetApiSmokeTests(unittest.TestCase):
    def test_loads_generated_dataset_without_model_runtime(self) -> None:
        with TemporaryDirectory(prefix="crack-to-label-ci-load-") as temp_dir:
            root = Path(temp_dir) / "dataset"
            images_dir = root / "images"
            images_dir.mkdir(parents=True)
            Image.new("RGB", (8, 6), color=(255, 255, 255)).save(
                images_dir / "frame.png"
            )
            session = SessionState()

            with patch.object(dataset, "get_session", return_value=session):
                response = dataset.load_dataset(
                    DatasetLoadRequest(path=str(root))
                )

            self.assertTrue(response.success)
            self.assertEqual(session.images, ["images/frame.png"])
            self.assertEqual(
                [image.rel_path for image in response.images],
                ["images/frame.png"],
            )
            self.assertTrue((root / CACHE_FILENAME).is_file())

    def test_invalid_replacement_preserves_the_loaded_session(self) -> None:
        with TemporaryDirectory(prefix="crack-to-label-ci-failed-load-") as temp_dir:
            root = Path(temp_dir)
            current_path = root / "current"
            current_path.mkdir()
            missing_path = root / "missing"
            app_state = AppState()
            app_state.reset(
                dataset_path=current_path,
                images=["images/kept.png"],
                class_labels=["crack"],
            )
            controller = object()
            session = SessionState(
                dataset_path=current_path,
                images=["images/kept.png"],
                labels=["crack"],
                app_state=app_state,
                controller=controller,
            )

            with patch.object(dataset, "get_session", return_value=session):
                response = dataset.load_dataset(
                    DatasetLoadRequest(path=str(missing_path))
                )

            self.assertFalse(response.success)
            self.assertEqual(session.dataset_path, current_path)
            self.assertEqual(session.images, ["images/kept.png"])
            self.assertEqual(session.labels, ["crack"])
            self.assertIs(session.app_state, app_state)
            self.assertIs(session.controller, controller)


if __name__ == "__main__":
    unittest.main()
