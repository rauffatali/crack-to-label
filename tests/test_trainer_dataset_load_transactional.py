"""Regression tests for reliable, transactional Setup dataset loading."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

from gui.web.backend.api import dataset_load_dispatch
from gui.web.backend.schemas import DatasetLoadRequest
from gui.web.backend.session import get_session


class TransactionalDatasetLoadTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory(prefix="ctl-dataset-load-")
        self.root = Path(self.temp.name)
        self.session = get_session()
        self.session.reset()

    def tearDown(self) -> None:
        self.session.reset()
        self.temp.cleanup()

    def make_dataset(self, name: str, *, image_count: int = 1) -> Path:
        root = self.root / name
        images = root / "images"
        images.mkdir(parents=True)
        for index in range(image_count):
            Image.new("RGB", (24, 16), (index * 30, 20, 10)).save(
                images / f"image-{index}.png"
            )
        return root

    def load(self, path: Path, *, skip_validation: bool = False):
        return dataset_load_dispatch.load_dataset(
            DatasetLoadRequest(
                path=str(path),
                skip_validation=skip_validation,
                labels=["crack"],
            )
        )

    def test_fresh_session_loads_without_async_prevalidation(self) -> None:
        dataset = self.make_dataset("fresh")
        response = self.load(dataset, skip_validation=False)

        self.assertTrue(response.success)
        self.assertEqual(len(response.images), 1)
        self.assertTrue(self.session.is_loaded())
        self.assertEqual(self.session.dataset_path, dataset.resolve())

    def test_validated_preflight_is_optional_for_load(self) -> None:
        dataset = self.make_dataset("skip-preflight")
        response = self.load(dataset, skip_validation=True)

        self.assertTrue(response.success)
        self.assertTrue(self.session.is_loaded())
        self.assertEqual(self.session.dataset_path, dataset.resolve())

    def test_replacing_loaded_dataset_commits_complete_new_session(self) -> None:
        first = self.make_dataset("first", image_count=1)
        second = self.make_dataset("second", image_count=2)
        self.load(first)
        first_generation = self.session.dataset_generation

        response = self.load(second)

        self.assertTrue(response.success)
        self.assertEqual(len(response.images), 2)
        self.assertEqual(self.session.dataset_path, second.resolve())
        self.assertEqual(len(self.session.images), 2)
        self.assertIsNotNone(self.session.app_state)
        self.assertIsNotNone(self.session.controller)
        self.assertNotEqual(self.session.dataset_generation, first_generation)

    def test_failed_replacement_preserves_previous_usable_session(self) -> None:
        first = self.make_dataset("first")
        second = self.make_dataset("second")
        self.load(first)
        previous_generation = self.session.dataset_generation
        previous_state = self.session.app_state
        previous_controller = self.session.controller
        previous_images = list(self.session.images)

        with patch.object(
            dataset_load_dispatch.legacy,
            "AnnotationController",
            side_effect=RuntimeError("synthetic controller failure"),
        ):
            with self.assertRaises(Exception):
                self.load(second)

        self.assertTrue(self.session.is_loaded())
        self.assertEqual(self.session.dataset_path, first.resolve())
        self.assertEqual(self.session.dataset_generation, previous_generation)
        self.assertIs(self.session.app_state, previous_state)
        self.assertIs(self.session.controller, previous_controller)
        self.assertEqual(self.session.images, previous_images)

    def test_empty_skip_validation_target_does_not_replace_loaded_dataset(self) -> None:
        first = self.make_dataset("first")
        empty = self.make_dataset("empty", image_count=0)
        self.load(first)
        previous_generation = self.session.dataset_generation
        previous_state = self.session.app_state

        response = self.load(empty, skip_validation=True)

        self.assertFalse(response.success)
        self.assertTrue(self.session.is_loaded())
        self.assertEqual(self.session.dataset_path, first.resolve())
        self.assertEqual(self.session.dataset_generation, previous_generation)
        self.assertIs(self.session.app_state, previous_state)

    def test_equivalent_path_spelling_uses_same_dataset_fast_path(self) -> None:
        dataset = self.make_dataset("same")
        self.load(dataset)
        generation = self.session.dataset_generation
        controller = self.session.controller

        # Preserve a genuine syntactic difference so this exercises canonical
        # identity rather than Path's automatic removal of a trailing '.'.
        equivalent = dataset.parent / dataset.name / ".." / dataset.name
        self.assertNotEqual(str(equivalent), str(dataset))
        response = self.load(equivalent)

        self.assertTrue(response.success)
        self.assertEqual(self.session.dataset_generation, generation)
        self.assertIs(self.session.controller, controller)


if __name__ == "__main__":
    unittest.main()
