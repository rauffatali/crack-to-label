"""Regression tests for reliable, transactional Setup dataset loading."""

from __future__ import annotations

import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

from core.io.utils import resolve_dataset_export_dir
from gui.web.backend.api import dataset_load_dispatch
from gui.web.backend.schemas import DatasetLoadRequest
from gui.web.backend.session import get_session


class _DummyRunner:
    pass


class TransactionalDatasetLoadTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory(prefix="ctl-dataset-load-")
        self.root = Path(self.temp.name)
        self.session = get_session()
        self.original_settings = copy.deepcopy(self.session.settings)
        self.session.reset()
        self.session.clear_hf_session()

    def tearDown(self) -> None:
        self.session.reset()
        self.session.settings = copy.deepcopy(self.original_settings)
        self.session.clear_hf_session()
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

    def test_successful_replacement_retires_runner_and_preserves_user_session_state(self) -> None:
        first = self.make_dataset("first")
        second = self.make_dataset("second")
        self.load(first)

        runner = _DummyRunner()
        self.session.set_ai_runner(runner, {"model": "synthetic-runner"})
        self.session.prediction_lock_for(runner)
        self.session.settings["ai"]["confidence"] = 0.73
        self.session.set_hf_session(
            "synthetic-test-token",
            source="test",
            account="test-account",
        )

        with patch("models.base.dispose_model_runner") as dispose:
            response = self.load(second)

        self.assertTrue(response.success)
        dispose.assert_called_once()
        self.assertIs(dispose.call_args.args[0], runner)
        self.assertIsNone(self.session.ai_runner)
        self.assertIsNone(self.session.ai_config)
        self.assertEqual(self.session.settings["ai"]["confidence"], 0.73)
        self.assertEqual(self.session.hf_token, "synthetic-test-token")
        self.assertEqual(self.session.hf_token_source, "test")
        self.assertEqual(self.session.hf_account, "test-account")

    def test_failed_replacement_preserves_previous_usable_session(self) -> None:
        first = self.make_dataset("first")
        second = self.make_dataset("second")
        self.load(first)
        previous_generation = self.session.dataset_generation
        previous_state = self.session.app_state
        previous_controller = self.session.controller
        previous_images = list(self.session.images)
        runner = _DummyRunner()
        self.session.set_ai_runner(runner, {"model": "synthetic-runner"})
        self.session.prediction_lock_for(runner)

        with patch("models.base.dispose_model_runner") as dispose:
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
        self.assertIs(self.session.ai_runner, runner)
        dispose.assert_not_called()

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

    def test_same_dataset_fast_path_refreshes_cached_app_output_stats(self) -> None:
        dataset = self.make_dataset("same-stats")
        initial = self.load(dataset)
        self.assertIsNotNone(initial.stats)
        self.assertEqual(initial.stats.app_annotated_images, 0)

        output_root = Path(
            resolve_dataset_export_dir(
                str(dataset.resolve()),
                "images/image-0.png",
                "output",
                use_split_dirs=True,
            )
        )
        yolo_dir = output_root / "mask" / "yolo"
        yolo_dir.mkdir(parents=True, exist_ok=True)
        (yolo_dir / "image-0.txt").write_text(
            "0 0.10 0.10 0.80 0.10 0.80 0.80 0.10 0.80\n",
            encoding="utf-8",
        )

        stale = copy.deepcopy(initial.stats)
        with patch.object(
            dataset_load_dispatch.legacy,
            "_latest_cached_validation_stats",
            return_value=stale,
        ):
            refreshed = self.load(dataset)

        self.assertTrue(refreshed.success)
        self.assertIsNotNone(refreshed.stats)
        self.assertEqual(refreshed.stats.app_annotated_images, 1)
        self.assertEqual(refreshed.stats.app_progress.processed_images, 1)

    def test_minimal_stats_fallback_survives_inventory_failure(self) -> None:
        dataset = self.make_dataset("stats-fallback")

        with patch.object(
            dataset_load_dispatch.legacy,
            "_collect_annotation_domain_inventory",
            side_effect=RuntimeError("synthetic inventory failure"),
        ):
            stats = dataset_load_dispatch.legacy._minimal_stats_from_images(
                dataset.resolve(),
                ["images/0.png"],
            )

        self.assertEqual(stats.total_images, 1)
        self.assertEqual(stats.annotated_images, 0)
        self.assertEqual(stats.app_annotated_images, 0)
        self.assertFalse(stats.has_app_output)
        self.assertEqual(stats.app_progress.processed_images, 0)

    def test_main_routes_transactional_loader_before_legacy_loader(self) -> None:
        # FastAPI/Starlette dispatches the first matching route.  The production
        # app intentionally keeps the legacy dataset router for every other
        # endpoint, so verify the transactional /load override is actually first.
        from gui.web.backend import main

        matching = [
            route
            for route in main.app.routes
            if getattr(route, "path", None) == "/api/dataset/load"
            and "POST" in (getattr(route, "methods", set()) or set())
        ]
        self.assertGreaterEqual(len(matching), 2)
        self.assertIs(matching[0].endpoint, dataset_load_dispatch.load_dataset)


if __name__ == "__main__":
    unittest.main()
