from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from gui.web.backend.api import dataset
from gui.web.backend.schemas import DatasetLoadRequest, DatasetStats
from gui.web.backend.session import SessionState


class DatasetLoadingInventoryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="ctl-load-inventory-")
        self.root = Path(self.temp.name)
        image = self.root / "images" / "one.png"
        image.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (8, 8), "white").save(image)

    def tearDown(self):
        self.temp.cleanup()

    def test_skip_validation_reuses_current_process_stats_without_rescan(self):
        cached = DatasetStats(
            total_images=1,
            annotated_images=1,
            app_annotated_images=0,
            formats=["Image Mask"],
            mask_files=1,
        )
        session = SessionState()
        with patch.object(dataset, "get_session", return_value=session), patch.object(
            dataset, "_latest_cached_validation_stats", return_value=cached
        ), patch.object(
            dataset,
            "_apply_precise_annotated_count",
            side_effect=AssertionError("validated inventory must not be rescanned"),
        ):
            response = dataset.load_dataset(
                DatasetLoadRequest(path=str(self.root), skip_validation=True)
            )
        self.assertTrue(response.success)
        self.assertIs(response.stats, cached)

    def test_uncached_skip_validation_builds_one_minimal_inventory(self):
        minimal = DatasetStats(
            total_images=1,
            annotated_images=0,
            app_annotated_images=0,
            formats=[],
        )
        session = SessionState()
        with patch.object(dataset, "get_session", return_value=session), patch.object(
            dataset, "_latest_cached_validation_stats", return_value=None
        ), patch.object(
            dataset, "_minimal_stats_from_images", return_value=minimal
        ) as build:
            response = dataset.load_dataset(
                DatasetLoadRequest(path=str(self.root), skip_validation=True)
            )
        self.assertTrue(response.success)
        build.assert_called_once()
        self.assertIs(response.stats, minimal)


if __name__ == "__main__":
    unittest.main()
