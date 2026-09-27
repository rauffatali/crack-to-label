"""Unit tests for MIIRAG reproducible baseline split manifests."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import tempfile
import unittest

from core.miirag.splits import (
    DatasetSplitConfig,
    build_split_manifest,
    load_split_manifest,
    save_split_manifest,
)


class DatasetSplitManifestTests(unittest.TestCase):
    """Verify deterministic, non-overlapping, protected dataset assignments."""

    def setUp(self) -> None:
        self.images = [f"images/road-{index:03d}.jpg" for index in range(20)]
        self.created_at = datetime(2026, 8, 7, 8, 0, tzinfo=timezone.utc)

    def test_same_source_and_seed_produce_same_assignment(self) -> None:
        config = DatasetSplitConfig(seed=123)
        first = build_split_manifest(self.images, config, created_at=self.created_at)
        second = build_split_manifest(reversed(self.images), config, created_at=self.created_at)

        self.assertEqual(first.train, second.train)
        self.assertEqual(first.validation, second.validation)
        self.assertEqual(first.test, second.test)
        self.assertEqual(first.source_digest, second.source_digest)

    def test_split_assigns_each_image_exactly_once(self) -> None:
        manifest = build_split_manifest(self.images, created_at=self.created_at)
        assigned = manifest.train + manifest.validation + manifest.test

        self.assertEqual(len(assigned), len(self.images))
        self.assertEqual(set(assigned), set(self.images))
        self.assertFalse(set(manifest.train) & set(manifest.validation))
        self.assertFalse(set(manifest.train) & set(manifest.test))
        self.assertFalse(set(manifest.validation) & set(manifest.test))

    def test_default_ratios_create_non_empty_roles(self) -> None:
        manifest = build_split_manifest(self.images, created_at=self.created_at)
        self.assertEqual(len(manifest.train), 14)
        self.assertEqual(len(manifest.validation) + len(manifest.test), 6)
        self.assertGreater(len(manifest.validation), 0)
        self.assertGreater(len(manifest.test), 0)

    def test_invalid_ratios_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            DatasetSplitConfig(train_fraction=0.8, validation_fraction=0.2, test_fraction=0.2)

    def test_tiny_dataset_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            build_split_manifest(["one.jpg", "two.jpg"])

    def test_duplicate_image_ids_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            build_split_manifest(["a.jpg", "a.jpg", "b.jpg"])

    def test_manifest_detects_dataset_drift(self) -> None:
        manifest = build_split_manifest(self.images, created_at=self.created_at)
        changed = list(self.images)
        changed[-1] = "images/new-road.jpg"
        with self.assertRaises(ValueError):
            manifest.verify_source(changed)

    def test_manifest_round_trip_and_overwrite_protection(self) -> None:
        manifest = build_split_manifest(self.images, created_at=self.created_at)
        with tempfile.TemporaryDirectory() as tempdir:
            path = Path(tempdir) / "baseline-v1.json"
            save_split_manifest(path, manifest)
            restored = load_split_manifest(path)
            self.assertEqual(restored, manifest)

            with self.assertRaises(FileExistsError):
                save_split_manifest(path, manifest)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
