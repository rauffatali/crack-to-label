"""Profile-to-dataset frozen split installation regressions."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from core.trainer.frozen_split import source_digest
from core.trainer.frozen_split_install import (
    FrozenSplitInstallError,
    NATIVE_FROZEN_SPLIT_RELATIVE_PATH,
    install_profile_frozen_split,
)


class FrozenSplitInstallTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="trainer-frozen-install-")
        self.root = Path(self.temp.name)
        self.dataset = self.root / "dataset"
        (self.dataset / "images").mkdir(parents=True)
        self.image_ids = [f"images/{index}.png" for index in range(1, 7)]
        for image_id in self.image_ids:
            (self.dataset / image_id).write_bytes(b"image")
        self.profile_manifest = self.root / "profile.json"
        self.write_manifest(
            train=self.image_ids[:4],
            validation=self.image_ids[4:5],
            test=self.image_ids[5:],
        )

    def tearDown(self):
        self.temp.cleanup()

    def write_manifest(self, *, train, validation, test, digest=None):
        payload = {
            "source_count": len(self.image_ids),
            "source_digest": digest or source_digest(self.image_ids),
            "train": list(train),
            "validation": list(validation),
            "test": list(test),
            "created_at": "historical metadata must not affect native copy",
            "config": {"seed": 42},
        }
        self.profile_manifest.write_text(json.dumps(payload), encoding="utf-8")

    def test_valid_profile_is_installed_and_reused(self):
        first = install_profile_frozen_split(
            dataset_root=self.dataset,
            source_manifest=self.profile_manifest,
            image_ids=self.image_ids,
        )
        destination = self.dataset / NATIVE_FROZEN_SPLIT_RELATIVE_PATH
        self.assertTrue(destination.is_file())
        payload = json.loads(destination.read_text(encoding="utf-8"))
        self.assertEqual(
            set(payload),
            {"source_count", "source_digest", "train", "validation", "test"},
        )
        second = install_profile_frozen_split(
            dataset_root=self.dataset,
            source_manifest=self.profile_manifest,
            image_ids=self.image_ids,
        )
        self.assertEqual(first.manifest_digest, second.manifest_digest)

    def test_inventory_drift_fails_before_promotion(self):
        self.write_manifest(
            train=self.image_ids[:4],
            validation=self.image_ids[4:5],
            test=self.image_ids[5:],
            digest="0" * 64,
        )
        with self.assertRaises(FrozenSplitInstallError):
            install_profile_frozen_split(
                dataset_root=self.dataset,
                source_manifest=self.profile_manifest,
                image_ids=self.image_ids,
            )
        self.assertFalse(
            (self.dataset / NATIVE_FROZEN_SPLIT_RELATIVE_PATH).exists()
        )

    def test_conflicting_existing_authority_is_not_overwritten(self):
        installed = install_profile_frozen_split(
            dataset_root=self.dataset,
            source_manifest=self.profile_manifest,
            image_ids=self.image_ids,
        )
        destination = self.dataset / NATIVE_FROZEN_SPLIT_RELATIVE_PATH
        before = destination.read_bytes()

        # Same complete inventory, different train/validation membership.
        self.write_manifest(
            train=[*self.image_ids[:3], self.image_ids[4]],
            validation=[self.image_ids[3]],
            test=self.image_ids[5:],
        )
        with self.assertRaises(FrozenSplitInstallError) as caught:
            install_profile_frozen_split(
                dataset_root=self.dataset,
                source_manifest=self.profile_manifest,
                image_ids=self.image_ids,
            )
        self.assertIn("conflicting", str(caught.exception).lower())
        self.assertEqual(destination.read_bytes(), before)
        self.assertTrue(installed.manifest_digest)

    def test_profile_with_overlapping_roles_is_rejected(self):
        self.write_manifest(
            train=self.image_ids[:4],
            validation=[self.image_ids[3]],
            test=self.image_ids[5:],
        )
        with self.assertRaises(FrozenSplitInstallError):
            install_profile_frozen_split(
                dataset_root=self.dataset,
                source_manifest=self.profile_manifest,
                image_ids=self.image_ids,
            )


if __name__ == "__main__":
    unittest.main()
