"""Unit tests for MIIRAG model-version lifecycle and rollback."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
import tempfile
import unittest

from core.miirag.lifecycle import ModelVersionEntry, ModelVersionRegistry, ModelVersionStatus


class ModelVersionRegistryTests(unittest.TestCase):
    """Verify safe candidate registration, promotion, rejection, and rollback."""

    def setUp(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory()
        self.root = Path(self.tempdir.name)
        self.registry = ModelVersionRegistry(self.root)
        self.started = datetime(2026, 8, 7, 8, 0, tzinfo=timezone.utc)

    def tearDown(self) -> None:
        self.tempdir.cleanup()

    def _entry(
        self,
        version_id: str,
        *,
        status: ModelVersionStatus = ModelVersionStatus.CANDIDATE,
        offset_minutes: int = 0,
    ) -> ModelVersionEntry:
        return ModelVersionEntry(
            version_id=version_id,
            model_family="yolo-segmentation",
            adapter_id="ultralytics-yolo-segmentation",
            checkpoint_path=str(self.root / f"{version_id}.pt"),
            parent_version=None if version_id == "v0" else "v0",
            created_at=self.started + timedelta(minutes=offset_minutes),
            status=status,
            metrics={"dice": 0.7 + offset_minutes / 100.0},
        )

    def test_register_and_get_version(self) -> None:
        entry = self._entry("v0", status=ModelVersionStatus.ACTIVE)
        self.registry.register(entry)
        self.assertEqual(self.registry.get("v0"), entry)
        self.assertEqual(self.registry.active("yolo-segmentation"), entry)

    def test_duplicate_version_is_rejected(self) -> None:
        entry = self._entry("v0")
        self.registry.register(entry)
        with self.assertRaises(ValueError):
            self.registry.register(entry)

    def test_promote_candidate_supersedes_previous_active(self) -> None:
        self.registry.register(self._entry("v0", status=ModelVersionStatus.ACTIVE))
        self.registry.register(self._entry("v1", offset_minutes=1))

        promoted = self.registry.promote(
            "v1",
            occurred_at=self.started + timedelta(minutes=2),
            reason="candidate passed evaluation gate",
        )

        self.assertEqual(promoted.status, ModelVersionStatus.ACTIVE)
        self.assertEqual(self.registry.get("v0").status, ModelVersionStatus.SUPERSEDED)
        self.assertEqual(self.registry.active("yolo-segmentation").version_id, "v1")
        self.assertEqual(self.registry.history()[-1].action, "promote")
        self.assertEqual(self.registry.history()[-1].previous_active, "v0")

    def test_reject_candidate_keeps_active_version(self) -> None:
        self.registry.register(self._entry("v0", status=ModelVersionStatus.ACTIVE))
        self.registry.register(self._entry("v1", offset_minutes=1))

        rejected = self.registry.reject(
            "v1",
            occurred_at=self.started + timedelta(minutes=2),
            reason="dice regressed",
        )

        self.assertEqual(rejected.status, ModelVersionStatus.REJECTED)
        self.assertEqual(self.registry.active("yolo-segmentation").version_id, "v0")
        self.assertEqual(self.registry.history()[-1].action, "reject")

    def test_active_version_cannot_be_rejected(self) -> None:
        self.registry.register(self._entry("v0", status=ModelVersionStatus.ACTIVE))
        with self.assertRaises(ValueError):
            self.registry.reject("v0")

    def test_rollback_reactivates_previous_superseded_version(self) -> None:
        self.registry.register(self._entry("v0", status=ModelVersionStatus.ACTIVE))
        self.registry.register(self._entry("v1", offset_minutes=1))
        self.registry.promote("v1", occurred_at=self.started + timedelta(minutes=2))

        restored = self.registry.rollback(
            "yolo-segmentation",
            occurred_at=self.started + timedelta(minutes=3),
            reason="runtime regression",
        )

        self.assertEqual(restored.version_id, "v0")
        self.assertEqual(restored.status, ModelVersionStatus.ACTIVE)
        self.assertEqual(self.registry.get("v1").status, ModelVersionStatus.SUPERSEDED)
        self.assertEqual(self.registry.history()[-1].action, "rollback")
        self.assertEqual(self.registry.history()[-1].previous_active, "v1")

    def test_rollback_requires_superseded_version(self) -> None:
        self.registry.register(self._entry("v0", status=ModelVersionStatus.ACTIVE))
        with self.assertRaises(ValueError):
            self.registry.rollback("yolo-segmentation")


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
