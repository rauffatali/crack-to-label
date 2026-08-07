"""Tests for loading the dataset-scoped active MIIRAG checkpoint into the app."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

from fastapi import FastAPI
from fastapi.testclient import TestClient

from core.miirag import HumanLoopService, ModelVersionEntry, ModelVersionStatus
from gui.web.backend.api import miirag_active_model as active_api


class ActiveModelLoadingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory()
        self.dataset = Path(self.tempdir.name) / "dataset"
        self.dataset.mkdir(parents=True)
        self.root = self.dataset / "output" / "miirag"
        self.service = HumanLoopService(self.root)
        self.started = datetime(2026, 8, 7, 17, 30, tzinfo=timezone.utc)

        self.original_get_session = active_api.get_session
        self.original_start_ai_load = active_api._start_ai_load
        active_api.get_session = lambda: SimpleNamespace(dataset_path=self.dataset)
        self.started_specs: list[dict] = []

        def fake_start(spec):
            self.started_specs.append(dict(spec))
            return {
                "success": True,
                "message": "load started",
                "load_attempt_id": "attempt-001",
            }

        active_api._start_ai_load = fake_start
        app = FastAPI()
        app.include_router(active_api.router, prefix="/api/miirag")
        self.client = TestClient(app)

    def tearDown(self) -> None:
        active_api.get_session = self.original_get_session
        active_api._start_ai_load = self.original_start_ai_load
        self.tempdir.cleanup()

    def _checkpoint(self, version: str) -> Path:
        path = self.root / "training" / version / "weights" / "best.pt"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"fake checkpoint")
        return path

    def _register(
        self,
        version: str,
        *,
        checkpoint: Path,
        status: ModelVersionStatus,
        parent: str | None = None,
        pretrained: str | None = "yolo11n-seg.pt",
    ) -> None:
        metadata = {}
        if pretrained is not None:
            metadata["pretrained_checkpoint"] = pretrained
        self.service.model_registry.register(
            ModelVersionEntry(
                version_id=version,
                model_family="yolo-segmentation",
                adapter_id="ultralytics-yolo-segmentation",
                checkpoint_path=str(checkpoint),
                parent_version=parent,
                created_at=self.started + timedelta(minutes=len(self.service.model_registry.versions())),
                status=status,
                metadata=metadata,
            )
        )

    def test_active_v0_spec_maps_to_existing_yolo11_descriptor(self) -> None:
        checkpoint = self._checkpoint("v0")
        self._register("v0", checkpoint=checkpoint, status=ModelVersionStatus.ACTIVE)

        response = self.client.get("/api/miirag/models/active/inference")
        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["version_id"], "v0")
        self.assertEqual(payload["model"], "YOLO11 Segmentation")
        self.assertEqual(payload["size"], "n")
        self.assertEqual(payload["weights"], "custom")
        self.assertEqual(Path(payload["checkpoint_path"]), checkpoint.resolve())

    def test_load_delegates_exact_active_checkpoint_to_normal_ai_loader(self) -> None:
        checkpoint = self._checkpoint("v0")
        self._register("v0", checkpoint=checkpoint, status=ModelVersionStatus.ACTIVE)

        response = self.client.post(
            "/api/miirag/models/active/load",
            json={"model_family": "yolo-segmentation"},
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(len(self.started_specs), 1)
        spec = self.started_specs[0]
        self.assertEqual(spec["version_id"], "v0")
        self.assertEqual(Path(spec["checkpoint_path"]), checkpoint.resolve())
        self.assertEqual(response.json()["load"]["load_attempt_id"], "attempt-001")

    def test_promoted_v1_inherits_model_descriptor_from_parent_lineage(self) -> None:
        v0_checkpoint = self._checkpoint("v0")
        v1_checkpoint = self._checkpoint("v1")
        self._register(
            "v0",
            checkpoint=v0_checkpoint,
            status=ModelVersionStatus.SUPERSEDED,
            pretrained="yolo11n-seg.pt",
        )
        self._register(
            "v1",
            checkpoint=v1_checkpoint,
            status=ModelVersionStatus.ACTIVE,
            parent="v0",
            pretrained=None,
        )

        response = self.client.get("/api/miirag/models/active/inference")
        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["version_id"], "v1")
        self.assertEqual(payload["parent_version"], "v0")
        self.assertEqual(payload["pretrained_lineage"], "yolo11n-seg.pt")
        self.assertEqual(payload["model"], "YOLO11 Segmentation")

    def test_checkpoint_outside_dataset_workspace_is_rejected(self) -> None:
        outside = Path(self.tempdir.name) / "outside.pt"
        outside.write_bytes(b"fake")
        self._register("v0", checkpoint=outside, status=ModelVersionStatus.ACTIVE)

        response = self.client.get("/api/miirag/models/active/inference")
        self.assertEqual(response.status_code, 409)
        self.assertIn("outside the current dataset workspace", response.json()["detail"])
        self.assertEqual(self.started_specs, [])

    def test_missing_active_checkpoint_is_rejected_before_model_load(self) -> None:
        missing = self.root / "training" / "v0" / "weights" / "best.pt"
        self._register("v0", checkpoint=missing, status=ModelVersionStatus.ACTIVE)

        response = self.client.post("/api/miirag/models/active/load", json={})
        self.assertEqual(response.status_code, 409)
        self.assertIn("was not found", response.json()["detail"])
        self.assertEqual(self.started_specs, [])

    def test_dataset_is_required(self) -> None:
        active_api.get_session = lambda: SimpleNamespace(dataset_path=None)
        response = self.client.get("/api/miirag/models/active/inference")
        self.assertEqual(response.status_code, 409)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
