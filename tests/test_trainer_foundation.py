"""Trainer Phase 1A contract, registry, and read-only API tests."""

from __future__ import annotations

import json
import hashlib
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from fastapi import HTTPException

from core.trainer.capabilities import (
    TRAINER_CAPABILITY_SCHEMA_VERSION,
    build_trainer_capability_response,
)
from core.trainer.families import (
    MODEL_FAMILY_DESCRIPTORS,
    active_catalog_references,
    build_model_family_registry,
)
from core.trainer.models import (
    ExecutorCapability,
    TrainingAdapterDescriptor,
    TrainingStatus,
)
from core.trainer.registries import (
    RegistryValidationError,
    TrainingAdapterRegistry,
    TrainingExecutorRegistry,
)
from gui.web.backend.api import trainer as trainer_api
from core.trainer.local_execution import RunRegistry


class TrainerFamilyCapabilityTests(unittest.TestCase):
    def test_stable_family_ids_are_unique_and_distinct_from_display_names(self):
        ids = [item.family_id for item in MODEL_FAMILY_DESCRIPTORS]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertTrue(all(item.family_id != item.display_name for item in MODEL_FAMILY_DESCRIPTORS))
        self.assertTrue(all(item.family_id == item.family_id.strip() for item in MODEL_FAMILY_DESCRIPTORS))

    def test_all_34_active_catalog_entries_are_represented_exactly_once(self):
        registry = build_model_family_registry()
        self.assertEqual(len(active_catalog_references()), 34)
        self.assertEqual(registry.catalog_references(), active_catalog_references())
        self.assertEqual(len(registry.list()), 32)

    def test_yolo11_detection_has_local_executor_contract_and_no_remote_path(self):
        response = build_trainer_capability_response()
        yolo11 = next(item for item in response.model_families if item.family_id == "yolo11-detection")
        self.assertEqual(yolo11.training_status, TrainingStatus.PLANNING_AVAILABLE)
        self.assertEqual(yolo11.supported_training_tasks, ("object_detection",))
        self.assertEqual(yolo11.required_annotation_representations, ("boxes",))
        self.assertEqual(yolo11.training_adapter_id, "ultralytics-yolo-detection")
        self.assertTrue(yolo11.local_training_supported)
        self.assertFalse(yolo11.remote_training_supported)
        self.assertIsNone(yolo11.unavailable_reason)

    def test_yolo11_segmentation_has_local_executor_contract_and_no_remote_path(self):
        response = build_trainer_capability_response()
        yolo11 = next(item for item in response.model_families if item.family_id == "yolo11-segmentation")
        self.assertEqual(yolo11.training_status, TrainingStatus.PLANNING_AVAILABLE)
        self.assertEqual(yolo11.supported_training_tasks, ("instance_segmentation",))
        self.assertEqual(
            yolo11.required_annotation_representations,
            ("instance_polygons", "semantic_masks"),
        )
        self.assertEqual(yolo11.training_adapter_id, "ultralytics-yolo-segmentation")
        self.assertTrue(yolo11.local_training_supported)
        self.assertFalse(yolo11.remote_training_supported)
        self.assertIsNone(yolo11.unavailable_reason)

    def test_only_yolo11_detection_and_segmentation_have_local_training_contracts(self):
        response = build_trainer_capability_response()
        self.assertTrue(response.can_start_training)
        self.assertTrue(response.model_families)
        self.assertEqual(
            [item.family_id for item in response.model_families if item.local_training_supported],
            ["yolo11-detection", "yolo11-segmentation"],
        )
        self.assertFalse(any(item.remote_training_supported for item in response.model_families))
        self.assertFalse(any(item.training_status is TrainingStatus.AVAILABLE for item in response.model_families))

    def test_unsupported_family_exposes_safe_reason(self):
        response = build_trainer_capability_response()
        family = next(item for item in response.model_families if item.family_id == "sam")
        self.assertEqual(family.training_status, TrainingStatus.UNSUPPORTED)
        self.assertEqual(family.unavailable_reason_code, "no_training_adapter")
        self.assertEqual(
            family.unavailable_reason,
            "No operational training adapter is registered for this family.",
        )

    def test_capability_schema_serializes_deterministically(self):
        first = build_trainer_capability_response()
        second = build_trainer_capability_response()
        first_json = json.dumps(first.to_dict(), sort_keys=True)
        second_json = json.dumps(second.to_dict(), sort_keys=True)
        self.assertEqual(first_json, second_json)
        self.assertEqual(first.schema_version, TRAINER_CAPABILITY_SCHEMA_VERSION)
        self.assertEqual(
            [item.family_id for item in first.model_families],
            sorted(item.family_id for item in first.model_families),
        )


class TrainerRegistryTests(unittest.TestCase):
    def setUp(self):
        self.families = build_model_family_registry()

    @staticmethod
    def _adapter(adapter_id: str, family_ids: tuple[str, ...]):
        adapter = Mock()
        adapter.descriptor.return_value = TrainingAdapterDescriptor(
            adapter_id=adapter_id,
            display_name=adapter_id,
            supported_family_ids=family_ids,
        )
        return adapter

    @staticmethod
    def _executor(executor_id: str):
        executor = Mock()
        executor.capabilities.return_value = ExecutorCapability(
            executor_id=executor_id,
            display_name=executor_id,
            local=True,
            remote=False,
        )
        return executor

    def test_training_adapter_duplicate_registration_is_rejected(self):
        registry = TrainingAdapterRegistry(self.families)
        registry.register(self._adapter("adapter-a", ("yolo11-detection",)))
        with self.assertRaisesRegex(RegistryValidationError, "Duplicate training adapter"):
            registry.register(self._adapter("adapter-a", ("yolo11-detection",)))

    def test_training_executor_duplicate_registration_is_rejected(self):
        registry = TrainingExecutorRegistry()
        registry.register(self._executor("local"))
        with self.assertRaisesRegex(RegistryValidationError, "Duplicate training executor"):
            registry.register(self._executor("local"))

    def test_registry_listing_is_deterministic(self):
        adapters = TrainingAdapterRegistry(self.families)
        adapters.register(self._adapter("z-adapter", ("sam",)))
        adapters.register(self._adapter("a-adapter", ("yolo11-detection",)))
        executors = TrainingExecutorRegistry()
        executors.register(self._executor("z-executor"))
        executors.register(self._executor("a-executor"))
        self.assertEqual(adapters.ids(), ("a-adapter", "z-adapter"))
        self.assertEqual(executors.ids(), ("a-executor", "z-executor"))

    def test_unknown_adapter_family_reference_is_rejected(self):
        registry = TrainingAdapterRegistry(self.families)
        with self.assertRaisesRegex(RegistryValidationError, "unknown families"):
            registry.register(self._adapter("bad-adapter", ("not-a-family",)))

    def test_registration_only_reads_descriptors_and_never_probes_or_loads(self):
        adapter = self._adapter("adapter-a", ("yolo11-detection",))
        executor = self._executor("local")
        TrainingAdapterRegistry(self.families).register(adapter)
        TrainingExecutorRegistry().register(executor)
        adapter.descriptor.assert_called_once_with()
        executor.capabilities.assert_called_once_with()
        adapter.validate_model.assert_not_called()
        adapter.build_execution_bundle.assert_not_called()
        executor.probe_environment.assert_not_called()
        executor.start.assert_not_called()


class TrainerApiTests(unittest.TestCase):
    def test_backend_lifecycle_uses_disposable_root_and_preserves_real_registry(self):
        repo_root = Path(__file__).resolve().parents[1]
        real_registry = repo_root / ".crack_to_label_training" / "run_registry.sqlite3"
        before = hashlib.sha256(real_registry.read_bytes()).hexdigest()
        with tempfile.TemporaryDirectory(prefix="trainer-isolation-") as disposable:
            with patch.dict(
                os.environ,
                {
                    "CRACK_TO_LABEL_TRAINING_ROOT": disposable,
                    "CRACK_TO_LABEL_REAL_REGISTRY_GUARD_ROOT": str(real_registry.parent),
                },
                clear=False,
            ):
                trainer_api.initialize_local_execution()
                try:
                    self.assertEqual(
                        trainer_api._run_service().registry.database_path,
                        Path(disposable).absolute() / "run_registry.sqlite3",
                    )
                finally:
                    trainer_api.shutdown_local_execution()
            self.assertTrue((Path(disposable) / "run_registry.sqlite3").is_file())
        self.assertEqual(before, hashlib.sha256(real_registry.read_bytes()).hexdigest())

    def test_real_registry_guard_rejects_an_intentional_registry_construction(self):
        real_registry = Path(__file__).resolve().parents[1] / ".crack_to_label_training" / "run_registry.sqlite3"
        with patch.dict(
            os.environ,
            {"CRACK_TO_LABEL_REAL_REGISTRY_GUARD_ROOT": str(real_registry.parent)},
            clear=False,
        ):
            with self.assertRaisesRegex(RuntimeError, "REAL_REGISTRY_ACCESS_BLOCKED"):
                RunRegistry(real_registry)

    def test_capability_api_response_is_path_free_and_read_only(self):
        with (
            patch.object(Path, "write_text") as write_text,
            patch.object(Path, "write_bytes") as write_bytes,
            patch.object(Path, "mkdir") as mkdir,
            patch.object(Path, "touch") as touch,
        ):
            response = trainer_api.trainer_capabilities()

        write_text.assert_not_called()
        write_bytes.assert_not_called()
        mkdir.assert_not_called()
        touch.assert_not_called()
        payload = response.model_dump(mode="json")
        serialized = json.dumps(payload, sort_keys=True)
        self.assertEqual(payload["schema_version"], 2)
        self.assertFalse(payload["can_start_training"])
        self.assertEqual(
            payload["registered_training_adapters"],
            ["ultralytics-yolo-detection", "ultralytics-yolo-segmentation"],
        )
        self.assertEqual(payload["registered_executors"], ["local"])
        self.assertTrue(payload["dry_run_available"])
        self.assertNotIn("\\", serialized)
        self.assertNotIn("D:/", serialized)
        self.assertNotIn("D:\\", serialized)
        self.assertNotIn(".py", serialized)

    def test_registry_initialization_failure_has_safe_public_error(self):
        with patch.object(
            trainer_api,
            "build_trainer_capability_response",
            side_effect=RuntimeError(r"D:\private\secret.py"),
        ):
            with self.assertRaises(HTTPException) as caught:
                trainer_api.trainer_capabilities()
        self.assertEqual(caught.exception.status_code, 503)
        self.assertEqual(
            caught.exception.detail,
            "Trainer capabilities are temporarily unavailable.",
        )
        self.assertNotIn("private", str(caught.exception.detail))


if __name__ == "__main__":
    unittest.main()
