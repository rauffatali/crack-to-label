"""Focused Phase 1F local Ultralytics training safety and contract tests."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from PIL import Image

import test_trainer_snapshot_materialization as snapshot_tests

from core.trainer.checkpoints import (
    checkpoint_registry_id,
    resolve_trusted_checkpoint_path,
    validate_base_checkpoint_reference,
)
from core.trainer.local_execution import (
    ACTIVE_RUN_STATES,
    FAILED,
    LocalExecutionError,
    LocalRunService,
    RunRegistry,
)
from models.train.ultralytics import (
    DIAGNOSTIC_FAULTS,
    REAL_EXECUTION_MODE,
    REAL_WORKER_ENTRYPOINT_ID,
    build_real_execution_bundle,
    prepare_ultralytics_dataset,
    real_training_preflight,
    ultralytics_version_supported,
    validate_real_execution_bundle,
    validate_real_training_parameters,
)
from models.train.ultralytics.ultralytics_training_worker import (
    _BatchProgressTracker,
    _apply_offline_settings,
    _is_cuda_oom,
    _metrics,
    _provision_offline_fonts,
    _ultralytics_download_guard,
)


class BatchProgressTelemetryTests(unittest.TestCase):
    class _Loader:
        def __init__(self, total: int, *, malformed: bool = False):
            self.total = total
            self.malformed = malformed

        def __len__(self):
            if self.malformed:
                raise TypeError("malformed loader length")
            return self.total

    @staticmethod
    def trainer(epoch: object, total_batches: int | None = 4, *, malformed_loader: bool = False):
        loader = (
            BatchProgressTelemetryTests._Loader(total_batches, malformed=malformed_loader)
            if total_batches is not None
            else None
        )
        return SimpleNamespace(epoch=epoch, train_loader=loader)

    def test_multi_batch_epoch_reports_one_based_monotonic_bounded_progress(self):
        tracker = _BatchProgressTracker(throttle_seconds=0)
        trainer = self.trainer(0, 4)
        tracker.start_epoch(trainer)

        observations = [tracker.observe(trainer, now=float(index)) for index in range(4)]

        self.assertEqual([item["batch"] for item in observations if item], [1, 2, 3, 4])
        self.assertEqual({item["total_batches"] for item in observations if item}, {4})
        self.assertEqual(observations[-1]["batch"], 4)

    def test_multi_epoch_progress_resets_batch_counter(self):
        tracker = _BatchProgressTracker(throttle_seconds=0)
        first = self.trainer(0, 3)
        tracker.start_epoch(first)
        first_epoch = [tracker.observe(first, now=float(index)) for index in range(3)]

        second = self.trainer(1, 3)
        tracker.start_epoch(second)
        second_epoch = [tracker.observe(second, now=float(index + 3)) for index in range(3)]

        self.assertEqual([item["epoch"] for item in first_epoch if item], [1, 1, 1])
        self.assertEqual([item["batch"] for item in first_epoch if item], [1, 2, 3])
        self.assertEqual([item["epoch"] for item in second_epoch if item], [2, 2, 2])
        self.assertEqual([item["batch"] for item in second_epoch if item], [1, 2, 3])

    def test_throttling_keeps_actual_batch_and_forces_epoch_final_observation(self):
        tracker = _BatchProgressTracker(throttle_seconds=1.0)
        trainer = self.trainer(0, 4)
        tracker.start_epoch(trainer)

        observations = [
            tracker.observe(trainer, now=100.0),
            tracker.observe(trainer, now=100.1),
            tracker.observe(trainer, now=100.2),
            tracker.observe(trainer, now=100.3),
        ]

        emitted = [item for item in observations if item]
        self.assertEqual([item["batch"] for item in emitted], [1, 4])
        self.assertEqual(emitted[-1]["batch"], emitted[-1]["total_batches"])

    def test_missing_or_malformed_optional_state_is_bounded(self):
        tracker = _BatchProgressTracker(throttle_seconds=0)

        malformed_epoch = self.trainer("not-an-epoch", 4)
        tracker.start_epoch(malformed_epoch)
        self.assertIsNone(tracker.observe(malformed_epoch, now=0))

        missing_loader = self.trainer(0, None)
        tracker.start_epoch(missing_loader)
        self.assertIsNone(tracker.observe(missing_loader, now=1))

        malformed_loader = self.trainer(0, 4, malformed_loader=True)
        tracker.start_epoch(malformed_loader)
        self.assertIsNone(tracker.observe(malformed_loader, now=2))

        bounded = self.trainer(0, 2)
        tracker.start_epoch(bounded)
        observations = [tracker.observe(bounded, now=float(index + 3)) for index in range(3)]
        emitted = [item for item in observations if item]
        self.assertEqual([item["batch"] for item in emitted], [1, 2])
        self.assertTrue(all(1 <= item["batch"] <= item["total_batches"] for item in emitted))


class UltralyticsWorkerAtomicJsonTests(unittest.TestCase):
    def test_real_worker_atomic_json_serializes_concurrent_heartbeat_writes(self):
        from models.train.ultralytics import ultralytics_training_worker

        with tempfile.TemporaryDirectory() as temporary_root:
            target = Path(temporary_root) / "heartbeat.json"
            barrier = threading.Barrier(2)
            errors: list[BaseException] = []
            sources: list[str] = []
            real_replace = ultralytics_training_worker.os.replace

            def coordinated_replace(source, destination):
                sources.append(Path(source).name)
                return real_replace(source, destination)

            def write(value):
                try:
                    barrier.wait(timeout=5)
                    ultralytics_training_worker._atomic_json(target, value)
                except BaseException as exc:  # pragma: no cover - asserted below
                    errors.append(exc)

            with patch.object(
                ultralytics_training_worker.os,
                "replace",
                side_effect=coordinated_replace,
            ):
                threads = [
                    threading.Thread(target=write, args=({"sequence": value},))
                    for value in (1, 2)
                ]
                for thread in threads:
                    thread.start()
                for thread in threads:
                    thread.join(timeout=5)

            self.assertTrue(all(not thread.is_alive() for thread in threads))
            self.assertEqual(errors, [])
            self.assertEqual(len(sources), 2)
            self.assertEqual(len(set(sources)), 2)
            self.assertIn(json.loads(target.read_text(encoding="utf-8"))["sequence"], {1, 2})
            self.assertEqual(list(Path(temporary_root).glob(".heartbeat.json.*.tmp")), [])

    def test_real_worker_atomic_json_retries_transient_windows_sharing(self):
        from models.train.ultralytics import ultralytics_training_worker

        with tempfile.TemporaryDirectory() as temporary_root:
            target = Path(temporary_root) / "heartbeat.json"
            real_replace = ultralytics_training_worker.os.replace
            calls = {"count": 0}

            def flaky_replace(source, destination):
                calls["count"] += 1
                if calls["count"] < 3:
                    raise PermissionError(5, "sharing violation")
                return real_replace(source, destination)

            with patch.object(
                ultralytics_training_worker.os,
                "replace",
                side_effect=flaky_replace,
            ):
                ultralytics_training_worker._atomic_json(target, {"status": "ok"})

            self.assertEqual(calls["count"], 3)
            self.assertEqual(
                json.loads(target.read_text(encoding="utf-8"))["status"],
                "ok",
            )
            self.assertEqual(list(Path(temporary_root).glob(".heartbeat.json.*.tmp")), [])


class UltralyticsLocalTrainingTests(unittest.TestCase):
    def setUp(self):
        self.fixture = snapshot_tests.SnapshotMaterializationFixture(
            methodName="test_snapshot_id_determinism_and_distinct_digest"
        )
        self.fixture.setUp()
        service = self.fixture.service()
        submitted = self.fixture.submit(service)
        ready = self.fixture.wait_terminal(service, submitted["snapshot_id"])
        self.assertEqual(ready["state"], "READY", ready.get("failure_message"))
        self.snapshot_id = submitted["snapshot_id"]
        self.snapshot_dir = self.fixture.snapshots / self.snapshot_id
        self.ready = ready

    def tearDown(self):
        self.fixture.tearDown()

    @staticmethod
    def real_parameters(**updates):
        values = {
            "base_model_family": "YOLO11",
            "model_size": "nano",
            "image_size": 320,
            "epochs": 1,
            "validation_percent": 20,
            "seed": 42,
            "pretrained": True,
            "batch_size": 1,
            "workers": 0,
            "device": "cpu",
            "amp": False,
            "patience": 0,
        }
        values.update(updates)
        return values

    def test_real_mode_is_separate_and_only_nano_small_train(self):
        self.assertNotEqual(REAL_EXECUTION_MODE, "structured_dry_run")
        self.assertEqual(
            REAL_WORKER_ENTRYPOINT_ID,
            "trainer-ultralytics-detection-training-v1",
        )
        self.assertEqual(validate_real_training_parameters(self.real_parameters())["model_size"], "nano")
        self.assertEqual(
            validate_real_training_parameters(self.real_parameters(model_size="small"))["model_size"],
            "small",
        )
        self.assertIn("ultralytics_import_oserror", DIAGNOSTIC_FAULTS)
        with self.assertRaises(LocalExecutionError) as caught:
            validate_real_training_parameters(self.real_parameters(model_size="medium"))
        self.assertEqual(caught.exception.code, "MODEL_SIZE_PLANNING_ONLY")

    def test_real_parameters_are_bounded_and_unknown_arguments_rejected(self):
        cases = (
            ({"epochs": 0}, "TRAINING_PARAMETERS_INVALID"),
            ({"batch_size": 0}, "TRAINING_PARAMETERS_INVALID"),
            ({"workers": 99}, "TRAINING_PARAMETERS_INVALID"),
            ({"device": "cuda:7"}, "TRAINING_PARAMETERS_INVALID"),
            ({"amp": True}, "TRAINING_PARAMETERS_INVALID"),
            ({"optimizer": "arbitrary"}, "TRAINING_PARAMETERS_INVALID"),
        )
        for updates, code in cases:
            with self.subTest(updates=updates):
                with self.assertRaises(LocalExecutionError) as caught:
                    validate_real_training_parameters(self.real_parameters(**updates))
                self.assertEqual(caught.exception.code, code)

    def test_trusted_checkpoint_resolution_is_registry_and_checksum_only(self):
        checkpoint = self.fixture.weights / "yolo11n.pt"
        checkpoint.write_bytes(b"disposable-checkpoint-fixture")
        reference = validate_base_checkpoint_reference(
            weights_root=self.fixture.weights,
            registry_id=checkpoint_registry_id("nano"),
            family_id="yolo11-detection",
            model_size="nano",
            pretrained=True,
        )
        resolved = resolve_trusted_checkpoint_path(
            weights_root=self.fixture.weights,
            registry_id=str(reference.registry_id),
            expected_sha256=str(reference.sha256),
        )
        self.assertEqual(resolved, checkpoint.resolve())
        with self.assertRaises(Exception):
            resolve_trusted_checkpoint_path(
                weights_root=self.fixture.weights,
                registry_id=str(reference.registry_id),
                expected_sha256="0" * 64,
            )

    def test_derived_dataset_is_physical_deterministic_and_snapshot_unchanged(self):
        before = {
            path.relative_to(self.snapshot_dir).as_posix(): path.read_bytes()
            for path in self.snapshot_dir.rglob("*")
            if path.is_file()
        }
        first_workspace = self.fixture.workspace / "attempt-a" / "workspace"
        second_workspace = self.fixture.workspace / "attempt-b" / "workspace"
        first_workspace.mkdir(parents=True)
        second_workspace.mkdir(parents=True)
        first = prepare_ultralytics_dataset(
            snapshot_dir=self.snapshot_dir,
            workspace_dir=first_workspace,
            expected_snapshot_digest=self.ready["content_digest"],
        )
        second = prepare_ultralytics_dataset(
            snapshot_dir=self.snapshot_dir,
            workspace_dir=second_workspace,
            expected_snapshot_digest=self.ready["content_digest"],
        )
        root = first_workspace / "ultralytics_dataset"
        self.assertEqual(first["image_count"], len(self.fixture.images))
        self.assertEqual(first["object_count"], len(self.fixture.images))
        first_yaml = json.loads((root / "data.yaml").read_text(encoding="utf-8"))
        second_yaml = json.loads(
            (second_workspace / "ultralytics_dataset" / "data.yaml").read_text(encoding="utf-8")
        )
        self.assertEqual(
            {key: value for key, value in first_yaml.items() if key != "path"},
            {key: value for key, value in second_yaml.items() if key != "path"},
        )
        self.assertEqual(first["inventory"], second["inventory"])
        for image in (root / "images").glob("*/*"):
            source = next(
                self.snapshot_dir.glob(f"data/*/images/{image.name}")
            )
            source_stat, copied_stat = source.stat(), image.stat()
            if source_stat.st_ino and copied_stat.st_ino:
                self.assertNotEqual(
                    (source_stat.st_dev, source_stat.st_ino),
                    (copied_stat.st_dev, copied_stat.st_ino),
                )
        label = next((root / "labels").glob("*/*.txt"))
        fields = label.read_text(encoding="utf-8").strip().split()
        self.assertEqual(len(fields), 5)
        self.assertEqual(fields[1:], ["0.5", "0.5", "0.25", "0.5"])
        after = {
            path.relative_to(self.snapshot_dir).as_posix(): path.read_bytes()
            for path in self.snapshot_dir.rglob("*")
            if path.is_file()
        }
        self.assertEqual(before, after)

    def test_confirmed_empty_creates_explicit_empty_label(self):
        manual = self.fixture.workspace / "manual-snapshot"
        (manual / "data/train/images").mkdir(parents=True)
        (manual / "data/train/annotations").mkdir(parents=True)
        image = manual / "data/train/images/train-000001.png"
        Image.new("RGB", (32, 24)).save(image)
        (manual / "data/train/annotations/train-000001.json").write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "snapshot_image_id": "train-000001",
                    "width": 32,
                    "height": 24,
                    "negative_example": True,
                    "objects": [],
                }
            ),
            encoding="utf-8",
        )
        (manual / "split_manifest.json").write_text(
            json.dumps(
                {
                    "membership": [
                        {
                            "snapshot_image_id": "train-000001",
                            "split": "train",
                            "image_relative_path": "data/train/images/train-000001.png",
                            "annotation_relative_path": "data/train/annotations/train-000001.json",
                        }
                    ]
                }
            ),
            encoding="utf-8",
        )
        (manual / "class_map.json").write_text(
            json.dumps(
                {
                    "class_map_digest": "sha256:" + "a" * 64,
                    "items": [{"training_index": 0, "name": "crack"}],
                }
            ),
            encoding="utf-8",
        )
        workspace = self.fixture.workspace / "manual-workspace"
        workspace.mkdir()
        verification = {
            "verified": True,
            "content_digest": "sha256:" + "b" * 64,
        }
        with patch(
            "models.train.ultralytics.ultralytics_training.verify_snapshot_directory",
            return_value=verification,
        ):
            result = prepare_ultralytics_dataset(
                snapshot_dir=manual,
                workspace_dir=workspace,
                expected_snapshot_digest=verification["content_digest"],
            )
        label = workspace / "ultralytics_dataset/labels/train/train-000001.txt"
        self.assertTrue(label.is_file())
        self.assertEqual(label.read_bytes(), b"")
        self.assertEqual(result["confirmed_empty_count"], 1)

    def test_invalid_canonical_coordinates_block_conversion(self):
        annotation = next(self.snapshot_dir.glob("data/*/annotations/*.json"))
        original = json.loads(annotation.read_text(encoding="utf-8"))
        altered = json.loads(json.dumps(original))
        altered["objects"][0]["bbox_xyxy_pixels"] = [-1, 0, 5, 5]
        annotation.chmod(0o600)
        annotation.write_text(json.dumps(altered), encoding="utf-8")
        workspace = self.fixture.workspace / "invalid-workspace"
        workspace.mkdir()
        verification = {
            "verified": True,
            "content_digest": self.ready["content_digest"],
        }
        try:
            with patch(
                "models.train.ultralytics.ultralytics_training.verify_snapshot_directory",
                return_value=verification,
            ):
                with self.assertRaises(LocalExecutionError) as caught:
                    prepare_ultralytics_dataset(
                        snapshot_dir=self.snapshot_dir,
                        workspace_dir=workspace,
                        expected_snapshot_digest=self.ready["content_digest"],
                    )
            self.assertEqual(caught.exception.code, "YOLO_COORDINATE_INVALID")
        finally:
            annotation.write_text(json.dumps(original, indent=2) + "\n", encoding="utf-8")

    def test_preflight_blocks_missing_checkpoint_and_unsaved_work(self):
        payload = real_training_preflight(
            run_root=self.fixture.workspace / "runs",
            snapshot_root=self.fixture.snapshots,
            weights_root=self.fixture.weights,
            parameters=self.real_parameters(),
            checkpoint_registry_id=checkpoint_registry_id("nano"),
            active_inference={"unsaved_annotation_work": True},
            snapshot_record=self.ready,
        )
        self.assertEqual(payload["state"], "UNSUPPORTED")
        self.assertIn("BASE_CHECKPOINT_MISSING", payload["reason_codes"])
        self.assertIn("UNSAVED_ANNOTATION_WORK", payload["reason_codes"])
        self.assertFalse(payload["network_required"])

    def test_gpu_preflight_requires_explicit_inference_unload(self):
        checkpoint = self.fixture.weights / "yolo11n.pt"
        checkpoint.write_bytes(b"fixture")
        with patch(
            "models.train.ultralytics.ultralytics_training._safe_nvidia_smi",
            return_value={
                "availability": "AVAILABLE",
                "initialized": False,
                "device_count": 1,
                "devices": [
                    {
                        "index": 0,
                        "name": "Disposable GPU",
                        "total_vram_bytes": 8 << 30,
                        "free_vram_bytes": 7 << 30,
                    }
                ],
            },
        ):
            payload = real_training_preflight(
                run_root=self.fixture.workspace / "runs",
                snapshot_root=self.fixture.snapshots,
                weights_root=self.fixture.weights,
                parameters=self.real_parameters(device="cuda:0", amp=True),
                checkpoint_registry_id=checkpoint_registry_id("nano"),
                active_inference={"active_model": "SAM 3", "active_requests": 0},
                snapshot_record=self.ready,
            )
        self.assertEqual(payload["state"], "REQUIRES_INFERENCE_UNLOAD")
        self.assertTrue(payload["inference_unload_required"])
        self.assertFalse(payload["cuda"]["initialized"])

    def test_bundle_is_sealed_deterministic_and_path_free(self):
        checkpoint_file = self.fixture.weights / "yolo11n.pt"
        checkpoint_file.write_bytes(b"fixture")
        checkpoint = validate_base_checkpoint_reference(
            weights_root=self.fixture.weights,
            registry_id=checkpoint_registry_id("nano"),
            family_id="yolo11-detection",
            model_size="nano",
            pretrained=True,
        ).to_dict()
        run = {
            "run_id": "train-run-" + "a" * 36,
            "snapshot_id": self.snapshot_id,
            "snapshot_content_digest": self.ready["content_digest"],
            "snapshot_specification_digest": self.ready["specification_digest"],
            "model_family_id": "yolo11-detection",
            "training_adapter_id": "ultralytics-yolo-detection",
        }
        values = dict(
            run=run,
            attempt_id="attempt-" + "b" * 36,
            parameters=self.real_parameters(),
            checkpoint=checkpoint,
            environment={
                "python": {"version": sys.version.split()[0]},
                "platform": sys.platform,
                "framework_metadata": {"ultralytics_version": "8.4.2", "torch_version": "2.8.0"},
            },
            resources={"exclusive_lease_acquired": True, "inference_unloaded": False},
            dataset_report={
                "class_map_digest": "sha256:" + "c" * 64,
                "dataset_digest": "sha256:" + "d" * 64,
            },
        )
        first = build_real_execution_bundle(**values)
        second = build_real_execution_bundle(**values)
        self.assertEqual(first, second)
        validate_real_execution_bundle(first)
        serialized = json.dumps(first)
        self.assertNotIn(str(self.fixture.workspace), serialized)
        self.assertNotIn('"command"', serialized)
        self.assertEqual(
            set(first["artifact_contract"]["required"]),
            {
                "training_report.json",
                "final_metrics.json",
                "checkpoints/last.pt",
                "artifact_manifest.json",
            },
        )
        self.assertEqual(
            set(first["artifact_contract"]["optional"]),
            {
                "checkpoints/best.pt",
                "results.csv",
                "args.yaml",
                "results.png",
                "confusion_matrix.png",
                "confusion_matrix_normalized.png",
            },
        )
        self.assertFalse(first["artifact_contract"]["model_registration_allowed"])
        self.assertFalse(first["artifact_contract"]["model_activation_allowed"])
        with self.assertRaises(LocalExecutionError):
            validate_real_execution_bundle({**first, "worker_entrypoint_id": "arbitrary"})

    def test_durable_exclusive_lease_rejects_duplicate_and_releases(self):
        registry = RunRegistry(self.fixture.workspace / "lease-registry.sqlite3")
        def create_terminalizable(name: str):
            return registry.create_run(
                {
                    "display_name": name,
                    "snapshot_id": self.snapshot_id,
                    "snapshot_content_digest": self.ready["content_digest"],
                    "snapshot_specification_digest": self.ready["specification_digest"],
                    "model_family_id": "yolo11-detection",
                    "training_adapter_id": "ultralytics-yolo-detection",
                    "executor_id": "local",
                    "execution_mode": REAL_EXECUTION_MODE,
                    "parameter_digest": "sha256:" + "e" * 64,
                }
            )
        first = create_terminalizable("first")
        registry.transition(first["run_id"], "VALIDATING")
        registry.transition(first["run_id"], "QUEUED")
        first_attempt = registry.create_attempt(first["run_id"])
        lease = registry.acquire_training_lease(
            run_id=first["run_id"],
            attempt_id=first_attempt["attempt_id"],
            device="cpu",
        )
        self.assertEqual(lease["release_state"], "acquired")
        # A second attempt identity cannot steal the singleton lease.
        with self.assertRaises(LocalExecutionError) as caught:
            registry.acquire_training_lease(
                run_id=first["run_id"],
                attempt_id="attempt-" + "f" * 36,
                device="cpu",
            )
        self.assertEqual(caught.exception.code, "LOCAL_TRAINING_LEASE_BUSY")
        self.assertTrue(
            registry.release_training_lease(
                run_id=first["run_id"],
                attempt_id=first_attempt["attempt_id"],
                release_state="completed",
            )
        )
        self.assertEqual(registry.training_lease()["release_state"], "completed")

    def test_worker_import_boundary_and_offline_contract(self):
        before = set(sys.modules)
        __import__("models.train.ultralytics.ultralytics_training_worker")
        loaded = set(sys.modules) - before
        self.assertNotIn("ultralytics", loaded)
        source = (
            Path(__file__).parents[1]
            / "models/train/ultralytics/ultralytics_training_worker.py"
        ).read_text(encoding="utf-8")
        self.assertIn('"YOLO_OFFLINE": "true"', source)
        # Windows workers retain only reviewed system variables; SystemRoot is
        # required by Python's _overlapped/DLL bootstrap and must not be
        # omitted from the constrained launch environment.
        local_execution_source = (
            Path(__file__).parents[1] / "core/trainer/local_execution.py"
        ).read_text(encoding="utf-8")
        self.assertIn('"SystemRoot"', local_execution_source)
        self.assertIn("YOLO(str(checkpoint)", source)
        self.assertNotIn("attempt_download", source)
        self.assertNotIn("requests.", source)
        self.assertTrue(ultralytics_version_supported("8.4.2"))
        self.assertFalse(ultralytics_version_supported("9.0.0"))

    def test_installed_8_4_2_metric_keys_are_normalized_without_swapping(self):
        class ResultMetrics:
            results_dict = {
                "metrics/precision(B)": 0.81,
                "metrics/recall(B)": 0.42,
                "metrics/mAP50(B)": 0.73,
                "metrics/mAP50-95(B)": 0.37,
                "fitness": 0.5,
            }

        class Validator:
            metrics = ResultMetrics()

        class Trainer:
            metrics = {"metrics/precision(B)": 0.80}
            validator = Validator()
            loss_names = ("box_loss", "cls_loss", "dfl_loss")
            loss_items = (1.1, 2.2, 3.3)

        self.assertEqual(
            _metrics(Trainer()),
            {
                "precision": 0.81,
                "recall": 0.42,
                "map50": 0.73,
                "map50_95": 0.37,
                "box_loss": 1.1,
                "cls_loss": 2.2,
                "dfl_loss": 3.3,
            },
        )

        class Missing:
            metrics = {"metrics/precision(B)": float("nan")}
            validator = None
            loss_names = ()
            loss_items = None

        self.assertEqual(_metrics(Missing()), {})

    def test_worker_offline_settings_disable_all_installed_integrations_in_memory(self):
        settings = {
            key: True
            for key in (
                "sync",
                "clearml",
                "comet",
                "dvc",
                "hub",
                "mlflow",
                "neptune",
                "raytune",
                "tensorboard",
                "wandb",
            )
        }
        settings.update({"api_key": "secret", "openai_api_key": "secret", "other": True})
        _apply_offline_settings(settings)
        self.assertTrue(settings["other"])
        self.assertFalse(any(settings[key] for key in settings if key not in {
            "api_key", "openai_api_key", "other"
        }))
        self.assertEqual(settings["api_key"], "")
        self.assertEqual(settings["openai_api_key"], "")

    def test_offline_settings_constrain_framework_runtime_paths(self):
        runtime_root = self.fixture.workspace / "framework-runtime"
        settings = {
            "sync": True,
            "clearml": True,
            "comet": True,
            "dvc": True,
            "hub": True,
            "mlflow": True,
            "neptune": True,
            "raytune": True,
            "tensorboard": True,
            "wandb": True,
            "platform": True,
            "api_key": "secret",
            "openai_api_key": "secret",
            "datasets_dir": "outside-datasets",
            "weights_dir": "outside-weights",
            "runs_dir": "outside-runs",
        }

        _apply_offline_settings(
            settings,
            runtime_root=runtime_root,
        )

        for key in (
            "sync",
            "clearml",
            "comet",
            "dvc",
            "hub",
            "mlflow",
            "neptune",
            "raytune",
            "tensorboard",
            "wandb",
            "platform",
        ):
            self.assertFalse(settings[key])

        self.assertEqual(settings["api_key"], "")
        self.assertEqual(settings["openai_api_key"], "")

        for key, name in (
            ("datasets_dir", "datasets"),
            ("weights_dir", "weights"),
            ("runs_dir", "runs"),
        ):
            configured = Path(settings[key]).resolve()
            expected = (runtime_root / name).resolve()
            self.assertEqual(configured, expected)
            self.assertTrue(configured.is_dir())
            self.assertTrue(
                configured.is_relative_to(
                    runtime_root.resolve()
                )
            )

    def test_offline_fonts_are_provisioned_from_local_source(self):
        source = self.fixture.workspace / "source-font.ttf"
        source.write_bytes(b"local-font-fixture")

        target = self.fixture.workspace / "font-config"
        result = _provision_offline_fonts(
            target,
            source_font=source,
        )

        self.assertEqual(
            set(result),
            {"Arial.ttf", "Arial.Unicode.ttf"},
        )
        self.assertEqual(
            (target / "Arial.ttf").read_bytes(),
            b"local-font-fixture",
        )
        self.assertEqual(
            (target / "Arial.Unicode.ttf").read_bytes(),
            b"local-font-fixture",
        )

    def test_ultralytics_download_guard_blocks_and_restores_helpers(self):
        from ultralytics.data import utils as data_utils
        from ultralytics.utils import downloads

        original_safe_download = downloads.safe_download
        original_is_url = downloads.is_url
        original_data_safe_download = data_utils.safe_download

        with _ultralytics_download_guard():
            with self.assertRaisesRegex(
                RuntimeError,
                "Offline training policy",
            ):
                downloads.safe_download(
                    url="https://example.invalid/file"
                )

            with self.assertRaisesRegex(
                RuntimeError,
                "Offline training policy",
            ):
                downloads.is_url(
                    "https://example.invalid/file",
                    check=True,
                )

            with self.assertRaisesRegex(
                RuntimeError,
                "Offline training policy",
            ):
                data_utils.safe_download(
                    url="https://example.invalid/file"
                )

        self.assertIs(
            downloads.safe_download,
            original_safe_download,
        )
        self.assertIs(
            downloads.is_url,
            original_is_url,
        )
        self.assertIs(
            data_utils.safe_download,
            original_data_safe_download,
        )

    def test_worker_cuda_oom_classification_is_explicit_and_does_not_rewrite_parameters(self):
        OutOfMemoryError = type("OutOfMemoryError", (RuntimeError,), {})
        self.assertTrue(_is_cuda_oom(OutOfMemoryError("allocation failed")))
        self.assertTrue(_is_cuda_oom(RuntimeError("CUDA out of memory")))
        self.assertFalse(_is_cuda_oom(RuntimeError("ordinary training failure")))

    def test_controlled_invalid_checkpoint_fails_in_worker_and_releases_lease(self):
        """Runtime acceptance for failure containment without a model download."""
        checkpoint = self.fixture.weights / "yolo11n.pt"
        checkpoint.write_bytes(b"not-a-real-checkpoint")
        service = LocalRunService(
            self.fixture.snapshots.parent,
            self.fixture.services[0].registry,
            weights_root=self.fixture.weights,
        )
        try:
            run = service.create_run(
                snapshot_id=self.snapshot_id,
                model_family_id="yolo11-detection",
                training_adapter_id="ultralytics-yolo-detection",
                executor_id="local",
                execution_mode=REAL_EXECUTION_MODE,
                parameters=self.real_parameters(),
                checkpoint_reference_id=checkpoint_registry_id("nano"),
                display_name="Disposable controlled worker failure",
            )
            service.start(run["run_id"])
            deadline = __import__("time").monotonic() + 45
            final = service.registry.get_run(run["run_id"])
            while final["status"] in ACTIVE_RUN_STATES and __import__("time").monotonic() < deadline:
                __import__("time").sleep(0.1)
                final = service.registry.get_run(run["run_id"])
            self.assertEqual(final["status"], FAILED, final.get("safe_error_message"))
            self.assertNotEqual(final["error_code"], "WORKER_EXIT_FAILED")
            self.assertIn(
                final["error_code"],
                {"CHECKPOINT_READ_FAILED", "CHECKPOINT_HASH_MISMATCH", "CHECKPOINT_DESERIALIZATION_FAILED"},
            )
            lease = service.registry.training_lease()
            self.assertIsNotNone(lease)
            self.assertNotEqual(lease["release_state"], "acquired")
            events = service.events(run["run_id"])
            self.assertIn("ERROR", {event["event_type"] for event in events})
            self.assertFalse(
                (
                    self.fixture.snapshots.parent
                    / "runs"
                    / run["run_id"]
                    / "attempts"
                    / final["current_attempt_id"]
                    / "artifacts"
                    / "checkpoints"
                    / "last.pt"
                ).exists()
            )
            attempt = service.registry.get_attempt(final["current_attempt_id"])
            self.assertTrue(attempt["diagnostic_id"])
            self.assertTrue(
                list(
                    (
                        self.fixture.snapshots.parent
                        / "runs"
                        / run["run_id"]
                        / "attempts"
                        / final["current_attempt_id"]
                        / "diagnostics"
                    ).glob("*.json")
                )
            )
        finally:
            service.close()

    def test_allowlisted_diagnostic_fault_preserves_authenticated_import_failure(self):
        """The no-training diagnostic path retains a categorized terminal error."""
        checkpoint = self.fixture.weights / "yolo11n.pt"
        checkpoint.write_bytes(b"diagnostic-fixture")
        service = LocalRunService(
            self.fixture.snapshots.parent,
            self.fixture.services[0].registry,
            weights_root=self.fixture.weights,
        )
        try:
            run = service.create_run(
                snapshot_id=self.snapshot_id,
                model_family_id="yolo11-detection",
                training_adapter_id="ultralytics-yolo-detection",
                executor_id="local",
                execution_mode=REAL_EXECUTION_MODE,
                parameters=self.real_parameters(),
                checkpoint_reference_id=checkpoint_registry_id("nano"),
                display_name="Disposable diagnostic fault",
                diagnostic_only=True,
            )
            started = service.start_diagnostic(
                run["run_id"], fault_injection="ultralytics_import_oserror"
            )
            self.assertIsNotNone(started["started_at"])
            self.assertEqual(
                started["started_at"],
                service.registry.get_attempt(started["current_attempt_id"])["started_at"],
            )
            deadline = __import__("time").monotonic() + 45
            final = service.registry.get_run(run["run_id"])
            while final["status"] in ACTIVE_RUN_STATES and __import__("time").monotonic() < deadline:
                __import__("time").sleep(0.1)
                final = service.registry.get_run(run["run_id"])
            self.assertEqual(final["status"], FAILED)
            self.assertEqual(final["error_code"], "ULTRALYTICS_IMPORT_FAILED")
            events = service.events(run["run_id"])
            self.assertEqual(events[-1]["event_type"], "ERROR")
            self.assertEqual(events[-1]["payload"]["failure_code"], "ULTRALYTICS_IMPORT_FAILED")
            attempt = service.registry.get_attempt(final["current_attempt_id"])
            self.assertEqual(attempt["worker_authenticated"], 1)
            self.assertTrue(attempt["diagnostic_id"])
            attempt_dir = (
                self.fixture.snapshots.parent
                / "runs"
                / run["run_id"]
                / "attempts"
                / final["current_attempt_id"]
            )
            private = next((attempt_dir / "diagnostics").glob("*.json"))
            private_payload = json.loads(private.read_text(encoding="utf-8"))
            self.assertEqual(private_payload["winerror"], 87)
            self.assertEqual(private_payload["errno"], 87)
            worker_exit = json.loads(
                (attempt_dir / "worker_exit.json").read_text(encoding="utf-8")
            )
            self.assertEqual(worker_exit["run_id"], run["run_id"])
            self.assertEqual(worker_exit["attempt_id"], final["current_attempt_id"])
            self.assertEqual(worker_exit["exit_code"], 2)
            # Diagnostics deliberately do not acquire the real training lease.
            self.assertIsNone(service.registry.training_lease())
        finally:
            service.close()


if __name__ == "__main__":
    unittest.main()
