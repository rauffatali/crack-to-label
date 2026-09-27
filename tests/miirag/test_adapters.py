"""Unit tests for MIIRAG training-adapter contracts and capability gating."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from core.miirag.adapters import (
    CORRECTION_DELTA,
    REGION_HARD_NEGATIVE,
    SUPERVISED_SEGMENTATION_TARGET,
    WHOLE_IMAGE_HARD_NEGATIVE,
    TrainingAdapter,
    TrainingAdapterRegistry,
    TrainingRequest,
    TrainingResult,
    YOLOSegmentationAdapter,
)


class _DummyAdapter(TrainingAdapter):
    adapter_id = "dummy"

    def train(self, request: TrainingRequest) -> TrainingResult:
        return TrainingResult(
            adapter_id=self.adapter_id,
            run_id=request.run_id,
            base_model_version=request.base_model_version,
            candidate_checkpoint=request.output_dir / "dummy.pt",
        )


class TrainingAdapterRegistryTests(unittest.TestCase):
    def test_registry_gates_supported_model_families(self) -> None:
        registry = TrainingAdapterRegistry()
        registry.register("YOLO_Segmentation", _DummyAdapter())

        self.assertTrue(registry.is_supported("yolo-segmentation"))
        self.assertEqual(registry.supported_families(), ("yolo-segmentation",))
        self.assertEqual(registry.adapter_for("YOLO_SEGMENTATION").adapter_id, "dummy")

    def test_duplicate_registration_is_rejected(self) -> None:
        registry = TrainingAdapterRegistry()
        registry.register("yolo-segmentation", _DummyAdapter())
        with self.assertRaises(ValueError):
            registry.register("yolo-segmentation", _DummyAdapter())

    def test_missing_adapter_raises_descriptive_error(self) -> None:
        registry = TrainingAdapterRegistry()
        with self.assertRaises(KeyError):
            registry.adapter_for("mask-rcnn")


class YOLOSegmentationAdapterTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory()
        self.root = Path(self.tempdir.name)
        self.base_checkpoint = self.root / "v0.pt"
        self.data_config = self.root / "data.yaml"
        self.base_checkpoint.write_bytes(b"fake-checkpoint")
        self.data_config.write_text("path: .\ntrain: train/images\nval: val/images\n", encoding="utf-8")

    def tearDown(self) -> None:
        self.tempdir.cleanup()

    def _request(self, **overrides) -> TrainingRequest:
        values = {
            "run_id": "candidate-v1",
            "base_model_version": "yolo11-seg-v0",
            "base_checkpoint": self.base_checkpoint,
            "data_config": self.data_config,
            "output_dir": self.root / "runs",
            "epochs": 25,
            "image_size": 640,
            "batch_size": 4,
            "learning_rate": 0.001,
            "device": "cpu",
            "extra_args": {"patience": 5},
        }
        values.update(overrides)
        return TrainingRequest(**values)

    def test_adapter_declares_supported_human_loop_feedback_signals(self) -> None:
        adapter = YOLOSegmentationAdapter(model_factory=lambda _: object())
        report = adapter.feedback_signal_capabilities().report(
            {
                SUPERVISED_SEGMENTATION_TARGET,
                WHOLE_IMAGE_HARD_NEGATIVE,
                REGION_HARD_NEGATIVE,
                CORRECTION_DELTA,
            }
        )

        self.assertEqual(
            report["usable"],
            [SUPERVISED_SEGMENTATION_TARGET, WHOLE_IMAGE_HARD_NEGATIVE],
        )
        self.assertEqual(
            report["unsupported"],
            [CORRECTION_DELTA, REGION_HARD_NEGATIVE],
        )

    def test_adapter_builds_expected_ultralytics_training_call(self) -> None:
        captured: dict[str, object] = {}

        class FakeResult:
            def __init__(self, save_dir: Path):
                self.save_dir = save_dir
                self.results_dict = {"metrics/mAP50(M)": 0.72, "ignored": "n/a"}

        class FakeModel:
            def __init__(self, checkpoint: str):
                captured["checkpoint"] = checkpoint

            def train(self, **kwargs):
                captured["kwargs"] = kwargs
                save_dir = Path(kwargs["project"]) / str(kwargs["name"])
                weights_dir = save_dir / "weights"
                weights_dir.mkdir(parents=True, exist_ok=True)
                (weights_dir / "best.pt").write_bytes(b"candidate")
                return FakeResult(save_dir)

        adapter = YOLOSegmentationAdapter(model_factory=FakeModel)
        request = self._request()
        result = adapter.train(request)

        self.assertEqual(captured["checkpoint"], str(self.base_checkpoint))
        kwargs = captured["kwargs"]
        self.assertEqual(kwargs["data"], str(self.data_config))
        self.assertEqual(kwargs["epochs"], 25)
        self.assertEqual(kwargs["imgsz"], 640)
        self.assertEqual(kwargs["batch"], 4)
        self.assertEqual(kwargs["lr0"], 0.001)
        self.assertEqual(kwargs["device"], "cpu")
        self.assertEqual(kwargs["patience"], 5)
        self.assertTrue(result.candidate_checkpoint.is_file())
        self.assertEqual(result.metrics["metrics/mAP50(M)"], 0.72)

    def test_reserved_training_arguments_cannot_be_overridden(self) -> None:
        adapter = YOLOSegmentationAdapter(model_factory=lambda _: object())
        request = self._request(extra_args={"data": "other.yaml"})
        with self.assertRaises(ValueError):
            adapter.train(request)

    def test_missing_best_checkpoint_fails_loudly(self) -> None:
        class FakeResult:
            def __init__(self, save_dir: Path):
                self.save_dir = save_dir
                self.results_dict = {}

        class FakeModel:
            def __init__(self, checkpoint: str):
                self.checkpoint = checkpoint

            def train(self, **kwargs):
                save_dir = Path(kwargs["project"]) / str(kwargs["name"])
                save_dir.mkdir(parents=True, exist_ok=True)
                return FakeResult(save_dir)

        adapter = YOLOSegmentationAdapter(model_factory=FakeModel)
        with self.assertRaises(RuntimeError):
            adapter.train(self._request())

    def test_invalid_training_request_is_rejected_before_training(self) -> None:
        with self.assertRaises(ValueError):
            self._request(epochs=0)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
