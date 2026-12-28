"""Explicit annotation device binding and provider fallback regressions."""

from types import SimpleNamespace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image
import torch

from core.models.config import find_model_descriptor
from gui.web.backend.api import ai
from gui.web.backend.services.annotation_loading import LOAD_SLOT
from gui.web.backend.session import SessionState
from models.hf.detr import HFDETRModelRunner


class Runner:
    def __init__(self, device, after=None):
        self.device = device
        self.after = after
        self.closed = self.loaded = False

    def load_weights(self, *_):
        self.loaded = True
        if self.after:
            self.device = self.after

    def ensure_model_device(self):
        pass

    def close(self):
        self.closed = True


class InferenceDevices(unittest.TestCase):
    def setUp(self):
        app = FastAPI()
        app.include_router(ai.router)
        self.client = self.enterContext(TestClient(app))
        self.session = SessionState()
        self.addCleanup(self.session.reset)
        self.enterContext(patch.object(ai, "get_session", return_value=self.session))
        self.enterContext(patch.object(ai, "resolve_token", return_value=SimpleNamespace(token=None, configured=False)))
        self.factory = self.enterContext(patch.object(ai, "create_model_runner"))
        self.cuda = self.enterContext(patch("torch.cuda.is_available", return_value=True))
        self.body = dict(category="Object Detection", model="YOLO11", size="n")

    def submit(self, **kwargs):
        response = self.client.post("/api/ai/config", json=self.body | kwargs)
        self.assertTrue(LOAD_SLOT.acquire(timeout=10))
        LOAD_SLOT.release()
        return response

    def test_capabilities_and_invalid_input(self):
        with patch("torch.cuda.get_device_name", return_value="Example accelerator"):
            result = self.client.get("/api/ai/devices")
        self.assertEqual(result.status_code, 200)
        self.assertIn("cuda", result.json()["available"])
        self.assertEqual(result.json()["cuda_name"], "Example accelerator")
        for invalid in ("cuda:1", "gpu", True, None, 0):
            self.assertEqual(self.submit(device=invalid).status_code, 422)
        self.factory.assert_not_called()

    def test_explicit_and_legacy_requests(self):
        for policy, actual in [(None, "cuda"), ("auto", "cuda"), ("cpu", "cpu"), ("cuda", "cuda")]:
            self.factory.return_value = Runner(actual)
            response = self.submit(**({"device": policy} if policy else {}))
            self.assertEqual(response.status_code, 200, response.text)
            requested = self.factory.call_args.kwargs.get("device")
            self.assertEqual(requested, None if policy in (None, "auto") else policy)
            identity = self.client.get("/api/ai/status").json()["loaded_model"]
            self.assertEqual(identity["device"], actual)
            self.assertEqual(identity.get("requested_device"), policy or "auto")

    def test_unavailable_unsupported_or_auto_only_never_load(self):
        self.cuda.return_value = False
        self.assertEqual(self.submit(device="cuda").status_code, 409)
        self.cuda.return_value = True
        self.assertEqual(self.submit(model="RF-DETR", device="cpu").status_code, 409)
        descriptor = find_model_descriptor("Object Detection", "YOLO11")
        with patch.object(ai, "find_model_descriptor", return_value=SimpleNamespace(
                **(vars(descriptor) | {"supported_devices": ("cpu",)}))):
            self.assertEqual(self.submit(device="cuda").status_code, 409)
        self.factory.assert_not_called()

    def test_explicit_mismatch_before_and_after_weights_keeps_runner(self):
        previous = Runner("cpu")
        self.session.set_ai_runner(previous, {"model": "previous"})
        for runner in (Runner("cpu"), Runner("cuda", "cpu")):
            self.factory.return_value = runner
            self.assertEqual(self.submit(device="cuda").status_code, 200)
            status = ai._status(self.session)
            self.assertEqual(status.error_code, "annotation_device_mismatch")
            self.assertEqual(status.loaded_model.device, "cpu")
            self.assertEqual(status.requested_model.device, "cuda")
            self.assertIs(self.session.ai_runner, previous)
            self.assertFalse(previous.closed)
            self.assertTrue(runner.closed)
            self.assertEqual(runner.loaded, bool(runner.after))

    def test_explicit_cuda_prevents_detr_oom_migration(self):
        runner = object.__new__(HFDETRModelRunner)
        runner._model = runner._processor = object()
        runner.device = torch.device("cuda")
        runner.strict_device = True
        runner._forward = Mock(side_effect=torch.OutOfMemoryError("oom"))
        runner._fallback_to_cpu_on_oom = Mock(return_value=True)
        runner._retry_on_cpu = Mock(side_effect=AssertionError("silent CPU retry"))
        with self.assertRaisesRegex(RuntimeError, "CUDA ran out"):
            runner.predict(Image.new("RGB", (4, 4)))
        runner._retry_on_cpu.assert_not_called()

    def test_automatic_cpu_retry_provenance_and_explicit_runtime_drift(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            Image.new("RGB", (32, 32)).save(root / "sample.png")
            for policy in ("auto", "cuda"):
                state = SessionState(dataset_path=root, images=["sample.png"], app_state=object())
                self.addCleanup(state.reset)
                runner = Runner("cuda")

                def predict(image):
                    runner.device = "cpu"
                    return SimpleNamespace(boxes=[], labels=[], scores=[], mask=None)

                runner.predict = predict
                config = {"model": "YOLO11", "size": "n", "requested_device": policy}
                state.begin_ai_attempt(config)
                state.set_ai_runner(runner, config)
                with patch.object(ai, "get_session", return_value=state):
                    result = self.client.post("/api/ai/predict", json={"image_id": 0})
                if policy == "cuda":
                    self.assertEqual(result.status_code, 409, result.text)
                    self.assertEqual(result.json()["detail"]["code"], "annotation_device_mismatch")
                else:
                    self.assertEqual(result.status_code, 200, result.text)
                    self.assertEqual(result.json()["provenance"]["device"], "cpu")

    def test_mislabeled_weights_or_predictor_are_rejected(self):
        for model in (SimpleNamespace(parameters=lambda: iter([torch.zeros(1)])),
                      SimpleNamespace(predictor=SimpleNamespace(device=torch.device("cpu")))):
            runner = Runner("cuda")
            runner._model = model
            self.factory.return_value = runner
            self.assertEqual(self.submit(device="cuda").status_code, 200)
            self.assertEqual(ai._status(self.session).error_code, "annotation_device_mismatch")
            self.assertTrue(runner.closed)
            self.assertIsNone(self.session.ai_runner)

    def test_detect_delivers_valid_geometry_when_feedback_is_unavailable(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            Image.new("RGB", (32, 32)).save(root / "sample.png")
            self.session.dataset_path = root
            self.session.images = ["sample.png"]
            self.session.app_state = object()
            self.session.labels = ["crack"]
            runner = Runner("cpu")
            runner.predict = Mock(return_value=SimpleNamespace(
                boxes=[[1, 1, 8, 8]], labels=["crack"], scores=[0.8], mask=None,
            ))
            runner.predict.__name__ = "predict"
            config = {"model": "YOLO11", "size": "n", "requested_device": "cpu"}
            self.session.begin_ai_attempt(config)
            self.session.set_ai_runner(runner, config)
            body = {"image_id": 0, "detect_context": {"before": {}, "complete_search": True}}
            for operation, failure in (
                ("load", ai.feedback_service.conflict("Corrupt journal")),
                ("add_detection", PermissionError("Unwritable journal")),
            ):
                with self.subTest(operation=operation), patch.object(ai.feedback_service, operation, side_effect=failure):
                    response = self.client.post("/api/ai/predict", json=body)
                    self.assertEqual(response.status_code, 200, response.text)
                    self.assertEqual(response.json()["boxes"], [[1, 1, 8, 8]])
                    self.assertIsNone(response.json()["feedback_batch_id"])
                    self.assertTrue(response.json()["feedback_warning"])
            runner.predict.return_value.boxes.append([9, 9, 9, 10])
            response = self.client.post("/api/ai/predict", json=body)
            self.assertEqual(response.status_code, 200, response.text)
            self.assertEqual(response.json()["boxes"], [[1, 1, 8, 8]])
            self.assertEqual(response.json()["labels"], ["crack"])
            self.assertIsNone(response.json()["feedback_batch_id"])
            runner.predict.return_value.mask = object()
            runner.predict.return_value.boxes.pop()
            valid = [[1, 1], [1, 8], [8, 8]]
            degenerate = [[1, 1], [2, 2], [3, 3]]
            with patch.object(ai, "_process_prediction_mask", return_value=(
                [valid, degenerate], ["", ""], None,
            )):
                response = self.client.post("/api/ai/predict", json=body)
            self.assertEqual(response.status_code, 200, response.text)
            self.assertEqual(response.json()["polygons"], [valid])
            self.assertIsNone(response.json()["feedback_batch_id"])

    def test_cpu_does_not_require_accelerator_probes(self):
        self.factory.return_value = Runner("cpu")
        self.cuda.side_effect = AssertionError("unexpected CUDA probe")
        self.assertEqual(self.submit(device="cpu").status_code, 200)
        self.cuda.assert_not_called()

    def test_unverified_cuda_name_and_mps_support(self):
        with patch("torch.cuda.get_device_name", side_effect=RuntimeError("driver detail")):
            response = self.client.get("/api/ai/devices")
            self.assertIsNone(response.json()["cuda_name"])
            self.assertNotIn("driver detail", response.text)
        self.cuda.return_value = False
        self.factory.return_value = Runner("mps")
        with patch("models.base._mps_is_available", return_value=True):
            self.assertEqual(self.submit(device="mps").status_code, 200)
            self.assertEqual(ai._status(self.session).loaded_model.device, "mps")
            with patch("sys.platform", "darwin"):
                sam = SimpleNamespace(name="SAM 3", supported_devices=("cpu", "mps"))
                self.assertEqual(ai.devices.supported(sam), ["cpu"])

    def test_device_move_and_out_of_memory_failures_are_actionable(self):
        previous = Runner("cpu")
        self.session.set_ai_runner(previous, {"model": "previous"})
        for exc, code in ((torch.OutOfMemoryError("oom"), "annotation_insufficient_memory"),
                          (RuntimeError("driver details"), "annotation_device_mismatch")):
            runner = Runner("cuda")
            runner.ensure_model_device = Mock(side_effect=exc)
            self.factory.return_value = runner
            self.assertEqual(self.submit(device="cuda").status_code, 200)
            status = ai._status(self.session)
            self.assertEqual(status.error_code, code)
            self.assertNotIn("driver details", status.message)
            self.assertIs(self.session.ai_runner, previous)
            self.assertTrue(runner.closed)

    def test_superseded_auth_retry_cannot_install(self):
        old = self.session.begin_ai_attempt({"model": "old"})
        self.session.begin_ai_attempt({"model": "new"})
        self.assertEqual(self.submit(device="cpu", load_attempt_id=old).status_code, 409)
        self.factory.assert_not_called()
