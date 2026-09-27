from __future__ import annotations

import pickle
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import Mock, patch

import torch

from core.models.config import find_model_descriptor
from core.services.checkpoint_trust import (
    CheckpointLoaderPolicy,
    classify_checkpoint_loader_policy,
)
from core.services.restricted_checkpoint import (
    CHECKPOINT_INCOMPATIBLE,
    RESTRICTED_LOAD_REJECTED,
    STATE_DICT_INVALID,
    RestrictedCheckpointError,
    install_state_dict,
    load_restricted_state_dict,
)
from gui.web.backend.api import ai
from gui.web.backend.schemas import AIConfigRequest
from gui.web.backend.services import custom_model_uploads as uploads
from gui.web.backend.session import SessionState
from gui.ctk.annotation_window import SegmentationAnnotator
from models.sam import SegmentAnythingModelRunner
from models.torchvision import TorchvisionRCNNRunner


ROOT = Path(__file__).resolve().parents[1]
SITE_PACKAGES = ROOT / ".venv" / "Lib" / "site-packages"


def _descriptor(category: str, model: str):
    descriptor = find_model_descriptor(category, model)
    if descriptor is None:
        raise AssertionError(f"missing descriptor {category}/{model}")
    return descriptor


class _FakeModel:
    def __init__(self, *, reject: bool = False):
        self.reject = reject
        self.loaded = None
        self.device = None

    def load_state_dict(self, state_dict):
        if self.reject:
            raise RuntimeError("private incompatible key details")
        self.loaded = state_dict
        return types.SimpleNamespace(missing_keys=[], unexpected_keys=[])

    def to(self, device):
        self.device = device
        return self

    def eval(self):
        return self


class _ImmediateThread:
    def __init__(self, *, target, args=(), **_kwargs):
        self.target = target
        self.args = args

    def start(self):
        self.target(*self.args)


class _RejectingRunner:
    device = "cpu"

    def load_weights(self, _weights_source, _custom_path):
        raise RestrictedCheckpointError(
            RESTRICTED_LOAD_REJECTED,
            RuntimeError(r"C:\private\checkpoint.pth unsafe internal detail"),
        )

    def ensure_model_device(self):
        raise AssertionError("must not continue after restricted rejection")


class RestrictedStateDictContractTests(unittest.TestCase):
    def test_explicit_weights_only_and_plain_state_dict(self) -> None:
        expected = {"layer.weight": torch.ones(2, 2)}
        with patch("core.services.restricted_checkpoint.torch.load", return_value=expected) as loader:
            result = load_restricted_state_dict("synthetic.pt", map_location="cpu")
        self.assertIs(result, expected)
        loader.assert_called_once_with(
            "synthetic.pt", map_location="cpu", weights_only=True
        )

    def test_supported_exact_wrappers_load(self) -> None:
        for wrapper in ("state_dict", "model_state_dict"):
            state = {"layer.weight": torch.ones(1)}
            with self.subTest(wrapper=wrapper), patch(
                "core.services.restricted_checkpoint.torch.load",
                return_value={wrapper: state},
            ):
                self.assertIs(load_restricted_state_dict("safe.pt"), state)

    def test_empty_unexpected_and_full_model_structures_are_rejected(self) -> None:
        invalid = (
            {},
            {"epoch": 3},
            {"state_dict": {"w": torch.ones(1)}, "optimizer": {}},
            torch.nn.Linear(1, 1),
        )
        for value in invalid:
            with self.subTest(value_type=type(value).__name__), patch(
                "core.services.restricted_checkpoint.torch.load", return_value=value
            ):
                with self.assertRaises(RestrictedCheckpointError) as caught:
                    load_restricted_state_dict("invalid.pt")
                self.assertEqual(caught.exception.code, STATE_DICT_INVALID)

    def test_restricted_rejection_never_retries_unrestricted(self) -> None:
        with patch(
            "core.services.restricted_checkpoint.torch.load",
            side_effect=pickle.UnpicklingError("unsafe global"),
        ) as loader:
            with self.assertRaises(RestrictedCheckpointError) as caught:
                load_restricted_state_dict("rejected.pt")
        self.assertEqual(caught.exception.code, RESTRICTED_LOAD_REJECTED)
        self.assertEqual(loader.call_count, 1)
        self.assertTrue(loader.call_args.kwargs["weights_only"])
        self.assertNotIn("unsafe global", caught.exception.safe_message)

    def test_incompatible_state_dict_has_safe_structured_error(self) -> None:
        with self.assertRaises(RestrictedCheckpointError) as caught:
            install_state_dict(_FakeModel(reject=True), {"w": torch.ones(1)})
        self.assertEqual(caught.exception.code, CHECKPOINT_INCOMPATIBLE)
        self.assertNotIn("private", caught.exception.safe_message)

    def test_owned_tensor_checkpoint_round_trip_is_restricted(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "owned.pt"
            torch.save({"weight": torch.arange(4)}, path)
            result = load_restricted_state_dict(path)
        self.assertTrue(torch.equal(result["weight"], torch.arange(4)))


class TorchvisionRestrictedLoadingTests(unittest.TestCase):
    def _runner(self):
        return TorchvisionRCNNRunner(
            _descriptor("Object Detection", "Faster R-CNN (Torchvision)"),
            device="cpu",
        )

    def test_custom_plain_and_wrapped_state_dicts_reach_model(self) -> None:
        for payload in (
            {"backbone.weight": torch.ones(1)},
            {"state_dict": {"backbone.weight": torch.ones(1)}},
        ):
            with self.subTest(keys=list(payload)), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "model.pt"
                torch.save(payload, path)
                model = _FakeModel()
                runner = self._runner()
                with patch.dict(
                    "models.torchvision._MODEL_MAP",
                    {("faster", "R50-FPN"): (lambda **_kwargs: model, Mock())},
                    clear=True,
                ):
                    runner.load_weights("custom", str(path))
                self.assertIn("backbone.weight", model.loaded)
                self.assertEqual(model.device, torch.device("cpu"))

    def test_builtin_torchvision_flow_uses_same_restricted_contract(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "official.pth"
            torch.save({"backbone.weight": torch.ones(1)}, path)
            model = _FakeModel()
            weights = types.SimpleNamespace(
                url="https://example.invalid/official.pth",
                transforms=lambda: "official-transform",
                meta={"categories": ["background", "crack"]},
            )
            runner = self._runner()
            with (
                patch.dict(
                    "models.torchvision._MODEL_MAP",
                    {("faster", "R50-FPN"): (lambda **_kwargs: model, weights)},
                    clear=True,
                ),
                patch("models.torchvision.ensure_download", return_value=path),
            ):
                runner.load_weights("R50-FPN", "")
            self.assertEqual(runner._preprocess, "official-transform")
            self.assertEqual(runner._categories, ["background", "crack"])


class SAMRestrictedLoadingTests(unittest.TestCase):
    def test_sam1_constructs_architecture_before_restricted_install(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sam.pth"
            torch.save({"image_encoder.weight": torch.ones(1)}, path)
            model = _FakeModel()
            builder = Mock(return_value=model)
            runner = SegmentAnythingModelRunner(
                _descriptor("Instance Segmentation", "SAM"), device="cpu"
            )
            with (
                patch.dict("models.sam.sam_model_registry", {"vit_b": builder}, clear=True),
                patch("models.sam.SamPredictor", side_effect=lambda value: ("predictor", value)),
                patch(
                    "models.sam.SamAutomaticMaskGenerator",
                    side_effect=lambda value, **_kwargs: ("generator", value),
                ),
            ):
                runner._load_sam1("custom", str(path))
            builder.assert_called_once_with(checkpoint=None)
            self.assertIn("image_encoder.weight", model.loaded)

    def test_sam1_invalid_structure_fails_without_dependency_checkpoint_loading(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "invalid.pth"
            torch.save({"epoch": 1}, path)
            model = _FakeModel()
            builder = Mock(return_value=model)
            runner = SegmentAnythingModelRunner(
                _descriptor("Instance Segmentation", "SAM"), device="cpu"
            )
            with patch.dict(
                "models.sam.sam_model_registry", {"vit_b": builder}, clear=True
            ):
                with self.assertRaises(RestrictedCheckpointError) as caught:
                    runner._load_sam1("custom", str(path))
            self.assertEqual(caught.exception.code, STATE_DICT_INVALID)
            builder.assert_called_once_with(checkpoint=None)
            self.assertIsNone(model.loaded)

    def test_sam2_and_sam3_active_dependency_paths_are_explicitly_restricted(self) -> None:
        sam2_source = (SITE_PACKAGES / "sam2" / "build_sam.py").read_text(encoding="utf-8")
        sam3_source = (SITE_PACKAGES / "sam3" / "model_builder.py").read_text(encoding="utf-8")
        runner_source = (ROOT / "models" / "sam.py").read_text(encoding="utf-8")
        self.assertIn("build_sam2(", runner_source)
        self.assertIn("build_sam3_image_model(", runner_source)
        self.assertIn('weights_only=True)["model"]', sam2_source)
        self.assertGreaterEqual(sam3_source.count("weights_only=True"), 2)
        self.assertNotIn("weights_only=False", sam2_source)
        self.assertNotIn("weights_only=False", sam3_source)


class LegacyBoundaryAndStateTests(unittest.TestCase):
    def test_yolo_and_rfdetr_remain_explicit_trusted_legacy(self) -> None:
        yolo = _descriptor("Object Detection", "YOLO11")
        rfdetr = _descriptor("Object Detection", "RF-DETR")
        torchvision = _descriptor("Object Detection", "Faster R-CNN (Torchvision)")
        sam = _descriptor("Instance Segmentation", "SAM")
        self.assertEqual(
            classify_checkpoint_loader_policy(yolo),
            CheckpointLoaderPolicy.TRUSTED_LEGACY,
        )
        self.assertEqual(
            classify_checkpoint_loader_policy(rfdetr),
            CheckpointLoaderPolicy.TRUSTED_LEGACY,
        )
        self.assertEqual(
            classify_checkpoint_loader_policy(torchvision),
            CheckpointLoaderPolicy.RESTRICTED,
        )
        self.assertEqual(
            classify_checkpoint_loader_policy(sam),
            CheckpointLoaderPolicy.RESTRICTED,
        )
        self.assertNotIn(
            "load_restricted_state_dict",
            (ROOT / "models" / "yolo.py").read_text(encoding="utf-8"),
        )
        self.assertNotIn(
            "load_restricted_state_dict",
            (ROOT / "models" / "detr.py").read_text(encoding="utf-8"),
        )

    def test_restricted_backend_failure_preserves_active_runner_and_config(self) -> None:
        descriptor = _descriptor("Object Detection", "Faster R-CNN (Torchvision)")
        old_runner = object()
        old_config = {"model": "working", "weights": "pretrained"}
        session = SessionState(
            ai_runner=old_runner,
            ai_config=old_config,
            ai_active_config=old_config,
        )
        request = AIConfigRequest(
            category="Object Detection",
            model=descriptor.name,
            size=descriptor.default_size,
            weights="custom",
            custom_path=r"C:\models\rejected.pth",
            trust_acknowledged=True,
        )
        with (
            patch.object(ai, "_require_session", return_value=session),
            patch.object(ai, "_HYPES_OK", False),
            patch.object(ai, "create_model_runner", return_value=_RejectingRunner()),
            patch.object(ai, "resolve_token", return_value=types.SimpleNamespace(token=None)),
            patch.object(ai.threading, "Thread", _ImmediateThread),
        ):
            response = ai.set_ai_config(request)
        self.assertTrue(response.success)
        self.assertIs(session.ai_runner, old_runner)
        self.assertIs(session.ai_config, old_config)
        self.assertEqual(session.ai_error_code, RESTRICTED_LOAD_REJECTED)
        self.assertFalse(session.ai_loading)
        self.assertNotIn("C:\\", session.ai_loading_message)
        self.assertIn("did not retry", session.ai_loading_message)
        with patch.object(ai, "_require_session", return_value=session):
            status = ai.ai_status()
        self.assertTrue(status.loaded)
        self.assertFalse(status.loading)
        self.assertEqual(status.error_code, RESTRICTED_LOAD_REJECTED)
        self.assertNotIn("C:\\", status.message)

    def test_managed_file_is_retained_after_restricted_failure(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            repo_root = Path(directory)
            managed_root = uploads.managed_weights_root(repo_root)
            managed_root.mkdir(parents=True)
            checkpoint = managed_root / ("d" * 32 + ".pth")
            checkpoint.write_bytes(b"owned-synthetic-not-deserialized")
            reference = uploads.managed_upload_reference(checkpoint, managed_root)
            descriptor = _descriptor("Object Detection", "Faster R-CNN (Torchvision)")
            session = SessionState()
            request = AIConfigRequest(
                category="Object Detection",
                model=descriptor.name,
                size=descriptor.default_size,
                weights="custom",
                custom_path=reference,
                trust_acknowledged=True,
            )
            with (
                patch.object(ai, "_repo_root", return_value=repo_root),
                patch.object(ai, "_require_session", return_value=session),
                patch.object(ai, "_HYPES_OK", False),
                patch.object(ai, "create_model_runner", return_value=_RejectingRunner()),
                patch.object(ai, "resolve_token", return_value=types.SimpleNamespace(token=None)),
                patch.object(ai.threading, "Thread", _ImmediateThread),
            ):
                ai.set_ai_config(request)
            self.assertTrue(checkpoint.exists())
            self.assertEqual(session.ai_error_code, RESTRICTED_LOAD_REJECTED)

    def test_ctk_restricted_failure_restores_previous_runner_and_config(self) -> None:
        old_runner = object()
        old_config = {
            "category": "Object Detection",
            "model": "YOLO11",
            "weights": "pretrained",
            "model_params": {},
        }

        class Root:
            def after(self, _delay, callback):
                callback()

        annotator = types.SimpleNamespace(
            root=Root(),
            ai_config=dict(old_config),
            _ai_runner=old_runner,
            _ai_runner_cache_key=("working",),
            _ai_runner_ready=True,
            status_var=Mock(),
            _reset_ai_runner_cache=Mock(),
            _ensure_ai_runner=Mock(
                side_effect=RestrictedCheckpointError(STATE_DICT_INVALID)
            ),
            _update_ai_info_display=Mock(),
            _update_tool_buttons_state=Mock(),
        )
        proposed = {
            "category": "Object Detection",
            "model": "Faster R-CNN (Torchvision)",
            "weights": "custom",
            "custom_weights_path": r"C:\models\invalid.pth",
            "size": "R50-FPN",
            "trust_acknowledged": True,
        }
        with (
            patch("gui.ctk.annotation_window.threading.Thread", _ImmediateThread),
            patch("gui.ctk.annotation_window.messagebox.showerror") as error,
        ):
            SegmentationAnnotator._on_ai_model_configured(annotator, proposed, None)
        error.assert_called_once()
        self.assertEqual(annotator.ai_config, old_config)
        self.assertIs(annotator._ai_runner, old_runner)
        self.assertEqual(annotator._ai_runner_cache_key, ("working",))
        self.assertTrue(annotator._ai_runner_ready)

    def test_web_commits_config_only_after_success_and_reports_load_error_first(self) -> None:
        source = (
            ROOT
            / "gui/web/frontend/src/components/dialogs/AIModelDialog.tsx"
        ).read_text(encoding="utf-8")
        error_branch = source.index("if (s.error_code) {")
        loaded_branch = source.index("if (s.loaded) {")
        self.assertLess(error_branch, loaded_branch)
        self.assertIn("setAIConfigStore(body)", source[loaded_branch:])
        apply_block = source[source.index("const handleApply"):source.index("const handleAuthSubmit")]
        self.assertNotIn("setAIConfigStore(body)", apply_block)


if __name__ == "__main__":
    unittest.main()
