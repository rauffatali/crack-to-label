from __future__ import annotations

import importlib.metadata
import inspect
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch

from fastapi import HTTPException
import torch

from core.models.config import find_model_descriptor, get_category_names, get_models_for_category
from gui.web.backend.api import ai
from gui.web.backend.schemas import AIConfigRequest
from gui.web.backend.services import custom_model_uploads as uploads
from gui.web.backend.session import SessionState


ROOT = Path(__file__).resolve().parents[1]
SITE_PACKAGES = ROOT / ".venv" / "Lib" / "site-packages"


def text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


class _ImmediateThread:
    def __init__(self, *, target, args, **_kwargs):
        self._target = target
        self._args = args

    def start(self) -> None:
        self._target(*self._args)


class _FakeRunner:
    def __init__(self) -> None:
        self.device = "cpu"
        self.loaded: tuple[str, str] | None = None

    def load_weights(self, weights_source: str, custom_path: str) -> None:
        self.loaded = (weights_source, custom_path)

    def ensure_model_device(self) -> None:
        return None


class CheckpointTrustPolicyTests(unittest.TestCase):
    def test_active_custom_adapter_inventory_is_complete(self) -> None:
        descriptors = [
            descriptor
            for category in get_category_names()
            for descriptor in get_models_for_category(category)
        ]
        active_kinds = {
            (descriptor.backend or "native", descriptor.runner_key or "")
            for descriptor in descriptors
        }
        self.assertTrue(
            {
                ("native", ""),
                ("torchvision", ""),
                ("ultralytics", ""),
                ("roboflow", ""),
                ("hf", "segmentation"),
                ("hf", "detr"),
                ("hf", "object-detection"),
            }.issubset(active_kinds)
        )
        registry = text(ROOT / "core" / "models" / "registry.py")
        for runner in (
            "SegmentAnythingModelRunner",
            "YOLOModelRunner",
            "TorchvisionRCNNRunner",
            "RFDETRModelRunner",
            "HFDETRModelRunner",
            "HFObjectDetectionModelRunner",
            "HFSegmentationModelRunner",
        ):
            self.assertIn(runner, registry)

    def test_detectron2_loader_is_dormant_not_catalog_active(self) -> None:
        names = {
            descriptor.name
            for category in get_category_names()
            for descriptor in get_models_for_category(category)
        }
        self.assertNotIn("Faster R-CNN (Detectron2)", names)
        self.assertNotIn("Mask R-CNN (Detectron2)", names)
        self.assertIn(
            "Detectron2RCNNRunner",
            text(ROOT / "core" / "models" / "registry.py"),
        )

    def test_project_direct_torch_load_sites_are_characterized(self) -> None:
        torchvision_source = text(ROOT / "models" / "torchvision.py")
        restricted_source = text(ROOT / "core" / "services" / "restricted_checkpoint.py")
        self.assertIn("load_restricted_state_dict(", torchvision_source)
        self.assertIn("install_state_dict(self._model, checkpoint)", torchvision_source)
        self.assertIn("weights_only=True", restricted_source)
        self.assertNotIn("weights_only=False", torchvision_source)
        self.assertIn("weights_only", inspect.signature(torch.load).parameters)

    def test_installed_pytorch_defaults_unspecified_loads_to_weights_only(self) -> None:
        self.assertEqual(torch.__version__, "2.8.0+cu126")
        self.assertTrue(torch.serialization._default_to_weights_only(None))
        serialization_source = text(SITE_PACKAGES / "torch" / "serialization.py")
        self.assertIn("changed the default value", serialization_source)
        self.assertIn("arbitrary code execution", serialization_source)
        self.assertIn("pickle.UnpicklingError", serialization_source)

    def test_ultralytics_normal_yolo_path_forces_general_object_loading(self) -> None:
        patches_source = text(SITE_PACKAGES / "ultralytics" / "utils" / "patches.py")
        tasks_source = text(SITE_PACKAGES / "ultralytics" / "nn" / "tasks.py")
        runner_source = text(ROOT / "models" / "yolo.py")
        self.assertIn('kwargs["weights_only"] = False', patches_source)
        self.assertIn("ckpt = torch_load(file, map_location=\"cpu\")", tasks_source)
        self.assertIn("self._model = YOLO(weight_path)", runner_source)
        self.assertIn("safe_only=False", tasks_source)

    def test_sam_family_restricted_loading_compatibility_is_visible(self) -> None:
        sam1 = text(SITE_PACKAGES / "segment_anything" / "build_sam.py")
        sam2 = text(SITE_PACKAGES / "sam2" / "build_sam.py")
        sam3 = text(SITE_PACKAGES / "sam3" / "model_builder.py")
        runner = text(ROOT / "models" / "sam.py")
        self.assertIn("state_dict = torch.load(f)", sam1)
        self.assertIn("sam.load_state_dict(state_dict)", sam1)
        self.assertIn("sam_model_registry[model_size](checkpoint=None)", runner)
        self.assertIn("load_restricted_state_dict(", runner)
        self.assertIn("weights_only=True", sam2)
        self.assertIn("weights_only=True", sam3)
        self.assertIn("build_sam2(", runner)
        self.assertIn("build_sam3_image_model(", runner)

    def test_rfdetr_explicitly_requires_legacy_general_object_loading(self) -> None:
        weights_source = text(SITE_PACKAGES / "rfdetr" / "models" / "weights.py")
        checkpoint_source = text(SITE_PACKAGES / "rfdetr" / "detr.py")
        runner_source = text(ROOT / "models" / "detr.py")
        self.assertIn("weights_only=False", weights_source)
        self.assertIn("argparse.Namespace", checkpoint_source)
        self.assertIn("weights_only=False", checkpoint_source)
        self.assertIn("pretrain_weights=custom_path", runner_source)

    def test_huggingface_path_disables_remote_code_and_prefers_constrained_weights(self) -> None:
        base_source = text(ROOT / "models" / "hf" / "base.py")
        transformers_source = text(SITE_PACKAGES / "transformers" / "modeling_utils.py")
        self.assertIn('"trust_remote_code": False', base_source)
        self.assertIn("weights_only: bool = True", transformers_source)
        self.assertIn("safe_open(checkpoint_path", transformers_source)
        self.assertEqual(importlib.metadata.version("safetensors"), "0.7.0")

    def test_huggingface_custom_source_is_directory_or_identifier_not_uploaded_file_contract(self) -> None:
        base_source = text(ROOT / "models" / "hf" / "base.py")
        object_detection = text(ROOT / "models" / "hf" / "object_detection.py")
        self.assertIn("local Hugging Face model directory or checkpoint ID", base_source)
        self.assertIn("from_pretrained(", object_detection)
        self.assertEqual(uploads.SUPPORTED_WEIGHT_EXTENSIONS, frozenset({".pt", ".pth"}))

    def test_onnx_and_safetensors_are_not_active_custom_upload_formats(self) -> None:
        registry_source = text(ROOT / "core" / "models" / "registry.py")
        self.assertNotIn("onnxruntime", registry_source.lower())
        self.assertNotIn("safetensors", registry_source.lower())
        self.assertEqual(importlib.metadata.version("onnxruntime"), "1.17.0")
        self.assertEqual(importlib.metadata.version("safetensors"), "0.7.0")

    def test_managed_reference_resolves_without_process_registration_or_deserialization(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            final_path = root / ("a" * 32 + ".pt")
            final_path.write_bytes(b"synthetic-not-a-checkpoint")
            reference = uploads.managed_upload_reference(final_path, root)
            uploads._active_temp_sizes.clear()
            fresh_session = SessionState()
            with patch.object(torch, "load", side_effect=AssertionError("must not deserialize")):
                resolved = uploads.resolve_managed_upload_reference(reference, root)
            self.assertEqual(resolved, final_path)
            self.assertIsNone(fresh_session.ai_attempt_id)

    def test_managed_reference_is_confined_and_external_paths_are_distinct(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            with self.assertRaises(uploads.UploadPolicyError) as malformed:
                uploads.resolve_managed_upload_reference("managed:../escape.pt", root)
            self.assertEqual(malformed.exception.status_code, 400)
            with self.assertRaises(uploads.UploadPolicyError) as missing:
                uploads.resolve_managed_upload_reference(
                    "managed:" + "b" * 32 + ".pt", root
                )
            self.assertEqual(missing.exception.status_code, 404)
            self.assertIsNone(
                uploads.resolve_managed_upload_reference(str(root / "external.pt"), root)
            )

    def test_managed_reference_reaches_mock_runner_as_resolved_path(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            repo_root = Path(directory).resolve()
            managed_root = uploads.managed_weights_root(repo_root)
            managed_root.mkdir(parents=True)
            final_path = managed_root / ("c" * 32 + ".pt")
            final_path.write_bytes(b"synthetic-not-a-checkpoint")
            reference = uploads.managed_upload_reference(final_path, managed_root)
            descriptor = find_model_descriptor("Object Detection", "YOLO11")
            session = SessionState()
            runner = _FakeRunner()
            request = AIConfigRequest(
                category="Object Detection",
                model="YOLO11",
                size=descriptor.default_size,
                weights="custom",
                custom_path=reference,
                trust_acknowledged=True,
            )
            with (
                patch.object(ai, "_repo_root", return_value=repo_root),
                patch.object(ai, "_require_session", return_value=session),
                patch.object(ai, "_HYPES_OK", False),
                patch.object(ai, "create_model_runner", return_value=runner),
                patch.object(ai, "resolve_token", return_value=types.SimpleNamespace(token=None)),
                patch.object(ai.threading, "Thread", _ImmediateThread),
                patch.object(torch, "load", side_effect=AssertionError("must not deserialize")),
            ):
                response = ai.set_ai_config(request)
            self.assertTrue(response.success)
            self.assertEqual(runner.loaded, ("custom", str(final_path)))
            self.assertEqual(session.ai_config["custom_path"], reference)

    def test_missing_managed_reference_fails_before_attempt_or_thread(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            repo_root = Path(directory).resolve()
            descriptor = find_model_descriptor("Object Detection", "YOLO11")
            prior_runner = object()
            prior_config = {"model": "working"}
            session = SessionState(ai_runner=prior_runner, ai_config=prior_config)
            request = AIConfigRequest(
                category="Object Detection",
                model="YOLO11",
                size=descriptor.default_size,
                weights="custom",
                custom_path="managed:" + "d" * 32 + ".pt",
            )
            with (
                patch.object(ai, "_repo_root", return_value=repo_root),
                patch.object(ai, "_require_session", return_value=session),
                patch.object(ai, "_HYPES_OK", False),
                patch.object(ai.threading, "Thread") as thread,
            ):
                with self.assertRaises(HTTPException) as caught:
                    ai.set_ai_config(request)
            self.assertEqual(caught.exception.status_code, 404)
            self.assertNotIn(str(repo_root), str(caught.exception.detail))
            self.assertIsNone(session.ai_attempt_id)
            self.assertIs(session.ai_runner, prior_runner)
            self.assertEqual(session.ai_config, prior_config)
            thread.assert_not_called()

    def test_ctk_external_custom_path_flows_directly_to_runner(self) -> None:
        ctk_window = text(ROOT / "gui" / "ctk" / "annotation_window.py")
        ctk_dialog = text(ROOT / "gui" / "ctk" / "ai_model_window.py")
        self.assertIn('self.ai_config.get("custom_weights_path", "")', ctk_window)
        self.assertIn("runner.load_weights(", ctk_window)
        self.assertIn("filedialog.askopenfilename", ctk_dialog)
        self.assertNotIn("managed:", ctk_dialog)

    def test_stage_one_trust_acknowledgment_and_warning_exist(self) -> None:
        web_dialog = text(
            ROOT
            / "gui"
            / "web"
            / "frontend"
            / "src"
            / "components"
            / "dialogs"
            / "AIModelDialog.tsx"
        ).lower()
        ctk_dialog = text(ROOT / "gui" / "ctk" / "ai_model_window.py").lower()
        warning = "only continue if this checkpoint came from a source you trust"
        self.assertIn(warning, web_dialog)
        self.assertIn("i trust the source of this checkpoint", web_dialog)
        self.assertIn("checkpoint_trust_warning", ctk_dialog)
        self.assertIn("trust_acknowledged", ctk_dialog)


if __name__ == "__main__":
    unittest.main()
