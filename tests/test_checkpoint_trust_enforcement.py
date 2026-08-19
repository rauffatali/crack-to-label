from __future__ import annotations

from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import Mock, patch

from fastapi import HTTPException

from core.models.config import find_model_descriptor, get_category_names, get_models_for_category
from core.services.checkpoint_trust import (
    CheckpointSource,
    TRUST_ACK_REQUIRED_CODE,
    checkpoint_requires_trust_acknowledgement,
    classify_checkpoint_source,
)
from gui.ctk.ai_model_window import AIModelConfigPanel
from gui.ctk.annotation_window import SegmentationAnnotator
from gui.web.backend.api import ai
from gui.web.backend.schemas import AIConfigRequest
from gui.web.backend.services import custom_model_uploads as uploads
from gui.web.backend.session import SessionState


ROOT = Path(__file__).resolve().parents[1]


class _NoStartThread:
    created = 0
    started = 0

    def __init__(self, *, target, args, **_kwargs):
        type(self).created += 1
        self.target = target
        self.args = args

    def start(self) -> None:
        type(self).started += 1


class _Var:
    def __init__(self, value: str):
        self.value = value

    def get(self) -> str:
        return self.value


def _descriptor(category: str = "Object Detection", model: str = "YOLO11"):
    result = find_model_descriptor(category, model)
    if result is None:
        raise AssertionError(f"missing test descriptor: {category}/{model}")
    return result


def _repository_descriptor():
    for category in get_category_names():
        for descriptor in get_models_for_category(category):
            if descriptor.backend == "hf" or descriptor.repository_id:
                return category, descriptor
    raise AssertionError("no repository-backed descriptor is configured")


class CheckpointSourceClassificationTests(unittest.TestCase):
    def test_builtin_and_repository_sources_are_derived(self) -> None:
        builtin = _descriptor()
        category, repository = _repository_descriptor()
        self.assertTrue(category)
        self.assertEqual(
            classify_checkpoint_source(weights="pretrained", custom_path=None, descriptor=builtin),
            CheckpointSource.BUILT_IN,
        )
        self.assertEqual(
            classify_checkpoint_source(weights="pretrained", custom_path=None, descriptor=repository),
            CheckpointSource.REPOSITORY,
        )

    def test_managed_and_external_pt_pth_sources_are_derived(self) -> None:
        descriptor = _descriptor()
        managed = classify_checkpoint_source(
            weights="custom", custom_path="managed:" + "a" * 32 + ".pt", descriptor=descriptor
        )
        external_pt = classify_checkpoint_source(
            weights="custom", custom_path=r"C:\models\one.pt", descriptor=descriptor
        )
        external_pth = classify_checkpoint_source(
            weights="custom", custom_path="/models/two.PTH", descriptor=descriptor
        )
        self.assertEqual(managed, CheckpointSource.MANAGED_UPLOAD)
        self.assertEqual(external_pt, CheckpointSource.EXTERNAL_LOCAL)
        self.assertEqual(external_pth, CheckpointSource.EXTERNAL_LOCAL)
        self.assertTrue(checkpoint_requires_trust_acknowledgement(managed, "managed:" + "a" * 32 + ".pt"))
        self.assertTrue(checkpoint_requires_trust_acknowledgement(external_pt, r"C:\models\one.pt"))
        self.assertTrue(checkpoint_requires_trust_acknowledgement(external_pth, "/models/two.PTH"))


class BackendCheckpointTrustTests(unittest.TestCase):
    def setUp(self) -> None:
        _NoStartThread.created = 0
        _NoStartThread.started = 0
        self.descriptor = _descriptor()

    def _request(self, path: str, *, acknowledged: bool = False, source_type: str | None = None):
        return AIConfigRequest(
            category="Object Detection",
            model="YOLO11",
            size=self.descriptor.default_size,
            weights="custom",
            custom_path=path,
            source_type=source_type,
            trust_acknowledged=acknowledged,
        )

    def _call(self, request: AIConfigRequest, session: SessionState, repo_root: Path):
        with (
            patch.object(ai, "_repo_root", return_value=repo_root),
            patch.object(ai, "_require_session", return_value=session),
            patch.object(ai, "_HYPES_OK", False),
            patch.object(ai.threading, "Thread", _NoStartThread),
        ):
            return ai.set_ai_config(request)

    def test_managed_without_ack_is_structured_rejection_before_attempt(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            repo_root = Path(directory)
            managed_root = uploads.managed_weights_root(repo_root)
            managed_root.mkdir(parents=True)
            path = managed_root / ("b" * 32 + ".pt")
            path.write_bytes(b"synthetic")
            reference = uploads.managed_upload_reference(path, managed_root)
            runner = object()
            config = {"model": "working"}
            session = SessionState(ai_runner=runner, ai_config=config)
            with self.assertRaises(HTTPException) as caught:
                self._call(self._request(reference), session, repo_root)
            self.assertEqual(caught.exception.status_code, 409)
            self.assertEqual(caught.exception.detail["code"], TRUST_ACK_REQUIRED_CODE)
            self.assertNotIn(str(repo_root), str(caught.exception.detail))
            self.assertIs(session.ai_runner, runner)
            self.assertIs(session.ai_config, config)
            self.assertIsNone(session.ai_attempt_id)
            self.assertEqual(_NoStartThread.created, 0)

    def test_external_without_ack_rejects_false_client_classification(self) -> None:
        session = SessionState(ai_runner=object(), ai_config={"model": "working"})
        with self.assertRaises(HTTPException) as caught:
            self._call(
                self._request(r"C:\models\custom.pth", source_type="built_in"),
                session,
                ROOT,
            )
        self.assertEqual(caught.exception.detail["code"], TRUST_ACK_REQUIRED_CODE)
        self.assertEqual(_NoStartThread.created, 0)

    def test_acknowledgement_starts_unchanged_loader_path_and_records_source(self) -> None:
        session = SessionState()
        response = self._call(
            self._request(r"C:\models\trusted.pt", acknowledged=True), session, ROOT
        )
        self.assertTrue(response.success)
        self.assertEqual(_NoStartThread.created, 1)
        self.assertEqual(_NoStartThread.started, 1)
        self.assertEqual(session.ai_config["source_type"], "external_local")
        self.assertTrue(session.ai_config["trust_acknowledged"])

    def test_noncustom_sources_need_no_custom_acknowledgement(self) -> None:
        session = SessionState()
        request = AIConfigRequest(
            category="Object Detection",
            model="YOLO11",
            size=self.descriptor.default_size,
            weights="pretrained",
        )
        response = self._call(request, session, ROOT)
        self.assertTrue(response.success)
        self.assertEqual(session.ai_config["source_type"], "built_in")

    def test_repository_source_needs_no_custom_acknowledgement(self) -> None:
        category, descriptor = _repository_descriptor()
        session = SessionState()
        request = AIConfigRequest(
            category=category,
            model=descriptor.name,
            size=descriptor.default_size,
            weights="pretrained",
        )
        response = self._call(request, session, ROOT)
        self.assertTrue(response.success)
        self.assertEqual(session.ai_config["source_type"], "repository")

    def test_ack_for_checkpoint_a_does_not_authorize_checkpoint_b(self) -> None:
        session = SessionState()
        self._call(self._request(r"C:\models\a.pt", acknowledged=True), session, ROOT)
        prior_attempt = session.ai_attempt_id
        prior_config = session.ai_config
        with self.assertRaises(HTTPException):
            self._call(self._request(r"C:\models\b.pt"), session, ROOT)
        self.assertEqual(session.ai_attempt_id, prior_attempt)
        self.assertIs(session.ai_config, prior_config)
        self.assertEqual(_NoStartThread.created, 1)

    def test_upload_and_reference_errors_keep_their_existing_precedence(self) -> None:
        session = SessionState()
        for reference, expected in (
            ("managed:../bad.pt", 400),
            ("managed:" + "c" * 32 + ".pt", 404),
        ):
            with self.subTest(reference=reference):
                with self.assertRaises(HTTPException) as caught:
                    self._call(self._request(reference), session, ROOT)
                self.assertEqual(caught.exception.status_code, expected)
        self.assertIsNone(session.ai_attempt_id)


class CTkCheckpointTrustTests(unittest.TestCase):
    def _panel(self, path: str):
        panel = types.SimpleNamespace(
            _selected_category="Object Detection",
            model_var=_Var("YOLO11"),
            size_var=_Var(_descriptor().default_size),
            weights_var=_Var("custom"),
            custom_path_var=_Var(path),
            _selected_backend_filter="ultralytics",
            on_apply=Mock(),
            set_loading=Mock(),
            set_status=Mock(),
            winfo_toplevel=lambda: None,
        )
        return panel

    def test_declining_warning_prevents_callback_and_preserves_state(self) -> None:
        panel = self._panel(r"C:\models\untrusted.pt")
        with patch("gui.ctk.ai_model_window.messagebox.askyesno", return_value=False) as dialog:
            AIModelConfigPanel._apply(panel)
        dialog.assert_called_once()
        panel.on_apply.assert_not_called()
        panel.set_loading.assert_not_called()
        panel.set_status.assert_called_once()

    def test_accepting_warning_passes_scoped_source_and_acknowledgement(self) -> None:
        panel = self._panel(r"C:\models\trusted.pth")
        with patch("gui.ctk.ai_model_window.messagebox.askyesno", return_value=True):
            AIModelConfigPanel._apply(panel)
        panel.on_apply.assert_called_once()
        config = panel.on_apply.call_args.args[0]
        self.assertEqual(config["source_type"], "external_local")
        self.assertTrue(config["trust_acknowledged"])
        self.assertEqual(config["custom_weights_path"], r"C:\models\trusted.pth")

    def test_each_different_checkpoint_selection_requires_confirmation(self) -> None:
        first = self._panel(r"C:\models\first.pt")
        second = self._panel(r"C:\models\second.pt")
        with patch("gui.ctk.ai_model_window.messagebox.askyesno", return_value=True) as dialog:
            AIModelConfigPanel._apply(first)
            AIModelConfigPanel._apply(second)
        self.assertEqual(dialog.call_count, 2)

    def test_defensive_callback_rejects_unacknowledged_config_without_state_change(self) -> None:
        current = {"model": "working", "weights": "pretrained"}
        annotator = types.SimpleNamespace(root=object(), ai_config=current)
        proposed = {
            "category": "Object Detection",
            "model": "YOLO11",
            "weights": "custom",
            "custom_weights_path": r"C:\models\unacknowledged.pt",
        }
        with patch("gui.ctk.annotation_window.messagebox.showwarning") as warning:
            SegmentationAnnotator._on_ai_model_configured(annotator, proposed, None)
        warning.assert_called_once()
        self.assertEqual(annotator.ai_config, current)
        self.assertNotIn("source_type", proposed)


class WebCheckpointTrustContractTests(unittest.TestCase):
    def test_web_warning_checkbox_reset_and_structured_error_handling_are_wired(self) -> None:
        dialog = (ROOT / "gui/web/frontend/src/components/dialogs/AIModelDialog.tsx").read_text(encoding="utf-8")
        client = (ROOT / "gui/web/frontend/src/api/client.ts").read_text(encoding="utf-8")
        self.assertIn("PyTorch .pt and .pth checkpoint files may contain serialized Python objects", dialog)
        self.assertIn("I trust the source of this checkpoint", dialog)
        self.assertIn("setTrustAcknowledged(false)", dialog)
        self.assertIn("trust_acknowledged: weights === 'custom' ? trustAcknowledged : false", dialog)
        self.assertIn("isCheckpointTrustAckError(err) ? 'warning' : 'error'", dialog)
        self.assertIn("CHECKPOINT_TRUST_ACK_REQUIRED", client)

    def test_upload_success_only_selects_path_and_does_not_acknowledge(self) -> None:
        dialog = (ROOT / "gui/web/frontend/src/components/dialogs/AIModelDialog.tsx").read_text(encoding="utf-8")
        upload_block = dialog[dialog.index("await api.uploadCustomWeights"):dialog.index("Failed to upload weights")]
        self.assertIn("setCustomPath(res.path)", upload_block)
        self.assertNotIn("setTrustAcknowledged(true)", upload_block)

    def test_no_loader_deserialization_flags_changed_in_stage_one(self) -> None:
        for relative in ("models/torchvision.py", "models/yolo.py", "models/detr.py", "models/sam.py"):
            source = (ROOT / relative).read_text(encoding="utf-8")
            self.assertNotIn("CHECKPOINT_TRUST_ACK_REQUIRED", source)


if __name__ == "__main__":
    unittest.main()
