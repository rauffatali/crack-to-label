"""Unit tests for the shared Hugging Face authentication service."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from core.models.config import AIModelDescriptor
from core.services.huggingface_auth import (
    HFErrorCode,
    HFAuthError,
    classify_hf_exception,
    persist_hf_token,
    resolve_token,
    validate_token_for_descriptor,
)
from gui.web.backend.session import SessionState


class HFAuthWorkflowTests(unittest.TestCase):
    def test_token_precedence(self) -> None:
        session = SessionState()
        names = ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_HUB_TOKEN")
        old = {key: os.environ.get(key) for key in names}
        try:
            os.environ["HF_TOKEN"] = "hf_env_test"
            os.environ["HUGGING_FACE_HUB_TOKEN"] = "hf_compat_test"
            os.environ["HUGGINGFACE_HUB_TOKEN"] = "hf_legacy_test"
            self.assertEqual(resolve_token(session, include_cache=False).source, "HF_TOKEN")
            session.set_hf_session("hf_session_test", source="session", account="tester")
            self.assertEqual(resolve_token(session, include_cache=False).source, "session")
        finally:
            for key, value in old.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value

    def test_env_persistence_preserves_comments_and_replaces_active_entry(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            env_path = Path(folder) / ".env"
            env_path.write_text(
                "# local settings\nOTHER_SETTING=value\nHF_TOKEN=old_test_token\n# HF_TOKEN=commented_out\n",
                encoding="utf-8",
            )
            persist_hf_token("hf_new_test_token", env_path)
            content = env_path.read_text(encoding="utf-8")
            self.assertEqual(sum(line.startswith("HF_TOKEN=") for line in content.splitlines()), 1)
            self.assertIn("OTHER_SETTING=value", content)
            self.assertIn("# HF_TOKEN=commented_out", content)

    def test_invalid_token_is_not_persisted(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            env_path = Path(folder) / ".env"
            with self.assertRaises(HFAuthError) as error:
                persist_hf_token("", env_path)
            self.assertEqual(error.exception.code, HFErrorCode.MISSING_TOKEN)
            self.assertFalse(env_path.exists())

    def test_validation_checks_identity_and_repository(self) -> None:
        class FakeInfo:
            siblings = [type("Sibling", (), {"rfilename": "weights.bin"})()]

        class FakeApi:
            def __init__(self, **_kwargs):
                pass

            def whoami(self, **_kwargs):
                return {"name": "approved-user"}

            def model_info(self, repo_id, **_kwargs):
                self.repo_id = repo_id
                return FakeInfo()

        descriptor = AIModelDescriptor(
            name="Gated test",
            provider="Test",
            description="test",
            gated=True,
            repository_id="org/approved-model",
            repository_filename="weights.bin",
        )
        with patch("huggingface_hub.HfApi", FakeApi):
            result = validate_token_for_descriptor("hf_valid_test", descriptor)
        self.assertEqual(result.account, "approved-user")
        self.assertTrue(result.repository_access)

    def test_valid_identity_with_forbidden_repository_is_not_invalid_token(self) -> None:
        class FakeResponse:
            status_code = 403

        class FakeApi:
            def __init__(self, **_kwargs):
                pass

            def whoami(self, **_kwargs):
                return {"name": "approved-user"}

            def model_info(self, *_args, **_kwargs):
                error = RuntimeError("gated repository access required")
                error.response = FakeResponse()
                raise error

        descriptor = AIModelDescriptor(
            name="Gated test",
            provider="Test",
            description="test",
            gated=True,
            repository_id="org/restricted-model",
        )
        with patch("huggingface_hub.HfApi", FakeApi):
            with self.assertRaises(HFAuthError) as error:
                validate_token_for_descriptor("hf_valid_test", descriptor)
        self.assertEqual(error.exception.code, HFErrorCode.REPOSITORY_ACCESS_REQUIRED)

    def test_classifier_returns_safe_message(self) -> None:
        error = classify_hf_exception(PermissionError("Authorization: token_like_test"))
        self.assertIn(error.code, {HFErrorCode.NETWORK_UNAVAILABLE, HFErrorCode.MODEL_LOAD_FAILED})
        self.assertNotIn("token_like_test", error.safe_message)


if __name__ == "__main__":
    unittest.main()
