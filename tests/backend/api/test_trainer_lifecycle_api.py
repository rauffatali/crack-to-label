from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fastapi import HTTPException
from PIL import Image

from core.trainer.app_output_identity import compute_raw_app_output_identity
from gui.web.backend.api import trainer_lifecycle
from gui.web.backend.schemas import TrainerAdoptionRequest, TrainerApprovalRequest


class TrainerLifecycleApiTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        image = self.root / "images/sample.png"
        image.parent.mkdir(parents=True)
        Image.new("RGB", (16, 16), "white").save(image)
        output = self.root / "output/bbox/yolo/sample.txt"
        output.parent.mkdir(parents=True)
        output.write_text("0 0.5 0.5 0.25 0.25\n", encoding="utf-8")
        self.session = SimpleNamespace(
            dataset_path=self.root,
            images=["images/sample.png"],
            labels=["crack"],
            is_loaded=lambda: True,
        )

    def tearDown(self) -> None:
        self.temp.cleanup()

    def test_get_and_mutations_use_identity_bound_contract(self) -> None:
        with patch.object(trainer_lifecycle, "get_session", return_value=self.session):
            current = trainer_lifecycle.get_image_lifecycle(0)
            self.assertEqual(current.state, "requires_adoption")
            self.assertFalse(hasattr(current, "normalized_rel_path"))
            adopted = trainer_lifecycle.adopt_image_output(
                0,
                TrainerAdoptionRequest(expected_raw_identity=current.current_raw_identity),
            )
            self.assertEqual(adopted.state, "awaiting_approval")
            approved = trainer_lifecycle.approve_image_output(
                0,
                TrainerApprovalRequest(
                    expected_raw_identity=current.current_raw_identity,
                    state="approved_for_training",
                ),
            )
            self.assertTrue(approved.eligible)

    def test_stale_api_mutation_returns_http_409(self) -> None:
        identity = compute_raw_app_output_identity(
            self.root, "images/sample.png", ["crack"]
        ).raw_identity_digest
        target = self.root / "output/bbox/yolo/sample.txt"
        target.write_text("0 0.5 0.5 0.35 0.25\n", encoding="utf-8")
        with patch.object(trainer_lifecycle, "get_session", return_value=self.session):
            with self.assertRaises(HTTPException) as raised:
                trainer_lifecycle.adopt_image_output(
                    0,
                    TrainerAdoptionRequest(expected_raw_identity=identity),
                )
        self.assertEqual(raised.exception.status_code, 409)
        self.assertEqual(raised.exception.detail["code"], "identity_conflict")


if __name__ == "__main__":
    unittest.main()
