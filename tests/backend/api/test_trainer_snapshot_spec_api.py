from __future__ import annotations

import hashlib
from pathlib import Path
import shutil
import tempfile
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

from core.io.utils import resolve_dataset_export_dir
from core.trainer.output_inventory import build_inventory
from core.trainer.readiness import (
    APPROVED_FOR_TRAINING,
    CONFIRMED_EMPTY,
    AppOutputLifecycle,
    approval_manifest_path,
)
from core.trainer import snapshot_spec
from gui.web.backend.api import trainer


class TrainerSnapshotSpecApiTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.images = ["images/approved.png", "images/empty.png", "images/needs.png"]
        for index, rel_path in enumerate(self.images):
            path = self.root / rel_path
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (16, 16), (index + 10, 20, 40)).save(path)
        self.session = SimpleNamespace(
            dataset_path=self.root,
            images=list(self.images),
            labels=["crack"],
            app_state=object(),
            _lock=threading.RLock(),
        )
        self.service = AppOutputLifecycle(self.root, self.session.labels)
        self.write_yolo("images/approved.png")
        self.write_yolo("images/empty.png", "")
        self.write_yolo("images/needs.png")
        self.adopt_and_approve("images/approved.png", APPROVED_FOR_TRAINING)
        self.adopt_and_approve("images/empty.png", CONFIRMED_EMPTY)

    def tearDown(self) -> None:
        self.temp.cleanup()

    def write_yolo(self, rel_path: str, text: str = "0 0.5 0.5 0.25 0.25\n") -> Path:
        output_root = Path(
            resolve_dataset_export_dir(str(self.root), rel_path, "output", use_split_dirs=True)
        )
        path = output_root / "bbox" / "yolo" / f"{Path(rel_path).stem}.txt"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return path

    def adopt_and_approve(self, rel_path: str, state: str) -> None:
        identity = self.service.current_identity(rel_path).raw_identity_digest
        self.service.adopt(rel_path, expected_raw_identity=identity)
        self.service.approve(rel_path, expected_raw_identity=identity, state=state)

    def inventory(self):
        return build_inventory(self.session)

    def stable_id(self, rel_path: str, inventory=None) -> str:
        current = inventory or self.inventory()
        return next(
            row["stable_image_id"]
            for row in current.items
            if row["normalized_rel_path"] == rel_path
        )

    def post_spec(self, payload: dict[str, object], session=None):
        app = FastAPI()
        app.include_router(trainer.router)
        with patch.object(trainer, "get_session", return_value=session or self.session):
            with TestClient(app) as client:
                return client.post("/api/trainer/snapshot-specifications", json=payload)

    @staticmethod
    def request_payload(token: str, stable_ids: list[str]) -> dict[str, object]:
        return {"inventory_token": token, "stable_image_ids": stable_ids}

    def file_snapshot(self) -> dict[str, str]:
        return {
            path.relative_to(self.root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in self.root.rglob("*")
            if path.is_file()
        }

    def assert_api_error(self, response, status: int, code: str) -> None:
        self.assertEqual(response.status_code, status, response.text)
        self.assertEqual(response.json()["detail"]["code"], code)

    def test_no_dataset_returns_400(self) -> None:
        session = SimpleNamespace(
            dataset_path=None,
            images=[],
            labels=[],
            app_state=None,
            _lock=threading.RLock(),
        )
        response = self.post_spec(self.request_payload("0" * 64, ["1" * 64]), session)
        self.assert_api_error(response, 400, "no_dataset")

    def test_request_schema_and_selection_errors_return_422(self) -> None:
        inventory = self.inventory()
        token = inventory.inventory_token
        valid_id = self.stable_id("images/approved.png", inventory)
        malformed = self.post_spec(self.request_payload(token, ["A" * 64]))
        self.assertEqual(malformed.status_code, 422)

        empty = self.post_spec(self.request_payload(token, []))
        self.assertEqual(empty.status_code, 422)

        duplicate = self.post_spec(self.request_payload(token, [valid_id, valid_id]))
        self.assert_api_error(duplicate, 422, "duplicate_selection")

        unknown = self.post_spec(self.request_payload(token, ["f" * 64]))
        self.assert_api_error(unknown, 422, "unknown_stable_image_id")

        needs_approval_id = self.stable_id("images/needs.png", inventory)
        ineligible = self.post_spec(self.request_payload(token, [valid_id, needs_approval_id]))
        self.assert_api_error(ineligible, 422, "ineligible_selection")
        self.assertNotIn("spec_digest", ineligible.json())
        self.assertEqual(self.service.status("images/needs.png").state, "requires_adoption")

        forbidden = self.post_spec(
            {
                **self.request_payload(token, [valid_id]),
                "source_dataset": "source.yaml",
            }
        )
        self.assertEqual(forbidden.status_code, 422)

    def test_approved_confirmed_empty_and_multiple_members_are_returned(self) -> None:
        inventory = self.inventory()
        approved_id = self.stable_id("images/approved.png", inventory)
        empty_id = self.stable_id("images/empty.png", inventory)
        approved = self.post_spec(self.request_payload(inventory.inventory_token, [approved_id]))
        empty = self.post_spec(self.request_payload(inventory.inventory_token, [empty_id]))
        multiple = self.post_spec(
            self.request_payload(inventory.inventory_token, [empty_id, approved_id])
        )

        self.assertEqual(approved.status_code, 200, approved.text)
        self.assertEqual(empty.status_code, 200, empty.text)
        self.assertEqual(multiple.status_code, 200, multiple.text)
        self.assertEqual(approved.json()["summary"]["member_count"], 1)
        self.assertEqual(empty.json()["members"][0]["approval_state"], CONFIRMED_EMPTY)
        self.assertEqual(empty.json()["members"][0]["annotation_count"], 0)
        self.assertEqual(multiple.json()["summary"]["member_count"], 2)
        self.assertEqual(multiple.json()["summary"]["confirmed_empty_count"], 1)
        self.assertEqual(
            [member["normalized_rel_path"] for member in multiple.json()["members"]],
            ["images/approved.png", "images/empty.png"],
        )
        self.assertNotIn(str(self.root), multiple.text)
        self.assertEqual(multiple.json()["spec_id"], multiple.json()["spec_digest"])

    def test_one_inventory_build_per_create_request_and_inert_filesystem(self) -> None:
        inventory = self.inventory()
        stable_id = self.stable_id("images/approved.png", inventory)
        before = self.file_snapshot()
        with patch.object(
            snapshot_spec,
            "build_inventory_with",
            wraps=snapshot_spec.build_inventory_with,
        ) as build_once:
            response = self.post_spec(self.request_payload(inventory.inventory_token, [stable_id]))
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(build_once.call_count, 1)
        self.assertEqual(self.file_snapshot(), before)

        app = FastAPI()
        app.include_router(trainer.router)
        paths = {(route.path, tuple(sorted(route.methods or ()))) for route in app.routes}
        self.assertIn(("/api/trainer/snapshot-specifications", ("POST",)), paths)
        self.assertFalse(
            any("snapshot-specifications/{" in path for path, _methods in paths)
        )
        self.assertNotIn(
            ("/api/trainer/snapshot-specifications", ("GET",)), paths
        )

    def test_old_token_rejects_raw_change(self) -> None:
        inventory = self.inventory()
        stable_id = self.stable_id("images/approved.png", inventory)
        self.write_yolo("images/approved.png", "0 0.5 0.5 0.35 0.25\n")
        response = self.post_spec(self.request_payload(inventory.inventory_token, [stable_id]))
        self.assert_api_error(response, 409, "stale_inventory")
        self.assertNotIn("spec_digest", response.json())

    def test_old_token_rejects_approval_revocation(self) -> None:
        inventory = self.inventory()
        stable_id = self.stable_id("images/approved.png", inventory)
        identity = self.service.current_identity("images/approved.png").raw_identity_digest
        self.service.revoke("images/approved.png", expected_raw_identity=identity)
        response = self.post_spec(self.request_payload(inventory.inventory_token, [stable_id]))
        self.assert_api_error(response, 409, "stale_inventory")

    def test_old_token_rejects_class_map_change(self) -> None:
        inventory = self.inventory()
        stable_id = self.stable_id("images/approved.png", inventory)
        self.session.labels = ["pothole", "crack"]
        response = self.post_spec(self.request_payload(inventory.inventory_token, [stable_id]))
        self.assert_api_error(response, 409, "stale_inventory")

    def test_old_token_rejects_candidate_set_change(self) -> None:
        inventory = self.inventory()
        stable_id = self.stable_id("images/approved.png", inventory)
        rel_path = "images/new.png"
        image = self.root / rel_path
        Image.new("RGB", (16, 16), (70, 20, 40)).save(image)
        self.write_yolo(rel_path)
        with self.session._lock:
            self.session.images.append(rel_path)
        response = self.post_spec(self.request_payload(inventory.inventory_token, [stable_id]))
        self.assert_api_error(response, 409, "stale_inventory")

    def test_same_path_reload_rejects_old_token_but_preserves_semantic_digest(self) -> None:
        inventory = self.inventory()
        stable_id = self.stable_id("images/approved.png", inventory)
        old_token = inventory.inventory_token
        before = self.post_spec(self.request_payload(old_token, [stable_id]))
        self.assertEqual(before.status_code, 200, before.text)

        self.session.app_state = object()
        stale = self.post_spec(self.request_payload(old_token, [stable_id]))
        self.assert_api_error(stale, 409, "stale_inventory")

        current = self.inventory()
        after = self.post_spec(
            self.request_payload(current.inventory_token, [stable_id])
        )
        self.assertEqual(after.status_code, 200, after.text)
        self.assertEqual(before.json()["spec_digest"], after.json()["spec_digest"])

    def test_dataset_replacement_rejects_old_token(self) -> None:
        inventory = self.inventory()
        stable_id = self.stable_id("images/approved.png", inventory)
        replacement_temp = tempfile.TemporaryDirectory()
        self.addCleanup(replacement_temp.cleanup)
        replacement_root = Path(replacement_temp.name)
        shutil.copytree(self.root, replacement_root, dirs_exist_ok=True)
        replacement_session = SimpleNamespace(
            dataset_path=replacement_root,
            images=list(self.images),
            labels=["crack"],
            app_state=object(),
            _lock=threading.RLock(),
        )
        response = self.post_spec(
            self.request_payload(inventory.inventory_token, [stable_id]),
            replacement_session,
        )
        self.assert_api_error(response, 409, "stale_inventory")

    def _assert_mutation_is_conflict(self, kind: str) -> None:
        inventory = self.inventory()
        stable_id = self.stable_id("images/approved.png", inventory)
        original_validate = snapshot_spec.validate_snapshot_spec
        mutated = False

        def validate_then_mutate(spec) -> None:
            nonlocal mutated
            original_validate(spec)
            if mutated:
                return
            mutated = True
            if kind == "raw_annotation":
                self.write_yolo("images/approved.png", "0 0.5 0.5 0.35 0.25\n")
            elif kind == "approval_manifest":
                path = approval_manifest_path(self.root, "images/approved.png")
                path.write_bytes(path.read_bytes() + b" ")
            else:
                path = self.root / "output" / "METADATA.json"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text('{"annotations":[]}', encoding="utf-8")

        with patch.object(snapshot_spec, "validate_snapshot_spec", side_effect=validate_then_mutate):
            response = self.post_spec(
                self.request_payload(inventory.inventory_token, [stable_id])
            )
        self.assertTrue(mutated)
        self.assert_api_error(response, 409, "input_changed")
        self.assertNotIn("spec_digest", response.json())

    def test_raw_annotation_mutation_after_assembly_returns_no_spec(self) -> None:
        self._assert_mutation_is_conflict("raw_annotation")

    def test_approval_manifest_mutation_after_assembly_returns_no_spec(self) -> None:
        self._assert_mutation_is_conflict("approval_manifest")

    def test_shared_metadata_mutation_after_assembly_returns_no_spec(self) -> None:
        self._assert_mutation_is_conflict("shared_metadata")


if __name__ == "__main__":
    unittest.main()
