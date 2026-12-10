from __future__ import annotations

from pathlib import Path
import tempfile
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from PIL import Image

from core.io.utils import resolve_dataset_export_dir
from core.trainer.output_identity import RawOutputValidationError
from core.trainer.output_inventory import InventoryError
from core.trainer.readiness import (
    APPROVED_FOR_TRAINING,
    CONFIRMED_EMPTY,
    AppOutputLifecycle,
    approval_manifest_path,
)
from gui.web.backend.api import trainer
from gui.web.backend.schemas import TrainerSelectionRequest
import core.trainer.output_identity as output_identity
import core.trainer.readiness as readiness


class TrainerInventoryApiTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.images = [
            "images/z.png",
            "images/needs.png",
            "images/b.png",
            "images/empty.png",
            "images/stale.png",
        ]
        for index, rel_path in enumerate(self.images):
            path = self.root / rel_path
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (16, 16), (index, 20, 40)).save(path)
        self.session = SimpleNamespace(
            dataset_path=self.root,
            images=list(self.images),
            labels=["crack"],
            app_state=object(),
            _lock=threading.RLock(),
        )
        self.service = AppOutputLifecycle(self.root, self.session.labels)
        self.write_yolo("images/z.png")
        self.write_yolo("images/needs.png")
        self.write_yolo("images/b.png")
        self.write_yolo("images/empty.png", "")
        self.write_yolo("images/stale.png")
        self.adopt("images/b.png")
        self.service.approve(
            "images/b.png",
            expected_raw_identity=self.identity("images/b.png"),
            state=APPROVED_FOR_TRAINING,
        )
        self.adopt("images/empty.png")
        self.service.approve(
            "images/empty.png",
            expected_raw_identity=self.identity("images/empty.png"),
            state=CONFIRMED_EMPTY,
        )
        self.adopt("images/stale.png")
        self.write_yolo("images/stale.png", "0 0.5 0.5 0.35 0.25\n")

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

    def identity(self, rel_path: str) -> str:
        return self.service.current_identity(rel_path).raw_identity_digest

    def adopt(self, rel_path: str) -> None:
        self.service.adopt(rel_path, expected_raw_identity=self.identity(rel_path))

    def inventory(self, **kwargs):
        values = {"page": 1, "page_size": 50}
        values.update(kwargs)
        with patch.object(trainer, "get_session", return_value=self.session):
            return trainer.get_trainer_inventory(**values)

    def selection(self, **kwargs):
        body = TrainerSelectionRequest(**kwargs)
        with patch.object(trainer, "get_session", return_value=self.session):
            return trainer.select_trainer_images(body)

    def post_selection(self, payload):
        app = FastAPI()
        app.include_router(trainer.router)
        with patch.object(trainer, "get_session", return_value=self.session):
            with TestClient(app) as client:
                return client.post("/api/trainer/selection", json=payload)

    def test_inventory_pagination_filters_and_path_privacy(self) -> None:
        response = self.inventory(page=1, page_size=2)
        self.assertEqual(response.page, 1)
        self.assertEqual(response.page_size, 2)
        self.assertEqual(response.summary.candidate_images, len(self.images))
        self.assertEqual(response.matched_count, len(self.images))
        self.assertEqual(response.total_pages, 3)
        self.assertEqual(
            [item.normalized_rel_path for item in response.items],
            ["images/b.png", "images/empty.png"],
        )
        self.assertNotIn(str(self.root), response.model_dump_json())
        filtered = self.inventory(eligible=True, annotation_mode="empty", path_contains="EMPTY")
        self.assertEqual(filtered.matched_count, 1)
        self.assertEqual(filtered.items[0].normalized_rel_path, "images/empty.png")
        beyond = self.inventory(page=99)
        self.assertEqual(beyond.items, [])
        self.assertEqual(beyond.summary.candidate_images, len(self.images))

    def test_candidate_gallery_includes_all_states_and_same_inventory_token(self) -> None:
        baseline = self.inventory(page_size=1)
        app = FastAPI()
        app.include_router(trainer.router)
        with patch.object(trainer, "get_session", return_value=self.session), TestClient(app) as client:
            response = client.get("/api/trainer/training-candidates")
        self.assertEqual(response.status_code, 200, response.text)
        data = response.json()
        self.assertEqual(data["inventory_token"], baseline.inventory_token)
        self.assertEqual(data["matched_count"], 5)
        self.assertEqual(len(data["items"]), 5)
        self.assertEqual(data["summary"]["eligible"], 2)
        self.assertEqual(sum(row["eligible"] for row in data["items"]), 2)
        self.assertEqual([row["normalized_rel_path"] for row in data["items"]],
                         ["images/b.png", "images/empty.png", "images/needs.png", "images/stale.png", "images/z.png"])
        self.assertNotIn(str(self.root), response.text)

    def test_scoped_revoke_cannot_follow_a_changed_project(self) -> None:
        image_id = self.images.index("images/b.png")
        identity = self.identity("images/b.png")
        self.session.is_loaded = lambda: True
        app = FastAPI()
        app.include_router(trainer.router)
        with patch.object(trainer, "get_session", return_value=self.session), TestClient(app) as client:
            path = f"/api/trainer/images/{image_id}/approval"
            denied = client.request("DELETE", path, params={"project_scope": "0"*64},
                                    json={"expected_raw_identity": identity})
            self.assertEqual(denied.status_code, 404, denied.text)
            self.assertTrue(self.service.status("images/b.png").eligible)
            good = client.request("DELETE", path, params={"project_scope": trainer._dataset_scope(self.root)},
                                  json={"expected_raw_identity": identity})
            self.assertEqual(good.status_code, 200, good.text)
        self.assertFalse(self.service.status("images/b.png").eligible)

    def test_all_first_n_and_explicit_selection_modes(self) -> None:
        token = self.inventory().inventory_token
        all_rows = self.selection(inventory_token=token, mode="all_eligible")
        self.assertEqual(all_rows.selected_count, 2)
        self.assertEqual(all_rows.available_eligible_count, 2)
        self.assertEqual(
            [row.approval_state for row in all_rows.selected],
            [APPROVED_FOR_TRAINING, CONFIRMED_EMPTY],
        )
        partial = self.selection(inventory_token=token, mode="first_n_eligible", count=3)
        self.assertEqual(partial.selected_count, 2)
        self.assertEqual(partial.shortfall, 1)
        row_by_path = {row.normalized_rel_path: row for row in all_rows.selected}
        approved_id = row_by_path["images/b.png"].stable_image_id
        needs_id = next(
            item.stable_image_id
            for item in self.inventory().items
            if item.normalized_rel_path == "images/needs.png"
        )
        explicit = self.selection(
            inventory_token=token,
            mode="explicit_ids",
            stable_image_ids=[approved_id, approved_id, "f" * 64, needs_id],
        )
        self.assertEqual(explicit.selected_count, 1)
        self.assertEqual(explicit.rejected_count, 3)
        self.assertEqual(
            [row.reason_code for row in explicit.rejected],
            ["duplicate_id", "not_found", "adoption_required"],
        )

    def test_explicit_ids_accept_known_and_valid_unknown_ids(self) -> None:
        inventory = self.inventory()
        known_id = next(
            item.stable_image_id
            for item in inventory.items
            if item.normalized_rel_path == "images/b.png"
        )
        known = self.post_selection(
            {
                "inventory_token": inventory.inventory_token,
                "mode": "explicit_ids",
                "stable_image_ids": [known_id],
            }
        )
        self.assertEqual(known.status_code, 200)
        self.assertEqual(known.json()["selected_count"], 1)

        unknown = self.post_selection(
            {
                "inventory_token": inventory.inventory_token,
                "mode": "explicit_ids",
                "stable_image_ids": ["f" * 64],
            }
        )
        self.assertEqual(unknown.status_code, 200)
        self.assertEqual(unknown.json()["rejected"][0]["reason_code"], "not_found")

    def test_selection_schema_rejects_contradictory_modes_and_malformed_ids(self) -> None:
        token = "0" * 64
        contradictory = [
            {"mode": "all_eligible", "count": 1},
            {"mode": "all_eligible", "stable_image_ids": ["a" * 64]},
            {"mode": "first_n_eligible"},
            {"mode": "first_n_eligible", "count": 1, "stable_image_ids": ["a" * 64]},
            {"mode": "explicit_ids"},
            {"mode": "explicit_ids", "count": 1, "stable_image_ids": ["a" * 64]},
        ]
        for values in contradictory:
            with self.subTest(values=values):
                response = self.post_selection({"inventory_token": token, **values})
                self.assertEqual(response.status_code, 422)

        malformed_ids = [
            "A" * 64,
            "a" * 63,
            "a" * 65,
            "g" * 64,
            r"C:\\images\\a.png",
            "/images/a.png",
            "../" + "a" * 61,
        ]
        for stable_id in malformed_ids:
            with self.subTest(stable_id=stable_id):
                response = self.post_selection(
                    {
                        "inventory_token": token,
                        "mode": "explicit_ids",
                        "stable_image_ids": [stable_id],
                    }
                )
                self.assertEqual(response.status_code, 422)

    def test_new_same_path_app_state_invalidates_inventory_token(self) -> None:
        token = self.inventory().inventory_token
        self.session._dataset_load_attempt_id = 42
        still_active = self.selection(inventory_token=token, mode="all_eligible")
        self.assertEqual(still_active.selected_count, 2)

        self.session.app_state = object()
        with self.assertRaises(HTTPException) as raised:
            self.selection(inventory_token=token, mode="all_eligible")
        self.assertEqual(raised.exception.status_code, 409)
        self.assertEqual(raised.exception.detail["code"], "stale_inventory")

    def test_unsafe_approval_metadata_preserves_direct_422_and_inventory_invalid_row(self) -> None:
        rel_path = "images/b.png"
        manifest = approval_manifest_path(self.root, rel_path)
        original_identity_safe = output_identity._assert_safe_path
        original_readiness_safe = readiness._assert_safe_path

        def reject_manifest(original):
            def check(dataset_root, path):
                if Path(path) == manifest:
                    raise RawOutputValidationError("unsafe_path", "Unsafe approval metadata.")
                return original(dataset_root, path)

            return check

        with patch.object(
            output_identity,
            "_assert_safe_path",
            side_effect=reject_manifest(original_identity_safe),
        ), patch.object(
            readiness,
            "_assert_safe_path",
            side_effect=reject_manifest(original_readiness_safe),
        ):
            with patch.object(
                trainer,
                "_target",
                return_value=(self.session, rel_path),
            ):
                with self.assertRaises(HTTPException) as raised:
                    trainer.get_image_lifecycle(0)
            self.assertEqual(raised.exception.status_code, 422)
            self.assertEqual(raised.exception.detail["code"], "unsafe_path")

            inventory = self.inventory()
            row = next(
                item
                for item in inventory.items
                if item.normalized_rel_path == rel_path
            )
        self.assertEqual(row.state, "invalid")
        self.assertFalse(row.eligible)

    def test_input_changed_inventory_error_is_http_409(self) -> None:
        with self.assertRaises(HTTPException) as raised:
            trainer._raise_inventory_error(
                InventoryError("input_changed", "input changed")
            )
        self.assertEqual(raised.exception.status_code, 409)
        self.assertEqual(raised.exception.detail["code"], "input_changed")

    def test_stale_token_fails_after_raw_approval_candidate_and_binding_changes(self) -> None:
        token = self.inventory().inventory_token
        self.write_yolo("images/b.png", "0 0.5 0.5 0.35 0.25\n")
        with self.assertRaises(HTTPException) as raised:
            self.selection(inventory_token=token, mode="all_eligible")
        self.assertEqual(raised.exception.status_code, 409)
        self.assertEqual(raised.exception.detail["code"], "stale_inventory")

        self.write_yolo("images/b.png")
        token = self.inventory().inventory_token
        self.service.revoke(
            "images/b.png", expected_raw_identity=self.identity("images/b.png")
        )
        with self.assertRaises(HTTPException) as raised:
            self.selection(inventory_token=token, mode="all_eligible")
        self.assertEqual(raised.exception.detail["code"], "stale_inventory")

        token = self.inventory().inventory_token
        metadata = self.root / "output" / "METADATA.json"
        metadata.parent.mkdir(parents=True, exist_ok=True)
        metadata.write_text("{", encoding="utf-8")
        with self.assertRaises(HTTPException) as raised:
            self.selection(inventory_token=token, mode="all_eligible")
        self.assertEqual(raised.exception.detail["code"], "stale_inventory")

        metadata.unlink()
        token = self.inventory().inventory_token
        new_rel_path = "images/new.png"
        path = self.root / new_rel_path
        Image.new("RGB", (16, 16), "white").save(path)
        self.write_yolo(new_rel_path)
        with self.session._lock:
            self.session.images.append(new_rel_path)
        with self.assertRaises(HTTPException) as raised:
            self.selection(inventory_token=token, mode="all_eligible")
        self.assertEqual(raised.exception.detail["code"], "stale_inventory")

        token = self.inventory().inventory_token
        self.session.labels = ["crack", "pothole"]
        with self.assertRaises(HTTPException) as raised:
            self.selection(inventory_token=token, mode="all_eligible")
        self.assertEqual(raised.exception.detail["code"], "stale_inventory")

    def test_session_replacement_during_scan_returns_dataset_changed(self) -> None:
        original = AppOutputLifecycle.status
        changed = [False]

        def replace_after_status(service, rel_path, *, read_context=None):
            status = original(service, rel_path, read_context=read_context)
            if not changed[0]:
                with self.session._lock:
                    self.session.images = list(self.session.images) + ["images/new.png"]
                changed[0] = True
            return status

        with patch.object(trainer, "get_session", return_value=self.session):
            with patch.object(AppOutputLifecycle, "status", new=replace_after_status):
                with self.assertRaises(HTTPException) as raised:
                    trainer.get_trainer_inventory(page=1, page_size=50)
        self.assertEqual(raised.exception.status_code, 409)
        self.assertEqual(raised.exception.detail["code"], "dataset_changed")

    def test_no_active_dataset_returns_http_400(self) -> None:
        empty = SimpleNamespace(
            dataset_path=None,
            images=[],
            labels=[],
            app_state=None,
            _lock=threading.RLock(),
        )
        with patch.object(trainer, "get_session", return_value=empty):
            with self.assertRaises(HTTPException) as raised:
                trainer.get_trainer_inventory(page=1, page_size=50)
        self.assertEqual(raised.exception.status_code, 400)
        self.assertEqual(raised.exception.detail["code"], "no_dataset")


if __name__ == "__main__":
    unittest.main()
