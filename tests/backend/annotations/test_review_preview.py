import io
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

from core.state.app import ImageAnnotation
from gui.web.backend.api import annotations, images
from gui.web.backend.local_security import install_local_security
from gui.web.backend.session import SessionState


class ReviewPreviewTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = self.root = Path(tmp.name)
        (root / "images").mkdir()
        (root / "output/bbox/yolo").mkdir(parents=True)
        (root / "output/bbox/yolo/a.txt").write_text("0 0.5 0.5 0.5 0.5\n")
        Image.new("RGB", (80, 40)).save(root / "images/a.png")
        exif = Image.Exif()
        exif[274] = 6
        Image.new("RGB", (80, 40)).save(root / "images/b.jpg", exif=exif)
        self.session = SessionState(
            dataset_path=root, images=["images/a.png", "images/b.jpg"],
            labels=["crack"], source_labels=["crack"], app_state=SimpleNamespace(annotations={}),
        )
        app = FastAPI()
        install_local_security(app)
        for module in (images, annotations):
            self.enterContext(patch.object(module, "get_session", return_value=self.session))
            app.include_router(module.router)
        self.client = self.enterContext(TestClient(app, base_url="http://127.0.0.1"))

    def token(self, index=0):
        response = self.client.get("/api/annotations/review-index")
        self.assertEqual(response.status_code, 200)
        self.assertIn("review_generation", response.json())
        return response.json()["images"][index]["review_token"]

    def test_read_only_geometry_matches_editing_and_keeps_empty_save(self):
        def files():
            return {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in self.root.rglob("*") if p.is_file()}

        before = files()
        path = "/api/images/0/review-preview"
        response = self.client.get(path, params={"token": self.token()})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["annotations"]["boxes"], [[20, 10, 60, 30]])
        self.assertEqual(self.session.app_state.annotations, {})
        self.assertEqual(files(), before)
        editing = self.client.get("/api/images/0/annotations").json()
        self.assertEqual(response.json()["annotations"], editing)
        self.assertEqual(len(self.session.app_state.annotations), 1)
        empty = ImageAnnotation()
        self.session.app_state.annotations[str(self.root / "images/a.png")] = empty
        self.session.invalidate_class_counts()
        self.assertEqual(self.client.get(path, params={"token": self.token()}).json()["annotations"]["boxes"], [])
        self.assertIs(self.session.app_state.annotations[str(self.root / "images/a.png")], empty)

    def test_orientation_and_admission(self):
        token = self.token(1)
        for endpoint in ("review-preview", "review-thumbnail"):
            url = "/api/images/1/" + endpoint
            self.assertEqual(self.client.get(url).status_code, 422)
            self.assertEqual(self.client.get(url, params={"token": self.token()}).status_code, 409)
            self.assertEqual(self.client.get(url, params={"token": token}, headers={"Origin": "https://example.com"}).status_code, 403)
            response = self.client.get(url, params={"token": token, "size": 32})
            self.assertEqual(response.status_code, 200)
            if endpoint == "review-thumbnail":
                self.assertEqual(Image.open(io.BytesIO(response.content)).size, (16, 32))
            else:
                detail = response.json()["detail"]
                self.assertEqual((detail["width"], detail["height"]), (40, 80))
        self.assertEqual(self.session.app_state.annotations, {})
        self.session.invalidate_class_counts()
        self.assertEqual(self.client.get(url, params={"token": token}).status_code, 409)

    def test_mutation_during_read_cannot_publish_old_index_or_geometry(self):
        with patch.object(annotations, "_load_metadata_review_index", side_effect=lambda *_: self.session.invalidate_class_counts() or {}):
            self.assertEqual(self.client.get("/api/annotations/review-index").status_code, 409)
        self.assertIsNone(self.session.get_review_index_cache())
        token = self.token()
        original = annotations._load_from_disk

        def change(**kwargs):
            self.session.invalidate_class_counts()
            return original(**kwargs)

        with patch.object(annotations, "_load_from_disk", change):
            self.assertEqual(self.client.get("/api/images/0/review-preview", params={"token": token}).status_code, 409)
        self.assertEqual(self.session.app_state.annotations, {})

    def test_stale_save_and_reused_id_cannot_reach_another_dataset(self):
        token = self.token()
        self.session.review_generation = "replacement"
        url = "/api/images/0/"
        for endpoint in ("review-preview", "review-thumbnail"):
            self.assertEqual(self.client.get(url + endpoint, params={"token": token}).status_code, 409)
        with patch.object(annotations, "run_annotation_save_transaction") as commit:
            result = self.client.put(url + "annotations", params={"review_token": token}, json={
                "boxes": [[1, 1, 4, 4]], "box_labels": ["crack"], "export_formats": ["coco"],
            })
            self.assertEqual(result.status_code, 409)
            commit.assert_not_called()
        self.assertEqual(self.session.app_state.annotations, {})

    def test_clear_overrides_disk_membership_as_well_as_geometry(self):
        self.client.get("/api/images/0/annotations")
        self.assertEqual(self.client.delete("/api/images/0/annotations").status_code, 200)
        item = self.client.get("/api/annotations/review-index").json()["images"][0]
        self.assertEqual(item["labels"], [])
