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

    def test_review_reads_do_not_decode_full_payload_for_geometry(self):
        token = self.token()
        with patch.object(annotations, "load_image_payload", wraps=annotations.load_image_payload) as ann_load:
            result = self.client.get("/api/images/0/review-preview", params={"token": token})
        self.assertEqual(result.status_code, 200)
        self.assertEqual(result.json()["annotations"]["boxes"], [[20, 10, 60, 30]])
        ann_load.assert_not_called()
        self.assertEqual(self.session.app_state.annotations, {})

    def test_thumbnail_reuse_does_not_load_masks_and_revalidates_file(self):
        token = self.token()
        with patch.object(images, "load_image_payload", wraps=images.load_image_payload) as payload, patch.object(
            images, "_pil_to_jpeg_bytes", wraps=images._pil_to_jpeg_bytes
        ) as encode:
            url = "/api/images/0/review-thumbnail"
            first = self.client.get(url, params={"token": token, "size": 32})
            self.assertEqual(first.status_code, 200)
            payload.assert_not_called()
            self.session.invalidate_class_counts()
            new_token = self.token()
            second = self.client.get(url, params={"token": new_token, "size": 32})
            self.assertEqual(second.content, first.content)
            self.assertEqual(encode.call_count, 1)
            Image.new("RGB", (80, 40), "white").save(self.root / "images/a.png")
            third = self.client.get(url, params={"token": new_token, "size": 32})
            self.assertEqual(third.status_code, 200)
            self.assertNotEqual(third.content, first.content)
            self.assertEqual(encode.call_count, 2)
        self.assertEqual(self.session.app_state.annotations, {})

    def test_shared_annotation_documents_are_reused_and_refresh_invalidates_tokens(self):
        import json
        from core.io import data_loader

        polygon = [[2, 3], [12, 3], [7, 18]]
        flat = [coordinate for point in polygon for coordinate in point]
        coco = self.root / "output/instance/coco/_annotations.coco.json"
        coco.parent.mkdir(parents=True)
        coco.write_text(json.dumps({
            "images": [{"id": i + 1, "file_name": path} for i, path in enumerate(self.session.images)],
            "categories": [{"id": 1, "name": "crack"}],
            "annotations": [{"id": i + 1, "image_id": i + 1, "category_id": 1,
                             "segmentation": [flat], "bbox": [2, 3, 10, 15]}
                            for i in range(2)],
        }), encoding="utf-8")
        meta = self.root / "output/METADATA.json"
        meta.write_text(json.dumps({"annotations": [
            {"image_id": path, "annotation_format": "polygon", "canonical_label": "crack",
             "instance_id": 7, "geometry": {"polygon": polygon}}
            for path in self.session.images
        ]}), encoding="utf-8")
        tokens = [self.token(i) for i in range(2)]
        with patch.object(data_loader, "_build_coco_index", wraps=data_loader._build_coco_index) as parse, patch.object(
            annotations, "_build_review_metadata_records_index", wraps=annotations._build_review_metadata_records_index
        ) as metadata:
            for i, token in enumerate(tokens):
                result = self.client.get(f"/api/images/{i}/review-preview", params={"token": token})
                self.assertEqual(result.status_code, 200)
                self.assertEqual(result.json()["annotations"]["polygons"], [polygon])
            self.assertEqual(parse.call_count, 1)
            self.assertEqual(metadata.call_count, 1)
            new_index = self.client.get("/api/annotations/review-index", params={"refresh": True}).json()
            new_token = new_index["images"][0]["review_token"]
            self.assertNotEqual(new_token, tokens[0])
            url = "/api/images/0/review-preview"
            self.assertEqual(self.client.get(url, params={"token": tokens[0]}).status_code, 409)
            self.assertEqual(self.client.get(url, params={"token": new_token}).status_code, 200)
            self.assertEqual(parse.call_count, 2)
            self.assertEqual(metadata.call_count, 2)
        self.assertEqual(self.session.app_state.annotations, {})

    def test_mask_preview_preserves_editor_geometry(self):
        from PIL import ImageDraw
        path = self.root / "output/mask/binary_mask/a.png"
        path.parent.mkdir(parents=True)
        mask = Image.new("L", (80, 40))
        ImageDraw.Draw(mask).polygon([(10, 10), (35, 12), (50, 25), (12, 30)], fill=255)
        mask.save(path)
        preview = self.client.get("/api/images/0/review-preview", params={"token": self.token()})
        self.assertEqual(preview.status_code, 200)
        self.assertTrue(preview.json()["annotations"]["polygons"])
        self.assertEqual(self.session.app_state.annotations, {})
        editing = self.client.get("/api/images/0/annotations")
        self.assertEqual(preview.json()["annotations"], editing.json())

    def test_review_cache_eviction_and_oversized_values(self):
        from gui.web.backend.services.review_cache import ReviewFileCache

        path = self.root / "images/a.png"
        cache = ReviewFileCache(512, 2)
        self.assertEqual(cache.read(path, "a", lambda: b"a" * 100), b"a" * 100)
        cache.read(path, "b", lambda: b"b" * 100)
        cache.read(path, "a", lambda: self.fail("LRU hit rebuilt"))
        cache.read(path, "c", lambda: b"c" * 100)
        self.assertEqual(len(cache._values), 2)
        self.assertLessEqual(cache._bytes, 512)
        rebuilt = []
        cache.read(path, "b", lambda: rebuilt.append(True) or b"b" * 100)
        self.assertEqual(rebuilt, [True])
        cache.read(path, "large", lambda: b"x" * 1024)
        self.assertLessEqual(cache._bytes, 512)
        cache.read(path, "large", lambda: rebuilt.append(True) or b"x" * 1024)
        self.assertEqual(rebuilt, [True, True])

    def test_mask_settings_invalidate_review_geometry(self):
        from gui.web.backend.api import settings
        from gui.web.backend.schemas import MaskSettings

        token = self.token()
        with patch.object(settings, "get_session", return_value=self.session):
            settings.update_mask_settings(MaskSettings(polygon_detail=0.7))
        self.assertNotEqual(self.token(), token)
        self.assertEqual(self.client.get("/api/images/0/review-preview", params={"token": token}).status_code, 409)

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
