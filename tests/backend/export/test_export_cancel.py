"""A full export can be cancelled while reading, without touching outputs."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fastapi import HTTPException
from PIL import Image

from gui.web.backend import api as _api_package  # noqa: F401
from gui.web.backend.api import annotations, export
from gui.web.backend.schemas import SaveAnnotationRequest
from gui.web.backend.session import SessionState
from tests.helpers.export_fixtures import LABELS, _polygon

FLAGS = {
    "export_yolo_bbox": True,
    "export_yolo_seg": True,
    "export_coco": True,
    "export_voc_bbox": False,
    "export_voc_seg": False,
    "export_mask_binary": False,
    "export_mask_multiclass": False,
    "export_mask_instance": False,
    "export_mask_instance_rgb": False,
    "export_metadata_json": True,
}


class ExportCancelTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        (self.root / "images").mkdir()
        self.session = SessionState()
        self.session.dataset_path = self.root
        self.session.images = [f"images/{i}.jpg" for i in range(3)]
        self.session.labels = list(LABELS)
        self.session.source_labels = list(LABELS)
        self.session.app_state = SimpleNamespace(annotations={})
        for index, rel in enumerate(self.session.images):
            Image.new("RGB", (400, 300), "gray").save(self.root / rel)
            body = SaveAnnotationRequest(
                polygons=[_polygon(150, 150, 40)],
                polygon_labels=["crack"],
                export_formats=["yolo_seg", "coco"],
            )
            with patch.object(annotations, "get_session", return_value=self.session):
                annotations.put_annotations(index, body)
        self.session.app_state.annotations.clear()

    def tearDown(self):
        self.temp.cleanup()

    def _snapshot(self):
        return {
            p.relative_to(self.root).as_posix(): (p.stat().st_mtime_ns, p.stat().st_size)
            for p in (self.root / "output").rglob("*")
            if p.is_file()
        }

    def _run(self, **job):
        self.session.create_export_job("job", progress=0.0, message="", done=False, error=None, **job)
        export._run_export(
            "job", self.session, FLAGS, False, 0, 0.0001, None, "1", "1", "1", "1",
        )
        return self.session.get_export_job("job")

    def test_cancel_before_writing_leaves_outputs_untouched(self):
        before = self._snapshot()
        job = self._run(cancellable=True, cancel_requested=True)
        self.assertTrue(job["done"])
        self.assertEqual(job["error"], "cancelled")
        self.assertEqual(self._snapshot(), before)

    def test_export_without_cancel_completes(self):
        job = self._run(cancellable=True, cancel_requested=False)
        self.assertTrue(job["done"])
        self.assertIsNone(job["error"])
        self.assertFalse(job["cancellable"], "writing phase is not cancellable")

    def test_trainer_export_rejects_changed_project_before_writes(self):
        from gui.web.backend.schemas import ExportRequest

        before = self._snapshot()
        with patch.object(export, "get_session", return_value=self.session):
            with self.assertRaises(HTTPException) as changed:
                export.start_export(ExportRequest(formats=["yolo_bbox"], project_scope="0" * 64))
            self.assertEqual(changed.exception.status_code, 409)
        self.session.create_export_job("job", progress=0.0, message="", done=False, error=None)
        export._run_export("job", self.session, FLAGS, False, 0, .0001, None,
                           "1", "1", "1", "1", "0" * 64)
        self.assertEqual(self.session.get_export_job("job")["error"], "project_changed")
        self.assertEqual(self._snapshot(), before)

    def test_trainer_import_of_existing_source_labels(self):
        from gui.web.backend.api.trainer import _dataset_scope
        from core.trainer.readiness import AppOutputLifecycle, APPROVED_FOR_TRAINING

        root = self.root / "source-only"
        (root / "images").mkdir(parents=True)
        (root / "labels").mkdir()
        relative = "images/one.jpg"
        Image.new("RGB", (400, 300), "gray").save(root / relative)
        label = root / "labels" / "one.txt"
        original = b"0 0.5 0.5 0.25 0.25\n"
        label.write_bytes(original)
        self.session.dataset_path = root
        self.session.images = [relative]
        self.session.labels = ["crack"]
        self.session.source_labels = ["crack"]
        self.session.app_state = SimpleNamespace(annotations={})
        self.session.create_export_job("job", progress=0.0, message="", done=False, error=None)
        export._run_export("job", self.session, FLAGS, False, 0, .0001, None,
                           "1", "1", "1", "1", _dataset_scope(root))
        self.assertIsNone(self.session.get_export_job("job")["error"])
        self.assertEqual(label.read_bytes(), original)
        lifecycle = AppOutputLifecycle(root, ["crack"])
        raw = lifecycle.current_identity(relative).raw_identity_digest
        lifecycle.adopt(relative, expected_raw_identity=raw)
        lifecycle.approve(relative, expected_raw_identity=raw, state=APPROVED_FOR_TRAINING)
        from core.trainer.output_inventory import build_inventory
        inventory = build_inventory(self.session)
        self.assertTrue(inventory.items[0]["eligible"])

    def test_trainer_export_accepts_matching_project(self):
        from gui.web.backend.api.trainer import _dataset_scope

        self.session.create_export_job("job", progress=0.0, message="", done=False, error=None)
        export._run_export("job", self.session, FLAGS, False, 0, .0001, None,
                           "1", "1", "1", "1", _dataset_scope(self.root))
        self.assertIsNone(self.session.get_export_job("job")["error"])
        self.assertTrue(self.session.get_export_job("job")["done"])

    def test_cancel_endpoint_rules(self):
        with patch.object(export, "get_session", return_value=self.session):
            with self.assertRaises(HTTPException) as unknown:
                export.cancel_export("missing")
            self.assertEqual(unknown.exception.status_code, 404)

            self.session.create_export_job("writing", done=False, cancellable=False)
            with self.assertRaises(HTTPException) as writing:
                export.cancel_export("writing")
            self.assertEqual(writing.exception.status_code, 409)

            self.session.create_export_job("finished", done=True, cancellable=True)
            with self.assertRaises(HTTPException) as finished:
                export.cancel_export("finished")
            self.assertEqual(finished.exception.status_code, 409)

            self.session.create_export_job("reading", done=False, cancellable=True)
            self.assertTrue(export.cancel_export("reading").success)
            self.assertTrue(self.session.get_export_job("reading")["cancel_requested"])
            self.assertFalse(export.export_status("reading").cancellable)


if __name__ == "__main__":
    unittest.main()
