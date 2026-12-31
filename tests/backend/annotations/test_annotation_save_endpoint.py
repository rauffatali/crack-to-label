from __future__ import annotations

import tempfile
import threading
import unittest
from contextlib import contextmanager
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

_TRAINER_SPEC = find_spec("core.trainer")
_READINESS_SPEC = (
    find_spec("core.trainer.readiness")
    if _TRAINER_SPEC is not None and _TRAINER_SPEC.submodule_search_locations is not None
    else None
)
_TRAINER_READINESS_API_AVAILABLE = _READINESS_SPEC is not None

if _TRAINER_READINESS_API_AVAILABLE:
    from PIL import Image

    from gui.web.backend import api as _api_package  # noqa: F401
    from gui.web.backend.api import annotations
    from gui.web.backend.schemas import SaveAnnotationRequest
    from core.state.app import ImageAnnotation
    from core.trainer.readiness import content_record_path


class _Session:
    def __init__(self, root: Path, old: ImageAnnotation):
        self.dataset_path = root
        self.images = ["images/sample.png"]
        self.labels = ["crack"]
        self.source_labels = ["crack"]
        self.app_state = SimpleNamespace(annotations={str(root / "images/sample.png"): old})
        self.invalidations = 0

    def is_loaded(self):
        return True

    def get_mask_settings(self):
        return {"polygon_detail": 0.1}

    def get_ai_settings(self):
        return {"min_area": 0}

    def invalidate_class_counts(self):
        self.invalidations += 1


@unittest.skipUnless(
    _TRAINER_READINESS_API_AVAILABLE,
    "Trainer readiness API is not available in this build.",
)
class AnnotationSaveEndpointTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        image = self.root / "images/sample.png"
        image.parent.mkdir(parents=True)
        Image.new("RGB", (16, 16), "white").save(image)

    def tearDown(self):
        self.temp.cleanup()

    @staticmethod
    def body():
        return SaveAnnotationRequest(
            boxes=[[1, 1, 8, 8]],
            box_labels=["crack"],
            export_formats=["yolo_bbox"],
        )

    def test_success_updates_memory_only_after_disk_commit(self):
        old = ImageAnnotation(boxes=[[2, 2, 4, 4]], labels=["crack"])
        session = _Session(self.root, old)
        with patch.object(annotations, "get_session", return_value=session):
            response = annotations.put_annotations(0, self.body())
        self.assertTrue(response.success)
        self.assertEqual(session.invalidations, 1)
        saved = session.app_state.annotations[str(self.root / "images/sample.png")]
        self.assertEqual(saved.boxes, [[1.0, 1.0, 8.0, 8.0]])
        self.assertTrue((self.root / "output/bbox/yolo/sample.txt").exists())
        self.assertTrue(content_record_path(self.root, "images/sample.png").is_file())

    def test_export_failure_returns_machine_error_and_preserves_memory_and_outputs(self):
        old = ImageAnnotation(boxes=[[2, 2, 4, 4]], labels=["crack"])
        session = _Session(self.root, old)
        output = self.root / "output/bbox/yolo/sample.txt"
        output.parent.mkdir(parents=True)
        output.write_text("old", encoding="utf-8")

        def failed_export(**_kwargs):
            return [("YOLO", True, None), ("Metadata", False, RuntimeError("denied"))]

        with patch.object(annotations, "get_session", return_value=session), patch.object(
            annotations, "sync_dataset_exports", failed_export
        ):
            with self.assertRaises(Exception) as raised:
                annotations.put_annotations(0, self.body())
        error = raised.exception
        self.assertEqual(getattr(error, "status_code", None), 500)
        self.assertEqual(error.detail["code"], "ANNOTATION_PERSISTENCE_FAILED")
        self.assertEqual(session.invalidations, 0)
        self.assertEqual(session.app_state.annotations[str(self.root / "images/sample.png")].boxes, [[2, 2, 4, 4]])
        self.assertEqual(output.read_text(encoding="utf-8"), "old")

    def test_save_captures_label_snapshot_after_dataset_lock(self):
        old = ImageAnnotation(boxes=[[2, 2, 4, 4]], labels=["old"])
        session = _Session(self.root, old)
        session._lock = threading.RLock()
        entered = threading.Event()
        observed = []
        can_read_session = []
        original_lock = annotations.dataset_export_lock

        @contextmanager
        def gated_lock(path):
            entered.set()
            with original_lock(path):
                yield

        def fake_transaction(*, stage_export, **_kwargs):
            stage_export(self.root)

        def export(**kwargs):
            observed.append(list(kwargs["class_labels"]))
            def read_session():
                acquired = session._lock.acquire(timeout=0.25)
                can_read_session.append(acquired)
                if acquired:
                    session._lock.release()
            reader = threading.Thread(target=read_session)
            reader.start()
            reader.join()
            return [("YOLO", True, None)]

        with patch.object(annotations, "get_session", return_value=session), patch.object(
            annotations, "dataset_export_lock", gated_lock
        ), patch.object(annotations, "run_annotation_save_transaction", fake_transaction), patch.object(
            annotations, "sync_dataset_exports", export
        ):
            with original_lock(str(self.root)):
                worker = threading.Thread(
                    target=lambda: annotations.put_annotations(0, self.body().model_copy(update={"box_labels": ["new"]}))
                )
                worker.start()
                self.assertTrue(entered.wait(1))
                session.labels = ["new"]
            worker.join(1)

        self.assertEqual(observed, [["new"]])
        self.assertEqual(can_read_session, [True])


if __name__ == "__main__":
    unittest.main()
