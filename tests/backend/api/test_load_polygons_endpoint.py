from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from fastapi import HTTPException
from PIL import Image

from core.io.image import apply_exif_orientation
from core.services.mask import polygons_from_mask
from core.state.app import AppState, ImageAnnotation
from gui.web.backend.api import annotations, images
from gui.web.backend.session import SessionState


def _write_image(root: Path, *, size=(32, 20), orientation=1) -> Path:
    path = root / "images" / "sample.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.new("RGB", size, "white")
    exif = Image.Exif()
    exif[274] = orientation
    image.save(path, exif=exif)
    return path


def _write_mask(root: Path, array: np.ndarray) -> Path:
    path = root / "masks" / "sample.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(array.astype(np.uint8), mode="L").save(path)
    return path


def _session(root: Path, *, rel_path="images/sample.png") -> SessionState:
    state = AppState(dataset_path=root, images=[rel_path], class_labels=["crack"])
    return SessionState(
        dataset_path=root,
        images=[rel_path],
        labels=["crack"],
        source_labels=["crack"],
        app_state=state,
    )


class LoadPolygonsEndpointTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        _write_image(self.root)

    def tearDown(self):
        self.temp.cleanup()

    def _call(self, session: SessionState | None = None):
        active = session or _session(self.root)
        with patch.object(annotations, "get_session", return_value=active):
            return annotations.load_polygons_from_file(0)

    def test_existing_mask_loads_without_name_error_and_mutates_by_contract(self):
        mask = np.zeros((20, 32), dtype=np.uint8)
        mask[3:14, 5:21] = 255
        _write_mask(self.root, mask)
        session = _session(self.root)

        response = self._call(session)

        self.assertEqual(len(response.polygons), 1)
        key = str(self.root / "images/sample.png")
        self.assertEqual(len(session.app_state.annotations[key].polygons), 1)

    def test_dataset_root_is_active_session_source(self):
        mask = np.zeros((20, 32), dtype=np.uint8)
        mask[2:12, 4:18] = 255
        mask_path = _write_mask(self.root, mask)
        observed = {}
        real_loader = annotations.load_and_binarize_mask

        def capture(path, *args, **kwargs):
            observed.update(path=path, kwargs=kwargs)
            return real_loader(path, *args, **kwargs)

        with patch.object(annotations, "load_and_binarize_mask", side_effect=capture):
            self._call()

        self.assertEqual(Path(observed["path"]), mask_path)
        self.assertEqual(observed["kwargs"]["dataset_root"], str(self.root))
        self.assertEqual(observed["kwargs"]["image_path"], str(self.root / "images/sample.png"))

    def test_load_polygons_and_preview_resolve_same_mask_and_orientation(self):
        mask_array = np.zeros((20, 32), dtype=np.uint8)
        mask_array[2:16, 6:24] = 255
        mask_path = _write_mask(self.root, mask_array)
        source_image = Image.new("RGB", (32, 20), "white")
        payload = {
            "image": source_image,
            "mask": None,
            "orientation": 3,
            "raw_size": (32, 20),
        }
        calls = []

        def capture(path, *args, **kwargs):
            calls.append((Path(path), kwargs))
            return Image.fromarray(mask_array, mode="L")

        session = _session(self.root)
        with patch.object(annotations, "get_session", return_value=session), patch.object(
            images, "get_session", return_value=session
        ), patch.object(annotations, "load_image_payload", return_value=payload), patch.object(
            images, "_load_payload", return_value=payload
        ), patch.object(annotations, "load_and_binarize_mask", side_effect=capture), patch.object(
            images, "load_and_binarize_mask", side_effect=capture
        ):
            annotations.load_polygons_from_file(0)
            preview = images.image_mask(0, labels=False, size=None)

        self.assertEqual(preview.status_code, 200)
        self.assertEqual([call[0] for call in calls], [mask_path, mask_path])
        for key in ("orientation", "target_size", "raw_size", "image_path", "dataset_root"):
            self.assertEqual(calls[0][1][key], calls[1][1][key])
        self.assertIs(calls[0][1]["corrected_image"], source_image)
        self.assertIs(calls[1][1]["corrected_image"], source_image)

    def test_multiple_disconnected_components_produce_multiple_polygons(self):
        mask = np.zeros((20, 32), dtype=np.uint8)
        mask[2:8, 2:9] = 255
        mask[11:18, 20:30] = 255
        _write_mask(self.root, mask)
        self.assertEqual(len(self._call().polygons), 2)

    def test_empty_mask_retains_current_no_polygons_404_behavior(self):
        _write_mask(self.root, np.zeros((20, 32), dtype=np.uint8))
        with self.assertRaises(HTTPException) as raised:
            self._call()
        self.assertEqual(raised.exception.status_code, 404)

    def test_missing_mask_returns_404(self):
        with self.assertRaises(HTTPException) as raised:
            self._call()
        self.assertEqual(raised.exception.status_code, 404)

    def test_missing_image_returns_404(self):
        session = _session(self.root, rel_path="images/missing.png")
        with self.assertRaises(HTTPException) as raised:
            self._call(session)
        self.assertEqual(raised.exception.status_code, 404)

    def test_malformed_mask_returns_safe_422(self):
        mask_path = self.root / "masks/sample.png"
        mask_path.parent.mkdir(parents=True)
        mask_path.write_bytes(b"not a png")
        with self.assertRaises(HTTPException) as raised:
            self._call()
        self.assertEqual(raised.exception.status_code, 422)
        self.assertNotIn(str(self.root), str(raised.exception.detail))
        self.assertNotIn("Traceback", str(raised.exception.detail))

    def test_unexpected_conversion_error_is_safe_500_and_does_not_mutate(self):
        mask = np.zeros((20, 32), dtype=np.uint8)
        mask[2:12, 4:18] = 255
        _write_mask(self.root, mask)
        session = _session(self.root)
        key = str(self.root / "images/sample.png")
        old = ImageAnnotation(polygons=[[(1, 1), (3, 1), (3, 3)]], polygon_labels=["old"])
        session.app_state.annotations[key] = old

        with patch("core.services.mask.polygons_from_mask", side_effect=RuntimeError("secret path")):
            with self.assertRaises(HTTPException) as raised:
                self._call(session)

        self.assertEqual(raised.exception.status_code, 500)
        self.assertEqual(raised.exception.detail, "Failed to convert mask to polygons.")
        self.assertIs(session.app_state.annotations[key], old)

    def test_dataset_switch_does_not_reuse_previous_root(self):
        first = self.root / "first"
        second = self.root / "second"
        _write_image(first)
        _write_image(second)
        first_mask = np.zeros((20, 32), dtype=np.uint8)
        first_mask[2:12, 3:14] = 255
        _write_mask(first, first_mask)
        second_mask = np.zeros((20, 32), dtype=np.uint8)
        second_mask[2:8, 2:9] = 255
        second_mask[11:18, 20:30] = 255
        _write_mask(second, second_mask)
        session = _session(first)

        self.assertEqual(len(self._call(session).polygons), 1)
        session.dataset_path = second
        session.images = ["images/sample.png"]
        session.app_state = AppState(dataset_path=second, images=session.images)
        self.assertEqual(len(self._call(session).polygons), 2)

    def test_non_square_exif_oriented_pair_is_display_corrected(self):
        root = self.root / "oriented"
        raw_size = (40, 18)
        raw_image = Image.new("RGB", raw_size, "white")
        image_path = root / "images/sample.png"
        image_path.parent.mkdir(parents=True)
        exif = Image.Exif()
        exif[274] = 6
        raw_image.save(image_path, exif=exif)
        raw_mask = np.zeros((18, 40), dtype=np.uint8)
        raw_mask[3:13, 5:24] = 255
        _write_mask(root, raw_mask)

        response = self._call(_session(root))

        self.assertEqual(len(response.polygons), 1)
        points = response.polygons[0]
        self.assertTrue(all(0 <= point[0] < 18 and 0 <= point[1] < 40 for point in points))

    def test_external_contour_hole_behavior_is_unchanged(self):
        mask = np.zeros((20, 32), dtype=np.uint8)
        mask[1:19, 1:31] = 255
        mask[6:14, 8:24] = 0
        _write_mask(self.root, mask)
        self.assertEqual(len(self._call().polygons), 1)
        self.assertEqual(len(polygons_from_mask(mask)), 1)

    def test_small_boundary_component_remains_valid(self):
        mask = np.zeros((20, 32), dtype=np.uint8)
        mask[0:3, 0:3] = 255
        _write_mask(self.root, mask)
        session = _session(self.root)
        session.settings["mask"]["polygon_min_area"] = 0
        response = self._call(session)
        self.assertEqual(len(response.polygons), 1)
        self.assertIn([0.0, 0.0], response.polygons[0])

    def test_class_mask_values_are_converted_as_separate_components(self):
        mask = np.zeros((20, 32), dtype=np.uint8)
        mask[2:10, 2:12] = 1
        mask[10:18, 18:30] = 2
        _write_mask(self.root, mask)
        self.assertEqual(len(self._call().polygons), 2)

    def test_preview_request_does_not_modify_existing_annotations(self):
        mask = np.zeros((20, 32), dtype=np.uint8)
        mask[2:12, 4:18] = 255
        _write_mask(self.root, mask)
        session = _session(self.root)
        key = str(self.root / "images/sample.png")
        old = ImageAnnotation(polygons=[[(1, 1), (3, 1), (3, 3)]])
        session.app_state.annotations[key] = old
        payload = {
            "image": Image.new("RGB", (32, 20), "white"),
            "mask": Image.fromarray(mask, mode="L"),
            "orientation": 1,
            "raw_size": (32, 20),
        }
        with patch.object(images, "get_session", return_value=session), patch.object(
            images, "_load_payload", return_value=payload
        ):
            response = images.image_mask(0, labels=False, size=None)
        self.assertEqual(response.status_code, 200)
        self.assertIs(session.app_state.annotations[key], old)


if __name__ == "__main__":
    unittest.main()
