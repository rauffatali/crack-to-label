from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from core.io.data_loader import load_image_and_mask_pil
from core.io.data_loader import load_image_payload
from core.io.image import apply_exif_orientation
from core.services.mask import load_and_binarize_mask
from core.services.mask import collapse_mask_channels
from core.services.mask import mask_to_boxes, polygons_from_mask
from core.io.export import export_mask_from_polygons
from core.services.mask_orientation import (
    MaskOrientationResolution,
    aggregate_orientation_decisions,
    resolve_mask_orientation,
    score_orientation_candidates,
)


class MaskDependencyBoundaryTests(unittest.TestCase):
    def _check_in_fresh_process(self, check):
        # Import-time boundaries must be observed before unrelated tests
        # initialize GUI and scientific dependencies in the parent process.
        result = subprocess.run(
            [sys.executable, "-B", "-c",
             "from tests.core.io.test_mask_orientation import MaskDependencyBoundaryTests\n"
             f"MaskDependencyBoundaryTests().{check}()"],
            cwd=Path(__file__).resolve().parents[3],
            capture_output=True, text=True, timeout=60,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_headless_mask_helpers_do_not_initialize_image_tk(self):
        self._check_in_fresh_process("_check_image_tk")

    def _check_image_tk(self):
        self.assertFalse("PIL.ImageTk" in sys.modules)
        mask = np.zeros((8, 10), dtype=np.uint8)
        self.assertEqual(mask_to_boxes(mask, split_connected_components=False), [])
        self.assertFalse("PIL.ImageTk" in sys.modules)

    def test_mask_helpers_and_empty_boxes_do_not_initialize_scipy(self):
        self._check_in_fresh_process("_check_scipy")

    def _check_scipy(self):
        self.assertFalse(any(name == "scipy" or name.startswith("scipy.") for name in sys.modules))
        mask = np.zeros((8, 10), dtype=np.uint8)
        mask[1:3, 2:4] = 1
        mask[5:7, 7:9] = 1
        rgb_mask = np.repeat(mask[..., None], 3, axis=2)
        self.assertTrue(np.array_equal(collapse_mask_channels(rgb_mask), mask))
        self.assertEqual(mask_to_boxes(np.zeros_like(mask), split_connected_components=False), [])
        self.assertFalse(any(name == "scipy" or name.startswith("scipy.") for name in sys.modules))


def _raw_pair(size=(120, 80), orientation=3):
    mask = Image.new("L", size, 0)
    arr = np.asarray(mask).copy()
    arr[8:24, 13:47] = 255
    arr[45:70, 80:105] = 255
    mask = Image.fromarray(arr)
    gray = np.full((size[1], size[0]), 230, dtype=np.uint8)
    gray[arr > 0] = 15
    image = Image.fromarray(gray, mode="L").convert("RGB")
    return image, mask, apply_exif_orientation(image, orientation), apply_exif_orientation(mask, orientation)


def _textured_pair(size=(160, 110), orientation=3, *, bright=False, low_contrast=False, noisy=False):
    width, height = size
    yy, xx = np.mgrid[:height, :width]
    gray = (150 + 18 * np.sin(xx / 8.0) + 14 * np.cos(yy / 11.0)).astype(np.float32)
    if noisy:
        gray += ((xx * 17 + yy * 29) % 23) - 11
    mask_array = np.zeros((height, width), dtype=np.uint8)
    for offset in range(-2, 3):
        xs = np.arange(14, width - 18)
        ys = np.clip((0.38 * xs + 14 + offset).astype(int), 0, height - 1)
        mask_array[ys, xs] = 255
    delta = 12 if low_contrast else 85
    gray[mask_array > 0] += delta if bright else -delta
    image = Image.fromarray(np.clip(gray, 0, 255).astype(np.uint8), mode="L").convert("RGB")
    mask = Image.fromarray(mask_array)
    return image, mask, apply_exif_orientation(image, orientation), apply_exif_orientation(mask, orientation)


def _write_dataset_pair(root: Path, name: str, orientation: int, convention: str, **kwargs):
    raw_image, raw_mask, corrected_image, corrected_mask = _textured_pair(
        orientation=orientation, **kwargs
    )
    image_dir = root / "images"; mask_dir = root / "masks"
    image_dir.mkdir(parents=True, exist_ok=True); mask_dir.mkdir(parents=True, exist_ok=True)
    image_path = image_dir / f"{name}.png"
    mask_path = mask_dir / f"{name}.png"
    exif = Image.Exif(); exif[274] = orientation
    raw_image.save(image_path, exif=exif)
    (raw_mask if convention == "raw" else corrected_mask).save(mask_path)
    return image_path, mask_path, raw_image, corrected_image


def _write_index(root: Path, names):
    (root / ".crack_to_label_index.json").write_text(json.dumps({
        "images": [f"images/{name}.png" for name in names]
    }), encoding="utf-8")


class MaskOrientationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.cache = self.root / "cache"

    def tearDown(self):
        self.temp.cleanup()

    def test_orientation_one_is_unchanged(self):
        _, mask, corrected, _ = _raw_pair(orientation=1)
        result = resolve_mask_orientation(mask, orientation=1, corrected_image=corrected)
        self.assertEqual((result.decision, result.method), ("skip", "orientation_fast_path"))

    def test_explicit_decision_precedes_inference(self):
        _, mask, corrected, _ = _raw_pair()
        result = resolve_mask_orientation(
            mask, orientation=3, corrected_image=corrected, explicit_decision="skip"
        )
        self.assertEqual((result.decision, result.method), ("skip", "explicit"))

    def test_dimensions_identify_raw_and_corrected_masks(self):
        raw_image, raw_mask, corrected_image, corrected_mask = _raw_pair(
            size=(120, 80), orientation=6
        )
        raw = resolve_mask_orientation(
            raw_mask,
            orientation=6,
            raw_size=raw_image.size,
            target_size=corrected_image.size,
        )
        corrected = resolve_mask_orientation(
            corrected_mask,
            orientation=6,
            raw_size=raw_image.size,
            target_size=corrected_image.size,
        )
        self.assertEqual((raw.decision, raw.method), ("apply", "dimensions"))
        self.assertEqual((corrected.decision, corrected.method), ("skip", "dimensions"))

    def test_ambiguous_orientation_three_scores_raw_mask(self):
        _, raw_mask, corrected_image, _ = _raw_pair(orientation=3)
        result = score_orientation_candidates(corrected_image, raw_mask, 3)
        self.assertIsNotNone(result)
        self.assertEqual(result.decision, "apply")

    def test_ambiguous_orientation_three_scores_corrected_mask(self):
        _, _, corrected_image, corrected_mask = _raw_pair(orientation=3)
        result = score_orientation_candidates(corrected_image, corrected_mask, 3)
        self.assertIsNotNone(result)
        self.assertEqual(result.decision, "skip")

    def test_raw_and_corrected_masks_resolve_for_all_exif_orientations(self):
        for orientation in range(2, 9):
            with self.subTest(orientation=orientation):
                raw_image, raw_mask, corrected_image, corrected_mask = _raw_pair(
                    size=(121, 79), orientation=orientation
                )
                raw = resolve_mask_orientation(
                    raw_mask,
                    orientation=orientation,
                    raw_size=raw_image.size,
                    target_size=corrected_image.size,
                    corrected_image=corrected_image,
                )
                corrected = resolve_mask_orientation(
                    corrected_mask,
                    orientation=orientation,
                    raw_size=raw_image.size,
                    target_size=corrected_image.size,
                    corrected_image=corrected_image,
                )
                self.assertEqual(raw.decision, "apply")
                self.assertEqual(corrected.decision, "skip")

    def test_square_image_uses_scoring_when_dimensions_are_ambiguous(self):
        raw_image, raw_mask, corrected_image, _ = _raw_pair(
            size=(101, 101), orientation=6
        )
        result = resolve_mask_orientation(
            raw_mask,
            orientation=6,
            raw_size=raw_image.size,
            target_size=corrected_image.size,
            corrected_image=corrected_image,
        )
        self.assertEqual((result.decision, result.method), ("apply", "alignment_score"))

    def test_square_raw_and_corrected_masks_resolve_for_all_orientations(self):
        for orientation in range(2, 9):
            with self.subTest(orientation=orientation):
                image, raw_mask, corrected, corrected_mask = _raw_pair(
                    size=(101, 101), orientation=orientation
                )
                common = dict(
                    orientation=orientation,
                    raw_size=image.size,
                    target_size=corrected.size,
                    corrected_image=corrected,
                )
                self.assertEqual(resolve_mask_orientation(raw_mask, **common).decision, "apply")
                self.assertEqual(resolve_mask_orientation(corrected_mask, **common).decision, "skip")

    def test_scoring_handles_bright_low_contrast_and_noisy_structures(self):
        for options in (
            {"bright": True},
            {"low_contrast": True},
            {"noisy": True},
            {"bright": True, "noisy": True},
        ):
            with self.subTest(options=options):
                _, raw_mask, corrected, _ = _textured_pair(orientation=3, **options)
                result = score_orientation_candidates(corrected, raw_mask, 3)
                self.assertIsNotNone(result)
                self.assertEqual(result.decision, "apply")

    def test_scoring_rejects_unusable_masks_and_equal_candidates(self):
        image = Image.new("RGB", (100, 80), "gray")
        masks = []
        empty = np.zeros((80, 100), dtype=np.uint8); masks.append(empty)
        nearly_empty = empty.copy(); nearly_empty[2, 2] = 255; masks.append(nearly_empty)
        nearly_full = np.full((80, 100), 255, dtype=np.uint8); nearly_full[:2, :2] = 0; masks.append(nearly_full)
        for array in masks:
            self.assertIsNone(score_orientation_candidates(image, Image.fromarray(array), 3))

    def test_large_damage_region_and_clearly_wrong_transform(self):
        image, mask, corrected, _ = _raw_pair(size=(180, 120), orientation=3)
        array = np.asarray(mask).copy()
        array[28:88, 34:132] = 255
        gray = np.asarray(image.convert("L")).copy()
        gray[array > 0] = 20
        corrected = apply_exif_orientation(Image.fromarray(gray).convert("RGB"), 3)
        result = score_orientation_candidates(corrected, Image.fromarray(array), 3)
        self.assertIsNotNone(result)
        self.assertEqual(result.decision, "apply")

    def test_unusable_blank_mask_falls_back_with_bounded_warning(self):
        image = Image.new("RGB", (50, 50), "white")
        mask = Image.new("L", (50, 50), 0)
        with self.assertLogs("core.services.mask_orientation", level=logging.WARNING) as logs:
            result = resolve_mask_orientation(mask, orientation=3, corrected_image=image)
        self.assertEqual(result.method, "low_confidence_fallback")
        self.assertEqual(len(logs.output), 1)

    def test_dataset_aggregation_requires_consensus_and_reports_mixed(self):
        apply = MaskOrientationResolution("apply", "alignment_score", 1.0)
        skip = MaskOrientationResolution("skip", "alignment_score", 1.0)
        self.assertEqual(
            aggregate_orientation_decisions([apply, apply, apply]).decision, "apply"
        )
        self.assertEqual(
            aggregate_orientation_decisions([apply, apply, skip, skip]).decision, "mixed"
        )
        self.assertIsNone(aggregate_orientation_decisions([apply, apply]))

    def test_dataset_aggregation_resists_one_outlier_and_is_deterministic(self):
        apply = MaskOrientationResolution("apply", "alignment_score", 1.0)
        skip = MaskOrientationResolution("skip", "alignment_score", 1.0)
        values = [apply, apply, apply, apply, skip]
        first = aggregate_orientation_decisions(values)
        second = aggregate_orientation_decisions(values)
        self.assertEqual(first, second)
        self.assertEqual(first.decision, "apply")

    def test_uniform_and_mixed_dataset_inference_and_pair_cache(self):
        for convention, expected in (("raw", "apply"), ("display_corrected", "skip")):
            dataset = self.root / convention
            names = []
            current = None
            for index in range(4):
                name = f"p{index}"; names.append(name)
                current = _write_dataset_pair(dataset, name, 3, convention)
            _write_index(dataset, names)
            image_path, mask_path, raw_image, corrected = current
            with Image.open(mask_path) as opened:
                result = resolve_mask_orientation(
                    opened.convert("L"), orientation=3,
                    raw_size=raw_image.size, target_size=corrected.size,
                    corrected_image=corrected, image_path=str(image_path),
                    mask_path=str(mask_path), dataset_root=str(dataset), cache_dir=self.cache,
                )
            self.assertEqual(result.decision, expected)
            self.assertEqual(result.method, "dataset_aggregate")

        dataset = self.root / "mixed"
        names = []
        pairs = []
        for index, convention in enumerate(("raw", "raw", "display_corrected", "display_corrected")):
            name = f"m{index}"; names.append(name)
            pairs.append(_write_dataset_pair(dataset, name, 3, convention))
        _write_index(dataset, names)
        image_path, mask_path, raw_image, corrected = pairs[0]
        with Image.open(mask_path) as opened:
            first = resolve_mask_orientation(
                opened.convert("L"), orientation=3, raw_size=raw_image.size,
                target_size=corrected.size, corrected_image=corrected,
                image_path=str(image_path), mask_path=str(mask_path),
                dataset_root=str(dataset), cache_dir=self.cache,
            )
            second = resolve_mask_orientation(
                opened.convert("L"), orientation=3, raw_size=raw_image.size,
                target_size=corrected.size, corrected_image=corrected,
                image_path=str(image_path), mask_path=str(mask_path),
                dataset_root=str(dataset), cache_dir=self.cache,
            )
        self.assertEqual((first.decision, first.method), ("apply", "mixed_pair_score"))
        self.assertEqual((second.decision, second.method), ("apply", "cache"))

    def test_insufficient_dataset_evidence_uses_pair_or_legacy_fallback(self):
        dataset = self.root / "insufficient"; dataset.mkdir()
        image = Image.new("RGB", (80, 60), "gray")
        mask = Image.new("L", (80, 60), 0)
        result = resolve_mask_orientation(
            mask, orientation=3, raw_size=image.size, target_size=image.size,
            corrected_image=image, dataset_root=str(dataset), cache_dir=self.cache,
        )
        self.assertEqual((result.decision, result.method), ("skip", "low_confidence_fallback"))

    def test_cache_is_deterministic_and_invalidates_on_source_change(self):
        image, mask, corrected, _ = _raw_pair(size=(120, 80), orientation=6)
        image_path = self.root / "images" / "a.jpg"
        mask_path = self.root / "masks" / "a.png"
        image_path.parent.mkdir(); mask_path.parent.mkdir()
        image.save(image_path)
        mask.save(mask_path)
        kwargs = dict(
            orientation=6,
            raw_size=image.size,
            target_size=corrected.size,
            image_path=str(image_path),
            mask_path=str(mask_path),
            dataset_root=str(self.root),
            cache_dir=self.cache,
        )
        first = resolve_mask_orientation(mask, **kwargs)
        second = resolve_mask_orientation(mask, **kwargs)
        self.assertEqual((first.method, second.method), ("dimensions", "cache"))
        mask_path.write_bytes(mask_path.read_bytes() + b"changed")
        third = resolve_mask_orientation(mask, **kwargs)
        self.assertEqual(third.method, "dimensions")
        payload = json.loads(next(self.cache.glob("*.json")).read_text())
        self.assertEqual(payload["schema_version"], 1)
        self.assertNotIn(str(self.root), json.dumps(payload))

    def test_malformed_cache_is_non_blocking(self):
        image, mask, corrected, _ = _raw_pair(size=(120, 80), orientation=6)
        image_path = self.root / "a.jpg"; mask_path = self.root / "a.png"
        image.save(image_path); mask.save(mask_path)
        resolve_mask_orientation(
            mask, orientation=6, raw_size=image.size, target_size=corrected.size,
            image_path=str(image_path), mask_path=str(mask_path), dataset_root=str(self.root),
            cache_dir=self.cache,
        )
        cache_file = next(self.cache.glob("*.json")); cache_file.write_text("not json")
        result = resolve_mask_orientation(
            mask, orientation=6, raw_size=image.size, target_size=corrected.size,
            image_path=str(image_path), mask_path=str(mask_path), dataset_root=str(self.root),
            cache_dir=self.cache,
        )
        self.assertEqual(result.method, "dimensions")

    def test_dataset_cache_invalidates_when_sample_source_changes(self):
        dataset = self.root / "invalidate"
        names = []
        pairs = []
        for index in range(3):
            name = f"p{index}"; names.append(name)
            pairs.append(_write_dataset_pair(dataset, name, 3, "raw"))
        _write_index(dataset, names)
        image_path, mask_path, raw_image, corrected = pairs[0]
        with Image.open(mask_path) as opened:
            first = resolve_mask_orientation(
                opened.convert("L"), orientation=3, raw_size=raw_image.size,
                target_size=corrected.size, corrected_image=corrected,
                image_path=str(image_path), mask_path=str(mask_path),
                dataset_root=str(dataset), cache_dir=self.cache,
            )
        self.assertEqual(first.method, "dataset_aggregate")
        changed_mask = np.asarray(Image.open(pairs[1][1])).copy()
        changed_mask[0:4, 0:4] = 255
        Image.fromarray(changed_mask).save(pairs[1][1])
        with Image.open(mask_path) as opened:
            second = resolve_mask_orientation(
                opened.convert("L"), orientation=3, raw_size=raw_image.size,
                target_size=corrected.size, corrected_image=corrected,
                image_path=str(image_path), mask_path=str(mask_path),
                dataset_root=str(dataset), cache_dir=self.cache,
            )
        self.assertNotEqual(second.method, "dataset_cache")

    def test_decisive_pair_downgrades_conflicting_dataset_cache_to_mixed(self):
        dataset = self.root / "cache_conflict"
        names = []
        pairs = []
        for index in range(3):
            name = f"raw{index}"; names.append(name)
            pairs.append(_write_dataset_pair(dataset, name, 3, "raw"))
        corrected_pair = _write_dataset_pair(
            dataset, "corrected", 6, "display_corrected"
        )
        _write_index(dataset, names)

        image_path, mask_path, raw_image, corrected = pairs[0]
        with Image.open(mask_path) as opened:
            first = resolve_mask_orientation(
                opened.convert("L"), orientation=3, raw_size=raw_image.size,
                target_size=corrected.size, corrected_image=corrected,
                image_path=str(image_path), mask_path=str(mask_path),
                dataset_root=str(dataset), cache_dir=self.cache,
            )
        self.assertEqual((first.decision, first.method), ("apply", "dataset_aggregate"))

        image_path, mask_path, raw_image, corrected = corrected_pair
        with Image.open(mask_path) as opened:
            conflict = resolve_mask_orientation(
                opened.convert("L"), orientation=6, raw_size=raw_image.size,
                target_size=corrected.size, corrected_image=corrected,
                image_path=str(image_path), mask_path=str(mask_path),
                dataset_root=str(dataset), cache_dir=self.cache,
            )
        self.assertEqual((conflict.decision, conflict.method), ("skip", "dimensions"))
        payload = json.loads(next(self.cache.glob("*.json")).read_text())
        self.assertEqual(payload["dataset_decision"]["convention"], "mixed")

    def test_unsampled_ambiguous_minority_is_scored_before_uniform_cache(self):
        dataset = self.root / "ambiguous_cache_conflict"
        names = []
        pairs = []
        for index in range(3):
            name = f"raw{index}"; names.append(name)
            pairs.append(_write_dataset_pair(dataset, name, 3, "raw"))
        corrected_pair = _write_dataset_pair(
            dataset, "corrected", 3, "display_corrected"
        )
        _write_index(dataset, names)

        image_path, mask_path, raw_image, corrected = pairs[0]
        with Image.open(mask_path) as opened:
            first = resolve_mask_orientation(
                opened.convert("L"), orientation=3, raw_size=raw_image.size,
                target_size=corrected.size, corrected_image=corrected,
                image_path=str(image_path), mask_path=str(mask_path),
                dataset_root=str(dataset), cache_dir=self.cache,
            )
        self.assertEqual(first.decision, "apply")

        image_path, mask_path, raw_image, corrected = corrected_pair
        with Image.open(mask_path) as opened:
            conflict = resolve_mask_orientation(
                opened.convert("L"), orientation=3, raw_size=raw_image.size,
                target_size=corrected.size, corrected_image=corrected,
                image_path=str(image_path), mask_path=str(mask_path),
                dataset_root=str(dataset), cache_dir=self.cache,
            )
        self.assertEqual((conflict.decision, conflict.method), ("skip", "mixed_pair_score"))
        payload = json.loads(next(self.cache.glob("*.json")).read_text())
        self.assertEqual(payload["dataset_decision"]["convention"], "mixed")

    def test_cache_is_outside_dataset_and_does_not_modify_sources(self):
        dataset = self.root / "source"; cache = self.root / "application-cache"
        image_path, mask_path, raw_image, corrected = _write_dataset_pair(
            dataset, "a", 6, "raw"
        )
        before = (image_path.read_bytes(), mask_path.read_bytes())
        with Image.open(mask_path) as opened:
            resolve_mask_orientation(
                opened.convert("L"), orientation=6, raw_size=raw_image.size,
                target_size=corrected.size, image_path=str(image_path),
                mask_path=str(mask_path), dataset_root=str(dataset), cache_dir=cache,
            )
        self.assertTrue(next(cache.glob("*.json")).is_file())
        self.assertFalse(any(dataset.glob("*.json")))
        self.assertEqual(before, (image_path.read_bytes(), mask_path.read_bytes()))

    def test_loader_entry_points_agree_on_transform(self):
        image, mask, corrected, corrected_mask = _raw_pair(orientation=3)
        image_path = self.root / "image.jpg"; mask_path = self.root / "mask.png"
        exif = Image.Exif(); exif[274] = 3
        image.save(image_path, exif=exif); mask.save(mask_path)
        direct = load_and_binarize_mask(
            str(mask_path), orientation=3, target_size=corrected.size, raw_size=image.size,
            corrected_image=corrected, image_path=str(image_path), dataset_root=str(self.root),
            orientation_cache_dir=str(self.cache),
        )
        loaded_image, delegated = load_image_and_mask_pil(
            str(image_path), str(mask_path), orientation_cache_dir=str(self.cache)
        )
        self.assertEqual(loaded_image.size, corrected.size)
        self.assertTrue(np.array_equal(np.array(direct), delegated))
        self.assertTrue(np.array_equal(np.array(direct) > 0, np.array(corrected_mask) > 0))

    def test_payload_boxes_polygons_and_mask_export_use_corrected_coordinates(self):
        dataset = self.root / "end_to_end"
        image_path, mask_path, raw_image, corrected = _write_dataset_pair(
            dataset, "a", 3, "raw"
        )
        payload = load_image_payload(
            str(dataset), "images/a.png", orientation_cache_dir=str(self.cache)
        )
        loaded = np.asarray(payload["mask"]) > 0
        with Image.open(mask_path) as opened:
            expected = np.asarray(apply_exif_orientation(opened.convert("L"), 3)) > 0
        self.assertTrue(np.array_equal(loaded, expected))

        boxes = mask_to_boxes(loaded.astype(np.uint8))
        polygons = polygons_from_mask(loaded.astype(np.uint8))
        self.assertTrue(boxes)
        self.assertTrue(polygons)
        output = self.root / "roundtrip.png"
        export_mask_from_polygons(
            polygons,
            ["damage"] * len(polygons),
            ["damage"],
            corrected.width,
            corrected.height,
            str(output),
            mask_type="binary",
        )
        roundtrip = np.asarray(Image.open(output)) > 0
        intersection = np.logical_and(roundtrip, loaded).sum()
        union = np.logical_or(roundtrip, loaded).sum()
        self.assertGreater(intersection / max(union, 1), 0.85)


if __name__ == "__main__":
    unittest.main()
