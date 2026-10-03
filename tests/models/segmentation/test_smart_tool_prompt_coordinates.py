"""Synthetic Smart-tool coordinate, cache, and failed-first-use checks."""

from __future__ import annotations

import unittest
from contextlib import nullcontext
import numpy as np
import torch
from PIL import Image

from core.models.sam import SAMPrompt, normalize_point_xy, prepare_sam3_points
from models.sam import SAM3PhaseOutOfMemoryError, SegmentAnythingModelRunner


class _ImageProcessor:
    def __init__(self):
        self.device = torch.device("cpu")
        self.model = type(
            "_Model",
            (),
            {
                "backbone": type(
                    "_Backbone",
                    (),
                    {
                        "forward_text": staticmethod(
                            lambda _prompts, *, device: {
                                "language_features": torch.ones((1, 1), device=device)
                            }
                        )
                    },
                )()
            },
        )()
        self.set_image_calls = 0

    def set_image(self, _image):
        self.set_image_calls += 1
        return {"backbone_out": {"features": object()}}


class _Predictor:
    def __init__(self):
        self.calls = 0

    def set_image(self, _image):
        self.calls += 1


def _bare_sam3_runner() -> SegmentAnythingModelRunner:
    runner = object.__new__(SegmentAnythingModelRunner)
    runner._sam3_processor = _ImageProcessor()
    runner._sam_version = 3
    runner._sam3_state = None
    runner._sam3_state_image_id = None
    runner._pending_prompt_image_key = "dataset|images/train/a.png|100x50|1"
    runner._sam3_autocast_context = lambda: nullcontext()
    return runner


class SmartToolPromptCoordinateTests(unittest.TestCase):
    def test_non_square_pixel_point_normalizes_as_xy(self):
        self.assertEqual(normalize_point_xy((50, 25), 200, 50), (0.25, 0.5))
        prompt = SAMPrompt(positive_points=[(50, 25)], negative_points=[(100, 10)])
        self.assertEqual(
            prepare_sam3_points(prompt, 200, 50),
            [((0.25, 0.5), True), ((0.5, 0.2), False)],
        )

    def test_sam3_masks_are_filtered_by_positive_pixel_location(self):
        runner = _bare_sam3_runner()
        unrelated = np.zeros((50, 100), dtype=np.uint8)
        unrelated[25:45, 60:90] = 1
        clicked = np.zeros((50, 100), dtype=np.uint8)
        clicked[10:20, 10:20] = 1

        masks, scores = runner._filter_sam3_masks_by_prompts(
            [unrelated, clicked],
            [0.99, 0.70],
            [],
            [],
            [(15, 15)],
            [],
        )

        self.assertEqual(len(masks), 1)
        self.assertTrue(bool(masks[0][15, 15]))
        self.assertEqual(scores, [0.70])

    def test_prompt_failure_retains_only_complete_sam3_image_state(self):
        runner = _bare_sam3_runner()
        runner._append_sam3_geometric_prompts = lambda *_args, **_kwargs: (_ for _ in ()).throw(
            torch.OutOfMemoryError("synthetic first-use OOM")
        )
        image = Image.new("RGB", (100, 50), "black")
        prompt = SAMPrompt(positive_points=[(15, 15)])

        with self.assertRaises(SAM3PhaseOutOfMemoryError):
            runner.prompt_predict(image, prompt)

        self.assertIsNotNone(runner._sam3_state)
        self.assertEqual(
            runner._sam3_state_image_id,
            "dataset|images/train/a.png|100x50|1",
        )
        self.assertEqual(runner._sam3_processor.set_image_calls, 1)

        with self.assertRaises(SAM3PhaseOutOfMemoryError):
            runner.prompt_predict(image, prompt)
        self.assertEqual(
            runner._sam3_processor.set_image_calls,
            1,
            "a complete embedding must survive prompt-stage failure",
        )

    def test_prompt_embedding_key_changes_force_reencode(self):
        runner = object.__new__(SegmentAnythingModelRunner)
        predictor = _Predictor()
        runner._pending_prompt_image_key = "dataset-a|images/train/shared.png|1"
        runner._last_set_image_key = None
        runner._last_interactive_logit = None
        image = Image.new("RGB", (20, 10), "black")

        runner._ensure_prompt_image_set(predictor, image)
        runner._ensure_prompt_image_set(predictor, image)
        self.assertEqual(predictor.calls, 1)

        runner._pending_prompt_image_key = "dataset-a|images/val/shared.png|1"
        runner._ensure_prompt_image_set(predictor, image)
        runner._pending_prompt_image_key = "dataset-b|images/val/shared.png|1"
        runner._ensure_prompt_image_set(predictor, image)
        self.assertEqual(predictor.calls, 3)


if __name__ == "__main__":
    unittest.main()
