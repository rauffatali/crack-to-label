"""Phase-aware SAM 3 image-state transaction characterization."""

from __future__ import annotations

import unittest
from contextlib import nullcontext

import torch
from PIL import Image

from core.models.sam import SAMPrompt
from models.sam import SAM3PhaseOutOfMemoryError, SegmentAnythingModelRunner


class _Processor:
    def __init__(self, *, encode_oom: bool = False):
        self.device = torch.device("cpu")
        self.encode_oom = encode_oom
        self.set_image_calls = 0

    def set_image(self, image):
        self.set_image_calls += 1
        if self.encode_oom:
            raise torch.OutOfMemoryError("synthetic encode OOM")
        return {
            "original_height": image.height,
            "original_width": image.width,
            "backbone_out": {"features": object()},
        }


def _runner(processor: _Processor | None = None) -> SegmentAnythingModelRunner:
    runner = object.__new__(SegmentAnythingModelRunner)
    runner._sam_version = 3
    runner._sam3_processor = processor or _Processor()
    runner._sam3_state = None
    runner._sam3_state_image_id = None
    runner._pending_prompt_image_key = "dataset-a|images/train/a.png|100x50|1"
    runner._sam3_autocast_context = lambda: nullcontext()
    return runner


class Sam3StateLifecycleTests(unittest.TestCase):
    def setUp(self):
        self.image = Image.new("RGB", (100, 50), "black")
        self.prompt = SAMPrompt(positive_points=[(15, 15)])

    def test_encoding_oom_never_publishes_state(self):
        runner = _runner(_Processor(encode_oom=True))

        with self.assertRaises(SAM3PhaseOutOfMemoryError) as caught:
            runner._predict_with_sam3_prompt(self.image, self.prompt)

        self.assertEqual(caught.exception.code, "SAM_IMAGE_ENCODING_OOM")
        self.assertIsNone(runner._sam3_state)
        self.assertIsNone(runner._sam3_state_image_id)

    def test_non_oom_prompt_failure_retains_complete_encoding(self):
        runner = _runner()
        runner._ground_sam3_prompt = lambda *_args: (_ for _ in ()).throw(
            RuntimeError("synthetic prompt failure")
        )

        with self.assertRaisesRegex(RuntimeError, "synthetic prompt failure"):
            runner._predict_with_sam3_prompt(self.image, self.prompt)

        self.assertIsNotNone(runner._sam3_state)
        self.assertEqual(runner._sam3_processor.set_image_calls, 1)

    def test_first_prompt_oom_retries_once_without_reencoding(self):
        runner = _runner()
        calls = 0

        def ground(*_args):
            nonlocal calls
            calls += 1
            if calls == 1:
                raise torch.OutOfMemoryError("synthetic prompt OOM")
            return {"masks": torch.empty((0, 1, 1, 1))}

        runner._ground_sam3_prompt = ground
        result = runner.prompt_predict(self.image, self.prompt)

        self.assertEqual(calls, 2)
        self.assertEqual(runner._sam3_processor.set_image_calls, 1)
        self.assertEqual(result.boxes, [])

    def test_second_prompt_oom_does_not_enter_generic_retry_loop(self):
        runner = _runner()
        runner._ground_sam3_prompt = lambda *_args: {
            "masks": torch.empty((0, 1, 1, 1))
        }
        runner._predict_with_sam3_prompt(self.image, self.prompt)

        calls = 0

        def fail(*_args):
            nonlocal calls
            calls += 1
            raise torch.OutOfMemoryError("synthetic cached prompt OOM")

        runner._ground_sam3_prompt = fail
        with self.assertRaises(SAM3PhaseOutOfMemoryError) as caught:
            runner._predict_with_sam3_prompt(self.image, self.prompt)

        self.assertEqual(caught.exception.code, "SAM_PROMPT_GROUNDING_OOM")
        self.assertEqual(calls, 1)
        self.assertEqual(runner._sam3_processor.set_image_calls, 1)

    def test_image_identity_change_forces_new_complete_encoding(self):
        runner = _runner()
        runner._ground_sam3_prompt = lambda *_args: {
            "masks": torch.empty((0, 1, 1, 1))
        }
        runner._predict_with_sam3_prompt(self.image, self.prompt)
        runner._pending_prompt_image_key = "dataset-a|images/val/a.png|100x50|1"
        runner._predict_with_sam3_prompt(self.image, self.prompt)

        self.assertEqual(runner._sam3_processor.set_image_calls, 2)
        self.assertEqual(
            runner._sam3_state_image_id,
            "dataset-a|images/val/a.png|100x50|1",
        )


if __name__ == "__main__":
    unittest.main()
