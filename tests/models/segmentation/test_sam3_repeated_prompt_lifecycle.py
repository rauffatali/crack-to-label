"""SAM 3 repeated-prompt ownership and reusable-feature regression tests."""

from __future__ import annotations

import unittest
from contextlib import nullcontext

import numpy as np
import torch
from PIL import Image

from core.models.sam import SAMPrompt
from models.sam import SAM3PhaseOutOfMemoryError, SegmentAnythingModelRunner


class _Backbone:
    def __init__(self):
        self.forward_text_calls = 0
        self.grad_enabled: list[bool] = []

    def forward_text(self, prompts, *, device):
        self.forward_text_calls += 1
        self.grad_enabled.append(torch.is_grad_enabled())
        return {
            "language_features": torch.ones((1, 1), device=device),
            "language_mask": torch.zeros((1, 1), dtype=torch.bool, device=device),
        }


class _Model:
    def __init__(self):
        self.backbone = _Backbone()


class _Processor:
    def __init__(self):
        self.device = torch.device("cpu")
        self.model = _Model()
        self.set_image_calls = 0

    def set_image(self, image):
        self.set_image_calls += 1
        return {
            "original_height": image.height,
            "original_width": image.width,
            "backbone_out": {"image_features": torch.ones((1, 1))},
        }

    def set_text_prompt(self, *, state, prompt):
        state["backbone_out"]["language_features"] = torch.full((1, 1), 2.0)
        state["text_prompt"] = prompt
        return state


def _runner() -> SegmentAnythingModelRunner:
    runner = object.__new__(SegmentAnythingModelRunner)
    runner._sam_version = 3
    runner._sam3_processor = _Processor()
    runner._sam3_state = None
    runner._sam3_state_image_id = None
    runner._pending_prompt_image_key = "dataset-a|images/a.png|20x10|1"
    runner._sam3_autocast_context = lambda: nullcontext()
    return runner


def _empty_grounding(state, _boxes, _points):
    state["masks"] = torch.empty((0, 1, 10, 20))
    return state


class Sam3RepeatedPromptLifecycleTests(unittest.TestCase):
    def setUp(self):
        self.image = Image.new("RGB", (20, 10), "black")
        self.prompt = SAMPrompt(positive_points=[(5, 5)])

    def test_repeated_geometric_prompts_compute_visual_features_once(self):
        runner = _runner()
        runner._append_sam3_geometric_prompts = _empty_grounding

        runner.prompt_predict(self.image, self.prompt)
        runner.prompt_predict(self.image, self.prompt)

        self.assertEqual(runner._sam3_processor.model.backbone.forward_text_calls, 1)
        self.assertEqual(runner._sam3_processor.set_image_calls, 1)

    def test_visual_feature_construction_uses_inference_mode(self):
        runner = _runner()
        runner._append_sam3_geometric_prompts = _empty_grounding

        runner.prompt_predict(self.image, self.prompt)

        self.assertEqual(
            runner._sam3_processor.model.backbone.grad_enabled,
            [False],
        )

    def test_prompt_outputs_are_not_published_into_image_state(self):
        runner = _runner()

        def grounding(state, _boxes, _points):
            state["masks"] = torch.ones((1, 1, 10, 20), dtype=torch.bool)
            state["scores"] = torch.tensor([0.9])
            state["boxes"] = torch.tensor([[0.0, 0.0, 1.0, 1.0]])
            return state

        runner._append_sam3_geometric_prompts = grounding
        prediction = runner.prompt_predict(self.image, self.prompt)

        self.assertIsInstance(prediction.mask, np.ndarray)
        self.assertNotIn("masks", runner._sam3_state)
        self.assertNotIn("scores", runner._sam3_state)
        self.assertNotIn("boxes", runner._sam3_state)

    def test_prompt_oom_retains_only_complete_reusable_features(self):
        runner = _runner()
        calls = 0

        def fail(state, _boxes, _points):
            nonlocal calls
            calls += 1
            raise torch.OutOfMemoryError("synthetic prompt OOM")

        runner._append_sam3_geometric_prompts = fail
        with self.assertRaises(SAM3PhaseOutOfMemoryError):
            runner.prompt_predict(self.image, self.prompt)

        self.assertEqual(calls, 2)
        self.assertIn("language_features", runner._sam3_state["backbone_out"])
        self.assertNotIn("masks", runner._sam3_state)
        self.assertEqual(runner._sam3_processor.model.backbone.forward_text_calls, 1)

    def test_cached_prompt_oom_is_not_retried(self):
        runner = _runner()
        runner._append_sam3_geometric_prompts = _empty_grounding
        runner.prompt_predict(self.image, self.prompt)
        calls = 0

        def fail(_state, _boxes, _points):
            nonlocal calls
            calls += 1
            raise torch.OutOfMemoryError("synthetic cached prompt OOM")

        runner._append_sam3_geometric_prompts = fail
        with self.assertRaises(SAM3PhaseOutOfMemoryError) as caught:
            runner.prompt_predict(self.image, self.prompt)

        self.assertEqual(caught.exception.code, "SAM_PROMPT_GROUNDING_OOM")
        self.assertEqual(calls, 1)

    def test_image_switch_gets_a_fresh_visual_feature_set(self):
        runner = _runner()
        runner._append_sam3_geometric_prompts = _empty_grounding
        runner.prompt_predict(self.image, self.prompt)

        first_state = runner._sam3_state
        runner._pending_prompt_image_key = "dataset-a|images/b.png|20x10|1"
        runner.prompt_predict(self.image, self.prompt)

        self.assertIsNot(first_state, runner._sam3_state)
        self.assertEqual(runner._sam3_processor.set_image_calls, 2)
        self.assertEqual(runner._sam3_processor.model.backbone.forward_text_calls, 2)

    def test_text_prompt_does_not_authorize_geometric_visual_cache(self):
        runner = _runner()
        runner._append_sam3_geometric_prompts = _empty_grounding
        prompt = SAMPrompt(
            text_prompt="crack",
            positive_points=[(5, 5)],
        )

        runner.prompt_predict(self.image, prompt)

        # Text features remain prompt-local and are computed exactly once;
        # they are not published into the reusable geometric image state.
        self.assertEqual(runner._sam3_processor.model.backbone.forward_text_calls, 1)
        self.assertNotIn("language_features", runner._sam3_state["backbone_out"])

    def test_dispose_clears_reusable_image_and_processor_state(self):
        runner = _runner()
        runner._model = runner._sam3_processor.model
        runner._sam1_mask_generator = None
        runner._sam1_predictor = None
        runner._sam2_mask_generator = None
        runner._sam2_predictor = None
        runner._last_set_image_key = None
        runner._last_interactive_logit = None
        runner._last_low_res_logits = []
        runner._append_sam3_geometric_prompts = _empty_grounding
        runner.prompt_predict(self.image, self.prompt)

        runner.dispose()

        self.assertIsNone(runner._sam3_state)
        self.assertIsNone(runner._sam3_processor)
        self.assertIsNone(runner._model)


if __name__ == "__main__":
    unittest.main()
