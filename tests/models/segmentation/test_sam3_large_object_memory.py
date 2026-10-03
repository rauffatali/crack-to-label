"""SAM 3 phase-aware OOM and streamed full-resolution mask tests."""

from __future__ import annotations

import unittest
from contextlib import nullcontext
from unittest.mock import patch

import torch

from models.sam import SAM3PhaseOutOfMemoryError, SegmentAnythingModelRunner


class _Model:
    def __init__(self, candidates: int = 3, *, forward_oom: bool = False):
        self.candidates = candidates
        self.forward_oom = forward_oom

    def forward_grounding(self, **_kwargs):
        if self.forward_oom:
            raise torch.OutOfMemoryError("synthetic forward OOM")
        values = torch.linspace(-2.0, 2.0, 16).reshape(1, 4, 4)
        masks = torch.stack(
            [values + float(index) / 4.0 for index in range(self.candidates)],
            dim=1,
        )
        return {
            "pred_boxes": torch.tensor(
                [[[0.5, 0.5, 0.5, 0.5]] * self.candidates],
                dtype=torch.float32,
            ),
            "pred_logits": torch.full(
                (1, self.candidates, 1),
                8.0,
                dtype=torch.float32,
            ),
            "pred_masks": masks,
            "presence_logit_dec": torch.tensor([8.0]),
        }


class _Processor:
    def __init__(self, model: _Model):
        self.model = model
        self.device = torch.device("cpu")
        self.find_stage = None
        self.confidence_threshold = 0.5


def _runner(candidates: int = 3, *, forward_oom: bool = False):
    runner = object.__new__(SegmentAnythingModelRunner)
    runner._sam3_processor = _Processor(
        _Model(candidates=candidates, forward_oom=forward_oom)
    )
    runner.device = torch.device("cpu")
    runner._sam3_autocast_context = lambda: nullcontext()
    return runner


def _state(width: int = 23, height: int = 17):
    return {
        "backbone_out": {"image_features": torch.ones((1, 1))},
        "geometric_prompt": object(),
        "original_width": width,
        "original_height": height,
    }


class Sam3LargeObjectMemoryTests(unittest.TestCase):
    def test_streams_one_full_resolution_candidate_at_a_time(self):
        runner = _runner(candidates=3)
        original = torch.nn.functional.interpolate
        batch_sizes: list[int] = []

        def tracked(value, *args, **kwargs):
            batch_sizes.append(int(value.shape[0]))
            return original(value, *args, **kwargs)

        with patch("models.sam.F.interpolate", side_effect=tracked):
            result = runner._forward_sam3_grounding_streamed(_state())

        self.assertEqual(batch_sizes, [1, 1, 1])
        self.assertEqual(tuple(result["masks"].shape), (3, 1, 17, 23))
        self.assertEqual(result["masks"].device.type, "cpu")
        self.assertEqual(result["scores"].device.type, "cpu")
        self.assertEqual(result["boxes"].device.type, "cpu")
        self.assertNotIn("masks_logits", result)

    def test_streamed_masks_match_legacy_simultaneous_interpolation(self):
        runner = _runner(candidates=3)
        state = _state()
        outputs = runner._sam3_processor.model.forward_grounding()
        legacy = (
            torch.nn.functional.interpolate(
                outputs["pred_masks"].reshape(3, 1, 4, 4),
                (17, 23),
                mode="bilinear",
                align_corners=False,
            ).sigmoid()
            > 0.5
        )

        result = runner._forward_sam3_grounding_streamed(state)

        self.assertTrue(torch.equal(result["masks"], legacy))
        self.assertEqual(result["scores"].tolist(), sorted(result["scores"].tolist()))
        self.assertEqual(result["boxes"].shape, (3, 4))

    def test_forward_oom_is_phase_specific_and_publishes_no_result(self):
        runner = _runner(forward_oom=True)
        state = _state()

        with self.assertRaises(SAM3PhaseOutOfMemoryError) as caught:
            runner._forward_sam3_grounding_streamed(state)

        self.assertEqual(caught.exception.code, "SAM_FORWARD_GROUNDING_OOM")
        self.assertNotIn("masks", state)
        self.assertNotIn("scores", state)
        self.assertNotIn("boxes", state)

    def test_mask_resize_oom_is_phase_specific_and_publishes_no_result(self):
        runner = _runner(candidates=2)
        state = _state()

        with patch(
            "models.sam.F.interpolate",
            side_effect=torch.OutOfMemoryError("synthetic resize OOM"),
        ):
            with self.assertRaises(SAM3PhaseOutOfMemoryError) as caught:
                runner._forward_sam3_grounding_streamed(state)

        self.assertEqual(caught.exception.code, "SAM_MASK_RESIZE_OOM")
        self.assertNotIn("masks", state)

    def test_transfer_oom_is_phase_specific_and_publishes_no_result(self):
        runner = _runner(candidates=1)
        state = _state()
        runner._sam3_result_to_cpu = lambda _value: (_ for _ in ()).throw(
            torch.OutOfMemoryError("synthetic transfer OOM")
        )

        with self.assertRaises(SAM3PhaseOutOfMemoryError) as caught:
            runner._forward_sam3_grounding_streamed(state)

        self.assertEqual(caught.exception.code, "SAM_RESULT_TRANSFER_OOM")
        self.assertNotIn("masks", state)

    def test_one_candidate_semantics_remain_unchanged(self):
        result = _runner(candidates=1)._forward_sam3_grounding_streamed(_state())

        self.assertEqual(tuple(result["masks"].shape), (1, 1, 17, 23))
        self.assertEqual(result["scores"].numel(), 1)
        self.assertEqual(result["boxes"].shape, (1, 4))


if __name__ == "__main__":
    unittest.main()
