import unittest

from core.trainer.annotation_feedback import FeedbackDecision, FeedbackShape, validate_decision


class FeedbackSemanticsTests(unittest.TestCase):
    def test_accept_ignores_polygon_ring_order_but_checks_class(self):
        original = FeedbackShape(kind="polygon", label="crack", geometry=[[1, 1], [1, 5], [5, 1]])
        retained = FeedbackShape(kind="polygon", label="crack", geometry=[[1, 5], [1, 1], [5, 1]])
        decision = FeedbackDecision(outcome="accepted", result=retained)
        validate_decision(original, decision, [retained], ["crack", "patch"])
        wrong = retained.model_copy(update={"label": "patch"})
        with self.assertRaises(ValueError):
            validate_decision(original, FeedbackDecision(outcome="accepted", result=wrong), [wrong], ["crack", "patch"])

    def test_single_surviving_model_mask_uses_its_instance_class(self):
        import numpy as np
        from gui.web.backend.api.ai import _process_prediction_mask

        mask = np.zeros((15, 15), dtype=np.uint8)
        mask[2:12, 2:12] = 2
        polygons, labels, indices = _process_prediction_mask(mask, ["first", "second"], 0, 0, strict_classes=True)
        self.assertEqual(len(polygons), 1)
        self.assertEqual(labels, ["second"])
        self.assertEqual(indices, [1])

    def test_rejection_preserves_other_geometry(self):
        original = FeedbackShape(kind="box", label="crack", geometry=[1, 1, 5, 5])
        manual = FeedbackShape(kind="box", label="patch", geometry=[10, 10, 20, 20])
        validate_decision(original, FeedbackDecision(outcome="rejected"), [manual], ["crack", "patch"])
        with self.assertRaises(ValueError):
            validate_decision(original, FeedbackDecision(outcome="rejected"), [manual, original], ["crack", "patch"])

    def test_mask_adapters_do_not_renumber_retained_instances(self):
        from types import SimpleNamespace

        import numpy as np
        from core.models.detr import build_mask_canvas as detr_canvas
        from core.models.torchvision import build_mask_canvas as torchvision_canvas
        from core.models.yolo import build_mask_canvas as yolo_canvas
        from gui.web.backend.api.ai import _process_prediction_mask

        masks = np.zeros((2, 15, 15), dtype=np.float32)
        masks[1, 2:12, 2:12] = 1
        tensor = SimpleNamespace(numel=lambda: masks.size, numpy=lambda: masks)
        tensor.detach = tensor.cpu = lambda: tensor
        polygon = np.asarray([[2, 2], [11, 2], [11, 11], [2, 11]])
        outputs = {
            "detr": detr_canvas(masks),
            "torchvision": torchvision_canvas({"masks": tensor}),
            "yolo polygon": yolo_canvas(SimpleNamespace(
                orig_shape=(15, 15), masks=SimpleNamespace(xy=[np.empty((0, 2)), polygon]),
            )),
            "yolo tensor": yolo_canvas(SimpleNamespace(
                orig_shape=(15, 15), masks=SimpleNamespace(xy=[], data=tensor),
            )),
        }
        for provider, canvas in outputs.items():
            with self.subTest(provider=provider):
                _, labels, indices = _process_prediction_mask(canvas, ["first", "second"], 0, 0, strict_classes=True)
                self.assertEqual(labels, ["second"])
                self.assertEqual(indices, [1])


if __name__ == "__main__":
    unittest.main()
