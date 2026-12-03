import unittest

from core.trainer import model_lake_science as science


class ModelLakeScienceTests(unittest.TestCase):
    def test_signed_delta_and_optional_missing(self):
        rules = [
            {"metric": "box.map50", "direction": "maximize", "minimum": 0.1, "required": True},
            {"metric": "mask.map50", "direction": "minimize", "minimum": 0.1, "required": True},
            {"metric": "pixel.micro.iou", "direction": "maximize", "minimum": 0, "required": False},
        ]
        before = {"box.map50": 0.2, "mask.map50": 0.4}
        after = {"box.map50": 0.3, "mask.map50": 0.3}
        outcomes = science.evaluate_rules(before, after, rules)
        self.assertEqual([row["outcome"] for row in outcomes], ["passed", "passed", "unavailable"])
        del after["mask.map50"]
        self.assertEqual(science.evaluate_rules(before, after, rules)[1]["outcome"], "missing_required")

    def test_exact_image_overlap_cannot_pass_even_with_new_ids(self):
        evidence = {"dataset_role": "independent_test", "population": {"digest": "data"},
                    "images": {"selection-id": "same-content"}, "settings": {}, "algorithm": {},
                    "metric_schema": 2, "geometry": {}, "pixels": None, "task": {},
                    "environment": {}, "framework": "8.4.2"}
        result = science.compare(evidence, evidence, {}, {"another-id": "same-content"})
        self.assertEqual(result["classification"], "incompatible")
        self.assertIn("training_overlap", result["differences"])

    def test_pixel_metric_names_preserve_reduction(self):
        base = {"box": None, "mask": None, "classes": []}
        pixels = {"classes": [{"class_id": 0, "global_truth": 4, "global_predicted": 6,
                              "global_intersection": 3, "global_union": 7, "global_iou": 3 / 7,
                              "global_dice": 0.6, "global_precision": 0.5, "global_recall": 0.75,
                              "mean_iou": 0.3, "mean_dice": 0.4, "foreground_positive": {"mean_iou": 0.5}}]}
        result = science.metrics(base, pixels)
        self.assertAlmostEqual(result["pixel.micro.iou"], 3 / 7)
        self.assertAlmostEqual(result["pixel.macro.image_mean_iou"], 0.3)
        self.assertAlmostEqual(result["pixel.class.0.foreground_positive.mean_iou"], 0.5)
