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

    def test_foreground_precision_and_recall_are_selectable_scientific_metrics(self):
        from core.trainer.model_lake_metrics import catalog

        paths = ["pixel.class.0.foreground_positive.mean_precision",
                 "pixel.class.0.foreground_positive.mean_recall"]
        baseline = dict.fromkeys(paths, 0.6)
        candidate = {paths[0]: 0.7, paths[1]: None}
        rules = [{"metric": path, "direction": "maximize", "minimum": 0, "required": index == 0}
                 for index, path in enumerate(paths)]
        actual = science.evaluate_rules(baseline, candidate, rules)
        self.assertEqual([row["outcome"] for row in actual], ["passed", "unavailable"])
        entries = {entry["id"]: entry for entry in catalog("instance_segmentation", ["crack"], candidate)["metrics"]}
        self.assertEqual([entries[path]["availability"] for path in paths], ["available", "unavailable"])
        self.assertTrue(all(entries[path]["policy_eligible"] for path in paths))
