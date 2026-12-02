"""Closed catalog resolution and independent vector-label interpretation."""

import copy
import unittest

from core.trainer.training_plan import training_plan_from_dict
from models.ultralytics.train import model_support as models
from models.ultralytics.train.dataset_preparation import serialize_labels, _target
from tests.core.trainer.test_training_plan import intent_values, wire_from_values


def create_training_plan(**values):
    return training_plan_from_dict(wire_from_values(values))


class ExecutionTargetTests(unittest.TestCase):
    def test_exact_thirty_resources_and_task_binding(self):
        found = set()
        for model in models.enumerate_ultralytics_model_targets():
            target = models.resolve_model_target(model)
            suffix = "-seg" if model.architecture_head == "instance_segment" else ""
            self.assertEqual(target.resource_name, model.model_family + model.model_scale + suffix + ".pt")
            plan = create_training_plan(**intent_values(head=model.architecture_head,
                family=model.model_family, scale=model.model_scale))
            _target(plan.to_dict(), model.architecture_head)
            segment = model.architecture_head == "instance_segment"
            annotation = self.annotation(segment=segment)
            encoded = serialize_labels(plan, annotation, {"crack": 0})
            self.assertEqual(serialize_labels(plan, annotation, {"crack": 0}), encoded)
            row = encoded.decode().split()
            self.assertEqual(row[0], "0")
            expected = ([.1, .1, .5, .1, .5, .5, .1, .5] if segment else [.3, .3, .4, .4])
            self.assertEqual(len(row) - 1, len(expected))
            for actual, coordinate in zip(map(float, row[1:]), expected):
                self.assertAlmostEqual(actual, coordinate, places=12)
            found.add(target.resource_name)
        self.assertEqual(len(found), 30)
        for family in ("YOLO11", "yolo11n.pt", "../yolov8", "http://weights", "yolo12"):
            with self.subTest(family=family), self.assertRaises(ValueError):
                models.create_ultralytics_model_identity(model_family=family, model_scale="n", architecture_head="detect")

    def annotation(self, *, segment):
        return {"image": {"encoded_format": "PNG", "exif_orientation": 1, "width": 40, "height": 20},
                "coordinate_frame": "exif_transposed_pixels", "semantics": {
                    "boxes": [] if segment else [{"label": "crack", "instance_id": 1, "geometry": [4, 2, 20, 10]}],
                    "polygons": [{"label": "crack", "instance_id": 1,
                                  "geometry": [[4, 2], [20, 2], [20, 10], [4, 10]]}] if segment else []}}

    def test_inverse_detection_and_polygon_coordinates(self):
        for segment in (False, True):
            plan = create_training_plan(**intent_values(head="instance_segment" if segment else "detect"))
            annotation = self.annotation(segment=segment)
            before = copy.deepcopy(annotation)
            row = serialize_labels(plan, annotation, {"crack": 0}).decode().split()
            self.assertEqual(row[0], "0")
            values = list(map(float, row[1:]))
            if segment:
                points = [[values[i] * 40, values[i+1] * 20] for i in range(0, len(values), 2)]
                self.assertEqual(points, annotation["semantics"]["polygons"][0]["geometry"])
            else:
                x, y, w, h = values
                for actual, expected in zip([(x-w/2)*40, (y-h/2)*20, (x+w/2)*40, (y+h/2)*20], [4, 2, 20, 10]):
                    self.assertAlmostEqual(actual, expected, places=12)
            self.assertEqual(annotation, before)

    def test_masks_groups_invalid_and_ambiguous_geometry_rejected(self):
        plan = create_training_plan(**intent_values(head="instance_segment"))
        valid = self.annotation(segment=True)
        mutations = []
        for ring in ([[0, 0], [1, 1], [2, 2]], [[0, 0], [50, 0], [0, 2]],
                     [[0, 0], [float("nan"), 1], [0, 2]], [[0, 0], [2, 2], [0, 2], [2, 0]]):
            bad = copy.deepcopy(valid)
            bad["semantics"]["polygons"][0]["geometry"] = ring
            mutations.append(bad)
        unrelated_box = self.annotation(segment=False)["semantics"]["boxes"][0] | {"instance_id": 2}
        for key, value in (("coco_instance_groups", [{"rings": []}]), ("mask", b"mask"),
                           ("boxes", [unrelated_box])):
            bad = copy.deepcopy(valid); bad["semantics"][key] = value; mutations.append(bad)
        for bad in mutations:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                serialize_labels(plan, bad, {"crack": 0})

    def test_segmentation_preserves_paired_polygon_and_rejects_mismatched_box(self):
        plan = create_training_plan(**intent_values(head="instance_segment"))
        annotation = self.annotation(segment=True)
        expected = serialize_labels(plan, annotation, {"crack": 0})
        box = self.annotation(segment=False)["semantics"]["boxes"][0]
        annotation["semantics"]["boxes"] = [box]
        self.assertEqual(serialize_labels(plan, annotation, {"crack": 0}), expected)
        box["geometry"][2] += 1
        with self.assertRaises(ValueError):
            serialize_labels(plan, annotation, {"crack": 0})
