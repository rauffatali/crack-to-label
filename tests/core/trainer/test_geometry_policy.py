"""Literal wire, vector grammar, exact predicates and purity regressions."""

import ast
from collections import UserList
from dataclasses import FrozenInstanceError, fields
from decimal import Decimal
from fractions import Fraction
import json
import math
from pathlib import Path
import unittest
from unittest.mock import patch

from core.trainer import geometry_policy as module
from core.trainer import task_identity as tasks
from tests.core.trainer.test_model_identity import check_no_effects, run_script


POLICIES = (
    "detection_boxes_and_polygon_envelopes", "instance_polygons_only", "semantic_geometry_deferred",
)
SOURCES = (
    "box_xyxy", "polygon_ring", "polygon_group", "binary_mask", "semantic_mask",
    "instance_mask", "instance_rgb_mask", "coco_rle", "point_prompt", "open_polyline",
)
JSONS = (
    '{"policy_kind":"detection_boxes_and_polygon_envelopes","schema_version":1}',
    '{"policy_kind":"instance_polygons_only","schema_version":1}',
    '{"policy_kind":"semantic_geometry_deferred","schema_version":1}',
)
META = dict(coordinate_frame="exif_transposed_pixels", image_width=10, image_height=10)
BOX = (0, 0, 4, 3)
RING = ((0, 0), (4, 0), (0, 3))
OTHER_RING = ((5, 1), (9, 1), (9, 7))
BOX_RESULT = ("axis_aligned_box", (0.0, 0.0, 4.0, 3.0), "preserve")
RING_RESULT = ("instance_polygon", ((0.0, 0.0), (4.0, 0.0), (0.0, 3.0)), "preserve")
ERRORS = {
    "invalid_training_geometry_policy": "The training geometry policy is invalid.",
    "unsupported_training_geometry_policy_schema": "The training geometry policy schema is unsupported.",
    "unsupported_training_geometry_policy": "The training geometry policy is unsupported.",
    "training_geometry_policy_task_mismatch": "The geometry policy and training task are incompatible.",
    "unsupported_training_source_geometry": "The source geometry kind is unsupported.",
    "forbidden_training_geometry_conversion": "The geometry conversion is forbidden.",
    "deferred_training_geometry_conversion": "The geometry conversion is deferred.",
    "invalid_training_geometry_metadata": "The immutable image metadata is invalid.",
    "invalid_training_source_geometry": "The source geometry is invalid.",
    "ambiguous_training_geometry_representations": "The annotation geometry representations are ambiguous.",
}


class String(str):
    pass


class Integer(int):
    pass


class Float(float):
    pass


class List(list):
    pass


class Tuple(tuple):
    pass


class Dictionary(dict):
    pass


class Opaque:
    def forbidden(self, *args, **kwargs):
        raise AssertionError("Blocked geometry was inspected.")
    __iter__ = __len__ = __bool__ = __getitem__ = __float__ = __int__ = __repr__ = forbidden


class TrainingGeometryPolicyTests(unittest.TestCase):
    def test_disjoint_edge_pairs_do_not_require_exact_intersection_predicates(self):
        # A long simple rectangle with many collinear forward vertices.
        ring = tuple((x, 0) for x in range(80)) + tuple((x, 10) for x in range(79, -1, -1))
        with patch.object(module, "_intersect", wraps=module._intersect) as intersect:
            module._validate_ring(ring, 80, 10)
        self.assertEqual(intersect.call_count, 0)

    def test_intersection_diagnostic_identifies_edges_without_changing_error_code(self):
        ring = ((0, 0), (6, 6), (0, 6), (4, 0))
        with self.assertRaises(module.TrainingGeometryPolicyError) as caught:
            module._validate_ring(ring, 10, 10)
        self.assertEqual(caught.exception.code, "invalid_training_source_geometry")
        self.assertIn("edges 1 and 3", caught.exception.detail)

    def build(self, index=0):
        return module.create_training_geometry_policy(policy_kind=POLICIES[index])

    def wire(self, **changes):
        return {"schema_version": 1, "policy_kind": POLICIES[0], **changes}

    def reject(self, callback, code="invalid_training_geometry_policy"):
        with self.assertRaises(module.TrainingGeometryPolicyError) as caught:
            callback()
        self.assertEqual(caught.exception.code, code)
        self.assertEqual(str(caught.exception), ERRORS[code])

    def bad_geometry(self, kind, value, **kwargs):
        self.reject(lambda: self.convert(kind, value, **kwargs), "invalid_training_source_geometry")

    def convert(self, kind="box_xyxy", geometry=BOX, policy=None, **metadata):
        return module.convert_training_geometry(self.build() if policy is None else policy,
                                               source_kind=kind, geometry=geometry, **{**META, **metadata})

    def collection(self, units, policy=None, **metadata):
        return module.convert_training_geometry_collection(self.build() if policy is None else policy,
                                                          source_geometries=units, **{**META, **metadata})

    def forged(self, **changes):
        value = object.__new__(module.TrainingGeometryPolicy)
        for name, item in self.wire(**changes).items():
            object.__setattr__(value, name, item)
        return value

    def vector_type(self, value):
        self.assertIs(type(value), tuple)
        for item in value:
            if type(item) is tuple:
                self.vector_type(item)
            else:
                self.assertIs(type(item), float)

    def test_public_constants_have_exact_literal_values_and_order(self):
        self.assertIs(type(module.TRAINING_GEOMETRY_POLICY_SCHEMA_VERSION), int)
        self.assertEqual(module.TRAINING_GEOMETRY_POLICY_SCHEMA_VERSION, 1)
        expected = (
            (module.TRAINING_GEOMETRY_POLICY_KINDS, (
                "detection_boxes_and_polygon_envelopes", "instance_polygons_only", "semantic_geometry_deferred")),
            (module.TRAINING_SOURCE_GEOMETRY_KINDS, (
                "box_xyxy", "polygon_ring", "polygon_group", "binary_mask", "semantic_mask",
                "instance_mask", "instance_rgb_mask", "coco_rle", "point_prompt", "open_polyline")),
            (module.TRAINING_GEOMETRY_CONVERSION_BEHAVIORS, ("preserve", "lossy_envelope", "reject", "defer")),
        )
        for actual, literal in expected:
            self.assertIs(type(actual), tuple)
            self.assertEqual(actual, literal)
            self.assertTrue(all(type(s) is str for s in actual))
        self.assertFalse(hasattr(module, "TRAINING_TARGET_GEOMETRY_KINDS"))

    def test_schema_requires_exact_builtin_integer(self):
        for value in (True, False, 1.0, "1", None, Integer(1)):
            with self.subTest(value=value):
                self.reject(lambda: module.training_geometry_policy_from_dict(self.wire(schema_version=value)))

    def test_schema_integer_bound(self):
        for value in (-10_000_000_000, 10_000_000_000, 10 ** 100):
            self.reject(lambda: module.TrainingGeometryPolicy(value, POLICIES[0]))
        for value in (-9_999_999_999, 9_999_999_999):
            self.reject(lambda: module.TrainingGeometryPolicy(value, POLICIES[0]),
                        "unsupported_training_geometry_policy_schema")

    def test_unsupported_schema(self):
        for schema in (0, -1, 2):
            self.reject(lambda: module.training_geometry_policy_from_dict(self.wire(schema_version=schema)),
                        "unsupported_training_geometry_policy_schema")

    def test_policy_kind_requires_exact_builtin_string(self):
        for value in (None, 1, True, [], b"instance_polygons_only", String(POLICIES[0])):
            self.reject(lambda: module.create_training_geometry_policy(policy_kind=value))

    def test_policy_kind_syntax(self):
        for value in ("", "UPPER", " leading", "trailing ", "with-hyphen", "é", "a0", "a" * 65):
            self.reject(lambda: module.create_training_geometry_policy(policy_kind=value))
        for value in ("a", "_", "a" * 64):
            self.reject(lambda: module.create_training_geometry_policy(policy_kind=value),
                        "unsupported_training_geometry_policy")

    def test_unknown_policy_kind(self):
        self.reject(lambda: module.create_training_geometry_policy(policy_kind="future_policy"),
                    "unsupported_training_geometry_policy")

    def test_frozen_slotted_and_non_subclassable(self):
        value = self.build()
        self.assertFalse(hasattr(value, "__dict__"))
        self.assertEqual(value.__slots__, ("schema_version", "policy_kind"))
        with self.assertRaises(FrozenInstanceError):
            value.policy_kind = POLICIES[1]
        with self.assertRaises(FrozenInstanceError):
            del value.schema_version
        with self.assertRaises(TypeError):
            type("Child", (module.TrainingGeometryPolicy,), {})

    def test_every_export_revalidates_forged_policy(self):
        for name, value, code in (("schema_version", True, "invalid_training_geometry_policy"),
                                  ("schema_version", 2, "unsupported_training_geometry_policy_schema"),
                                  ("policy_kind", "future", "unsupported_training_geometry_policy")):
            policy = self.forged(**{name: value})
            for method in (policy.to_dict, policy.to_json):
                self.reject(method, code)

    def test_missing_slots_fail_without_defaults(self):
        for field in ("schema_version", "policy_kind"):
            value = self.forged()
            object.__delattr__(value, field)
            for callback in (value.to_dict, value.to_json,
                             lambda: module.geometry_conversion_behavior(value, "box_xyxy"),
                             lambda: self.convert(policy=value), lambda: self.collection([], policy=value),
                             lambda: module.validate_training_geometry_policy_task(value, None)):
                self.reject(callback)

    def test_no_extra_authority_fields(self):
        self.assertEqual(tuple(f.name for f in fields(module.TrainingGeometryPolicy)),
                         ("schema_version", "policy_kind"))
        with self.assertRaises(TypeError):
            module.TrainingGeometryPolicy()
        with self.assertRaises(TypeError):
            module.create_training_geometry_policy()
        for extra in ("task", "provider", "image_width", "path", "can_train"):
            self.reject(lambda: module.training_geometry_policy_from_dict({**self.wire(), extra: None}))

    def test_no_standalone_digest(self):
        value = self.build()
        for name in ("digest", "policy_id", "policy_digest", "domain", "semantic_payload"):
            self.assertFalse(hasattr(value, name))
            self.reject(lambda: module.training_geometry_policy_from_dict({**self.wire(), name: "x"}))

    def test_api_specific_error_precedence_with_simultaneous_defects(self):
        invalid = self.forged(schema_version=True)
        for callback in (
            lambda: module.geometry_conversion_behavior(invalid, "unknown"),
            lambda: self.convert("unknown", None, policy=invalid, image_width=False),
            lambda: self.collection(None, policy=invalid, image_width=False),
            lambda: module.validate_training_geometry_policy_task(invalid, None),
        ):
            self.reject(callback)
        self.reject(lambda: module.training_geometry_policy_from_dict(self.wire(schema_version=2, policy_kind=None)))
        self.reject(lambda: module.training_geometry_policy_from_dict(self.wire(schema_version=2, policy_kind="future")),
                    "unsupported_training_geometry_policy_schema")
        self.reject(lambda: module.training_geometry_policy_from_json(
            '{"schema_version":2,"policy_kind":"future","schema_version":2}'))
        self.reject(lambda: self.convert("unknown", None, coordinate_frame="bad"),
                    "invalid_training_geometry_metadata")
        self.reject(lambda: self.collection(None, image_width=False), "invalid_training_geometry_metadata")
        for blocked in ("point_prompt", "binary_mask"):
            self.reject(lambda: self.collection([(blocked, Opaque()), ("unknown", None)]),
                        "unsupported_training_source_geometry")
        for policy in (self.build(), self.build(1)):
            for polygon in ("polygon_ring", "polygon_group"):
                self.reject(lambda: self.collection([("box_xyxy", None), (polygon, Opaque())], policy=policy),
                            "ambiguous_training_geometry_representations")
        self.reject(lambda: self.collection([("polygon_ring", []), ("binary_mask", Opaque())]),
                    "invalid_training_source_geometry")
        self.reject(lambda: self.collection([("binary_mask", Opaque()), ("polygon_ring", [])]),
                    "deferred_training_geometry_conversion")
        self.reject(lambda: self.collection([("box_xyxy", None), ("polygon_ring", None)], policy=self.build(2)),
                    "deferred_training_geometry_conversion")
        for callback in (lambda: module.geometry_conversion_behavior(self.build(), "unknown"),
                         lambda: self.convert("unknown", []),
                         lambda: self.collection([("unknown", []), ("point_prompt", Opaque())])):
            self.reject(callback, "unsupported_training_source_geometry")
        with self.assertRaises(tasks.TrainingTaskIdentityError):
            module.validate_training_geometry_policy_task(self.build(), object())

    def test_dict_exact_keys(self):
        for value in ({}, {"schema_version": 1}, {"policy_kind": POLICIES[0]}, {**self.wire(), "extra": 1}):
            self.reject(lambda: module.training_geometry_policy_from_dict(value))

    def test_dict_requires_exact_builtin_type(self):
        for value in (Dictionary(self.wire()), list(self.wire().items()), None, self.build(), "{}"):
            self.reject(lambda: module.training_geometry_policy_from_dict(value))

    def test_dict_requires_builtin_string_keys(self):
        for value in ({String("schema_version"): 1, "policy_kind": POLICIES[0]}, {1: 1, "policy_kind": POLICIES[0]}):
            self.reject(lambda: module.training_geometry_policy_from_dict(value))

    def test_dict_roundtrip_all_policy_kinds(self):
        for index, kind in enumerate(POLICIES):
            value = self.build(index)
            self.assertEqual(value.to_dict(), {"schema_version": 1, "policy_kind": kind})
            self.assertEqual(module.training_geometry_policy_from_dict(value.to_dict()), value)

    def test_literal_canonical_json_all_policy_kinds(self):
        for index, literal in enumerate(JSONS):
            actual = self.build(index).to_json()
            self.assertIs(type(actual), str)
            self.assertEqual(actual, literal)
            self.assertFalse(actual.endswith("\n"))

    def test_json_str_bytes_roundtrip(self):
        for index, literal in enumerate(JSONS):
            for value in (literal, literal.encode("utf-8")):
                self.assertEqual(module.training_geometry_policy_from_json(value), self.build(index))
        for value in (String(JSONS[0]), bytearray(JSONS[0].encode()), None):
            self.reject(lambda: module.training_geometry_policy_from_json(value))

    def test_json_4096_4097_byte_boundary(self):
        exact = JSONS[0] + " " * (4096 - len(JSONS[0]))
        for value in (exact, exact.encode()):
            self.assertEqual(module.training_geometry_policy_from_json(value), self.build())
        for value in (exact + " ", (exact + " ").encode()):
            self.reject(lambda: module.training_geometry_policy_from_json(value))

    def test_json_multibyte_byte_budget(self):
        value = '{"policy_kind":"' + "é" * 2040 + '","schema_version":1}'
        self.assertLess(len(value), 4096)
        self.assertGreater(len(value.encode()), 4096)
        with patch.object(module.json, "loads", side_effect=AssertionError("Parser entered")):
            self.reject(lambda: module.training_geometry_policy_from_json(value))

    def test_json_depth_one_and_quoted_braces(self):
        for text in ('{"schema_version":1,"policy_kind":{"x":1}}', '[[]]', "[" * 2000 + "]" * 2000):
            with patch.object(module.json, "loads", side_effect=AssertionError("Parser entered")):
                self.reject(lambda: module.training_geometry_policy_from_json(text))
        value = '{"schema_version":1,"policy_kind":"[{}]\\\"\\\\"}'
        with patch.object(module.json, "loads", wraps=json.loads) as parse:
            self.reject(lambda: module.training_geometry_policy_from_json(value))
            self.assertEqual(parse.call_count, 1)

    def test_json_duplicate_keys(self):
        for text in ('{"schema_version":1,"schema_version":1,"policy_kind":"instance_polygons_only"}',
                     '{"schema_version":1,"policy_kind":"instance_polygons_only","policy_kind":"instance_polygons_only"}'):
            self.reject(lambda: module.training_geometry_policy_from_json(text))

    def test_json_bom_rejected(self):
        for value in ("\ufeff" + JSONS[0], b"\xef\xbb\xbf" + JSONS[0].encode()):
            self.reject(lambda: module.training_geometry_policy_from_json(value))

    def test_json_invalid_utf8(self):
        for value in (b"\xff", b"\xc0\xaf", b"\xed\xa0\x80", b"\xf0\x80\x80\x80"):
            self.reject(lambda: module.training_geometry_policy_from_json(value))

    def test_json_raw_and_escaped_surrogates(self):
        for value in ("\ud800", "\udfff", '{"policy_kind":"\\ud800","schema_version":1}',
                      '{"\\udfff":1,"schema_version":1,"policy_kind":"instance_polygons_only"}'):
            self.reject(lambda: module.training_geometry_policy_from_json(value))

    def test_json_float_and_nonfinite_tokens_rejected(self):
        for token in ("1.0", "1e0", "1E+0", "NaN", "Infinity", "-Infinity"):
            self.reject(lambda: module.training_geometry_policy_from_json(
                '{"schema_version":' + token + ',"policy_kind":"instance_polygons_only"}'))

    def test_json_integer_token_cap(self):
        for token in ("10000000000", "-10000000000", "9" * 100):
            self.reject(lambda: module.training_geometry_policy_from_json(
                '{"schema_version":' + token + ',"policy_kind":"instance_polygons_only"}'))
        for token in ("9999999999", "-9999999999"):
            self.reject(lambda: module.training_geometry_policy_from_json(
                '{"schema_version":' + token + ',"policy_kind":"instance_polygons_only"}'),
                "unsupported_training_geometry_policy_schema")

    def test_json_malformed_trailing_and_top_level_shape(self):
        for value in ("", "{", "[]", "null", "1", '"x"', JSONS[0] + " true", "{'x':1}"):
            self.reject(lambda: module.training_geometry_policy_from_json(value))

    def test_aliases_defaults_coercion_and_case_folding_rejected(self):
        for value in ("detect", "instance", "semantic", "Instance_Polygons_Only", "instance_polygons_only "):
            code = "unsupported_training_geometry_policy" if value in ("detect", "instance", "semantic") else "invalid_training_geometry_policy"
            self.reject(lambda: module.create_training_geometry_policy(policy_kind=value), code)
        for value in ({"schema": 1, "kind": POLICIES[0]}, {"policy_kind": POLICIES[0]}, self.wire(schema_version="1")):
            self.reject(lambda: module.training_geometry_policy_from_dict(value))

    def test_unexpected_json_programmer_errors_propagate(self):
        for exception in (RuntimeError("bug"), TypeError("bug"), RecursionError("bug")):
            with patch.object(module.json, "loads", side_effect=exception):
                with self.assertRaises(type(exception)):
                    module.training_geometry_policy_from_json(JSONS[0])

    def test_detection_policy_task_binding(self):
        self.assertIsNone(module.validate_training_geometry_policy_task(self.build(), tasks.create_training_task_identity("object_detection")))

    def test_instance_policy_task_binding(self):
        self.assertIsNone(module.validate_training_geometry_policy_task(self.build(1), tasks.create_training_task_identity("instance_segmentation")))

    def test_semantic_deferred_policy_task_binding(self):
        self.assertIsNone(module.validate_training_geometry_policy_task(self.build(2), tasks.create_training_task_identity("semantic_segmentation")))

    def test_task_requires_exact_identity_type(self):
        class Child(tasks.TrainingTaskIdentity):
            pass
        task = tasks.create_training_task_identity("object_detection")
        for value in (None, task.to_dict(), Child(**task.to_dict())):
            with self.assertRaises(tasks.TrainingTaskIdentityError) as caught:
                module.validate_training_geometry_policy_task(self.build(), value)
            self.assertEqual(caught.exception.code, "invalid_training_task_identity")

    def test_task_identity_digest_and_schema_revalidated(self):
        for field, value, code in (("schema_version", 2, "unsupported_training_task_schema"),
                                   ("task_digest", "0" * 64, "training_task_digest_mismatch"),
                                   ("task_id", None, "invalid_training_task_identity")):
            task = tasks.create_training_task_identity("object_detection")
            object.__setattr__(task, field, value)
            with self.assertRaises(tasks.TrainingTaskIdentityError) as caught:
                module.validate_training_geometry_policy_task(self.build(), task)
            self.assertEqual(caught.exception.code, code)
        task = tasks.create_training_task_identity("object_detection")
        object.__delattr__(task, "task_digest")
        with self.assertRaises(tasks.TrainingTaskIdentityError):
            module.validate_training_geometry_policy_task(self.build(), task)

    def test_task_exports_are_not_trusted(self):
        task = tasks.create_training_task_identity("object_detection")
        with patch.object(tasks.TrainingTaskIdentity, "to_dict", side_effect=AssertionError("Export trusted")):
            module.validate_training_geometry_policy_task(self.build(), task)
            object.__setattr__(task, "task_digest", "0" * 64)
            with self.assertRaises(tasks.TrainingTaskIdentityError):
                module.validate_training_geometry_policy_task(self.build(), task)

    def test_all_cross_task_policy_mismatches(self):
        names = ("object_detection", "instance_segmentation", "semantic_segmentation")
        for i in range(3):
            for j in range(3):
                if i != j:
                    self.reject(lambda: module.validate_training_geometry_policy_task(self.build(i), tasks.create_training_task_identity(names[j])),
                                "training_geometry_policy_task_mismatch")

    def test_full_three_task_source_matrix(self):
        rows = (
            ("preserve", "reject", "defer"),
            ("lossy_envelope", "preserve", "defer"),
            ("lossy_envelope", "defer", "defer"),
            ("defer", "defer", "defer"), ("defer", "defer", "defer"),
            ("defer", "defer", "defer"), ("defer", "defer", "defer"),
            ("defer", "defer", "defer"), ("reject", "reject", "reject"), ("reject", "reject", "reject"),
        )
        for source, row in zip(SOURCES, rows):
            for i, expected in enumerate(row):
                with self.subTest(source=source, policy=i):
                    actual = module.geometry_conversion_behavior(self.build(i), source)
                    self.assertIs(type(actual), str)
                    self.assertEqual(actual, expected)
                    if expected in ("reject", "defer"):
                        code = "forbidden_training_geometry_conversion" if expected == "reject" else "deferred_training_geometry_conversion"
                        self.reject(lambda: self.convert(source, Opaque(), policy=self.build(i)), code)
                        self.reject(lambda: self.collection([(source, Opaque())], policy=self.build(i)), code)

    def test_source_kind_exact_type_membership_and_alias_rejection(self):
        for value, code in ((None, "invalid_training_source_geometry"), (String("box_xyxy"), "invalid_training_source_geometry"),
                            (b"box_xyxy", "invalid_training_source_geometry"), ("box", "unsupported_training_source_geometry"),
                            ("BOX_XYXY", "unsupported_training_source_geometry"), ("box_xyxy ", "unsupported_training_source_geometry")):
            for callback in (lambda: module.geometry_conversion_behavior(self.build(), value),
                             lambda: self.convert(value), lambda: self.collection([(value, BOX)])):
                self.reject(callback, code)

    def test_semantic_conversion_deferred_even_for_empty_collection(self):
        for value in ([], (), [("box_xyxy", BOX)], [("polygon_ring", RING)]):
            self.reject(lambda: self.collection(value, policy=self.build(2)), "deferred_training_geometry_conversion")

    def test_no_filename_runtime_or_provider_inference(self):
        for value in ("sample.png", "sample.jpg", "ultralytics", "yolo", "mask", "polygon", "xywh"):
            self.reject(lambda: module.geometry_conversion_behavior(self.build(), value), "unsupported_training_source_geometry")
        for source in ("point_prompt", "open_polyline"):
            self.assertEqual(module.geometry_conversion_behavior(self.build(), source), "reject")
            self.reject(lambda: self.convert(source, RING), "forbidden_training_geometry_conversion")

    def test_box_identity_literal_result(self):
        self.assertEqual(self.convert(), ("axis_aligned_box", (0.0, 0.0, 4.0, 3.0), "preserve"))

    def test_fractional_box_coordinates_preserved(self):
        value = (0.125, 0.5, 4.25, 3.75)
        self.assertEqual(self.convert(geometry=value), ("axis_aligned_box", value, "preserve"))

    def test_exact_coordinate_frame_required(self):
        for value in ("pixels", "EXIF_TRANSPOSED_PIXELS", "exif_transposed_pixels ", String("exif_transposed_pixels"), None):
            for callback in (lambda: self.convert(coordinate_frame=value), lambda: self.collection([], coordinate_frame=value)):
                self.reject(callback, "invalid_training_geometry_metadata")

    def test_image_dimensions_require_positive_builtin_integers(self):
        for field in ("image_width", "image_height"):
            for value in (0, -1, True, 10.0, Integer(10), "10", None):
                for callback in (lambda: self.convert(**{field: value}), lambda: self.collection([], **{field: value})):
                    self.reject(callback, "invalid_training_geometry_metadata")
        self.assertEqual(self.convert(image_width=10 ** 400), BOX_RESULT)

    def test_bounds_include_zero_and_image_extent_edges(self):
        self.assertEqual(self.convert(geometry=(0, 0, 10, 10))[1], (0.0, 0.0, 10.0, 10.0))
        self.assertEqual(self.convert("polygon_ring", ((0, 0), (10, 0), (0, 10)))[1], (0.0, 0.0, 10.0, 10.0))

    def test_negative_and_out_of_bounds_coordinates_rejected(self):
        for value in ((-0.1, 0, 4, 3), (0, 0, 11, 3), (0, -1, 4, 3), (0, 0, 4, 11)):
            self.bad_geometry("box_xyxy", value)
        for point in ((-1, 0), (11, 0), (0, -1), (0, 11)):
            self.bad_geometry("polygon_ring", (point, (4, 0), (0, 3)))

    def test_zero_area_box_rejected(self):
        for value in ((0, 0, 0, 3), (0, 0, 4, 0)):
            self.bad_geometry("box_xyxy", value)

    def test_reversed_box_coordinates_rejected(self):
        for value in ((4, 0, 0, 3), (0, 3, 4, 0)):
            self.bad_geometry("box_xyxy", value)

    def test_polygon_identity_literal_result(self):
        self.assertEqual(self.convert("polygon_ring", RING, policy=self.build(1)), RING_RESULT)

    def test_polygon_start_and_winding_are_preserved(self):
        for ring in (RING, RING[1:] + RING[:1], tuple(reversed(RING))):
            self.assertEqual(self.convert("polygon_ring", ring, policy=self.build(1))[1],
                             tuple(tuple(float(c) for c in p) for p in ring))

    def test_duplicate_closing_vertex_rejected(self):
        self.bad_geometry("polygon_ring", RING + (RING[0],))

    def test_polygon_requires_three_distinct_vertices(self):
        for value in ([], [(0, 0)], [(0, 0), (1, 1)], [(0, 0), (1, 1), (0, 0)]):
            self.bad_geometry("polygon_ring", value)

    def test_zero_area_polygon_rejected(self):
        self.bad_geometry("polygon_ring", ((0, 0), (1, 1), (2, 2)))

    def test_self_intersecting_polygon_rejected(self):
        for ring in (((0, 0), (4, 4), (0, 4), (4, 0)),
                     ((0, 0), (5, 4), (0, 4), (4, 0))):
            self.bad_geometry("polygon_ring", ring)

    def test_nonadjacent_touch_and_edge_overlap_rejected(self):
        rings = (
            ((0, 0), (4, 0), (4, 4), (2, 0), (0, 4)),
            ((0, 0), (4, 0), (2, 0), (4, 4), (0, 4)),
            ((0, 0), (4, 0), (4, 4), (1, 0), (3, 0), (0, 4)),
        )
        for ring in rings:
            self.bad_geometry("polygon_ring", ring)

    def test_repeated_interior_vertex_rejected(self):
        self.bad_geometry("polygon_ring", ((0, 0), (4, 0), (4, 4), (4, 0), (0, 4)))

    def test_valid_collinear_boundary_vertices_preserved(self):
        ring = ((0, 0), (2, 0), (4, 0), (4, 4), (0, 4))
        result = self.convert("polygon_ring", ring, policy=self.build(1))
        self.assertEqual(result[1], ((0.0, 0.0), (2.0, 0.0), (4.0, 0.0), (4.0, 4.0), (0.0, 4.0)))
        self.assertEqual(self.convert("polygon_ring", tuple(reversed(ring)))[1], (0.0, 0.0, 4.0, 4.0))

    def test_concave_polygon_envelope_literal_result(self):
        ring = ((1, 1), (7, 1), (7, 7), (4, 3), (1, 7))
        self.assertEqual(self.convert("polygon_ring", ring), ("axis_aligned_box", (1.0, 1.0, 7.0, 7.0), "lossy_envelope"))

    def test_polygon_envelope_always_declared_lossy(self):
        ring = ((0, 0), (4, 0), (4, 3), (0, 3))
        self.assertEqual(self.convert("polygon_ring", ring), ("axis_aligned_box", (0.0, 0.0, 4.0, 3.0), "lossy_envelope"))

    def test_group_envelope_uses_every_ring(self):
        self.assertEqual(self.convert("polygon_group", (RING, OTHER_RING)),
                         ("axis_aligned_box", (0.0, 0.0, 9.0, 7.0), "lossy_envelope"))

    def test_group_envelope_invariant_to_ring_order(self):
        group = [RING, OTHER_RING, RING]
        original = list(group)
        self.assertEqual(self.convert("polygon_group", group), self.convert("polygon_group", list(reversed(group))))
        self.assertEqual(group, original)
        self.assertEqual(len(group), 3)
        self.assertEqual(self.convert("polygon_group", [RING, RING])[1], (0.0, 0.0, 4.0, 3.0))

    def test_group_exact_nested_grammar_and_one_ring_projection_boundary(self):
        for outer in (list, tuple):
            group = outer([list(RING), tuple(list(p) for p in OTHER_RING)])
            self.assertEqual(self.convert("polygon_group", group)[1], (0.0, 0.0, 9.0, 7.0))
        for group in ([], (), [RING], (RING,), [RING, []], List([RING, OTHER_RING]),
                      Tuple((RING, OTHER_RING)), {"rings": [RING, OTHER_RING]}, [RING, List(OTHER_RING)]):
            self.bad_geometry("polygon_group", group)
        self.assertEqual(self.convert("polygon_ring", RING)[2], "lossy_envelope")
        self.reject(lambda: self.convert("polygon_group", [RING], policy=self.build(1)), "deferred_training_geometry_conversion")

    def test_box_to_instance_polygon_forbidden(self):
        self.assertEqual(module.geometry_conversion_behavior(self.build(1), "box_xyxy"), "reject")
        for geometry in (BOX, [], Opaque()):
            self.reject(lambda: self.convert("box_xyxy", geometry, policy=self.build(1)), "forbidden_training_geometry_conversion")
            self.reject(lambda: self.collection([("box_xyxy", geometry)], policy=self.build(1)), "forbidden_training_geometry_conversion")

    def test_all_native_raster_and_rle_kinds_deferred(self):
        for source in ("binary_mask", "semantic_mask", "instance_mask", "instance_rgb_mask", "coco_rle"):
            for i in range(3):
                self.assertEqual(module.geometry_conversion_behavior(self.build(i), source), "defer")
                self.reject(lambda: self.convert(source, Opaque(), policy=self.build(i)), "deferred_training_geometry_conversion")
                self.reject(lambda: self.collection([(source, Opaque())], policy=self.build(i)), "deferred_training_geometry_conversion")

    def test_hole_roles_and_unrecognized_topology_rejected(self):
        for source, geometry in (("polygon_ring", {"shell": RING, "holes": []}),
                                 ("polygon_group", {"rings": [RING, OTHER_RING], "roles": ["shell", "hole"]}),
                                 ("polygon_group", [("shell", RING), ("hole", OTHER_RING)])):
            self.bad_geometry(source, geometry)
        nested = (((0, 0), (9, 0), (9, 9), (0, 9)), ((2, 2), (3, 2), (2, 3)))
        self.assertEqual(self.convert("polygon_group", nested)[1], (0.0, 0.0, 9.0, 9.0))

    def test_integer_coordinates_require_exact_binary64_conversion(self):
        for value in (2 ** 53 + 1, 10 ** 400):
            self.bad_geometry("box_xyxy", (0, 0, value, 3), image_width=10 ** 401)
            self.bad_geometry("polygon_ring", ((0, 0), (value, 0), (0, 3)), image_width=10 ** 401)
        result = self.convert(geometry=(0, 0, 2 ** 100, 3), image_width=2 ** 100)
        self.assertEqual(result[1][2], float(2 ** 100))

    def test_geometry_coordinate_types_and_nonfinite_values(self):
        for value in (True, False, Integer(1), Float(1), Decimal(1), Fraction(1), "1", None,
                      float("nan"), float("inf"), -float("inf")):
            self.bad_geometry("box_xyxy", (0, 0, value, 3))
            self.bad_geometry("polygon_ring", ((0, 0), (value, 0), (0, 3)))

    def test_box_exact_container_and_coordinate_grammar(self):
        for value in (list(BOX), tuple(BOX)):
            self.assertEqual(self.convert(geometry=value), BOX_RESULT)
        for value in ([], (), BOX[:3], BOX + (5,), List(BOX), Tuple(BOX), UserList(BOX),
                      iter(BOX), range(4), {"box": BOX}):
            self.bad_geometry("box_xyxy", value)
        with self.assertRaises(TypeError):
            module.convert_training_geometry(self.build(), "box_xyxy", BOX, **META)
        with self.assertRaises(TypeError):
            module.convert_training_geometry(self.build(), source_kind="box_xyxy", geometry=BOX)

    def test_ring_exact_nested_container_grammar(self):
        for outer in (list, tuple):
            for point in (list, tuple):
                ring = outer(point(p) for p in RING)
                self.assertEqual(self.convert("polygon_ring", ring, policy=self.build(1)), RING_RESULT)
        self.assertEqual(self.convert("polygon_ring", [(0, 0), [4, 0], (0, 3)], policy=self.build(1)), RING_RESULT)
        for ring in (List(RING), Tuple(RING), UserList(RING), iter(RING),
                     [[0], [4, 0], [0, 3]], [[0, 0, 1], [4, 0], [0, 3]],
                     [List([0, 0]), [4, 0], [0, 3]], [Tuple((0, 0)), [4, 0], [0, 3]],
                     [iter((0, 0)), [4, 0], [0, 3]]):
            self.bad_geometry("polygon_ring", ring)

    def test_collection_exact_outer_and_unit_grammar(self):
        for outer in (list, tuple):
            for unit in (list, tuple):
                values = outer([unit(("box_xyxy", list(BOX))), unit(("box_xyxy", BOX))])
                self.assertEqual(self.collection(values), (BOX_RESULT, BOX_RESULT))
        for values in (List([]), Tuple(()), UserList([]), iter([]), {},
                       [List(["box_xyxy", BOX])], [Tuple(("box_xyxy", BOX))],
                       [()], [("box_xyxy",)], [("box_xyxy", BOX, None)]):
            self.reject(lambda: self.collection(values), "invalid_training_source_geometry")
        with self.assertRaises(TypeError):
            module.convert_training_geometry_collection(self.build(), [], **META)

    def test_polygon_only_detection_collection_converted(self):
        self.assertEqual(self.collection([("polygon_ring", RING), ("polygon_group", [RING, OTHER_RING])]),
                         (("axis_aligned_box", (0.0, 0.0, 4.0, 3.0), "lossy_envelope"),
                          ("axis_aligned_box", (0.0, 0.0, 9.0, 7.0), "lossy_envelope")))

    def test_detection_dual_representation_collection_rejected(self):
        for source in ("polygon_ring", "polygon_group"):
            self.reject(lambda: self.collection([("box_xyxy", BOX), (source, RING)]),
                        "ambiguous_training_geometry_representations")

    def test_instance_dual_representation_collection_rejected(self):
        for source in ("polygon_ring", "polygon_group"):
            self.reject(lambda: self.collection([(source, Opaque()), ("box_xyxy", Opaque())], policy=self.build(1)),
                        "ambiguous_training_geometry_representations")

    def test_collection_failure_is_atomic_without_dropping(self):
        for source, geometry, code in (("box_xyxy", [], "invalid_training_source_geometry"),
                                       ("point_prompt", Opaque(), "forbidden_training_geometry_conversion"),
                                       ("binary_mask", Opaque(), "deferred_training_geometry_conversion")):
            self.reject(lambda: self.collection([("box_xyxy", BOX), (source, geometry)]), code)

    def test_confirmed_empty_geometry_collection_stays_empty(self):
        for i in (0, 1):
            for values in ([], ()):
                self.assertEqual(self.collection(values, policy=self.build(i)), ())
        self.assertEqual(self.build().to_dict(), {"schema_version": 1, "policy_kind": POLICIES[0]})

    def test_duplicate_source_units_are_not_deduplicated(self):
        self.assertEqual(self.collection([("box_xyxy", BOX)] * 3), (BOX_RESULT,) * 3)
        self.assertEqual(self.collection([("polygon_ring", RING)] * 2, policy=self.build(1)), (RING_RESULT,) * 2)

    def test_input_unit_order_preserved_without_group_inference(self):
        units = [("polygon_ring", OTHER_RING), ["polygon_ring", list(RING)]]
        forward = self.collection(units, policy=self.build(1))
        self.assertEqual(forward[1], RING_RESULT)
        self.assertEqual(forward[0][1][0], (5.0, 1.0))
        self.assertEqual(self.collection(tuple(reversed(units)), policy=self.build(1)), tuple(reversed(forward)))

    def test_class_review_split_and_coverage_remain_caller_owned(self):
        for field in ("class_id", "approved", "split", "coverage", "sample_id"):
            with self.assertRaises(TypeError):
                module.convert_training_geometry(self.build(), source_kind="box_xyxy", geometry=BOX, **META, **{field: 1})
        self.assertEqual(self.convert(), BOX_RESULT)
        self.assertEqual(self.collection([]), ())

    def test_repeatability(self):
        for i in range(20):
            self.assertEqual(self.convert("polygon_group", [RING, OTHER_RING]),
                             ("axis_aligned_box", (0.0, 0.0, 9.0, 7.0), "lossy_envelope"))
            self.assertEqual(self.build().to_json(), JSONS[0])

    def test_distinct_hash_seed_processes(self):
        script = '''import json
from core.trainer.geometry_policy import create_training_geometry_policy, convert_training_geometry_collection
p=create_training_geometry_policy(policy_kind="detection_boxes_and_polygon_envelopes")
r=convert_training_geometry_collection(p,source_geometries=[("polygon_ring",[(0,0),(4,0),(0,3)])],coordinate_frame="exif_transposed_pixels",image_width=10,image_height=10)
print(json.dumps([p.to_json(),r],separators=(",",":")))
'''
        expected = '["{\\"policy_kind\\":\\"detection_boxes_and_polygon_envelopes\\",\\"schema_version\\":1}",[["axis_aligned_box",[0.0,0.0,4.0,3.0],"lossy_envelope"]]]\n'
        for seed in (17, 913):
            self.assertEqual(run_script(script, seed), expected)

    def test_exact_predicates_for_tiny_fractional_geometry(self):
        tiny = float.fromhex("0x0.0000000000001p-1022")
        ring = ((0.0, 0.0), (tiny, 0.0), (0.0, tiny))
        self.assertEqual(self.convert("polygon_ring", ring, policy=self.build(1))[1], ring)
        self.assertEqual(self.convert("polygon_ring", ring)[1], (0.0, 0.0, tiny, tiny))
        almost = ((1.0, 1.0), (2.0, 2.0), (3.0, math.nextafter(3.0, 4.0)))
        self.assertEqual(self.convert("polygon_ring", almost, policy=self.build(1))[1], almost)
        self.bad_geometry("polygon_ring", ((0.0, 0.0), (tiny, tiny), (0.0, tiny), (tiny, 0.0)))

    def test_negative_zero_normalized(self):
        result = self.convert(geometry=(-0.0, -0.0, 4, 3))
        self.assertEqual(result, BOX_RESULT)
        self.assertEqual(math.copysign(1, result[1][0]), 1)
        ring = ((-0.0, -0.0), (4, -0.0), (-0.0, 3))
        for point in self.convert("polygon_ring", ring, policy=self.build(1))[1]:
            for c in point:
                if c == 0:
                    self.assertEqual(math.copysign(1, c), 1)

    def test_source_geometry_and_metadata_unchanged(self):
        geometry = [list(p) for p in RING]
        original = json.dumps(geometry)
        metadata = dict(META)
        self.convert("polygon_ring", geometry, **metadata)
        self.assertEqual(json.dumps(geometry), original)
        self.assertEqual(metadata, META)
        units = [["polygon_ring", geometry], ["polygon_ring", geometry]]
        original = json.dumps(units)
        self.collection(units, policy=self.build(1))
        self.assertEqual(json.dumps(units), original)

    def test_outputs_detached_and_immutable(self):
        geometry = [list(p) for p in RING]
        output = self.collection([["polygon_ring", geometry]], policy=self.build(1))
        geometry[0][0] = 9
        geometry.append([8, 8])
        self.assertEqual(output, (RING_RESULT,))
        with self.assertRaises(TypeError):
            output[0][1][0][0] = 9
        exported = self.build().to_dict()
        exported["policy_kind"] = "bad"
        self.assertEqual(self.build().to_json(), JSONS[0])

    def test_success_result_exact_tuple_nesting_target_and_behavior_tokens(self):
        cases = (
            (self.convert(), ("axis_aligned_box", (0.0, 0.0, 4.0, 3.0), "preserve")),
            (self.convert("polygon_ring", RING), ("axis_aligned_box", (0.0, 0.0, 4.0, 3.0), "lossy_envelope")),
            (self.convert("polygon_group", [RING, OTHER_RING]), ("axis_aligned_box", (0.0, 0.0, 9.0, 7.0), "lossy_envelope")),
            (self.convert("polygon_ring", RING, policy=self.build(1)), RING_RESULT),
        )
        for actual, literal in cases:
            self.assertEqual(actual, literal)
            self.assertIs(type(actual), tuple)
            self.assertEqual(len(actual), 3)
            self.assertIs(type(actual[0]), str)
            self.assertIs(type(actual[2]), str)
            self.vector_type(actual[1])
        output = self.collection([("box_xyxy", BOX)])
        self.assertIs(type(output), tuple)
        self.assertEqual(output, (BOX_RESULT,))

    def test_import_ast_allowlist(self):
        tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                imported.add(node.module)
        self.assertEqual(imported, {"dataclasses", "fractions", "json", "math", "re", "types", "core.trainer.task_identity"})

    def test_fresh_import_without_runtime_or_framework_modules(self):
        script = '''import importlib.abc, sys
def forbidden(name):
 return name.split(".")[0] in {"models","ultralytics","torch","numpy","PIL","cv2","gui","fastapi","backend"} or name.startswith(("core.models","core.trainer.checkpoint","core.trainer.materialized","core.trainer.dataset"))
class Guard(importlib.abc.MetaPathFinder):
 def find_spec(self, fullname, path=None, target=None):
  if forbidden(fullname): raise AssertionError(fullname)
sys.meta_path.insert(0,Guard())
import core.trainer.geometry_policy
assert not any(forbidden(n) for n in sys.modules)
'''
        self.assertEqual(run_script(script), "")

    def test_no_io_network_process_environment_device_or_checkpoint_effects(self):
        def exercise(pure):
            for i, kind in enumerate(POLICIES):
                policy = pure.create_training_geometry_policy(policy_kind=kind)
                self.assertEqual(policy.to_json(), JSONS[i])
                self.assertEqual(pure.training_geometry_policy_from_json(JSONS[i]).to_dict(), policy.to_dict())
                self.assertEqual(pure.training_geometry_policy_from_dict(policy.to_dict()), policy)
                pure.validate_training_geometry_policy_task(policy, tasks.create_training_task_identity(
                    ("object_detection", "instance_segmentation", "semantic_segmentation")[i]))
                for source in SOURCES:
                    pure.geometry_conversion_behavior(policy, source)
            policy = pure.create_training_geometry_policy(policy_kind=POLICIES[0])
            self.assertEqual(pure.convert_training_geometry(policy, source_kind="polygon_group", geometry=[RING, OTHER_RING], **META)[1], (0.0, 0.0, 9.0, 7.0))
            self.assertEqual(pure.convert_training_geometry_collection(policy, source_geometries=[("box_xyxy", BOX)], **META), (BOX_RESULT,))
            self.assertEqual(pure.convert_training_geometry_collection(policy, source_geometries=[], **META), ())
        check_no_effects(self, "core.trainer.geometry_policy", exercise)

    def test_blocked_geometry_payloads_are_opaque_and_programmer_errors_propagate(self):
        for i, source, code in ((0, "point_prompt", "forbidden_training_geometry_conversion"),
                                (1, "box_xyxy", "forbidden_training_geometry_conversion"),
                                (1, "polygon_group", "deferred_training_geometry_conversion"),
                                (2, "polygon_ring", "deferred_training_geometry_conversion")):
            self.reject(lambda: self.convert(source, Opaque(), policy=self.build(i)), code)
            self.reject(lambda: self.collection([(source, Opaque())], policy=self.build(i)), code)
        with patch.object(module, "_validate_ring", side_effect=RuntimeError("programmer bug")):
            with self.assertRaisesRegex(RuntimeError, "programmer bug"):
                self.convert("polygon_ring", RING)
            with self.assertRaises(RuntimeError):
                self.collection([("polygon_ring", RING)])


if __name__ == "__main__":
    unittest.main()
