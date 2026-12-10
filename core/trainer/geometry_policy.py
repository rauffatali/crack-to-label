"""Pure vector conversion rules, independent of dataset and execution authority."""

from dataclasses import dataclass
from fractions import Fraction
import json
import math
import re
from types import MappingProxyType

from core.trainer.task_identity import (
    TrainingTaskIdentity, TrainingTaskIdentityError, training_task_identity_from_dict,
)


TRAINING_GEOMETRY_POLICY_SCHEMA_VERSION = 1
TRAINING_GEOMETRY_POLICY_KINDS = (
    "detection_boxes_and_polygon_envelopes",
    "instance_polygons_only",
    "semantic_geometry_deferred",
)
TRAINING_SOURCE_GEOMETRY_KINDS = (
    "box_xyxy", "polygon_ring", "polygon_group", "binary_mask", "semantic_mask",
    "instance_mask", "instance_rgb_mask", "coco_rle", "point_prompt", "open_polyline",
)
TRAINING_GEOMETRY_CONVERSION_BEHAVIORS = ("preserve", "lossy_envelope", "reject", "defer")

_FIELDS = ("schema_version", "policy_kind")
_TOKEN = re.compile(r"[a-z_]{1,64}")
_MAX_INTEGER = 9_999_999_999
_MESSAGES = MappingProxyType({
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
})


class TrainingGeometryPolicyError(ValueError):
    def __init__(self, code):
        super().__init__(_MESSAGES[code])
        self.code = code


def _error(code="invalid_training_geometry_policy", detail=None):
    error = TrainingGeometryPolicyError(code)
    if detail is not None:
        error.detail = detail
    raise error from None


def _validate_fields(schema, kind):
    if type(schema) is not int or not -_MAX_INTEGER <= schema <= _MAX_INTEGER:
        _error()
    if type(kind) is not str or _TOKEN.fullmatch(kind) is None:
        _error()
    if schema != 1:
        _error("unsupported_training_geometry_policy_schema")
    if kind not in TRAINING_GEOMETRY_POLICY_KINDS:
        _error("unsupported_training_geometry_policy")


def _stored_wire(policy):
    if type(policy) is not TrainingGeometryPolicy:
        _error()
    wire = {name: getattr(policy, name, None) for name in _FIELDS}
    _validate_fields(wire["schema_version"], wire["policy_kind"])
    return wire


@dataclass(frozen=True, slots=True)
class TrainingGeometryPolicy:
    schema_version: int
    policy_kind: str

    def __init_subclass__(cls, **kwargs):
        raise TypeError("Training geometry policies cannot be subclassed.")

    def __post_init__(self):
        _stored_wire(self)

    def to_dict(self):
        return _stored_wire(self)

    def to_json(self):
        return json.dumps(_stored_wire(self), ensure_ascii=False, allow_nan=False,
                          sort_keys=True, separators=(",", ":"))


def create_training_geometry_policy(*, policy_kind):
    return TrainingGeometryPolicy(1, policy_kind)


def training_geometry_policy_from_dict(value):
    if (type(value) is not dict or any(type(key) is not str for key in value)
            or value.keys() != frozenset(_FIELDS)):
        _error()
    return TrainingGeometryPolicy(**value)


def _json_pairs(items):
    result = {}
    for key, value in items:
        if key in result:
            _error()
        result[key] = value
    return result


def _json_integer(token):
    if len(token) - int(token.startswith("-")) > 10:
        _error()
    return int(token)


def _reject_number(_):
    _error()


def _check_json_depth(text):
    depth = 0
    quoted = escaped = False
    for char in text:
        if quoted:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                quoted = False
        elif char == '"':
            quoted = True
        elif char in "[{":
            depth += 1
            if depth > 1:
                _error()
        elif char in "]}":
            depth -= 1


def training_geometry_policy_from_json(value):
    if type(value) not in (str, bytes) or len(value) > 4096:
        _error()
    try:
        if type(value) is bytes:
            value = value.decode("utf-8")
        elif len(value.encode("utf-8")) > 4096:
            _error()
    except (UnicodeDecodeError, UnicodeEncodeError):
        _error()
    if value.startswith("\ufeff"):
        _error()
    _check_json_depth(value)
    try:
        parsed = json.loads(value, object_pairs_hook=_json_pairs, parse_int=_json_integer,
                            parse_float=_reject_number, parse_constant=_reject_number)
    except json.JSONDecodeError:
        _error()
    if type(parsed) is dict:
        for key, item in parsed.items():
            if any(0xD800 <= ord(c) <= 0xDFFF for c in key):
                _error()
            if type(item) is str and any(0xD800 <= ord(c) <= 0xDFFF for c in item):
                _error()
    return training_geometry_policy_from_dict(parsed)


def validate_training_geometry_policy_task(policy, task_identity):
    wire = _stored_wire(policy)
    if type(task_identity) is not TrainingTaskIdentity:
        raise TrainingTaskIdentityError("invalid_training_task_identity") from None
    task = training_task_identity_from_dict({
        name: getattr(task_identity, name, None)
        for name in ("schema_version", "task_kind", "task_id", "task_digest")
    })
    expected = ("object_detection", "instance_segmentation", "semantic_segmentation")[
        TRAINING_GEOMETRY_POLICY_KINDS.index(wire["policy_kind"])]
    if task.task_kind != expected:
        _error("training_geometry_policy_task_mismatch")


def _source_kind(kind):
    if type(kind) is not str:
        _error("invalid_training_source_geometry")
    if kind not in TRAINING_SOURCE_GEOMETRY_KINDS:
        _error("unsupported_training_source_geometry")


def _behavior(policy_kind, source_kind):
    if source_kind in ("point_prompt", "open_polyline"):
        return "reject"
    if policy_kind == "detection_boxes_and_polygon_envelopes":
        if source_kind == "box_xyxy":
            return "preserve"
        if source_kind in ("polygon_ring", "polygon_group"):
            return "lossy_envelope"
    elif policy_kind == "instance_polygons_only":
        if source_kind == "box_xyxy":
            return "reject"
        if source_kind == "polygon_ring":
            return "preserve"
    return "defer"


def geometry_conversion_behavior(policy, source_kind):
    wire = _stored_wire(policy)
    _source_kind(source_kind)
    return _behavior(wire["policy_kind"], source_kind)


def _metadata(frame, width, height):
    if type(frame) is not str or frame != "exif_transposed_pixels":
        _error("invalid_training_geometry_metadata")
    if type(width) is not int or width <= 0:
        _error("invalid_training_geometry_metadata")
    if type(height) is not int or height <= 0:
        _error("invalid_training_geometry_metadata")


def _container(value, length=None, minimum=None):
    if type(value) not in (list, tuple):
        _error("invalid_training_source_geometry")
    if ((length is not None and len(value) != length)
            or (minimum is not None and len(value) < minimum)):
        _error("invalid_training_source_geometry")


def _coordinate(value):
    if type(value) not in (int, float):
        _error("invalid_training_source_geometry")
    try:
        number = float(value)
    except OverflowError:
        _error("invalid_training_source_geometry")
    if not math.isfinite(number) or (type(value) is int and int(number) != value):
        _error("invalid_training_source_geometry")
    return 0.0 if number == 0 else number


def _ring_coordinates(value):
    _container(value, minimum=3)
    points = []
    for point in value:
        _container(point, length=2)
        points.append(tuple(_coordinate(c) for c in point))
    return tuple(points)


def _cross(a, b, c):
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _on_segment(a, b, p):
    return (_cross(a, b, p) == 0
            and min(a[0], b[0]) <= p[0] <= max(a[0], b[0])
            and min(a[1], b[1]) <= p[1] <= max(a[1], b[1]))


def _intersect(a, b, c, d):
    ab_c, ab_d, cd_a, cd_b = _cross(a, b, c), _cross(a, b, d), _cross(c, d, a), _cross(c, d, b)
    if any((_on_segment(a, b, c), _on_segment(a, b, d),
            _on_segment(c, d, a), _on_segment(c, d, b))):
        return True
    return ((ab_c > 0 > ab_d or ab_d > 0 > ab_c)
            and (cd_a > 0 > cd_b or cd_b > 0 > cd_a))


def _validate_ring(points, width, height):
    for index, (x, y) in enumerate(points, start=1):
        if not (0 <= x <= width and 0 <= y <= height):
            _error("invalid_training_source_geometry", f"Polygon vertex {index} is outside the image.")
    if len(set(points)) != len(points):
        _error("invalid_training_source_geometry", "Polygon contains repeated nonconsecutive vertices.")
    exact = tuple(tuple(Fraction(c) for c in p) for p in points)
    n = len(exact)
    area = sum(exact[i][0] * exact[(i + 1) % n][1]
               - exact[(i + 1) % n][0] * exact[i][1] for i in range(n))
    if area == 0:
        _error("invalid_training_source_geometry", "Polygon has zero signed area; it may cross itself or be degenerate.")
    # Disjoint closed edge bounds prove that no intersection is possible.
    # Retain exact rational predicates for every overlapping/touching pair;
    # neither a floating-point tolerance nor a topology heuristic is used.
    bounds = tuple((min(a[0], b[0]), min(a[1], b[1]),
                    max(a[0], b[0]), max(a[1], b[1]))
                   for a, b in zip(points, points[1:] + points[:1]))
    for i in range(n):
        a, b, c = exact[i - 1], exact[i], exact[(i + 1) % n]
        # Collinear neighbors may continue forward but cannot retrace an edge.
        if _cross(a, b, c) == 0 and sum((b[k] - a[k]) * (c[k] - b[k]) for k in (0, 1)) <= 0:
            _error("invalid_training_source_geometry", f"Polygon retraces an edge at vertex {i+1}.")
        x1, y1, x2, y2 = bounds[i]
        for j in range(i + 2, n):
            if i == 0 and j == n - 1:
                continue
            x3, y3, x4, y4 = bounds[j]
            if x2 < x3 or x4 < x1 or y2 < y3 or y4 < y1:
                continue
            if _intersect(exact[i], exact[(i + 1) % n], exact[j], exact[(j + 1) % n]):
                _error("invalid_training_source_geometry", f"Polygon has intersecting or overlapping edges {i+1} and {j+1}.")


def _convert(kind, source_kind, geometry, width, height):
    behavior = _behavior(kind, source_kind)
    if behavior == "reject":
        _error("forbidden_training_geometry_conversion")
    if behavior == "defer":
        _error("deferred_training_geometry_conversion")
    if source_kind == "box_xyxy":
        _container(geometry, length=4)
        coordinates = tuple(_coordinate(c) for c in geometry)
        x1, y1, x2, y2 = coordinates
        if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
            _error("invalid_training_source_geometry", "Bounding box is outside the image or has nonpositive extent.")
        return ("axis_aligned_box", coordinates, behavior)
    if source_kind == "polygon_group":
        _container(geometry, minimum=2)
        rings = tuple(_ring_coordinates(ring) for ring in geometry)
    else:
        rings = (_ring_coordinates(geometry),)
    for ring in rings:
        _validate_ring(ring, width, height)
    if kind == "instance_polygons_only":
        return ("instance_polygon", rings[0], behavior)
    points = tuple(point for ring in rings for point in ring)
    coordinates = (min(p[0] for p in points), min(p[1] for p in points),
                   max(p[0] for p in points), max(p[1] for p in points))
    if not (coordinates[0] < coordinates[2] and coordinates[1] < coordinates[3]):
        raise AssertionError("Invalid vector envelope invariant.")
    return ("axis_aligned_box", coordinates, behavior)


def convert_training_geometry(policy, *, source_kind, geometry, coordinate_frame, image_width, image_height):
    wire = _stored_wire(policy)
    _metadata(coordinate_frame, image_width, image_height)
    _source_kind(source_kind)
    return _convert(wire["policy_kind"], source_kind, geometry, image_width, image_height)


def convert_training_geometry_collection(policy, *, source_geometries, coordinate_frame, image_width, image_height):
    wire = _stored_wire(policy)
    _metadata(coordinate_frame, image_width, image_height)
    _container(source_geometries)
    kinds = []
    for unit in source_geometries:
        _container(unit, length=2)
        _source_kind(unit[0])
        kinds.append(unit[0])
    kind = wire["policy_kind"]
    if (kind != "semantic_geometry_deferred" and "box_xyxy" in kinds
            and any(k in ("polygon_ring", "polygon_group") for k in kinds)):
        _error("ambiguous_training_geometry_representations")
    if not source_geometries and kind == "semantic_geometry_deferred":
        _error("deferred_training_geometry_conversion")
    converted = []
    for index, unit in enumerate(source_geometries):
        try:
            converted.append(_convert(kind, unit[0], unit[1], image_width, image_height))
        except TrainingGeometryPolicyError as error:
            error.geometry_index = index
            raise
    return tuple(converted)
