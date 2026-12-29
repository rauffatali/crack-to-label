"""Bounded, advisory failure evidence; never an admission or storage capability."""

import re

_MAX_INTEGER = (1 << 53) - 1
_NUMERIC = {
    "ram": ({"local_insufficient_memory"}, ("dataset_bytes", "worker_bytes", "reserve_bytes", "available_bytes")),
    "disk": ({"local_insufficient_disk"}, ("required_bytes", "available_bytes")),
    "cpu_memory": ({"local_worker_memory_limit"}, ("required_bytes", "limit_bytes")),
    "dataset_size": ({"local_dataset_storage_limit", "publication_too_large", "invalid_assets"},
                     ("required_bytes", "limit_bytes")),
    "file_count": ({"publication_too_large", "invalid_assets"}, ("required_count", "limit_count")),
    "gpu_memory": ({"gpu_workload_ineligible", "executor_unavailable", "provider_quota_exceeded"},
                   ("required_total_mib", "required_free_mib", "total_mib", "free_mib")),
    "publication_count": ({"publication_capacity"}, ("current_count", "limit_count")),
    "publication_bytes": ({"publication_capacity"}, ("required_bytes", "limit_bytes")),
}
_MEMBER_CODES = {
    "unsupported_preparation_geometry", "unsupported_training_source_geometry",
    "ambiguous_training_geometry_representations", "invalid_training_source_geometry",
    "invalid_training_geometry_metadata", "forbidden_training_geometry_conversion",
    "deferred_training_geometry_conversion", "duplicate_instance", "invalid_class_mapping",
    "invalid_normalized_geometry", "snapshot_corrupt", "snapshot_changed", "unsafe_snapshot",
}
_BASE = {"schema_version", "code", "kind"}


def _number(value):
    return type(value) is int and 0 <= value <= _MAX_INTEGER


def _text(value, limit):
    return (type(value) is str and 0 < len(value) <= limit
            and all(ord(char) >= 32 and ord(char) != 127 for char in value))


def _relative_name(value):
    return (_text(value, 512) and ":" not in value and chr(92) not in value
            and all(part not in {"", ".", ".."} for part in value.split("/")))


def valid(value, code):
    """Validate only known, bounded facts tied to the receipt's actual error."""
    if (type(value) is not dict or type(value.get("schema_version")) is not int
            or value["schema_version"] != 1 or type(code) is not str
            or value.get("code") != code or type(value.get("kind")) is not str):
        return False
    kind = value["kind"]
    if kind in _NUMERIC:
        codes, fields = _NUMERIC[kind]
        if (code not in codes or set(value) != _BASE | set(fields)
                or not all(_number(value[field]) for field in fields)):
            return False
        if kind == "ram":
            required = 2 * value["dataset_bytes"] + value["worker_bytes"] + value["reserve_bytes"]
            return value["available_bytes"] < required <= _MAX_INTEGER
        if kind == "disk":
            return value["available_bytes"] < value["required_bytes"]
        if kind == "gpu_memory":
            return (value["free_mib"] <= value["total_mib"]
                    and (value["total_mib"] < value["required_total_mib"]
                         or value["free_mib"] < value["required_free_mib"]))
        if kind == "publication_count":
            return value["current_count"] >= value["limit_count"] > 0
        if kind == "file_count":
            return value["required_count"] > value["limit_count"] > 0
        return value["required_bytes"] > value["limit_bytes"] > 0
    if kind == "member":
        required = _BASE | {"image_id", "image_index", "image_count"}
        return (code in _MEMBER_CODES and required <= set(value)
                and set(value) <= required | {"image_name", "annotation_index", "geometry_detail"}
                and type(value["image_id"]) is str and re.fullmatch("[0-9a-f]{64}", value["image_id"]) is not None
                and _number(value["image_index"]) and _number(value["image_count"])
                and 1 <= value["image_index"] <= value["image_count"] <= 10000
                and ("image_name" not in value or _relative_name(value["image_name"]))
                and ("annotation_index" not in value or _number(value["annotation_index"])
                     and value["annotation_index"] > 0)
                and ("geometry_detail" not in value or _text(value["geometry_detail"], 512)))
    if kind == "composition_input":
        return (code == "composition_eligibility_changed"
                and set(value) == _BASE | {"source_scope", "image_name", "contribution"}
                and type(value["source_scope"]) is str and re.fullmatch("[0-9a-f]{64}", value["source_scope"]) is not None
                and _relative_name(value["image_name"]) and value["contribution"] in ("new", "replay"))
    if kind == "independent_test":
        return (code in {"evaluation_dataset_overlap", "evaluation_image_match_suspected", "evaluation_independence_unverified"}
                and set(value) == _BASE | {"detail"} and _text(value["detail"], 512))
    if kind == "asset":
        return (code in {"publication_corrupt", "publication_changed"}
                and set(value) == _BASE | {"asset_name"}
                and _relative_name(value["asset_name"]) and "/" not in value["asset_name"])
    return False


def with_failure(error, kind, **facts):
    """Attach facts without changing the exception type, code or rejection."""
    code = getattr(error, "code", None)
    value = {"schema_version": 1, "code": code, "kind": kind, **facts}
    if valid(value, code):
        error.preparation_failure = value
    return error


def member_failure(error, member, index, count):
    facts = {"image_id": member.stable_image_id, "image_index": index, "image_count": count}
    if _relative_name(member.normalized_source_path):
        facts["image_name"] = member.normalized_source_path
    geometry_index = getattr(error, "geometry_index", None)
    if _number(geometry_index) and geometry_index < _MAX_INTEGER:
        facts["annotation_index"] = geometry_index + 1
    detail = getattr(error, "preparation_geometry_detail", None)
    if _text(detail, 512):
        facts["geometry_detail"] = detail
    return with_failure(error, "member", **facts)


def composition_input_failure(error, cause):
    return with_failure(error, "composition_input", source_scope=cause.scope,
                        image_name=cause.path, contribution=cause.contribution)


def capture(error):
    value = getattr(error, "preparation_failure", None)
    return value if valid(value, getattr(error, "code", None)) else None
