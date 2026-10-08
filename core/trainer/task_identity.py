"""Versioned prediction semantics, independent of training authorities.

Schema 1 defines object_detection as class-labelled individual objects localized
with bounding boxes; instance_segmentation as class-labelled individual instance
delineations; semantic_segmentation as per-location class labelling without
required instance distinction. Semantic changes require a schema/domain revision.

These meanings specify no coordinates, source-geometry derivation, geometry conversion, annotation sufficiency,
polygon/raster/contour encoding, holes, touching-instance grouping, background or
void/ignore IDs, class taxonomy, or overlap policy. Identity proves no model/task
compatibility, checkpoint validity/provenance, class coverage, adapter support or
executability, training readiness/authorization, full-run reproducibility, or
model authenticity.
"""

from dataclasses import dataclass
import hashlib
import json
import re


TRAINING_TASK_IDENTITY_SCHEMA_VERSION = 1
TRAINING_TASK_IDENTITY_DOMAIN = "trainer_training_task_identity_v1"
_TASKS = frozenset(("object_detection", "instance_segmentation", "semantic_segmentation"))
_FIELDS = frozenset(("schema_version", "task_kind", "task_id", "task_digest"))
_SHA = re.compile(r"[a-f0-9]{64}")
_MESSAGES = {
    "invalid_training_task_identity": "The training task identity is invalid.",
    "unsupported_training_task_schema": "The training task schema is unsupported.",
    "unsupported_training_task": "The training task is unsupported.",
    "training_task_digest_mismatch": "The training task digest does not match.",
}


class TrainingTaskIdentityError(ValueError):
    def __init__(self, code: str):
        super().__init__(_MESSAGES[code])
        self.code = code


def _invalid():
    raise TrainingTaskIdentityError("invalid_training_task_identity")


def _validate_task(task_kind):
    if type(task_kind) is not str or len(task_kind) > 64:
        _invalid()
    if task_kind not in _TASKS:
        raise TrainingTaskIdentityError("unsupported_training_task")


def _payload(schema_version, task_kind):
    return {"domain": TRAINING_TASK_IDENTITY_DOMAIN,
            "schema_version": schema_version, "task_kind": task_kind}


def _digest(schema_version, task_kind):
    canonical = json.dumps(_payload(schema_version, task_kind), ensure_ascii=False,
                           allow_nan=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


@dataclass(frozen=True)
class TrainingTaskIdentity:
    schema_version: int
    task_kind: str
    task_id: str
    task_digest: str

    def __post_init__(self):
        if type(self.schema_version) is not int:
            _invalid()
        if self.schema_version != TRAINING_TASK_IDENTITY_SCHEMA_VERSION:
            raise TrainingTaskIdentityError("unsupported_training_task_schema")
        _validate_task(self.task_kind)
        for value in (self.task_id, self.task_digest):
            if type(value) is not str or _SHA.fullmatch(value) is None:
                _invalid()
        if self.task_id != self.task_digest or self.task_digest != _digest(self.schema_version, self.task_kind):
            raise TrainingTaskIdentityError("training_task_digest_mismatch")

    def semantic_payload(self):
        return _payload(self.schema_version, self.task_kind)

    def to_dict(self):
        return {"schema_version": self.schema_version, "task_kind": self.task_kind,
                "task_id": self.task_id, "task_digest": self.task_digest}


def create_training_task_identity(task_kind):
    _validate_task(task_kind)
    digest = _digest(TRAINING_TASK_IDENTITY_SCHEMA_VERSION, task_kind)
    return TrainingTaskIdentity(TRAINING_TASK_IDENTITY_SCHEMA_VERSION, task_kind, digest, digest)


def training_task_identity_from_dict(value):
    if type(value) is not dict or any(type(key) is not str for key in value) or value.keys() != _FIELDS:
        _invalid()
    return TrainingTaskIdentity(**value)


def training_task_identity_from_json(value):
    if type(value) not in (str, bytes):
        _invalid()
    try:
        if type(value) is bytes:
            if len(value) > 4096:
                _invalid()
            value = value.decode("utf-8")
        elif len(value) > 4096 or len(value.encode("utf-8")) > 4096:
            _invalid()
    except UnicodeError:
        _invalid()
    if value.startswith("\ufeff"):
        _invalid()

    def pairs(items):
        result = {}
        for key, item in items:
            if key in result:
                _invalid()
            result[key] = item
        return result

    def constant(_):
        _invalid()

    try:
        parsed = json.loads(value, object_pairs_hook=pairs, parse_constant=constant)
    except TrainingTaskIdentityError:
        raise
    except (ValueError, RecursionError):
        _invalid()
    return training_task_identity_from_dict(parsed)
