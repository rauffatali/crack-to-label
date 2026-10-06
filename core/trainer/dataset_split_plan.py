"""Transient partition intent bound to a deeply verified materialized snapshot."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import re

from .materialized_snapshot import MaterializedSnapshot, canonical_json, load_materialized_snapshot


SPLIT_PLAN_SCHEMA_VERSION = 1
SPLIT_PLAN_DOMAIN = "trainer_dataset_split_plan_v1"
SPLIT_ASSIGNMENT_DOMAIN = "trainer_dataset_split_assignment_v1"
_ID = re.compile(r"[0-9a-f]{64}\Z")


class DatasetSplitPlanError(ValueError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def _fail(code="invalid_split_plan", message="The dataset split plan is invalid."):
    raise DatasetSplitPlanError(code, message)


def _keys(value, expected):
    if type(value) is not dict or set(value) != set(expected):
        _fail()


def _id(value):
    if type(value) is not str or _ID.fullmatch(value) is None:
        _fail()
    return value


def _integer(value, low, high):
    if type(value) is not int or not low <= value <= high:
        _fail("invalid_split", "The split policy is invalid.")
    return value


@dataclass(frozen=True)
class AutomaticSplitPolicy:
    algorithm_version: int
    seed: int
    validation_percent: int

    def __post_init__(self):
        _integer(self.algorithm_version, 1, 1)
        _integer(self.seed, 0, 2147483647)
        _integer(self.validation_percent, 1, 50)

    def to_dict(self):
        return {"kind": "automatic", **asdict(self)}


@dataclass(frozen=True)
class ExplicitSplitPolicy:
    policy_version: int

    def __post_init__(self):
        _integer(self.policy_version, 1, 1)

    def to_dict(self):
        return {"kind": "explicit", **asdict(self)}


def _policy(value):
    if type(value) is not dict:
        _fail()
    if value.get("kind") == "automatic":
        _keys(value, ("kind", "algorithm_version", "seed", "validation_percent"))
        return AutomaticSplitPolicy(value["algorithm_version"], value["seed"], value["validation_percent"])
    if value.get("kind") == "explicit":
        _keys(value, ("kind", "policy_version"))
        return ExplicitSplitPolicy(value["policy_version"])
    _fail("invalid_split", "The split policy is invalid.")


def _members(value, *, canonical=False):
    if type(value) is not (tuple if canonical else list) or not value:
        _fail("invalid_split", "Both splits must be nonempty.")
    for member in value:
        _id(member)
    if len(set(value)) != len(value):
        _fail("split_member_duplicate", "A member is assigned more than once.")
    if canonical and value != tuple(sorted(value)):
        _fail()
    return tuple(sorted(value))


def _partition(train, validation):
    if set(train) & set(validation):
        _fail("split_member_duplicate", "A member is assigned to both splits.")


@dataclass(frozen=True)
class DatasetSplitPlan:
    schema_version: int
    split_plan_id: str
    split_plan_digest: str
    snapshot_id: str
    spec_digest: str
    class_map_digest: str
    split_policy: AutomaticSplitPolicy | ExplicitSplitPolicy
    train_member_ids: tuple[str, ...]
    validation_member_ids: tuple[str, ...]

    def __post_init__(self):
        if type(self.schema_version) is not int:
            _fail()
        if self.schema_version != SPLIT_PLAN_SCHEMA_VERSION:
            _fail("unsupported_split_plan_schema", "The split plan schema is unsupported.")
        for value in (self.split_plan_id, self.split_plan_digest, self.snapshot_id,
                      self.spec_digest, self.class_map_digest):
            _id(value)
        if type(self.split_policy) not in (AutomaticSplitPolicy, ExplicitSplitPolicy):
            _fail()
        _members(self.train_member_ids, canonical=True)
        _members(self.validation_member_ids, canonical=True)
        _partition(self.train_member_ids, self.validation_member_ids)
        if self.split_plan_id != self.split_plan_digest or self.split_plan_digest != _digest(self.semantic_payload()):
            _fail("split_plan_digest_mismatch", "The split plan identity does not match its contents.")

    def semantic_payload(self):
        return {
            "domain": SPLIT_PLAN_DOMAIN, "schema_version": self.schema_version,
            "snapshot_id": self.snapshot_id, "spec_digest": self.spec_digest,
            "class_map_digest": self.class_map_digest, "split_policy": self.split_policy.to_dict(),
            "train_member_ids": list(self.train_member_ids),
            "validation_member_ids": list(self.validation_member_ids),
        }

    def to_dict(self):
        payload = self.semantic_payload()
        del payload["domain"]
        return {**payload, "split_plan_id": self.split_plan_id, "split_plan_digest": self.split_plan_digest}


def _digest(payload):
    return hashlib.sha256(canonical_json(payload)).hexdigest()


def dataset_split_plan_from_dict(value) -> DatasetSplitPlan:
    _keys(value, ("schema_version", "split_plan_id", "split_plan_digest", "snapshot_id", "spec_digest",
                  "class_map_digest", "split_policy", "train_member_ids", "validation_member_ids"))
    arrays = {}
    for key in ("train_member_ids", "validation_member_ids"):
        ids = value[key]
        if type(ids) is not list:
            _fail()
        arrays[key] = tuple(ids)
    return DatasetSplitPlan(**{key: item for key, item in value.items()
                              if key not in (*arrays, "split_policy")},
                            split_policy=_policy(value["split_policy"]), **arrays)


def dataset_split_plan_from_json(value: str | bytes) -> DatasetSplitPlan:
    def pairs(items):
        result = {}
        for key, item in items:
            if key in result:
                _fail()
            result[key] = item
        return result

    def nonfinite(_):
        _fail()

    if type(value) not in (str, bytes):
        _fail()
    try:
        parsed = json.loads(value, object_pairs_hook=pairs, parse_constant=nonfinite)
    except DatasetSplitPlanError:
        raise
    except (UnicodeError, ValueError, RecursionError) as exc:
        raise DatasetSplitPlanError("invalid_split_plan", "The split plan JSON is invalid.") from exc
    return dataset_split_plan_from_dict(parsed)


def _automatic(snapshot, policy):
    ids = [member.stable_image_id for member in snapshot.manifest.members]
    if len(ids) < 2:
        _fail("invalid_split", "At least two snapshot members are required.")
    ranks = sorted((_digest({"domain": SPLIT_ASSIGNMENT_DOMAIN, "algorithm_version": policy.algorithm_version,
                             "spec_digest": snapshot.spec.spec_digest, "seed": policy.seed,
                             "stable_image_id": member}), member) for member in ids)
    rounded = (len(ids) * policy.validation_percent + 50) // 100
    count = min(len(ids) - 1, max(1, rounded))
    return (tuple(sorted(member for _, member in ranks[count:])),
            tuple(sorted(member for _, member in ranks[:count])), rounded != count)


def validate_dataset_split_plan(plan: DatasetSplitPlan, snapshot: MaterializedSnapshot) -> None:
    """Bind an inert decoded plan to a snapshot returned by the deep loader."""
    if type(plan) is not DatasetSplitPlan:
        _fail()
    plan.__post_init__()
    if (plan.snapshot_id != snapshot.manifest.snapshot_id or plan.spec_digest != snapshot.spec.spec_digest
            or plan.class_map_digest != snapshot.spec.class_map_digest):
        _fail("invalid_split_plan", "The split plan references different snapshot evidence.")
    known = {member.stable_image_id for member in snapshot.manifest.members}
    assigned = set(plan.train_member_ids) | set(plan.validation_member_ids)
    if assigned - known:
        _fail("split_member_unknown", "The split contains an unknown member.")
    if known - assigned:
        _fail("split_member_missing", "The split omits a snapshot member.")
    descriptors = {item.relative_path: item.sha256 for item in snapshot.manifest.files}
    image_hashes = {member.stable_image_id: descriptors[member.image_path] for member in snapshot.manifest.members}
    if {image_hashes[item] for item in plan.train_member_ids} & {image_hashes[item] for item in plan.validation_member_ids}:
        _fail("split_duplicate_image_bytes", "Byte-identical images occur across splits.")
    if type(plan.split_policy) is AutomaticSplitPolicy:
        train, validation, _ = _automatic(snapshot, plan.split_policy)
        if (train, validation) != (plan.train_member_ids, plan.validation_member_ids):
            _fail("invalid_split_plan", "The frozen assignment does not match the automatic policy.")


def _build(snapshot, policy, train, validation):
    _partition(train, validation)
    payload = {"domain": SPLIT_PLAN_DOMAIN, "schema_version": SPLIT_PLAN_SCHEMA_VERSION,
               "snapshot_id": snapshot.manifest.snapshot_id, "spec_digest": snapshot.spec.spec_digest,
               "class_map_digest": snapshot.spec.class_map_digest, "split_policy": policy.to_dict(),
               "train_member_ids": list(train), "validation_member_ids": list(validation)}
    digest = _digest(payload)
    plan = DatasetSplitPlan(SPLIT_PLAN_SCHEMA_VERSION, digest, digest, snapshot.manifest.snapshot_id,
                            snapshot.spec.spec_digest, snapshot.spec.class_map_digest, policy, train, validation)
    validate_dataset_split_plan(plan, snapshot)
    return plan


def create_dataset_split_plan(snapshot_id: str, split: dict, *, root: Path) -> dict:
    """Read existing sealed evidence and return a plan without publishing anything."""
    snapshot = load_materialized_snapshot(root, snapshot_id)
    if len(snapshot.manifest.members) < 2:
        _fail("invalid_split", "At least two snapshot members are required.")
    if type(split) is not dict:
        _fail()
    if split.get("kind") == "explicit":
        _keys(split, ("kind", "policy_version", "train_member_ids", "validation_member_ids"))
        policy = ExplicitSplitPolicy(split["policy_version"])
        train = _members(split["train_member_ids"])
        validation = _members(split["validation_member_ids"])
    else:
        policy = _policy(split)
        train, validation, _ = _automatic(snapshot, policy)
    plan = _build(snapshot, policy, train, validation)
    return dataset_split_plan_response(plan, snapshot)


def dataset_split_plan_response(plan: DatasetSplitPlan, snapshot: MaterializedSnapshot) -> dict:
    validate_dataset_split_plan(plan, snapshot)
    members = {member.stable_image_id: member for member in snapshot.manifest.members}
    summaries, diagnostics = {}, []
    for name, ids in (("train", plan.train_member_ids), ("validation", plan.validation_member_ids)):
        selected = [members[item] for item in ids]
        positive = sum(member.annotation_count > 0 for member in selected)
        empty = sum(member.approval_state == "confirmed_empty" for member in selected)
        summaries[name] = {"member_count": len(ids), "positive_member_count": positive,
                           "confirmed_empty_member_count": empty,
                           "annotation_primitive_count": sum(member.annotation_count for member in selected)}
        if positive == 0:
            diagnostics.append({"code": "zero_positive_members", "split": name})
        if empty * 2 > len(ids):
            diagnostics.append({"code": "high_confirmed_empty_fraction", "split": name})
    if not snapshot.spec.class_map:
        diagnostics.append({"code": "empty_class_map"})
    if len(plan.validation_member_ids) == 1:
        diagnostics.append({"code": "tiny_validation_split", "split": "validation"})
    if type(plan.split_policy) is AutomaticSplitPolicy and _automatic(snapshot, plan.split_policy)[2]:
        diagnostics.append({"code": "split_allocation_adjusted"})
    return {"split_plan": plan.to_dict(), "class_map": [item.to_dict() for item in snapshot.spec.class_map],
            "summaries": summaries, "diagnostics": diagnostics}
