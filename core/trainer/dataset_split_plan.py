"""Transient partition intent bound to a deeply verified materialized snapshot."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import re

def canonical_json(value) -> bytes:
    return json.dumps(_json_data(value), ensure_ascii=False, allow_nan=False, sort_keys=True,
                      separators=(",", ":")).encode("utf-8")


def load_materialized_snapshot(root, snapshot_id: str) -> __getattr__("MaterializedSnapshot"):
    _locator(root, snapshot_id)
    from .materialized_snapshot import load_materialized_snapshot as load
    return load(root, snapshot_id)


def _locator(root, snapshot_id):
    from .materialized_snapshot import MaterializationError
    if type(snapshot_id) is not str or _ID.fullmatch(snapshot_id) is None:
        raise MaterializationError("unsafe_path", "Snapshot IDs must be lowercase SHA-256 digests.")
    root_type = type(root)
    if root_type is not str and root_type is not type(Path()):
        raise MaterializationError("unsafe_path", "Trainer storage could not be inspected safely.")


def __getattr__(name):
    if type(name) is not str:
        raise AttributeError(f"module {__name__!r} has no such attribute")
    if name == "MaterializedSnapshot":
        from .materialized_snapshot import MaterializedSnapshot
        return MaterializedSnapshot
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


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
    _mapping(value)
    if set(value) != set(expected):
        _fail()


def _mapping(value):
    if type(value) is not dict or any(type(key) is not str for key in value):
        _fail()


def _kind(value):
    _mapping(value)
    kind = value.get("kind")
    if type(kind) is not str:
        _fail("invalid_split", "The split policy is invalid.")
    return kind


def _json_data(value, active=None):
    cls = type(value)
    if cls is str or cls is int or cls is float or cls is bool or value is None:
        return value
    if cls is not dict and cls is not list and cls is not tuple:
        name = str.__str__(type.__dict__["__name__"].__get__(cls))
        raise TypeError(f"Object of type {name} is not JSON serializable")
    active = set() if active is None else active
    identity = id(value)
    if identity in active:
        raise ValueError("Circular reference detected")
    active.add(identity)
    try:
        if cls is dict:
            for key in value:
                if type(key) is not str:
                    name = str.__str__(type.__dict__["__name__"].__get__(type(key)))
                    raise TypeError(f"keys must be str, int, float, bool or None, not {name}")
            return {key: _json_data(child, active) for key, child in value.items()}
        return [_json_data(child, active) for child in value]
    finally:
        active.remove(identity)


def _fields(value, cls, names):
    if type(value) is not cls:
        _fail()
    try:
        return {name: object.__getattribute__(value, name) for name in names}
    except AttributeError:
        _fail()


def _initialize(value, cls, names, values):
    if type(value) is not cls:
        _fail()
    for name, item in zip(names, values):
        object.__setattr__(value, name, item)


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

    def __new__(cls, algorithm_version: int, seed: int, validation_percent: int):
        if cls is not AutomaticSplitPolicy:
            _fail()
        return object.__new__(cls)

    def __init__(self, algorithm_version: int, seed: int, validation_percent: int) -> None:
        _initialize(self, AutomaticSplitPolicy, ("algorithm_version", "seed", "validation_percent"),
                    (algorithm_version, seed, validation_percent))
        _policy_wire(self)

    def __post_init__(self):
        _policy_wire(self)

    def to_dict(self):
        return _policy_wire(self)

    def __getnewargs__(self):
        wire = _policy_wire(self)
        return wire["algorithm_version"], wire["seed"], wire["validation_percent"]


@dataclass(frozen=True)
class ExplicitSplitPolicy:
    policy_version: int

    def __new__(cls, policy_version: int):
        if cls is not ExplicitSplitPolicy:
            _fail()
        return object.__new__(cls)

    def __init__(self, policy_version: int) -> None:
        _initialize(self, ExplicitSplitPolicy, ("policy_version",), (policy_version,))
        _policy_wire(self)

    def __post_init__(self):
        _policy_wire(self)

    def to_dict(self):
        return _policy_wire(self)

    def __getnewargs__(self):
        return (_policy_wire(self)["policy_version"],)


def _policy_wire(value):
    cls = type(value)
    if cls is AutomaticSplitPolicy:
        data = _fields(value, cls, ("algorithm_version", "seed", "validation_percent"))
        _integer(data["algorithm_version"], 1, 1)
        _integer(data["seed"], 0, 2147483647)
        _integer(data["validation_percent"], 1, 50)
        return {"kind": "automatic", **data}
    if cls is ExplicitSplitPolicy:
        data = _fields(value, cls, ("policy_version",))
        _integer(data["policy_version"], 1, 1)
        return {"kind": "explicit", **data}
    _fail()


def _policy(value):
    kind = _kind(value)
    if kind == "automatic":
        _keys(value, ("kind", "algorithm_version", "seed", "validation_percent"))
        return AutomaticSplitPolicy(value["algorithm_version"], value["seed"], value["validation_percent"])
    if kind == "explicit":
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

    def __new__(cls, schema_version: int, split_plan_id: str, split_plan_digest: str,
                snapshot_id: str, spec_digest: str, class_map_digest: str,
                split_policy: AutomaticSplitPolicy | ExplicitSplitPolicy,
                train_member_ids: tuple[str, ...], validation_member_ids: tuple[str, ...]):
        if cls is not DatasetSplitPlan:
            _fail()
        return object.__new__(cls)

    def __init__(self, schema_version: int, split_plan_id: str, split_plan_digest: str,
                 snapshot_id: str, spec_digest: str, class_map_digest: str,
                 split_policy: AutomaticSplitPolicy | ExplicitSplitPolicy,
                 train_member_ids: tuple[str, ...], validation_member_ids: tuple[str, ...]) -> None:
        _initialize(self, DatasetSplitPlan, _PLAN_FIELDS,
                    (schema_version, split_plan_id, split_plan_digest, snapshot_id, spec_digest,
                     class_map_digest, split_policy, train_member_ids, validation_member_ids))
        _plan_wire(self)

    def __post_init__(self):
        _plan_wire(self)

    def semantic_payload(self):
        return _semantic(_plan_wire(self))

    def to_dict(self):
        return _plan_wire(self)

    def __getnewargs__(self):
        _plan_wire(self)
        data = _fields(self, DatasetSplitPlan, _PLAN_FIELDS)
        return tuple(data[name] for name in _PLAN_FIELDS)


_PLAN_FIELDS = ("schema_version", "split_plan_id", "split_plan_digest", "snapshot_id", "spec_digest",
                "class_map_digest", "split_policy", "train_member_ids", "validation_member_ids")


def _semantic(wire):
    return {"domain": SPLIT_PLAN_DOMAIN, **{key: value for key, value in wire.items()
                                         if key not in ("split_plan_id", "split_plan_digest")}}


def _plan_wire(value):
    data = _fields(value, DatasetSplitPlan, _PLAN_FIELDS)
    if type(data["schema_version"]) is not int:
        _fail()
    if data["schema_version"] != SPLIT_PLAN_SCHEMA_VERSION:
        _fail("unsupported_split_plan_schema", "The split plan schema is unsupported.")
    for name in ("split_plan_id", "split_plan_digest", "snapshot_id", "spec_digest", "class_map_digest"):
        _id(data[name])
    data["split_policy"] = _policy_wire(data["split_policy"])
    for name in ("train_member_ids", "validation_member_ids"):
        data[name] = list(_members(data[name], canonical=True))
    _partition(data["train_member_ids"], data["validation_member_ids"])
    if data["split_plan_id"] != data["split_plan_digest"] or data["split_plan_digest"] != _digest(_semantic(data)):
        _fail("split_plan_digest_mismatch", "The split plan identity does not match its contents.")
    return data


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

    value_type = type(value)
    if value_type is not str and value_type is not bytes:
        _fail()
    try:
        parsed = json.loads(value, object_pairs_hook=pairs, parse_constant=nonfinite)
    except DatasetSplitPlanError:
        raise
    except (UnicodeError, ValueError, RecursionError) as exc:
        raise DatasetSplitPlanError("invalid_split_plan", "The split plan JSON is invalid.") from exc
    return dataset_split_plan_from_dict(parsed)


def _snapshot_data(snapshot):
    from .materialized_snapshot import (MaterializedSnapshot, MaterializedSnapshotManifest,
                                        MaterializedSnapshotMember, MaterializedFileDescriptor)
    from .snapshot_spec import SnapshotSpec, SnapshotClass

    owners = _fields(snapshot, MaterializedSnapshot, ("manifest", "spec"))
    manifest = _fields(owners["manifest"], MaterializedSnapshotManifest, ("snapshot_id", "members", "files"))
    spec = _fields(owners["spec"], SnapshotSpec, ("spec_digest", "class_map_digest", "class_map"))
    for value in (manifest["snapshot_id"], spec["spec_digest"], spec["class_map_digest"]):
        _id(value)
    for value in (manifest["members"], manifest["files"], spec["class_map"]):
        if type(value) is not tuple:
            _fail()
    files = {}
    for owner in manifest["files"]:
        item = _fields(owner, MaterializedFileDescriptor, ("relative_path", "sha256"))
        if type(item["relative_path"]) is not str:
            _fail()
        _id(item["sha256"])
        if item["relative_path"] in files:
            _fail()
        files[item["relative_path"]] = item["sha256"]
    members = {}
    for owner in manifest["members"]:
        item = _fields(owner, MaterializedSnapshotMember,
                       ("stable_image_id", "image_path", "annotation_count", "approval_state"))
        _id(item["stable_image_id"])
        if (type(item["image_path"]) is not str or type(item["approval_state"]) is not str
                or type(item["annotation_count"]) is not int or item["annotation_count"] < 0):
            _fail()
        if item["image_path"] not in files or item["stable_image_id"] in members:
            _fail()
        item["image_sha256"] = files[item["image_path"]]
        members[item["stable_image_id"]] = item
    classes = []
    for owner in spec["class_map"]:
        item = _fields(owner, SnapshotClass, ("class_id", "label"))
        if type(item["class_id"]) is not int or item["class_id"] < 0 or type(item["label"]) is not str:
            _fail()
        classes.append(item)
    composition = None
    if "composition.json" in files:
        from .composition_snapshot import read_receipt
        composition = read_receipt(snapshot)
    return {"composition": composition, "snapshot_id": manifest["snapshot_id"], "spec_digest": spec["spec_digest"],
            "class_map_digest": spec["class_map_digest"], "members": members, "class_map": classes}


def _automatic(snapshot, policy):
    data = _snapshot_data(snapshot)
    if type(policy) is not AutomaticSplitPolicy:
        _fail()
    return _automatic_data(data, _policy_wire(policy))


def _automatic_data(snapshot, policy):
    ids = list(snapshot["members"])
    if len(ids) < 2:
        _fail("invalid_split", "At least two snapshot members are required.")
    ranks = sorted((_digest({"domain": SPLIT_ASSIGNMENT_DOMAIN, "algorithm_version": policy["algorithm_version"],
                             "spec_digest": snapshot["spec_digest"], "seed": policy["seed"],
                             "stable_image_id": member}), member) for member in ids)
    rounded = (len(ids) * policy["validation_percent"] + 50) // 100
    count = min(len(ids) - 1, max(1, rounded))
    return (tuple(sorted(member for _, member in ranks[count:])),
            tuple(sorted(member for _, member in ranks[:count])), rounded != count)


def validate_dataset_split_plan(plan: DatasetSplitPlan, snapshot: __getattr__("MaterializedSnapshot")) -> None:
    """Bind an inert decoded plan to a snapshot returned by the deep loader."""
    _binding(_plan_wire(plan), _snapshot_data(snapshot))


def _binding(plan, snapshot):
    if any(plan[name] != snapshot[name] for name in ("snapshot_id", "spec_digest", "class_map_digest")):
        _fail("invalid_split_plan", "The split plan references different snapshot evidence.")
    known = set(snapshot["members"])
    assigned = set(plan["train_member_ids"]) | set(plan["validation_member_ids"])
    if assigned - known:
        _fail("split_member_unknown", "The split contains an unknown member.")
    if known - assigned:
        _fail("split_member_missing", "The split omits a snapshot member.")
    if composition := snapshot.get("composition"):
        expected = {identifier: row["role"] for identifier, row in composition["members"].items()}
        supplied = {identifier: role for role in ("train", "validation") for identifier in plan[f"{role}_member_ids"]}
        if composition["kind"] != "adaptation" or supplied != expected:
            _fail("split_composition_conflict", "Use the frozen composition membership.")
    image_hashes = {key: item["image_sha256"] for key, item in snapshot["members"].items()}
    if {image_hashes[item] for item in plan["train_member_ids"]} & {image_hashes[item] for item in plan["validation_member_ids"]}:
        _fail("split_duplicate_image_bytes", "Byte-identical images occur across splits.")
    if plan["split_policy"]["kind"] == "automatic":
        train, validation, _ = _automatic_data(snapshot, plan["split_policy"])
        if (train, validation) != (tuple(plan["train_member_ids"]), tuple(plan["validation_member_ids"])):
            _fail("invalid_split_plan", "The frozen assignment does not match the automatic policy.")


def _build(snapshot, policy, train, validation):
    _partition(train, validation)
    payload = {"domain": SPLIT_PLAN_DOMAIN, "schema_version": SPLIT_PLAN_SCHEMA_VERSION,
               "snapshot_id": snapshot["snapshot_id"], "spec_digest": snapshot["spec_digest"],
               "class_map_digest": snapshot["class_map_digest"], "split_policy": _policy_wire(policy),
               "train_member_ids": list(train), "validation_member_ids": list(validation)}
    digest = _digest(payload)
    plan = DatasetSplitPlan(SPLIT_PLAN_SCHEMA_VERSION, digest, digest, snapshot["snapshot_id"],
                            snapshot["spec_digest"], snapshot["class_map_digest"], policy, train, validation)
    _binding(_plan_wire(plan), snapshot)
    return plan


def create_dataset_split_plan(snapshot_id: str, split: dict, *, root: Path) -> dict:
    """Read existing sealed evidence and return a plan without publishing anything."""
    _locator(root, snapshot_id)
    snapshot = load_materialized_snapshot(root, snapshot_id)
    response, _ = _split_from_verified_snapshot(snapshot, split)
    return response


def _split_from_verified_snapshot(snapshot, split):
    """Plan a split with the seal already verified by the current operation."""
    data = _snapshot_data(snapshot)
    if composition := data["composition"]:
        if composition["kind"] != "adaptation":
            _fail("split_composition_conflict", "The snapshot is reserved for independent evaluation.")
        if _kind(split) == "automatic":
            _policy(split)
            split = {"kind": "explicit", "policy_version": 1, **{
                f"{role}_member_ids": sorted(key for key, item in composition["members"].items() if item["role"] == role)
                for role in ("train", "validation")
            }}
    if len(data["members"]) < 2:
        _fail("invalid_split", "At least two snapshot members are required.")
    if _kind(split) == "explicit":
        _keys(split, ("kind", "policy_version", "train_member_ids", "validation_member_ids"))
        policy = ExplicitSplitPolicy(split["policy_version"])
        train = _members(split["train_member_ids"])
        validation = _members(split["validation_member_ids"])
    else:
        policy = _policy(split)
        train, validation, _ = _automatic_data(data, _policy_wire(policy))
    plan = _build(data, policy, train, validation)
    return _split_plan_response(plan, data), data["composition"]


def dataset_split_plan_response(plan: DatasetSplitPlan, snapshot: __getattr__("MaterializedSnapshot")) -> dict:
    return _split_plan_response(plan, _snapshot_data(snapshot))


def _split_plan_response(plan, data):
    wire = _plan_wire(plan)
    _binding(wire, data)
    members = data["members"]
    summaries, diagnostics = {}, []
    for name, ids in (("train", wire["train_member_ids"]), ("validation", wire["validation_member_ids"])):
        selected = [members[item] for item in ids]
        positive = sum(member["annotation_count"] > 0 for member in selected)
        empty = sum(member["approval_state"] == "confirmed_empty" for member in selected)
        summaries[name] = {"member_count": len(ids), "positive_member_count": positive,
                           "confirmed_empty_member_count": empty,
                           "annotation_primitive_count": sum(member["annotation_count"] for member in selected)}
        if positive == 0:
            diagnostics.append({"code": "zero_positive_members", "split": name})
        if empty * 2 > len(ids):
            diagnostics.append({"code": "high_confirmed_empty_fraction", "split": name})
    if not data["class_map"]:
        diagnostics.append({"code": "empty_class_map"})
    if len(wire["validation_member_ids"]) == 1:
        diagnostics.append({"code": "tiny_validation_split", "split": "validation"})
    if wire["split_policy"]["kind"] == "automatic" and _automatic_data(data, wire["split_policy"])[2]:
        diagnostics.append({"code": "split_allocation_adjusted"})
    return {"split_plan": wire, "class_map": data["class_map"],
            "summaries": summaries, "diagnostics": diagnostics}


# Wildcard imports explicitly request the lazy snapshot type alongside released exports.
__all__ = [name for name in globals() if not name.startswith("_")] + ["MaterializedSnapshot"]
