"""Validate the complete bounded Model Lake state and replay its lifecycle."""

import math
import re

from . import training_run as domain
from .model_lake import MAX_VERSIONS, _digest, _fail, canonical_json
from .model_lake_science import validate_rules, verify_evidence
from .training_capacity import RESEARCH_RECIPES, SMOKE_RECIPE, production_envelope
from .training_plan import training_plan_from_dict
from .output_identity import class_map_digest
from .training_initialization import describe_parent, parent_of, validate_pinned_origin
from .training_research_settings import validate_effective
from models.ultralytics.train.model_support import resolve_model_target


_SOURCE = ("run_id", "store_id", "role", "sha256", "bytes", "output_sha256", "request_sha256", "publication_id",
           "manifest_sha256", "plan", "software", "classes", "platform", "execution_profile", "device",
           "recipe_profile", "train_images", "epoch", "metrics", "effective_settings")
_VERSION = ("id", "status", "source", "parent", "name", "description", "evaluations", "created_at")
_ACTIVATION = ("version_id", "previous_active", "reason")
_BASELINE = ("baseline", "previous_baseline", "reason")
_FIELDS = {
    "register": ("version_id",), "unregister": ("version_id",), "reregister": ("version_id",), "attach_evaluation": ("version_id", "evaluation_id", "run_id"),
    "establish_baseline": _BASELINE, "replace_baseline": _BASELINE, "set_policy": ("policy",),
    "assess": ("assessment",), "promote": (*_ACTIVATION, "assessment_id"),
    "select": _ACTIVATION, "rollback": _ACTIVATION, "reject": ("version_id", "reason"),
}
_SOFTWARE = ("application_version", "python_version", "ultralytics_version", "torch_version")
_DEVICE = re.compile(r"(?:cpu|GPU-[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12})\Z")
_VERSION_TAG = re.compile(r"[0-9][0-9A-Za-z.+-]{0,39}\Z")


def _require(condition):
    if not condition:
        _fail("registry_invalid")


def _fields(value, names):
    _require(type(value) is dict and set(value) == set(names))


def _text(value, maximum):
    _require(type(value) is str and len(value) <= maximum)


def _time(value):
    _text(value, 32)
    domain._timestamp(value.removesuffix("+00:00") + "Z" if value.endswith("+00:00") else value)


def _same(left, right):
    _require(canonical_json(left) == canonical_json(right))


def _source(source):
    _fields(source, _SOURCE)
    for name in ("run_id", "store_id"):
        domain._uuid(source[name])
    for name in ("sha256", "output_sha256", "request_sha256", "publication_id", "manifest_sha256"):
        domain._sha(source[name])
    _require(type(source["role"]) is str and source["role"] in ("best", "last"))
    plan = training_plan_from_dict(source["plan"])
    target = resolve_model_target(plan.model_identity)
    validate_pinned_origin(source["plan"], target.resource_name)
    domain._integer(source["bytes"], 1, production_envelope(target.resource_name).checkpoint)
    if source["epoch"] is None:
        _require(source["metrics"] is None)
    else:
        domain._integer(source["epoch"], 1, source["plan"]["training_config"]["epochs"])
        if source["role"] == "last":
            _require(source["epoch"] == source["plan"]["training_config"]["epochs"])
        metrics = source["metrics"]
        _require(type(metrics) is dict and 1 <= len(metrics) <= 128 and metrics.get("epoch") == source["epoch"])
        for name, value in metrics.items():
            _text(name, 100)
            _require(value is None or (type(value) in (float, int) and math.isfinite(value)))
    settings = source["effective_settings"]
    requested = source["plan"].get("research_settings")
    if settings is not None or requested is not None:
        validate_effective(settings, requested)
    labels = source["classes"]
    _require(type(labels) is list and 1 <= len(labels) <= 1000)
    for name in labels:
        _text(name, 256)
        _require(bool(name))
    _require(len(set(labels)) == len(labels) and all(label == label.strip() for label in labels))
    _require(class_map_digest(labels) == plan.split_plan.class_map_digest)
    software = source["software"]
    _fields(software, _SOFTWARE)
    for key, value in software.items():
        if key == "application_version" and value is None:
            continue
        _require(type(value) is str and _VERSION_TAG.fullmatch(value) is not None)
    _require(software["ultralytics_version"] == "8.4.2" and software["torch_version"] == "2.8.0+cu126")
    profile = source["execution_profile"]
    _require(profile in ("trusted-local-v1", "strict-linux-cpu-v1") and source["platform"] in ("linux", "windows"))
    _require(type(source["device"]) is str and _DEVICE.fullmatch(source["device"]) is not None)
    _require(profile != "strict-linux-cpu-v1" or (source["platform"], source["device"]) == ("linux", "cpu"))
    _require(source["recipe_profile"] in (SMOKE_RECIPE, *RESEARCH_RECIPES))
    images = source["train_images"]
    _require(type(images) is dict and set(images) == set(source["plan"]["split_plan"]["train_member_ids"]))
    for digest in images.values():
        domain._sha(digest)


def _policy(value):
    _fields(value, ("schema_version", "id", "rules"))
    _require(type(value["schema_version"]) is int and value["schema_version"] == 1)
    validate_rules(value["rules"])
    _require(value["id"] == _digest(["model-lake-policy-v1", value["rules"]]))


def _reference(state, reference):
    _fields(reference, ("version_id", "evaluation_id"))
    version = state["versions"][reference["version_id"]]
    _require(version["status"] not in {"rejected", "unregistered"} and reference["evaluation_id"] in version["evaluations"])


def _apply(lake, replay, versions, event, prior):
    action = event["action"]
    current = replay["versions"]
    if action == "register":
        version_id = event["version_id"]
        _require(version_id not in current)
        item = versions[version_id]
        parent = parent_of(item["source"]["plan"])
        if parent is not None:
            _require(item["parent"] in current and current[item["parent"]]["status"] != "unregistered")
            _same(parent, describe_parent(replay["scope"], current[item["parent"]]))
        current[version_id] = {**item, "status": "candidate", "evaluations": {}}
    elif action == "unregister":
        item = current[event["version_id"]]
        _require(lake._can_unregister(replay, item))
        item["status"] = "unregistered"
    elif action == "reregister":
        item = current[event["version_id"]]
        _require(item["status"] == "unregistered")
        _require(item["parent"] is None or current[item["parent"]]["status"] != "unregistered")
        item["status"] = "candidate"
    elif action == "attach_evaluation":
        item = current[event["version_id"]]
        evidence_id = event["evaluation_id"]
        _require(item["status"] not in {"rejected", "unregistered"} and evidence_id not in item["evaluations"])
        entry = versions[event["version_id"]]["evaluations"][evidence_id]
        _require(event["run_id"] == entry["result"]["run_id"])
        item["evaluations"][evidence_id] = entry
    elif action in ("establish_baseline", "replace_baseline"):
        reference = event["baseline"]
        previous = replay["baseline"]
        _same(previous, event["previous_baseline"])
        _require((action == "replace_baseline") == (previous is not None) and reference != previous)
        _reference(replay, reference)
        replay["baseline"] = reference
    elif action == "set_policy":
        value = event["policy"]
        _policy(value)
        _require(value != replay["policy"])
        replay["policy"] = value
    elif action == "assess":
        report = event["assessment"]
        comparison = lake._comparison(None, replay, report["candidate"], report["evaluation_id"])
        expected = {"revision": event["revision"], **comparison}
        expected["id"] = _digest(["model-lake-assessment-v1", expected])
        _same(expected, report)
    elif action == "reject":
        item = current[event["version_id"]]
        _require(item["status"] == "candidate" and
                 (replay["baseline"] or {}).get("version_id") != item["id"])
        item["status"] = "rejected"
    else:
        item = current[event["version_id"]]
        previous = replay["active"]
        _require(previous == event["previous_active"] and previous != item["id"] and item["status"] not in {"rejected", "unregistered"})
        if action == "promote":
            report = prior.get("assessment") if prior is not None else None
            _require(report is not None and report["eligible"] and
                     report["id"] == event["assessment_id"] and report["candidate"] == item["id"])
        elif action == "select":
            _require(item["status"] == "superseded" or (replay["baseline"] or {}).get("version_id") == item["id"])
        else:
            _require(previous is not None and item["status"] == "superseded")
        if previous is not None:
            current[previous]["status"] = "superseded"
        item["status"] = "active"
        replay["active"] = item["id"]


def validate_state(lake, state):
    versions = state["versions"]
    _require(type(versions) is dict and len(versions) <= MAX_VERSIONS)
    seen_sources = set()
    for version_id, item in versions.items():
        domain._sha(version_id)
        _fields(item, _VERSION)
        _source(item["source"])
        source_key = (item["source"]["run_id"], item["source"]["role"])
        _require(source_key not in seen_sources and version_id == item["id"] == lake._version_id(item["source"]))
        seen_sources.add(source_key)
        parent = parent_of(item["source"]["plan"])
        _require(item["parent"] == (parent["version_id"] if parent is not None else None))
        _text(item["name"], 120)
        _text(item["description"], 2000)
        _time(item["created_at"])
        entries = item["evaluations"]
        _require(type(entries) is dict and len(entries) <= 8)
        for evidence_id, entry in entries.items():
            domain._sha(evidence_id)
            verify_evidence(entry, item["source"], version_id, state["scope"], evidence_id)
    replay = lake._empty()
    prior = None
    for revision, event in enumerate(state["events"], 1):
        action = event["action"]
        _fields(event, ("revision", "action", "at", *_FIELDS[action]))
        _require(type(event["revision"]) is int and event["revision"] == revision)
        _time(event["at"])
        if "reason" in event:
            lake._reason(event["reason"])
        _apply(lake, replay, versions, event, prior)
        replay["events"].append(event)
        prior = event
    for key in ("active", "baseline", "policy", "versions"):
        _same(replay[key], state[key])
