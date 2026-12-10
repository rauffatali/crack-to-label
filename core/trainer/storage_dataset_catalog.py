"""Advisory dataset labels derived from immutable metadata and saved intents.

Listing reads bounded metadata only. Neither labels nor recorded splits grant
readiness, publication reuse, or cleanup authority.
"""
from collections import defaultdict
from datetime import datetime
import json

from . import materialized_snapshot as sealed
from . import provider_dataset_publication as publications
from .snapshot_spec import snapshot_spec_from_json, validate_snapshot_spec

_MAX_METADATA = 32 << 20
_MAX_SPLITS = 8


def _time(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()


def _summary(spec):
    return {"created_at": spec.created_at, **spec.summary.to_dict()}


def read_snapshot_metadata(directory, identifier):
    encoded_manifest = publications.read_file(directory, "manifest.json", limit=_MAX_METADATA)
    manifest = sealed.manifest_from_dict(sealed.decode_json(encoded_manifest))
    encoded = publications.read_file(directory, "spec.json", limit=_MAX_METADATA)
    spec = snapshot_spec_from_json(encoded)
    validate_snapshot_spec(spec)
    descriptor = next((row for row in manifest.files if row.relative_path == "spec.json"), None)
    if (manifest.snapshot_id != identifier or descriptor is None
            or descriptor.byte_size != len(encoded) or descriptor.sha256 != sealed.sha256(encoded)
            or sealed.canonical_json(spec.to_dict()) != encoded
            or manifest.spec_digest != spec.spec_digest
            or manifest.class_map_digest != spec.class_map_digest
            or manifest.summary != spec.summary):
        sealed._corrupt("Snapshot metadata binding mismatch.")
    return manifest, spec, encoded_manifest


def publication_metadata(directory, identifier, scope):
    encoded = publications.read_file(directory, "manifest.json", limit=publications.MAX_METADATA_BYTES)
    marker = publications.read_file(directory, "owner.json", limit=8192)
    value = json.loads(encoded)
    if (marker != publications.canonical({"schema_version": 1, "scope_id": scope,
                "publication_id": identifier, "manifest_sha256": publications.digest(encoded)})
            or publications.canonical(value) != encoded or value["scope_id"] != scope
            or value["publication_id"] != identifier):
        raise publications.PublicationError("publication_corrupt")
    provenance = value["provenance"]
    plan = provenance.get("plan") or {}
    population = ((provenance.get("dataset_binding") or {}).get("population")
                  or provenance.get("selection") or plan.get("split_plan") or {})
    snapshot_id = population.get("snapshot_id") or plan.get("snapshot_id")
    if type(snapshot_id) is not str or not sealed._DIGEST.fullmatch(snapshot_id):
        snapshot_id = None
    train = population.get("train_member_ids")
    validation = population.get("validation_member_ids")
    held_out = population.get("member_ids")
    classes = provenance.get("class_order")
    return {"snapshot_id": snapshot_id, "source_snapshot_id": plan.get("snapshot_id"),
            "member_count": len(train)+len(validation) if isinstance(train,list) and isinstance(validation,list)
                            else len(held_out) if isinstance(held_out,list) else None,
            "train_count": len(train) if isinstance(train,list) else None,
            "validation_count": len(validation) if isinstance(validation,list) else None,
            "class_count": len(classes) if isinstance(classes,list) else None,
            "dataset_role": "independent_test" if isinstance(held_out,list) else "training"}


class DatasetCatalog:
    def __init__(self, runs, receipts, lake):
        self.names = {}
        self.dates = {}
        self.uses = defaultdict(list)
        self.publications = defaultdict(list)
        for run in runs:
            self.dates[("run", run["run_id"])] = run["created_at"]
        for receipt in receipts:
            sid = receipt["submission_id"]
            intent = receipt["intent"]
            name = intent.get("experiment_name")
            when = receipt["created_at"]
            self.dates[("submission", sid)] = when
            if name:
                self.names[("submission", sid)] = name
                if receipt.get("run_id"):
                    self.names[("run", receipt["run_id"])] = name
            publication = (receipt.get("preparation") or {}).get("publication_id") or receipt["publication_id"]
            if publication:
                self.publications[publication].append((when, name))
            if receipt["kind"] == "training" and intent.get("snapshot_id"):
                self.uses[intent["snapshot_id"]].append({
                    "id": sid, "name": name or "Previous training setup", "created_at": when,
                    "split": intent["split"], "named": bool(name)})
        for version_id, version in lake["versions"].items():
            if version["name"]:
                self.names[("model_version", version_id)] = version["name"]
            self.dates[("model_version", version_id)] = version["created_at"]
            source = version["source"]
            self.publications[source["publication_id"]].append((version["created_at"], version["name"]))
        for run in runs:
            run_id = run["run_id"]
            if "evaluation" in run:
                continue
            plan = run["plan"]
            # The accepted intent is preferred over its reciprocal run.
            if any(row["id"] == (run.get("submission") or {}).get("submission_id")
                   for row in self.uses[plan["snapshot_id"]]):
                continue
            self.uses[plan["snapshot_id"]].append({
                "id": run_id, "name": self.names.get(("run",run_id), "Previous training run"),
                "created_at": run["created_at"], "split": plan["split_plan"],
                "named": ("run",run_id) in self.names})
        for records in self.uses.values():
            records.sort(key=lambda row: (_time(row["created_at"]),row["id"]), reverse=True)

    def describe(self, kind, identifier):
        value = {}
        if name := self.names.get((kind,identifier)):
            value["name"] = name
        if when := self.dates.get((kind,identifier)):
            value["created_at"] = when
        return value or None

    def references(self, refs):
        return [{**edge, **({"name": name} if (name := self.names.get((edge["kind"],edge["id"]))) else {})}
                for edge in refs]

    def previous_splits(self, identifier, spec):
        members = {member.stable_image_id for member in spec.members}
        seen = set()
        result = []
        for row in self.uses[identifier]:
            train = row["split"]["train_member_ids"]
            validation = row["split"]["validation_member_ids"]
            if (not train or not validation or len(set(train)) != len(train)
                    or len(set(validation)) != len(validation) or set(train)&set(validation)
                    or not set(train+validation) <= members):
                continue
            signature = (tuple(sorted(train)), tuple(sorted(validation)))
            if signature in seen:
                continue
            seen.add(signature)
            result.append({**{key:row[key] for key in ("id","name","created_at")},
                           "train_member_ids":train, "validation_member_ids":validation})
            if len(result) == _MAX_SPLITS:
                break
        return result

    def snapshot(self, identifier, spec):
        result = _summary(spec)
        records = self.uses[identifier]
        names = list(dict.fromkeys(row["name"] for row in records if row["named"]))
        result["name"] = names[0] if names else f"Dataset of {spec.summary.member_count} images"
        result["experiment_names"] = names
        result["last_used_at"] = records[0]["created_at"] if records else None
        splits = self.previous_splits(identifier,spec)
        if splits:
            result.update(train_count=len(splits[0]["train_member_ids"]),
                          validation_count=len(splits[0]["validation_member_ids"]))
        return result

    def publication(self, identifier, metadata):
        rows = sorted(self.publications[identifier], key=lambda row:_time(row[0]), reverse=True)
        names = list(dict.fromkeys(name for _,name in rows if name))
        return {**metadata, "name": names[0] if names else (
                    "Prepared dataset" if metadata.get("member_count") is None
                    else f"Prepared dataset of {metadata['member_count']} images"),
                "experiment_names": names, "last_used_at": rows[0][0] if rows else None}
