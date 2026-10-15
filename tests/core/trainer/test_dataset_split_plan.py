from __future__ import annotations

from dataclasses import FrozenInstanceError, replace
import hashlib
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from core.trainer import dataset_split_plan as engine
from core.trainer.materialized_snapshot import (canonical_json, MaterializedSnapshot,
    MaterializedSnapshotManifest, MaterializedSnapshotMember, MaterializedFileDescriptor)
from core.trainer.snapshot_spec import SnapshotSpec, SnapshotClass, SnapshotSummary
from tests.core.trainer.test_materialization import SnapshotFixture


def fixture(count=5, *, empty=False, classes=True):
    """Already-verified evidence for pure partition tests; no filesystem authority."""
    ids = tuple(f"{index:064x}" for index in range(1, count + 1))
    members = tuple(MaterializedSnapshotMember(item, f"images/{item}.png", "d" * 64, "polygons",
                                   "confirmed_empty" if empty else "approved_for_training",
                                   0 if empty else index + 1, "e" * 64,
                                   f"images/{item}.png", f"annotations/{item}.json")
                    for index, item in enumerate(ids))
    files = tuple(MaterializedFileDescriptor(member.image_path, 0,
                                  hashlib.sha256(member.stable_image_id.encode()).hexdigest())
                  for member in members)
    class_map = (SnapshotClass(0, "crack"),) if classes else ()
    summary = SnapshotSummary(count, sum(m.annotation_count for m in members), count if empty else 0, len(class_map))
    manifest = MaterializedSnapshotManifest("trainer_materialized_snapshot_v1", 1, 1, "a" * 64,
        "a" * 64, "b" * 64, "c" * 64, summary, len(files), 0, files, members)
    spec = SnapshotSpec(1, 1, "b" * 64, "b" * 64, "c" * 64, class_map, (), summary, "fixture")
    return MaterializedSnapshot(Path("unused"), manifest, spec)


AUTO = {"kind": "automatic", "algorithm_version": 1, "seed": 123, "validation_percent": 20}


class DatasetSplitPlanTests(unittest.TestCase):
    def setUp(self):
        self.snapshot = fixture()
        self.ids = [item.stable_image_id for item in self.snapshot.manifest.members]

    def create(self, split=None, snapshot=None):
        snapshot = snapshot or self.snapshot
        with patch.object(engine, "load_materialized_snapshot", return_value=snapshot) as load:
            result = engine.create_dataset_split_plan(snapshot.manifest.snapshot_id, split or AUTO, root=Path("unused"))
        load.assert_called_once_with(Path("unused"), snapshot.manifest.snapshot_id)
        return result

    def explicit(self, train=None, validation=None):
        return {"kind": "explicit", "policy_version": 1,
                "train_member_ids": self.ids[:-1] if train is None else train,
                "validation_member_ids": self.ids[-1:] if validation is None else validation}

    def error(self, code, action):
        with self.assertRaises(engine.DatasetSplitPlanError) as caught:
            action()
        self.assertEqual(caught.exception.code, code)

    def decode(self, value=None):
        return engine.dataset_split_plan_from_dict(value or self.create()["split_plan"])

    def rehash(self, payload):
        semantic = {key: value for key, value in payload.items() if key not in ("split_plan_id", "split_plan_digest")}
        semantic["domain"] = engine.SPLIT_PLAN_DOMAIN
        digest = hashlib.sha256(canonical_json(semantic)).hexdigest()
        return {**payload, "split_plan_id": digest, "split_plan_digest": digest}

    def test_frozen_nested_immutable(self):
        plan = self.decode()
        for target, field, value in ((plan, "snapshot_id", "0" * 64), (plan.split_policy, "seed", 4)):
            with self.assertRaises(FrozenInstanceError):
                setattr(target, field, value)
        self.assertIsInstance(plan.train_member_ids, tuple)
        copied = plan.to_dict()
        copied["train_member_ids"].clear()
        self.assertTrue(plan.train_member_ids)

    def test_schema_and_identity(self):
        plan = self.decode()
        self.assertEqual(plan.schema_version, 1)
        self.assertEqual(plan.split_plan_id, plan.split_plan_digest)
        self.assertNotIn("domain", plan.to_dict())

    def test_json_roundtrip(self):
        plan = self.decode()
        self.assertEqual(engine.dataset_split_plan_from_json(canonical_json(plan.to_dict())), plan)
        self.assertEqual(engine.dataset_split_plan_from_json(json.dumps(plan.to_dict())), plan)

    def test_unknown_and_missing_fields(self):
        for key in ("task", "summaries", "diagnostics", "domain", "created_at", "root"):
            self.error("invalid_split_plan", lambda key=key: self.decode({**self.create()["split_plan"], key: "extra"}))
        payload = self.create()["split_plan"]
        del payload["snapshot_id"]
        self.error("invalid_split_plan", lambda: self.decode(payload))

    def test_unsupported_schema(self):
        self.error("unsupported_split_plan_schema", lambda: self.decode({**self.create()["split_plan"], "schema_version": 2}))

    def test_schema_strict_types(self):
        for value in (True, 1.0, "1", None):
            self.error("invalid_split_plan", lambda value=value: self.decode({**self.create()["split_plan"], "schema_version": value}))

    def test_policy_strict_types_and_bounds(self):
        for key, values in (("algorithm_version", [True, 1.0, "1", 0, 2]),
                            ("seed", [True, 1.0, "1", -1, 2147483648, float("inf"), float("nan")]),
                            ("validation_percent", [True, 20.0, "20", 0, 51])):
            for value in values:
                with self.subTest(key=key, value=value):
                    self.error("invalid_split", lambda: self.create({**AUTO, key: value}))

    def test_explicit_version_strict(self):
        for value in (True, 1.0, "1", 0, 2):
            self.error("invalid_split", lambda: self.create({**self.explicit(), "policy_version": value}))

    def test_policy_unknown_fields_and_kind(self):
        for split in ({**AUTO, "extra": 1}, {**self.explicit(), "task": "bbox"}):
            self.error("invalid_split_plan", lambda: self.create(split))
        self.error("invalid_split", lambda: self.create({"kind": "test"}))
        payload = self.create()["split_plan"]
        payload["split_policy"]["extra"] = 1
        self.error("invalid_split_plan", lambda: self.decode(payload))

    def test_duplicate_json_keys_at_every_level(self):
        raw = json.dumps(self.create()["split_plan"])
        for value in (raw.replace('"schema_version": 1', '"schema_version": 1, "schema_version": 1'),
                      raw.replace('"seed": 123', '"seed": 123, "seed": 123')):
            self.error("invalid_split_plan", lambda: engine.dataset_split_plan_from_json(value))

    def test_nonfinite_and_malformed_json(self):
        for value in ('{"value": NaN}', '{"value": Infinity}', '{"value": -Infinity}', '{', b'\xff', '[]', 'null', 1):
            self.error("invalid_split_plan", lambda: engine.dataset_split_plan_from_json(value))

    def test_oversized_schema_integer_json(self):
        raw = json.dumps(self.create()["split_plan"]).replace('"schema_version": 1', '"schema_version": ' + "9" * 5000)
        self.error("invalid_split_plan", lambda: engine.dataset_split_plan_from_json(raw))

    def test_oversized_policy_integer_json(self):
        raw = json.dumps(self.create()["split_plan"]).replace('"seed": 123', '"seed": ' + "9" * 5000)
        self.error("invalid_split_plan", lambda: engine.dataset_split_plan_from_json(raw))

    def test_json_post_parse_domain_codes_preserved(self):
        payload = self.create()["split_plan"]
        cases = [("split_plan_digest_mismatch", {**payload, "split_plan_digest": "0" * 64}),
                 ("invalid_split", {**payload, "split_policy": {**AUTO, "seed": -1}}),
                 ("split_member_duplicate", {**payload, "train_member_ids": [self.ids[0]] * 2})]
        for code, value in cases:
            self.error(code, lambda: engine.dataset_split_plan_from_json(json.dumps(value)))

    def test_invalid_ids(self):
        for value in ("A" * 64, "a" * 63, "g" * 64, "images/a.png", 1, True, None, []):
            for key in ("snapshot_id", "spec_digest", "class_map_digest", "split_plan_id", "split_plan_digest"):
                self.error("invalid_split_plan", lambda: self.decode({**self.create()["split_plan"], key: value}))
            self.error("invalid_split_plan", lambda: self.create(self.explicit([value], self.ids[1:])))

    def test_noncanonical_arrays_rejected(self):
        payload = self.create(self.explicit())["split_plan"]
        payload["train_member_ids"].reverse()
        self.error("invalid_split_plan", lambda: self.decode(self.rehash(payload)))

    def test_decoder_array_types(self):
        for value in (tuple(self.ids[:-1]), "ids", None):
            self.error("invalid_split_plan", lambda: self.decode({**self.create()["split_plan"], "train_member_ids": value}))

    def test_decoder_duplicate_and_overlap(self):
        payload = self.create(self.explicit())["split_plan"]
        self.error("split_member_duplicate", lambda: self.decode({**payload, "train_member_ids": [self.ids[0]] * 2}))
        self.error("split_member_duplicate", lambda: self.decode({**payload, "validation_member_ids": [self.ids[0]]}))

    def test_decoder_empty_splits(self):
        for key in ("train_member_ids", "validation_member_ids"):
            self.error("invalid_split", lambda: self.decode({**self.create()["split_plan"], key: []}))

    def test_digest_and_id_mismatch(self):
        payload = self.create()["split_plan"]
        for key in ("split_plan_id", "split_plan_digest"):
            self.error("split_plan_digest_mismatch", lambda: self.decode({**payload, key: "0" * 64}))

    def test_explicit_membership_digest_tampering(self):
        payload = self.create(self.explicit())["split_plan"]
        payload["train_member_ids"], payload["validation_member_ids"] = payload["validation_member_ids"], payload["train_member_ids"]
        self.error("split_plan_digest_mismatch", lambda: self.decode(payload))

    def test_explicit_input_order_independence(self):
        first = self.create(self.explicit(self.ids[:3], self.ids[3:]))
        second = self.create(self.explicit(list(reversed(self.ids[:3])), list(reversed(self.ids[3:]))))
        self.assertEqual(first, second)
        self.assertEqual(first["split_plan"]["split_policy"], {"kind": "explicit", "policy_version": 1})

    def test_automatic_deterministic_and_order_independent(self):
        first = self.create()
        self.assertEqual(first, self.create())
        reversed_snapshot = fixture()
        reversed_snapshot = replace(reversed_snapshot, manifest=replace(reversed_snapshot.manifest,
                                    members=tuple(reversed(reversed_snapshot.manifest.members))))
        self.assertEqual(first, self.create(snapshot=reversed_snapshot))
        for key in ("train_member_ids", "validation_member_ids"):
            self.assertEqual(first["split_plan"][key], sorted(first["split_plan"][key]))

    def test_golden_assignment_and_digest(self):
        plan = self.create()["split_plan"]
        self.assertEqual(plan["validation_member_ids"], [f"{2:064x}"])
        self.assertEqual(plan["train_member_ids"], [f"{index:064x}" for index in (1, 3, 4, 5)])
        self.assertEqual(plan["split_plan_digest"], "a92e4be4df30830d501bffa94fcab560ebe3ec8ef2b0e64728316a1ed8f48ab3")

    def test_algorithm_independent_reference(self):
        for count in (2, 3, 5, 11):
            snapshot = fixture(count)
            for percent in (1, 20, 50):
                for seed in (0, 123, 2147483647):
                    request = {**AUTO, "seed": seed, "validation_percent": percent}
                    ranks = sorted((hashlib.sha256(json.dumps({"domain": "trainer_dataset_split_assignment_v1",
                        "algorithm_version": 1, "spec_digest": "b" * 64, "seed": seed,
                        "stable_image_id": member.stable_image_id}, sort_keys=True, separators=(",", ":"),
                        ensure_ascii=False, allow_nan=False).encode("utf-8")).hexdigest(), member.stable_image_id)
                        for member in snapshot.manifest.members)
                    n = min(count - 1, max(1, (count * percent + 50) // 100))
                    plan = self.create(request, snapshot)["split_plan"]
                    self.assertEqual(plan["validation_member_ids"], sorted(item for _, item in ranks[:n]))
                    self.assertEqual(plan["train_member_ids"], sorted(item for _, item in ranks[n:]))

    def test_n1_rejected_both_modes(self):
        for split in (AUTO, self.explicit()):
            self.error("invalid_split", lambda: self.create(split, fixture(1)))

    def test_n2_and_n3_cardinality(self):
        for count in (2, 3):
            result = self.create(snapshot=fixture(count))
            self.assertEqual(result["summaries"]["validation"]["member_count"], 1)
            self.assertEqual(result["summaries"]["train"]["member_count"], count - 1)

    def test_partition_unknown_missing_duplicate_overlap_empty(self):
        cases = [("split_member_unknown", self.explicit(["f" * 64], self.ids)),
                 ("split_member_missing", self.explicit(self.ids[:1], self.ids[2:])),
                 ("split_member_duplicate", self.explicit([self.ids[0]] * 2, self.ids[1:])),
                 ("split_member_duplicate", self.explicit(self.ids[:-1], self.ids)),
                 ("invalid_split", self.explicit([], self.ids)),
                 ("invalid_split", self.explicit(self.ids, []))]
        for code, split in cases:
            self.error(code, lambda: self.create(split))

    def test_confirmed_empty_preserved_and_summary(self):
        snapshot = fixture()
        object.__setattr__(snapshot.manifest.members[0], "annotation_count", 0)
        object.__setattr__(snapshot.manifest.members[0], "approval_state", "confirmed_empty")
        result = self.create(self.explicit(self.ids[1:], self.ids[:1]), snapshot)
        self.assertEqual(result["summaries"]["validation"], {"member_count": 1, "positive_member_count": 0,
            "confirmed_empty_member_count": 1, "annotation_primitive_count": 0})
        self.assertEqual(result["summaries"]["train"]["annotation_primitive_count"], 14)
        self.assertEqual(result["summaries"]["train"]["positive_member_count"], 4)
        self.assertEqual(set(result["split_plan"]["train_member_ids"] + result["split_plan"]["validation_member_ids"]), set(self.ids))

    def test_all_negative_and_empty_class_map_diagnostics(self):
        result = self.create(snapshot=fixture(3, empty=True, classes=False))
        self.assertEqual(result["diagnostics"], [
            {"code": "zero_positive_members", "split": "train"},
            {"code": "high_confirmed_empty_fraction", "split": "train"},
            {"code": "zero_positive_members", "split": "validation"},
            {"code": "high_confirmed_empty_fraction", "split": "validation"},
            {"code": "empty_class_map"}, {"code": "tiny_validation_split", "split": "validation"}])
        self.assertEqual(sum(s["confirmed_empty_member_count"] for s in result["summaries"].values()), 3)

    def test_allocation_adjusted_diagnostic(self):
        result = self.create({**AUTO, "validation_percent": 1}, fixture(3))
        self.assertIn({"code": "split_allocation_adjusted"}, result["diagnostics"])
        self.assertNotIn({"code": "split_allocation_adjusted"}, self.create(snapshot=fixture(3))["diagnostics"])

    def test_high_empty_fraction_threshold(self):
        snapshot = fixture(4)
        object.__setattr__(snapshot.manifest.members[0], "approval_state", "confirmed_empty")
        result = self.create(self.explicit(self.ids[:2], self.ids[2:4]), snapshot)
        self.assertFalse(any(item["code"] == "high_confirmed_empty_fraction" for item in result["diagnostics"]))

    def duplicate(self, snapshot, first, second):
        object.__setattr__(snapshot.manifest.files[second], "sha256", snapshot.manifest.files[first].sha256)

    def test_duplicates_within_train_allowed(self):
        snapshot = fixture()
        self.duplicate(snapshot, 0, 1)
        self.create(self.explicit(), snapshot)

    def test_duplicates_within_validation_allowed(self):
        snapshot = fixture()
        self.duplicate(snapshot, 0, 1)
        self.create(self.explicit(self.ids[2:], self.ids[:2]), snapshot)

    def test_duplicates_across_explicit_rejected(self):
        snapshot = fixture()
        self.duplicate(snapshot, 0, 4)
        self.error("split_duplicate_image_bytes", lambda: self.create(self.explicit(), snapshot))

    def test_automatic_duplicate_conflict_no_reassignment(self):
        result = self.create()["split_plan"]
        snapshot = fixture()
        train = self.ids.index(result["train_member_ids"][0])
        validation = self.ids.index(result["validation_member_ids"][0])
        self.duplicate(snapshot, train, validation)
        self.error("split_duplicate_image_bytes", lambda: self.create(snapshot=snapshot))
        self.assertEqual(AUTO, {"kind": "automatic", "algorithm_version": 1, "seed": 123, "validation_percent": 20})

    def test_snapshot_spec_and_class_digest_binding(self):
        for key in ("snapshot_id", "spec_digest", "class_map_digest"):
            payload = {**self.create()["split_plan"], key: "d" * 64}
            plan = self.decode(self.rehash(payload))
            self.error("invalid_split_plan", lambda: engine.validate_dataset_split_plan(plan, self.snapshot))

    def test_future_validator_exhaustive_partition(self):
        payload = self.create(self.explicit())["split_plan"]
        for code, train in (("split_member_unknown", ["f" * 64]), ("split_member_missing", [self.ids[0]])):
            plan = self.decode(self.rehash({**payload, "train_member_ids": train}))
            self.error(code, lambda: engine.validate_dataset_split_plan(plan, self.snapshot))

    def test_automatic_rehashed_assignment_tampering(self):
        payload = self.create()["split_plan"]
        payload["train_member_ids"], payload["validation_member_ids"] = payload["validation_member_ids"], payload["train_member_ids"]
        plan = self.decode(self.rehash(payload))
        self.error("invalid_split_plan", lambda: engine.validate_dataset_split_plan(plan, self.snapshot))

    def test_automatic_rehashed_policy_tampering(self):
        payload = self.create()["split_plan"]
        payload["split_policy"]["validation_percent"] = 50
        plan = self.decode(self.rehash(payload))
        self.error("invalid_split_plan", lambda: engine.validate_dataset_split_plan(plan, self.snapshot))

    def test_summaries_diagnostics_are_derived_not_identity(self):
        result = self.create()
        result["summaries"].clear()
        result["diagnostics"].clear()
        plan = self.decode(result["split_plan"])
        fresh = engine.dataset_split_plan_response(plan, self.snapshot)
        self.assertEqual(fresh, self.create())
        self.assertNotIn("summaries", plan.semantic_payload())
        self.assertNotIn("diagnostics", plan.semantic_payload())


class DatasetSplitPlanSnapshotTests(SnapshotFixture, unittest.TestCase):
    def test_same_semantic_spec_different_sealed_realization(self):
        first = self.materialize()
        second = self.materialize(replace(self.spec, created_at="2027-01-01T00:00:00+00:00", app_version="later"))
        responses = [engine.create_dataset_split_plan(item.manifest.snapshot_id, AUTO, root=self.storage)
                     for item in (first, second)]
        plans = [item["split_plan"] for item in responses]
        self.assertEqual(plans[0]["spec_digest"], plans[1]["spec_digest"])
        self.assertNotEqual(plans[0]["snapshot_id"], plans[1]["snapshot_id"])
        self.assertNotEqual(plans[0]["split_plan_id"], plans[1]["split_plan_id"])
        for key in ("train_member_ids", "validation_member_ids"):
            self.assertEqual(plans[0][key], plans[1][key])

    def test_deep_loader_independent_of_live_dataset(self):
        snapshot = self.materialize()
        self.session.dataset_path = None
        self.revoke()
        result = engine.create_dataset_split_plan(snapshot.manifest.snapshot_id, AUTO, root=self.storage)
        self.assertEqual(result["split_plan"]["snapshot_id"], snapshot.manifest.snapshot_id)
