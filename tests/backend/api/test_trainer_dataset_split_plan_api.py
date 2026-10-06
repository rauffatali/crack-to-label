from __future__ import annotations

import hashlib
import json
import os
import unittest
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from core.trainer.materialized_snapshot import canonical_json
from core.trainer import dataset_split_plan as split_engine

from gui.web.backend.api import trainer
from tests.core.trainer.test_materialization import SnapshotFixture
from tests.core.trainer.test_dataset_split_plan import AUTO


class TrainerDatasetSplitPlanApiTests(SnapshotFixture, unittest.TestCase):
    def setUp(self):
        super().setUp()
        self.snapshot = self.materialize(self.make_spec(self.images))
        self.ids = [item.stable_image_id for item in self.snapshot.manifest.members]
        root_patch = patch.dict(os.environ, {"CRACK_TO_LABEL_TRAINING_ROOT": str(self.storage)})
        root_patch.start()
        self.addCleanup(root_patch.stop)
        session_patch = patch.object(trainer, "get_session", side_effect=AssertionError("Live session access is forbidden"))
        self.session_access = session_patch.start()
        self.addCleanup(session_patch.stop)
        app = FastAPI()
        app.include_router(trainer.router)
        self.app = app
        self.client = TestClient(app)
        self.client.__enter__()
        self.addCleanup(self.client.__exit__, None, None, None)

    def payload(self, split=None):
        return {"snapshot_id": self.snapshot.manifest.snapshot_id, "split": split or dict(AUTO)}

    def explicit(self, train=None, validation=None):
        return {"kind": "explicit", "policy_version": 1,
                "train_member_ids": self.ids[:-1] if train is None else train,
                "validation_member_ids": self.ids[-1:] if validation is None else validation}

    def post(self, payload=None):
        return self.client.post("/api/trainer/dataset-split-plans", json=self.payload() if payload is None else payload)

    def error(self, payload, status=422, code="invalid_split_plan"):
        response = self.post(payload)
        self.assertEqual(response.status_code, status, response.text)
        self.assertEqual(response.json()["detail"]["code"], code)
        self.assertNotIn(str(self.dataset), response.text)
        self.assertNotIn(str(self.storage), response.text)
        return response

    def tree(self):
        # This root is owned by this test's TemporaryDirectory.
        return {path.relative_to(self.storage).as_posix():
                hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None
                for path in self.storage.rglob("*")}

    def test_automatic_success_repeat_and_response(self):
        first, second = self.post(), self.post()
        self.assertEqual(first.status_code, 200, first.text)
        self.assertEqual(first.json(), second.json())
        self.assertEqual(set(first.json()), {"split_plan", "class_map", "summaries", "diagnostics"})
        self.assertEqual(first.json()["class_map"], [item.to_dict() for item in self.snapshot.spec.class_map])
        self.assertNotIn("reused", first.text)
        self.assertNotIn(str(self.storage), first.text)
        self.assertNotIn(str(self.dataset), first.text)

    def test_explicit_success_order_independence(self):
        first = self.post(self.payload(self.explicit()))
        second = self.post(self.payload(self.explicit(list(reversed(self.ids[:-1])), self.ids[-1:])))
        self.assertEqual(first.status_code, 200, first.text)
        self.assertEqual(first.json(), second.json())

    def test_unknown_snapshot(self):
        self.error({**self.payload(), "snapshot_id": "f" * 64}, 404, "snapshot_not_found")

    def test_corrupt_snapshot(self):
        member = self.snapshot.manifest.members[0]
        (self.snapshot.path / member.image_path).write_bytes(b"corrupt")
        self.error(self.payload(), 409, "snapshot_corrupt")

    def test_unsupported_materialization_schema(self):
        path = self.snapshot.path / "manifest.json"
        value = json.loads(path.read_bytes())
        value["schema_version"] = 2
        path.write_bytes(canonical_json(value))
        self.error(self.payload(), 422, "unsupported_materialization_schema")

    def test_unsafe_snapshot_ids(self):
        for value in ("../outside", str(self.dataset), "A" * 64, "g" * 64, "a" * 63):
            self.error({**self.payload(), "snapshot_id": value}, 422, "unsafe_path")

    def test_unsafe_training_root(self):
        with patch.dict(os.environ, {"CRACK_TO_LABEL_TRAINING_ROOT": "relative-root"}):
            self.error(self.payload(), 422, "unsafe_path")

    def test_automatic_strict_integer_validation(self):
        for key, values in (("algorithm_version", [True, 1.0, "1", 0, 2]),
                            ("seed", [True, 1.0, "1", -1, 2147483648]),
                            ("validation_percent", [True, 20.0, "20", 0, 51])):
            for value in values:
                with self.subTest(key=key, value=value):
                    self.error(self.payload({**AUTO, key: value}))

    def test_explicit_policy_strict_integer_validation(self):
        for value in (True, 1.0, "1", 0, 2):
            self.error(self.payload({**self.explicit(), "policy_version": value}))

    def test_nonfinite_request(self):
        for value in ("NaN", "Infinity", "-Infinity", "1e400"):
            raw = json.dumps(self.payload()).replace('"seed": 123', f'"seed": {value}')
            response = self.client.post("/api/trainer/dataset-split-plans", content=raw,
                                        headers={"Content-Type": "application/json"})
            self.assertEqual(response.status_code, 422, response.text)
            self.assertEqual(response.json()["detail"]["code"], "invalid_split_plan")

    def assert_raw_parse_error(self, raw):
        with patch.object(trainer, "resolve_training_root") as root, \
             patch.object(split_engine, "load_materialized_snapshot") as load:
            response = self.client.post("/api/trainer/dataset-split-plans", content=raw,
                                        headers={"Content-Type": "application/json"})
        self.assertEqual(response.status_code, 422, response.text)
        self.assertEqual(response.json()["detail"]["code"], "invalid_split_plan")
        root.assert_not_called()
        load.assert_not_called()
        self.assertNotIn("4300", response.text)
        self.assertNotIn(str(self.storage), response.text)

    def test_oversized_seed_integer_raw_body(self):
        raw = json.dumps(self.payload()).replace('"seed": 123', '"seed": ' + "9" * 5000)
        self.assert_raw_parse_error(raw)

    def test_oversized_percent_integer_raw_body(self):
        raw = json.dumps(self.payload()).replace('"validation_percent": 20', '"validation_percent": ' + "9" * 5000)
        self.assert_raw_parse_error(raw)

    def test_malformed_json_route_local(self):
        self.assert_raw_parse_error("{")
        response = self.client.post("/api/trainer/snapshots", content="{",
                                    headers={"Content-Type": "application/json"})
        self.assertEqual(response.status_code, 422)
        self.assertIsInstance(response.json()["detail"], list)

    def test_post_parse_domain_code_preserved(self):
        self.error(self.payload(self.explicit([self.ids[0]] * 2, self.ids[1:])),
                   422, "split_member_duplicate")

    def test_partition_errors(self):
        cases = [("split_member_unknown", self.explicit(["f" * 64], self.ids)),
                 ("split_member_missing", self.explicit(self.ids[:1], self.ids[2:])),
                 ("split_member_duplicate", self.explicit([self.ids[0]] * 2, self.ids[1:])),
                 ("split_member_duplicate", self.explicit(self.ids[:-1], self.ids))]
        for code, split in cases:
            self.error(self.payload(split), 422, code)

    def test_empty_and_invalid_member_arrays(self):
        for value in ([], [True], [123], ["images/a.png"], ["A" * 64], "ids", None):
            self.error(self.payload({**self.explicit(), "train_member_ids": value}))

    def test_top_level_extra_fields(self):
        for key in ("task", "model", "config", "path", "training_root", "inventory_token", "source_dataset", "class_map"):
            self.error({**self.payload(), key: "forbidden"})

    def test_nested_extra_fields_both_variants(self):
        for split in (AUTO, self.explicit()):
            for key in ("task", "model", "config", "path", "training_root", "epochs", "class_map"):
                self.error(self.payload({**split, key: "forbidden"}))

    def test_missing_and_unknown_discriminator(self):
        for split in ({"seed": 1}, {"kind": "test"}, {"kind": "automatic"}, {"kind": "explicit"}):
            self.error(self.payload(split))
        self.error({"split": AUTO})

    def test_no_live_dataset_or_session_needed(self):
        self.session.dataset_path = None
        self.session.images.clear()
        response = self.post()
        self.assertEqual(response.status_code, 200, response.text)
        self.session_access.assert_not_called()
        self.assertFalse(self.session.can_start_training)

    def test_no_storage_execution_download_or_session_mutation(self):
        before = self.tree()
        session_before = dict(vars(self.session))
        with patch("subprocess.Popen", side_effect=AssertionError("process forbidden")), \
             patch("urllib.request.urlopen", side_effect=AssertionError("download forbidden")), \
             patch("requests.get", side_effect=AssertionError("download forbidden")):
            for split in (AUTO, self.explicit()):
                response = self.post(self.payload(split))
                self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(self.tree(), before)
        self.assertEqual(vars(self.session), session_before)
        self.session_access.assert_not_called()

    def test_only_post_route(self):
        paths = self.app.openapi()["paths"]
        routes = [path for path in paths if "dataset-split-plans" in path]
        self.assertEqual(routes, ["/api/trainer/dataset-split-plans"])
        self.assertEqual(set(paths[routes[0]]), {"post"})
        for method in ("get", "delete"):
            self.assertEqual(getattr(self.client, method)("/api/trainer/dataset-split-plans").status_code, 405)

    def duplicate_snapshot(self):
        (self.dataset / self.images[1]).write_bytes((self.dataset / self.images[0]).read_bytes())
        self.approve(self.images[1])
        snapshot = self.materialize(self.make_spec(self.images))
        ids = {member.normalized_source_path: member.stable_image_id for member in snapshot.manifest.members}
        return snapshot, ids

    def test_explicit_duplicate_bytes_cross_split(self):
        snapshot, ids = self.duplicate_snapshot()
        split = self.explicit([ids[self.images[0]], ids[self.images[2]]], [ids[self.images[1]]])
        self.error({"snapshot_id": snapshot.manifest.snapshot_id, "split": split}, 422, "split_duplicate_image_bytes")

    def test_automatic_duplicate_bytes_conflict(self):
        from core.trainer.dataset_split_plan import AutomaticSplitPolicy, _automatic
        snapshot, ids = self.duplicate_snapshot()
        seed = next(seed for seed in range(100) if
                    ((ids[self.images[0]] in _automatic(snapshot, AutomaticSplitPolicy(1, seed, 20))[1]) !=
                     (ids[self.images[1]] in _automatic(snapshot, AutomaticSplitPolicy(1, seed, 20))[1])))
        before = self.tree()
        self.error({"snapshot_id": snapshot.manifest.snapshot_id, "split": {**AUTO, "seed": seed}},
                   422, "split_duplicate_image_bytes")
        self.assertEqual(self.tree(), before)

    def test_unrelated_validation_behavior_unchanged(self):
        response = self.client.post("/api/trainer/snapshots", json={"extra": True})
        self.assertEqual(response.status_code, 422)
        self.assertIsInstance(response.json()["detail"], list)
