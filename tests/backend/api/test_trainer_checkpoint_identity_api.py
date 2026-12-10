from __future__ import annotations

import builtins
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import tempfile
import unittest
from unittest.mock import patch
import urllib.request

from fastapi import FastAPI
from fastapi.testclient import TestClient

from core.trainer import checkpoint_identity as engine
from gui.web.backend.api import trainer
from gui.web.backend.services import custom_model_uploads as uploads


ROUTE = "/api/trainer/checkpoint-identities"


class TrainerCheckpointIdentityApiTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.reference = "managed:" + "a" * 32 + ".pt"
        self.path = self.root / self.reference.removeprefix("managed:")
        self.payload = b"opaque bytes, deliberately not a checkpoint"
        self.path.write_bytes(self.payload)
        root_patch = patch.object(trainer, "managed_weights_root", return_value=self.root)
        root_patch.start()
        self.addCleanup(root_patch.stop)
        app = FastAPI()
        app.include_router(trainer.router)
        self.app = app
        self.client = TestClient(app)
        self.client.__enter__()
        self.addCleanup(self.client.__exit__, None, None, None)

    def post(self, body=None):
        return self.client.post(ROUTE, json={"managed_reference": self.reference} if body is None else body)

    def error(self, body, status=422, code="invalid_checkpoint_reference"):
        response = self.post(body)
        self.assertEqual(response.status_code, status, response.text)
        self.assertEqual(response.json()["detail"]["code"], code)
        self.assertNotIn(str(self.root), response.text)
        self.assertNotIn("private OS detail", response.text)
        return response

    def test_success_opaque_bytes_and_privacy(self):
        response = self.post()
        self.assertEqual(response.status_code, 200, response.text)
        data = response.json()
        self.assertEqual(set(data), {"managed_reference", "content_identity"})
        self.assertEqual(data["managed_reference"], self.reference)
        identity = engine.checkpoint_identity_from_dict(data["content_identity"])
        self.assertEqual(identity.byte_count, len(self.payload))
        self.assertEqual(identity.sha256, hashlib.sha256(self.payload).hexdigest())
        self.assertNotIn(str(self.root), response.text)
        for key in ("path", "task", "model", "framework", "adapter", "compatible", "can_start_training"):
            self.assertNotIn(key, data["content_identity"])

    def test_repeat_transient_success(self):
        self.assertEqual(self.post().json(), self.post().json())

    def test_equal_bytes_different_references(self):
        other = "managed:" + "b" * 32 + ".pth"
        (self.root / other.removeprefix("managed:")).write_bytes(self.payload)
        self.assertEqual(self.post().json()["content_identity"],
                         self.post({"managed_reference": other}).json()["content_identity"])

    def test_empty_file_is_opaque_success(self):
        self.path.write_bytes(b"")
        response = self.post()
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["content_identity"]["byte_count"], 0)

    def test_unknown_namespace(self):
        self.error({"managed_reference": "unknown:model"})

    def test_forged_reference_and_raw_value(self):
        for value in (str(self.path), "../weights.pt", "managed:../outside.pt",
                      "managed:" + "A" * 32 + ".pt", self.reference + "\n"):
            self.error({"managed_reference": value})

    def test_missing_managed_file(self):
        self.error({"managed_reference": "managed:" + "f" * 32 + ".pth"}, 404, "checkpoint_not_found")

    def test_directory_target(self):
        self.path.unlink()
        self.path.mkdir()
        self.error({"managed_reference": self.reference}, 422, "checkpoint_not_regular_file")

    def test_inspection_failure_private_error(self):
        with patch.object(uploads, "inspect_path", side_effect=OSError("private OS detail " + str(self.root))):
            self.error({"managed_reference": self.reference}, 422, "unsafe_path")

    def test_root_resolution_failure_private_error(self):
        with patch.object(trainer, "managed_weights_root", side_effect=OSError("private OS detail")):
            self.error({"managed_reference": self.reference}, 422, "unsafe_path")

    def test_unexpected_value_error_propagates(self):
        for operation in ("identify_managed_checkpoint", "managed_weights_root"):
            with self.subTest(operation=operation), \
                 patch.object(trainer, operation, side_effect=ValueError("Unexpected internal failure")):
                with self.assertRaisesRegex(ValueError, "Unexpected internal failure"):
                    self.post()

    def test_unexpected_value_error_returns_private_server_error(self):
        with TestClient(self.app, raise_server_exceptions=False) as client:
            for operation in ("identify_managed_checkpoint", "managed_weights_root"):
                with self.subTest(operation=operation), \
                     patch.object(trainer, operation, side_effect=ValueError("Private internal " + str(self.root))):
                    response = client.post(ROUTE, json={"managed_reference": self.reference})
                self.assertEqual(response.status_code, 500)
                self.assertNotIn("unsafe_path", response.text)
                self.assertNotIn("Private internal", response.text)
                self.assertNotIn(str(self.root), response.text)

    def test_unexpected_final_resolver_value_error_propagates(self):
        original = trainer.resolve_managed_checkpoint_reference
        calls = 0
        def resolve(reference, root):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise ValueError("Unexpected final resolver failure")
            return original(reference, root)
        with patch.object(trainer, "resolve_managed_checkpoint_reference", side_effect=resolve):
            with self.assertRaisesRegex(ValueError, "Unexpected final resolver failure"):
                self.post()

    def test_unreadable(self):
        with patch.object(engine.os, "open", side_effect=PermissionError("private OS detail " + str(self.root))):
            self.error({"managed_reference": self.reference}, 409, "checkpoint_unreadable")

    def test_changed_during_hash(self):
        original = trainer.resolve_managed_checkpoint_reference
        calls = 0
        def resolve(reference, root):
            nonlocal calls
            calls += 1
            if calls == 2:
                self.path.write_bytes(b"changed")
            return original(reference, root)
        with patch.object(trainer, "resolve_managed_checkpoint_reference", side_effect=resolve):
            self.error({"managed_reference": self.reference}, 409, "checkpoint_changed_during_identity")

    def test_strict_extra_fields(self):
        for key in ("task", "model", "framework", "configuration", "adapter", "snapshot_id", "extra"):
            self.error({"managed_reference": self.reference, key: "forbidden"})

    def test_raw_path_field(self):
        self.error({"path": str(self.path)})
        self.error({"managed_reference": self.reference, "path": str(self.path)})

    def test_client_digest_fields(self):
        for key in ("sha256", "checkpoint_content_id", "checkpoint_content_digest", "content_identity"):
            self.error({"managed_reference": self.reference, key: "a" * 64})

    def test_missing_and_wrong_reference_types(self):
        self.error({})
        for value in (None, True, 1, 1.0, [], {}):
            self.error({"managed_reference": value})
        for body in ([], "reference", 42):
            self.error(body)

    def test_malformed_duplicate_and_nonfinite_json(self):
        valid = json.dumps({"managed_reference": self.reference})
        for raw in ("{", b"\xff", valid[:-1] + ',"managed_reference":"unknown"}',
                    '{"managed_reference":NaN}', '{"managed_reference":Infinity}',
                    '{"managed_reference":1e400}', "[" * 2000):
            with patch.object(trainer, "managed_weights_root") as root:
                response = self.client.post(ROUTE, content=raw, headers={"Content-Type": "application/json"})
            self.assertEqual(response.status_code, 422, response.text)
            self.assertEqual(response.json()["detail"]["code"], "invalid_checkpoint_reference")
            root.assert_not_called()

    def test_post_only_openapi_and_methods(self):
        paths = self.app.openapi()["paths"]
        allowed = {ROUTE, "/api/trainer/checkpoints/acquire"}
        self.assertEqual({path for path in paths if "checkpoint" in path}, allowed)
        for path in sorted(allowed):
            with self.subTest(path=path):
                operations = paths[path]
                self.assertEqual(set(operations), {"post"})
                self.assertIn("200", operations["post"]["responses"])
                for method in ("GET", "DELETE", "PUT", "PATCH"):
                    self.assertEqual(self.client.request(method, path).status_code, 405)

    def test_no_session_dataset_or_snapshot_dependency(self):
        names = ("get_session", "resolve_training_root", "AppOutputLifecycle", "build_inventory",
                 "select_from_inventory", "create_snapshot_spec", "materialize_snapshot",
                 "load_materialized_snapshot", "create_dataset_split_plan", "dataset_export_lock")
        with ExitStack() as stack:
            guards = [stack.enter_context(patch.object(trainer, name,
                      side_effect=AssertionError("Unexpected dataset dependency"))) for name in names]
            response = self.post()
        self.assertEqual(response.status_code, 200, response.text)
        for guard in guards:
            guard.assert_not_called()

    def test_no_writes_network_process_or_model_import(self):
        before = {path.name: (path.read_bytes(), path.stat().st_mtime_ns) for path in self.root.iterdir()}
        original_open, original_import, original_os_open = builtins.open, builtins.__import__, os.open
        def read_only(file, mode="r", *args, **kwargs):
            if any(letter in mode for letter in "wax+"):
                raise AssertionError("Unexpected write")
            return original_open(file, mode, *args, **kwargs)
        def read_only_os(path, flags, *args, **kwargs):
            if flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC):
                raise AssertionError("Unexpected write")
            return original_os_open(path, flags, *args, **kwargs)
        def inert_import(name, *args, **kwargs):
            if name.split(".")[0] in {"torch", "ultralytics", "pickle", "safetensors", "onnx", "tensorflow"}:
                raise AssertionError("Unexpected model/format import")
            return original_import(name, *args, **kwargs)
        with ExitStack() as stack:
            stack.enter_context(patch.object(builtins, "open", side_effect=read_only))
            stack.enter_context(patch.object(builtins, "__import__", side_effect=inert_import))
            stack.enter_context(patch.object(engine.os, "open", side_effect=read_only_os))
            guards = [stack.enter_context(patch.object(target, name, side_effect=AssertionError("Unexpected side effect")))
                      for target, name in ((subprocess, "Popen"), (socket.socket, "connect"),
                                           (urllib.request, "urlopen"), (uploads, "store_custom_weights"),
                                           (Path, "write_bytes"), (Path, "write_text"), (Path, "mkdir"),
                                           (Path, "rename"), (Path, "unlink"), (os, "replace"), (os, "utime"))]
            response = self.post()
        self.assertEqual(response.status_code, 200, response.text)
        for guard in guards:
            guard.assert_not_called()
        after = {path.name: (path.read_bytes(), path.stat().st_mtime_ns) for path in self.root.iterdir()}
        self.assertEqual(before, after)
