"""Cross-project annotation uses owned copies and leaves both registries intact."""

import os
import subprocess
import sys
import threading
import unittest
from unittest.mock import patch

from core.storage import ApplicationStorage
from core.trainer.model_lake import ModelLake, ModelLakeError
from core.trainer.training_run_store import TrainingRunStore
from gui.web.backend.api import ai, model_lake, trainer
from gui.web.backend.services import model_lake_inference as inference
from gui.web.backend.session import SessionState
from tests.backend.api import test_trainer_training_submissions as fixtures
from tests.core.trainer import test_model_lake as models


class Runner:
    device = "cpu"
    closed = False

    def close(self):
        self.closed = True


class AnnotationCatalog(fixtures.ApplicationFixture, unittest.TestCase):
    url = "/api/model-lake/catalog"

    def setUp(self):
        super().setUp()
        self.client.app.include_router(model_lake.router)
        self.state = SessionState(dataset_path=self.dataset, labels=["other", "crack"])
        self.addCleanup(self.state.reset)
        for module in (trainer, model_lake):
            self.enterContext(patch.object(module, "get_session", return_value=self.state))
        self.auth = dict(params={"project_scope": self.scope}, headers={"X-Trainer-Control": self.jobs.token(self.scope)})
        self.app = ApplicationStorage.open()
        self.fixture = models.ModelLakeTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.enterContext(patch("core.trainer.model_lake.capture_training", self.fixture.capture))

    def register(self, name="Source"):
        path = self.workspace / name
        path.mkdir()
        project = self.app.register_project(path)
        TrainingRunStore.initialize(project=project)
        self.fixture.project = project
        self.fixture.lake = lake = ModelLake(project)
        entry = lake.register(self.fixture.run_id, "best", name="Road model")
        return lake, entry

    def catalog(self):
        response = self.client.get(self.url, **self.auth)
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.headers["Cache-Control"], "no-store")
        return response.json()

    def request(self, entry, **changes):
        return dict(source_scope=entry["source_scope"], version_id=entry["id"], revision=entry["revision"],
                    sha256=entry["sha256"], mode="preview", device="cpu", trust_acknowledged=True,
                    dataset_generation=self.state._dataset_load_attempt_id) | changes

    def load(self, entry, status=202, **changes):
        response = self.client.post(self.url + "/load", json=self.request(entry, **changes), **self.auth)
        self.assertEqual(response.status_code, status, response.text)
        return response.json()

    def wait(self):
        self.assertTrue(inference.LOAD_SLOT.acquire(timeout=10))
        inference.LOAD_SLOT.release()
        return ai._status(self.state)

    def test_fresh_noncreating_authority_and_partial_inventory(self):
        self.assertEqual(self.client.get(self.url, params=self.auth["params"]).status_code, 403)
        empty = self.workspace / "empty"
        with patch.dict(os.environ, CRACK_TO_LABEL_APP_ROOT=str(empty)):
            self.assertEqual(self.catalog()["versions"], [])
            self.assertFalse(empty.exists())
        self.assertEqual(self.catalog()["versions"], [])
        self.assertFalse(ModelLake(self.project_storage).root.exists())
        first, _ = self.register()
        first.project.project_root.rmdir()
        second, _ = self.register("Second")
        rows = self.catalog()["versions"]
        self.assertEqual([v["name"] for v in rows], ["Road model"] * 2)
        self.assertEqual({v["source_scope"] for v in rows}, {first.project.scope_id, second.project.scope_id})
        (second.root / "registry.json").write_bytes(b"{}")
        (self.project_storage.root / "project.json").write_bytes(b"{}")
        result = self.catalog()
        self.assertEqual(len(result["issues"]), 2)
        self.assertEqual([row["id"] for row in result["versions"]], [first.snapshot()["events"][0]["version_id"]])

    def test_preview_preserves_science_and_protects_pending_and_loaded_use(self):
        lake, item = self.register()
        before = lake.snapshot()
        row, = self.catalog()["versions"]
        runner = Runner()
        started, resume = threading.Event(), threading.Event()

        def create(*args):
            started.set()
            resume.wait(8)
            return runner

        with patch.object(inference, "_runner", create):
            response = self.load(row)
            try:
                self.assertTrue(started.wait(5))
                with self.assertRaisesRegex(ModelLakeError, "unregister_loaded"):
                    lake.unregister(item["id"], revision=1)
            finally:
                resume.set()
            status = self.wait()
        self.assertIsNone(status.error_code)
        identity = status.loaded_model
        self.assertEqual(identity.generation, response["attempt_id"])
        self.assertEqual(identity.project_scope, lake.project.scope_id)
        self.assertEqual(identity.destination_scope, self.scope)
        self.assertEqual(identity.display_name, "Road model")
        self.assertTrue(identity.preview)
        with self.assertRaisesRegex(ModelLakeError, "unregister_loaded"):
            lake.unregister(item["id"], revision=1)
        self.assertEqual(lake.snapshot(), before)
        self.assertEqual(ModelLake(self.project_storage).snapshot()["revision"], 0)
        unload = {"generation": identity.generation, "source_scope": identity.project_scope,
                  "version_id": identity.version_id}
        self.assertEqual(self.client.post(self.url + "/unload", json=unload, **self.auth).status_code, 200)
        self.assertTrue(runner.closed)
        lake.unregister(item["id"], revision=1)
        self.assertFalse(self.catalog()["versions"])

    def test_reject_untrusted_incompatible_stale_and_unauthorized(self):
        lake, item = self.register()
        row, = self.catalog()["versions"]
        for change in ({"trust_acknowledged": False}, {"device": "invalid"}, {"source_scope": "../other"},
                       {"path": "checkpoint.pt"}):
            self.load(row, 422, **change)
        for change in ({"revision": 0}, {"sha256": "a" * 64}, {"dataset_generation": 99}, {"mode": "session"}):
            self.load(row, 409, **change)
        for labels in ([], ["unrelated"], ["crack", "crack"]):
            self.state.labels = labels
            self.assertEqual(self.catalog()["versions"][0]["compatibility_error"], "annotation_class_mapping_changed")
            self.load(row, 409)
        lake.reject(item["id"], revision=1, reason="review")
        rejected, = self.catalog()["versions"]
        self.assertEqual(rejected["compatibility_error"], "version_rejected")
        self.load(rejected, 409)

    def test_changed_bytes_and_superseded_epoch_never_replace_runner(self):
        lake, item = self.register()
        row, = self.catalog()["versions"]
        previous = Runner()
        self.state.set_ai_runner(previous, {"model": "Prior"})
        failed = Runner()

        def supersede(*args):
            self.state.begin_dataset_load_attempt()
            return failed

        with patch.object(inference, "_runner", supersede):
            self.load(row)
            self.assertEqual(self.wait().error_code, "project_changed")
        self.assertTrue(failed.closed)
        artifact = lake.root / (row["sha256"] + ".pt")
        artifact.write_bytes(b"x" * len(self.fixture.data))
        self.assertEqual(self.catalog()["versions"][0]["compatibility_error"], "artifact_invalid")
        self.load(row, 409)
        self.assertIs(self.state.ai_runner, previous)
        self.assertFalse(previous.closed)

    def test_approved_session_switch_does_not_set_active_or_baseline(self):
        lake, first = self.register()
        last = lake.register(self.fixture.run_id, "last", name="Road model")
        for index, item in enumerate((first, last)):
            evidence = self.fixture.add_evidence(item, 0.4)
            lake.set_baseline(item["id"], evidence, revision=lake.snapshot()["revision"],
                              replace=bool(index), reason="Reviewed reference")
            lake.select(item["id"], revision=lake.snapshot()["revision"], reason="Use reference")
        before = lake.snapshot()
        rows = self.catalog()["versions"]
        old = next(row for row in rows if row["id"] == first["id"])
        self.assertEqual(old["status"], "superseded")
        self.assertEqual(old["evaluations"][0]["scores"]["box.map50"], 0.4)
        first_runner = Runner()
        with patch.object(inference, "_runner", return_value=first_runner):
            self.load(old, mode="session")
            status = self.wait()
        self.assertEqual(status.loaded_model.selection_mode, "session")
        self.assertFalse(status.loaded_model.preview)
        self.assertEqual(lake.snapshot(), before)
        with patch.object(inference, "_runner", side_effect=ModelLakeError("annotation_insufficient_memory")):
            self.load(old, mode="session")
            failed = self.wait()
        self.assertEqual(failed.loaded_model, status.loaded_model)
        self.assertNotEqual(failed.requested_model.generation, status.loaded_model.generation)
        self.assertEqual(failed.error_code, "annotation_insufficient_memory")
        self.assertFalse(first_runner.closed)
        self.register("Another")
        other = next(row for row in self.catalog()["versions"] if row["source_scope"] != lake.project.scope_id)
        with patch.object(inference, "_runner", return_value=Runner()):
            self.load(other)
            current = self.wait().loaded_model
        self.assertTrue(first_runner.closed)
        self.assertEqual(current.project_scope, other["source_scope"])
        self.assertEqual(lake.snapshot(), before)
        stale = dict(source_scope=old["source_scope"], version_id=old["id"], generation=status.loaded_model.generation)
        self.assertEqual(self.client.post(self.url + "/unload", json=stale, **self.auth).status_code, 409)
        self.assertEqual(ai._status(self.state).loaded_model, current)

    def test_same_project_and_changed_revision_during_load(self):
        self.fixture.project = self.project_storage
        lake = ModelLake(self.project_storage)
        item = lake.register(self.fixture.run_id, "best")
        row, = self.catalog()["versions"]
        runner = Runner()

        def change(*args):
            lake.register(self.fixture.run_id, "last")
            return runner

        with patch.object(inference, "_runner", change):
            self.load(row)
            self.assertEqual(self.wait().error_code, "stale_revision")
        self.assertTrue(runner.closed)
        self.assertIsNone(self.state.ai_runner)
        with patch.object(inference, "_runner", return_value=Runner()):
            self.load(row, revision=2)
            actual = self.wait().loaded_model
        self.assertEqual(actual.destination_scope, actual.project_scope)
        self.assertEqual(actual.version_id, item["id"])
        self.state.labels = ["pothole"]
        self.assertFalse(self.state.is_current_runner(self.state.ai_runner, actual.generation))

    def test_budget_limits_and_unsafe_artifacts(self):
        lake, _ = self.register()
        lake.register(self.fixture.run_id, "last")
        with patch("core.trainer.model_catalog.MAX_ROWS", 1):
            result = self.catalog()
            self.assertEqual(len(result["versions"]), 1)
            self.assertTrue(result["truncated"])
        with patch("core.trainer.model_catalog.MAX_PROJECTS", 1):
            self.assertTrue(self.catalog()["truncated"])
        with patch("core.trainer.model_catalog.MAX_VERIFY_BYTES", 0):
            self.assertEqual(self.catalog()["versions"][0]["verification"], "verify_on_load")
        artifact = lake.root / (self.fixture.digest + ".pt")
        os.link(artifact, self.workspace / "alias.pt")
        for row in self.catalog()["versions"]:
            self.assertEqual(row["compatibility_error"], "artifact_invalid")
            self.load(row, 409)

    def test_provider_task_follows_the_loaded_runner_during_replacement(self):
        for source in ("built_in", "managed_upload", "external_local"):
            config = {"model": "YOLO11", "size": "n", "category": "Object Detection", "source_type": source}
            self.state.begin_ai_attempt(config)
            self.state.set_ai_runner(Runner(), config)
            self.state.begin_ai_attempt({"model": "YOLO11 Segmentation", "category": "Instance Segmentation"})
            status = ai._status(self.state)
            self.assertEqual(status.loaded_model.source_type, source)
            self.assertEqual(status.loaded_model.task, "Object Detection")
            self.assertEqual(status.requested_model.task, "Instance Segmentation")

    def test_auto_resolves_within_registered_contract_and_rejects_device_drift(self):
        self.register()
        row, = self.catalog()["versions"]
        for cuda, expected in ((False, "cpu"), (True, "cuda")):
            runner = Runner()
            runner.device = expected
            with patch("torch.cuda.is_available", return_value=cuda), patch.object(
                    inference, "_runner", return_value=runner) as make:
                self.load(row, device="auto")
                actual = self.wait().loaded_model
            self.assertEqual(make.call_args.args[4], expected)
            self.assertEqual(actual.requested_device, "auto")
            self.assertEqual(actual.device, expected)
        self.load(row, 422, device="mps")
        with patch("torch.cuda.is_available", return_value=True), patch.object(inference, "_runner", return_value=Runner()):
            self.load(row, device="cuda")
            failed = self.wait()
        self.assertEqual(failed.error_code, "annotation_device_mismatch")
        self.assertEqual(failed.loaded_model, actual)

    def test_device_and_framework_failures_cannot_install_a_model(self):
        self.register()
        row, = self.catalog()["versions"]
        with patch.object(inference, "version", return_value="unsupported"):
            self.load(row, 409)
        with patch.object(inference, "available_memory", return_value=(0, None)):
            self.load(row)
            self.assertEqual(self.wait().error_code, "annotation_insufficient_memory")
        with patch("torch.cuda.is_available", return_value=False):
            self.load(row, device="cuda")
            self.assertEqual(self.wait().error_code, "annotation_device_unavailable")
        self.assertIsNone(self.state.ai_runner)

    def test_separate_process_cannot_retire_a_loaded_version(self):
        lake, item = self.register()
        row, = self.catalog()["versions"]
        with patch.object(inference, "_runner", return_value=Runner()):
            self.load(row)
            self.assertIsNone(self.wait().error_code)
        script = """
import sys
from core.storage import ApplicationStorage
from core.trainer.model_lake import ModelLake, ModelLakeError

lake = ModelLake(ApplicationStorage.open().open_project(sys.argv[1]))
try:
    lake.reject(sys.argv[2], revision=1, reason="Independent review")
except ModelLakeError as error:
    print(error.code)
else:
    print("rejected")
"""
        def attempt():
            result = subprocess.run([sys.executable, "-B", "-c", script, lake.project.scope_id, item["id"]],
                                    timeout=45, capture_output=True, text=True, check=True)
            return result.stdout.strip()

        self.assertEqual(attempt(), "unregister_loaded")
        self.state.reset()
        self.assertEqual(attempt(), "rejected")

    def test_superseded_request_and_replaced_destination_are_not_installed(self):
        self.register()
        row, = self.catalog()["versions"]
        for supersede in (lambda: self.state.begin_ai_attempt({"model": "replacement"}), self.state.reset):
            retired = Runner()

            def create(*args):
                supersede()
                return retired

            with patch.object(inference, "_runner", create):
                self.load(row)
                self.assertFalse(self.wait().loaded)
            self.assertTrue(retired.closed)
            self.assertIsNone(self.state.ai_runner)
