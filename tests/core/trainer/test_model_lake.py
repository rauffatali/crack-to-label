import hashlib
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from concurrent.futures import ThreadPoolExecutor
from unittest import TestCase
from unittest.mock import patch

from core.storage import ApplicationStorage


class ModelLakeTests(TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        source = root / "source"
        source.mkdir()
        self.app = ApplicationStorage.initialize(root_override=root / "storage")
        self.project = self.app.register_project(source)
        from core.trainer.model_lake import ModelLake
        self.lake = ModelLake(self.project)
        self.run_id = "00000000000040008000000000000001"
        self.data = b"checkpoint"
        self.digest = hashlib.sha256(self.data).hexdigest()

    @contextmanager
    def capture(self, project, run_id, role):
        self.assertEqual(project.scope_id, self.project.scope_id)
        yield {
            "run_id": run_id, "role": role, "sha256": self.digest, "bytes": len(self.data),
            "output_sha256": "1" * 64, "plan": {}, "software": {}, "train_images": {},
        }, lambda directory, name: self.write(directory, name)

    def write(self, directory, name):
        from core.trainer.training_workspace import _write
        _write(directory, name, self.data)

    def register(self, role="best"):
        with patch("core.trainer.model_lake.capture_training", self.capture):
            return self.lake.register(self.run_id, role)

    def test_explicit_role_idempotency_and_shared_bytes(self):
        best = self.register()
        self.assertEqual(best, self.register())
        last = self.register("last")
        self.assertNotEqual(best["id"], last["id"])
        state = self.lake.snapshot()
        self.assertEqual(state["active"], None)
        self.assertEqual(state["revision"], 2)
        self.assertEqual(state["capacity"]["artifact_bytes"], len(self.data))
        for version in (best, last):
            with self.lake.checkpoint(version["id"]) as stream:
                self.assertEqual(stream.read(), self.data)

    def test_concurrent_duplicate_creates_one_event(self):
        with patch("core.trainer.model_lake.capture_training", self.capture):
            with ThreadPoolExecutor(max_workers=2) as executor:
                first, second = list(executor.map(lambda _: self.lake.register(self.run_id, "best"), range(2)))
        self.assertEqual(first, second)
        self.assertEqual(self.lake.snapshot()["revision"], 1)

    def test_changed_bytes_fail_before_registration(self):
        from core.trainer.model_lake import ModelLakeError
        self.digest = "3" * 64
        with self.assertRaises(ModelLakeError) as error:
            self.register()
        self.assertEqual(error.exception.code, "artifact_invalid")
        self.assertFalse(self.lake.snapshot()["versions"])
        self.digest = hashlib.sha256(self.data).hexdigest()
        self.assertEqual(self.register()["source"]["sha256"], self.digest)

    def test_corrupted_artifact_fails_closed_after_reopening(self):
        from core.trainer.model_lake import ModelLake, ModelLakeError
        item = self.register()
        path = self.lake.root / (self.digest + ".pt")
        path.write_bytes(b"x" * len(self.data))
        reopened = ModelLake(self.app.open_project(self.project.scope_id))
        self.assertEqual(reopened.snapshot()["versions"][item["id"]]["status"], "candidate")
        with self.assertRaises(ModelLakeError), reopened.checkpoint(item["id"]):
            self.fail("corrupted checkpoint opened")

    def test_baseline_and_active_are_independent_and_rollback_uses_history(self):
        from core.trainer.model_lake import ModelLakeError
        baseline = self.register()
        candidate = self.register("last")
        self.add_evidence(baseline, 0.3)
        self.add_evidence(candidate, 0.4)
        self.lake.set_baseline(baseline["id"], "e" * 64, revision=4, replace=False, reason="Initial reference")
        self.assertIsNone(self.lake.snapshot()["active"])
        self.lake.select(baseline["id"], revision=5, reason="Select baseline")
        self.lake.set_policy([{"metric": "box.map50", "direction": "maximize",
                               "minimum": 0.1, "required": True}], revision=6)
        assessment = self.lake.assess(candidate["id"], "e" * 64, revision=7)
        self.assertTrue(assessment["eligible"])
        with self.assertRaises(ModelLakeError) as error:
            self.lake.promote(candidate["id"], assessment["id"], revision=7, reason="Stale request")
        self.assertEqual(error.exception.code, "stale_revision")
        self.lake.promote(candidate["id"], assessment["id"], revision=8, reason="Policy passed")
        self.assertEqual(self.lake.snapshot()["active"], candidate["id"])
        self.lake.rollback(None, revision=9, reason="Restore annotation model")
        state = self.lake.snapshot()
        self.assertEqual(state["active"], baseline["id"])
        self.assertEqual(state["baseline"]["version_id"], baseline["id"])
        self.assertEqual(state["events"][-1]["previous_active"], candidate["id"])

    def add_evidence(self, item, score):
        contract = {"dataset_role": "independent_test", "population": {"digest": "data"},
                    "images": {"test": "test-content"}, "settings": {}, "algorithm": {},
                    "metric_schema": 2, "geometry": {}, "pixels": None, "task": {},
                    "environment": {}, "framework": "8.4.2"}
        result = {"result": {"output_sha256": "e" * 64}, "contract": contract,
                  "observations": {"box.map50": score}}
        with patch("core.trainer.model_lake_science.evidence", return_value=result):
            self.lake.attach(item["id"], self.run_id, revision=self.lake.snapshot()["revision"])

    def test_inference_descriptor_comes_from_registered_semantic_identity(self):
        from gui.web.backend.services.model_lake_inference import descriptor_for
        from models.ultralytics.train.model_support import create_ultralytics_model_identity

        for family, label in (("yolov8", "YOLOv8"), ("yolo11", "YOLO11"), ("yolo26", "YOLO26")):
            for head, suffix in (("detect", ""), ("instance_segment", " Segmentation")):
                model = create_ultralytics_model_identity(model_family=family, model_scale="s", architecture_head=head)
                entry = {"source": {"plan": {"model_identity": model.to_dict()}}}
                descriptor, target = descriptor_for(entry)
                self.assertEqual(descriptor.name, label + suffix)
                self.assertEqual(target.model_identity.model_scale, "s")

    def test_explicit_capacity_and_interrupted_transfer_recovery(self):
        from core.trainer.model_lake import ModelLakeError
        with patch("core.trainer.model_lake.MAX_PROJECT_BYTES", len(self.data) - 1):
            with self.assertRaises(ModelLakeError) as error:
                self.register()
        self.assertEqual(error.exception.code, "artifact_capacity")
        writer = self.write

        def interrupted(directory, name):
            writer(directory, name)
            raise RuntimeError("interrupted")

        with patch.object(self, "write", interrupted), self.assertRaisesRegex(RuntimeError, "^interrupted$"):
            self.register()
        self.assertEqual(self.lake.snapshot()["capacity"]["pending_bytes"], 0)
        self.assertFalse(self.lake.snapshot()["versions"])
        self.assertEqual(self.register()["source"]["sha256"], self.digest)

    def test_hardlinked_checkpoint_is_refused(self):
        import os
        from core.trainer.model_lake import ModelLakeError
        item = self.register()
        target = self.lake.root / (self.digest + ".pt")
        os.link(target, self.lake.root.parent / "linked.pt")
        with self.assertRaises(ModelLakeError):
            with self.lake.checkpoint(item["id"]):
                self.fail("hardlinked checkpoint opened")

    def test_copied_registry_cannot_authorize_another_project(self):
        import shutil
        from core.trainer.model_lake import ModelLake, ModelLakeError
        self.register()
        source = self.project.project_root.with_name("second-project")
        source.mkdir()
        other = ModelLake(self.app.register_project(source))
        shutil.copytree(self.lake.root, other.root)
        with self.assertRaises(ModelLakeError) as error:
            other.snapshot()
        self.assertEqual(error.exception.code, "registry_invalid")

    def test_malformed_registry_does_not_reset_selection(self):
        from core.trainer.model_lake import ModelLakeError
        self.register()
        (self.lake.root / "registry.json").write_text('{"registry": {}, "registry": {}}', encoding="utf-8")
        with self.assertRaises(ModelLakeError) as error:
            self.lake.snapshot()
        self.assertEqual(error.exception.code, "registry_invalid")

    def test_concurrent_rejections_compare_and_swap(self):
        from core.trainer.model_lake import ModelLakeError
        best, last = self.register(), self.register("last")
        def reject(item):
            try:
                self.lake.reject(item["id"], revision=2, reason="Reviewed")
                return "accepted"
            except ModelLakeError as error:
                return error.code
        with ThreadPoolExecutor(max_workers=2) as executor:
            outcomes = list(executor.map(reject, (best, last)))
        self.assertCountEqual(outcomes, ("accepted", "stale_revision"))
        self.assertEqual(self.lake.snapshot()["revision"], 3)

    def test_artifact_path_links_are_rejected_after_registration(self):
        import os
        from core.trainer.model_lake import ModelLakeError
        item = self.register()
        artifact = self.lake.root / (self.digest + ".pt")
        outside = self.lake.root.parent / "outside.pt"
        artifact.rename(outside)
        try:
            os.symlink(outside, artifact)
        except OSError as error:
            self.skipTest(f"Symlink creation unavailable: {error.winerror if os.name == 'nt' else error.errno}")
        with self.assertRaises(ModelLakeError):
            with self.lake.checkpoint(item["id"]):
                self.fail("symlink was followed")
        self.assertEqual(outside.read_bytes(), self.data)

    def test_failed_runtime_request_keeps_the_loaded_identity(self):
        from gui.web.backend.services.model_lake_inference import _load_failed, runtime
        from gui.web.backend.session import SessionState
        session = SessionState()
        previous = {"model_version_id": "previous", "checkpoint_sha256": self.digest}
        session.ai_active_config = previous
        attempt = session.begin_ai_attempt({"model_version_id": "requested"})
        _load_failed(session, "stale-attempt", "artifact_invalid")
        self.assertTrue(runtime(session)["loading"])
        _load_failed(session, attempt, "artifact_invalid")
        status = runtime(session)
        self.assertFalse(status["loading"])
        self.assertEqual(status["version_id"], "previous")
        self.assertEqual(status["error"], "artifact_invalid")
        self.assertEqual(session.ai_config, previous)

    def test_baseline_replacement_invalidates_assessment_and_active_rejection_is_refused(self):
        from core.trainer.model_lake import ModelLakeError
        baseline, candidate = self.register(), self.register("last")
        self.add_evidence(baseline, 0.3)
        self.add_evidence(candidate, 0.4)
        self.lake.set_baseline(baseline["id"], "e" * 64, revision=4, replace=False, reason="Initial")
        with self.assertRaises(ModelLakeError) as error:
            self.lake.set_baseline(candidate["id"], "e" * 64, revision=5, replace=False, reason="Initial")
        self.assertEqual(error.exception.code, "baseline_state_changed")
        self.lake.select(baseline["id"], revision=5, reason="Selected")
        with self.assertRaises(ModelLakeError) as error:
            self.lake.reject(baseline["id"], revision=6, reason="Invalid")
        self.assertEqual(error.exception.code, "rejection_ineligible")
        self.lake.set_policy([{"metric": "box.map50", "direction": "maximize", "minimum": 0.0, "required": True}],
                             revision=6)
        assessment = self.lake.assess(candidate["id"], "e" * 64, revision=7)
        self.lake.set_baseline(candidate["id"], "e" * 64, revision=8, replace=True, reason="New reference")
        with self.assertRaises(ModelLakeError) as error:
            self.lake.promote(candidate["id"], assessment["id"], revision=9, reason="Stale")
        self.assertEqual(error.exception.code, "stale_assessment")
        self.assertEqual(self.lake.snapshot()["active"], baseline["id"])

    def test_rejected_candidate_cannot_be_loaded_or_rolled_back(self):
        from core.trainer.model_lake import ModelLakeError
        model = self.register()
        self.lake.reject(model["id"], revision=1, reason="Rejected")
        with self.assertRaises(ModelLakeError) as error:
            with self.lake.checkpoint(model["id"]):
                self.fail("rejected checkpoint opened")
        self.assertEqual(error.exception.code, "version_rejected")
        with self.assertRaises(ModelLakeError) as error:
            self.lake.rollback(model["id"], revision=2, reason="Invalid rollback")
        self.assertEqual(error.exception.code, "rollback_ineligible")

    def test_corrupted_rollback_leaves_selection_at_previous_revision(self):
        from core.trainer.model_lake import ModelLake, ModelLakeError
        baseline = self.register()
        self.data = b"second-model"
        self.digest = hashlib.sha256(self.data).hexdigest()
        candidate = self.register("last")
        self.add_evidence(baseline, 0.3)
        self.add_evidence(candidate, 0.4)
        self.lake.set_baseline(baseline["id"], "e" * 64, revision=4, replace=False, reason="Initial")
        self.lake.select(baseline["id"], revision=5, reason="Selected")
        self.lake.set_policy([{"metric": "box.map50", "direction": "maximize", "minimum": 0.0, "required": True}],
                             revision=6)
        assessment = self.lake.assess(candidate["id"], "e" * 64, revision=7)
        self.lake.promote(candidate["id"], assessment["id"], revision=8, reason="Qualified")
        raw = self.lake.root / (baseline["source"]["sha256"] + ".pt")
        raw.write_bytes(b"corrupted")
        reopened = ModelLake(self.app.open_project(self.project.scope_id))
        with self.assertRaises(ModelLakeError) as error:
            reopened.rollback(None, revision=9, reason="Restore")
        self.assertEqual(error.exception.code, "artifact_invalid")
        state = reopened.snapshot()
        self.assertEqual((state["active"], state["revision"]), (candidate["id"], 9))
