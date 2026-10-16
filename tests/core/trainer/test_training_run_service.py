"""Fresh run admission preserves sealed identities and never consults live source history."""

from datetime import datetime, timezone
import hashlib
import os
from pathlib import Path
import shutil
import unittest
from unittest.mock import patch

from core.storage import ApplicationStorage
from core.trainer import dataset_split_plan as split
from core.trainer import materialized_snapshot
from core.trainer import training_plan_builder as builder
from core.trainer import training_run_service as service
from core.trainer.training_run_store import TrainingRunStore
from tests.core.trainer.test_materialization import SnapshotFixture
from tests.core.trainer.test_training_plan import intent_values


class ServiceTests(SnapshotFixture, unittest.TestCase):
    def setUp(self):
        super().setUp()
        self.use_project_storage()
        home = patch.object(Path, "home", side_effect=AssertionError("real home forbidden"))
        home.start()
        self.addCleanup(home.stop)
        self.snapshot = self.materialize()
        ids = sorted(m.stable_image_id for m in self.snapshot.manifest.members)
        split_wire = split.create_dataset_split_plan(self.snapshot.manifest.snapshot_id,
            {"kind": "explicit", "policy_version": 1, "train_member_ids": ids[:-1], "validation_member_ids": ids[-1:]},
            root=self.storage)["split_plan"]
        self.plan = builder.create_training_plan(root=self.storage, **intent_values(split.dataset_split_plan_from_dict(split_wire)))
        self.store = TrainingRunStore.initialize(project=self.project_storage,
            clock=lambda: datetime(2026, 10, 16, tzinfo=timezone.utc))

    def tree(self, root):
        return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in root.rglob("*") if p.is_file()}

    def test_fresh_admission_and_exact_identity_preservation(self):
        before_source = self.tree(self.dataset)
        before_snapshot = self.tree(self.snapshot.path)
        before_plan = self.plan.to_json()
        with patch.object(builder, "revalidate_training_plan", wraps=builder.revalidate_training_plan) as revalidate:
            first = service.create_training_run(self.plan, store=self.store)
            second = service.create_training_run(self.plan, store=self.store)
        self.assertEqual(revalidate.call_count, 2)
        self.assertEqual(revalidate.call_args.kwargs, {"root": self.storage})
        self.assertNotEqual(first.run_id, second.run_id)
        self.assertEqual(first.plan_id, second.plan_id)
        self.assertEqual(first.to_dict()["plan"], self.plan.to_dict())
        self.assertEqual(self.tree(self.dataset), before_source)
        self.assertEqual(self.tree(self.snapshot.path), before_snapshot)
        self.assertEqual(self.plan.to_json(), before_plan)
        self.assertFalse((self.store._root / "data").exists())

    def test_failed_revalidation_leaves_no_run_event_or_database_change(self):
        from core.trainer.training_run import TrainingRunError
        image = self.snapshot.path / self.snapshot.manifest.members[0].image_path
        image.write_bytes(b"corrupt disposable fixture")
        before = self.tree(self.store._root)
        with self.assertRaises(TrainingRunError) as caught:
            service.create_training_run(self.plan, store=self.store)
        self.assertEqual(caught.exception.code, "plan_revalidation_failed")
        self.assertEqual(self.store.list_runs(), ())
        self.assertEqual(self.tree(self.store._root), before)

    def test_offline_create_and_read_after_unload_removal_and_project_switch(self):
        original_scope = self.project_storage.scope_id
        app_root = self.workspace / "app"
        self.session.dataset_path = None
        shutil.rmtree(self.dataset)
        original = Path.lstat
        def trap(path):
            if path == self.dataset or self.dataset in path.parents:
                raise AssertionError("live dataset accessed")
            return original(path)
        with patch.object(Path, "lstat", trap):
            run = service.create_training_run(self.plan, store=self.store)
            project = ApplicationStorage.open(root_override=app_root).open_project(original_scope)
            self.assertEqual(TrainingRunStore.open(project=project).get(run.run_id), run)
        other = self.workspace / "other-source"
        other.mkdir()
        ApplicationStorage.open(root_override=app_root).register_project(other)
        self.session.dataset_path = other
        self.assertEqual(self.store.get(run.run_id), run)

    def test_other_project_cannot_admit_plan_without_its_sealed_snapshot(self):
        from core.trainer.training_run import TrainingRunError
        other_source = self.workspace / "other-source"
        other_source.mkdir()
        app = ApplicationStorage.open(root_override=self.workspace / "app")
        other = TrainingRunStore.initialize(project=app.register_project(other_source))
        with self.assertRaises(TrainingRunError) as caught:
            service.create_training_run(self.plan, store=other)
        self.assertEqual(caught.exception.code, "plan_revalidation_failed")
        self.assertEqual(other.list_runs(), ())

    def test_readonly_capability_rejects_before_plan_revalidation(self):
        from core.trainer.training_run import TrainingRunError
        reader = TrainingRunStore.open(project=self.project_storage)
        with patch.object(builder, "revalidate_training_plan", side_effect=AssertionError("read-only admission")):
            with self.assertRaises(TrainingRunError) as caught:
                service.create_training_run(self.plan, store=reader)
        self.assertEqual(caught.exception.code, "run_store_read_only")

    def test_no_execution_preparation_or_model_imports(self):
        import ast
        import core.trainer.training_run as domain
        import core.trainer.training_run_paths as paths
        import core.trainer.training_run_store as store
        for module in (domain, paths, store, service):
            tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
            names = [alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names]
            names += [node.module or "" for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)]
            self.assertFalse(any(name.split(".")[0] in {"subprocess", "socket", "torch", "ultralytics", "ctypes"} for name in names))
        with patch.object(materialized_snapshot, "load_materialized_snapshot", wraps=materialized_snapshot.load_materialized_snapshot) as read:
            service.create_training_run(self.plan, store=self.store)
        self.assertEqual(read.call_count, 1)
