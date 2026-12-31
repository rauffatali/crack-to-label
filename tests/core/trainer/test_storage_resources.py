import unittest
import os
import uuid
from unittest.mock import patch

from core.trainer import provider_dataset_publication as publications, storage_reclamation, storage_resources
from core.trainer import training_run as domain, training_runtime as native, training_workspace as workspace
from core.trainer import training_workspace_reclamation as work_cleanup
from core.trainer.training_run import TrainingRunError
from core.trainer.training_run_store import TrainingRunStore
from core.trainer import training_submission_store as submissions
from tests.backend.api.test_trainer_training_submissions import association_fixture
from tests.core.trainer.test_materialization import SnapshotFixture


class StorageResourceTests(SnapshotFixture, unittest.TestCase):
    def setUp(self):
        super().setUp()
        self.use_project_storage()

    def test_import_evaluation_retains_prepared_snapshot(self):
        from core.trainer.storage_resources import _references
        receipt = {"kind": "evaluation", "phase": "accepted", "submission_id": "a"*32,
                   "intent": {"preparation": {"snapshot_id": "b"*64}}, "publication_id": None}
        state = {"versions": {}, "baseline": None, "events": [], "active": None}
        references, pending = _references([], [receipt], state)
        self.assertTrue(pending)
        self.assertEqual(references[("snapshot", "b"*64)], [
            {"kind": "submission", "id": "a"*32, "reason": "pending_preparation", "live": True}])

    def test_independent_intake_evaluation_protects_both_populations(self):
        from core.trainer.storage_resources import _references

        state = {"versions": {}, "baseline": None, "events": [], "active": None}
        receipt = {"kind": "evaluation", "phase": "accepted", "submission_id": "a"*32,
                   "intent": {"preparation": {"snapshot_id": "b"*64},
                              "dataset": "independent_test", "snapshot_id": "c"*64}, "publication_id": None}
        references, pending = _references([], [receipt], state)
        self.assertTrue(pending)
        for key in ("b"*64, "c"*64):
            self.assertEqual(references[("snapshot", key)][0]["id"], "a"*32)
            self.assertTrue(references[("snapshot", key)][0]["live"])
        run = {"run_id": "d"*32, "state": "SUCCEEDED", "execution_kind": domain.PROVIDER_KIND,
               "plan": {"snapshot_id": "b"*64},
               "submission": {"publication_id": "e"*64},
               "evaluation": {"intake_id": "f"*64, "dataset": "independent_test",
                              "source_publication_id": "1"*64,
                              "selection": {"snapshot_id": "c"*64}}}
        references, pending = _references([run], [], state)
        for kind, key in (("snapshot", "b"*64), ("snapshot", "c"*64),
                          ("provider_publication", "e"*64), ("provider_publication", "1"*64)):
            self.assertEqual(references[(kind, key)][0]["id"], "d"*32)
            self.assertTrue(references[(kind, key)][0]["live"])

    def test_inventory_measures_owned_snapshot_without_creating_run_store(self):
        snapshot = self.materialize()
        result = storage_resources.inventory(self.project_storage)
        row, = result["items"]
        self.assertEqual(row["kind"], "snapshot")
        self.assertEqual(row["id"], snapshot.manifest.snapshot_id)
        self.assertGreaterEqual(row["logical_bytes"], snapshot.manifest.payload_byte_count)
        self.assertFalse((self.storage / "runs").exists())
        self.assertNotIn(str(self.workspace), repr(result))

    def test_durable_preparation_creates_a_live_reference_to_its_snapshot(self):
        snapshot = self.materialize()
        store = TrainingRunStore.initialize(project=self.project_storage)
        body, _, _ = association_fixture(self.project_storage.scope_id)
        body["snapshot_id"] = snapshot.manifest.snapshot_id
        receipt, _, _ = submissions.accept(store, kind="training", intent=body)
        rows = storage_resources.inventory(self.project_storage)["items"]
        snapshot_row = next(row for row in rows if row["kind"] == "snapshot")
        self.assertIn("pending_preparation", snapshot_row["blocking_reasons"])
        self.assertEqual(snapshot_row["references"][0]["id"], receipt["submission_id"])

    def test_dataset_catalog_uses_recorded_names_and_exact_previous_split(self):
        snapshot = self.materialize()
        store = TrainingRunStore.initialize(project=self.project_storage)
        body, _, _ = association_fixture(self.project_storage.scope_id)
        ids = [member.stable_image_id for member in snapshot.manifest.members]
        body.update(snapshot_id=snapshot.manifest.snapshot_id, experiment_name="Baseline experiment",
                    split={"kind":"explicit", "policy_version":1,
                           "train_member_ids":ids[:1], "validation_member_ids":ids[1:]})
        record, _, _ = submissions.accept(store, kind="training", intent=body)
        # Inventory labels must not require reading the entire sealed image payload.
        with patch.object(storage_resources, "load_materialized_snapshot", side_effect=AssertionError("deep read")):
            row = next(item for item in storage_resources.inventory(self.project_storage)["items"]
                       if item["kind"] == "snapshot")
        details = row["details"]
        self.assertEqual(details["name"], "Baseline experiment")
        self.assertEqual(details["member_count"], 2)
        self.assertEqual(details["class_count"], 1)
        self.assertEqual(details["created_at"], snapshot.spec.created_at)
        self.assertEqual(details["experiment_names"], ["Baseline experiment"])
        self.assertEqual(row["references"][0]["name"], "Baseline experiment")
        selected = storage_resources.snapshot_details(self.project_storage, snapshot.manifest.snapshot_id)
        self.assertEqual(selected["previous_splits"][0]["name"], "Baseline experiment")
        self.assertEqual(selected["previous_splits"][0]["train_member_ids"], ids[:1])
        self.assertEqual(selected["previous_splits"][0]["validation_member_ids"], ids[1:])
        self.assertEqual(selected["previous_splits"][0]["id"], record["submission_id"])
        self.assertEqual(selected["summary"], snapshot.spec.summary.to_dict())

    def test_publication_catalog_names_come_from_its_own_verified_binding(self):
        snapshot = self.materialize()
        ids = [member.stable_image_id for member in snapshot.manifest.members]
        project = self.project_storage
        store = TrainingRunStore.initialize(project=project)
        identifier = "b"*64
        publications.publish(project.provider_dataset_destination(), identifier, provenance={
            "preparation_contract":"ultralytics-shared-png-vectors-v2",
            "dataset_binding":{"population":{"snapshot_id":snapshot.manifest.snapshot_id,
                "train_member_ids":ids[:1], "validation_member_ids":ids[1:]}},
            "class_order":[item.to_dict() for item in snapshot.spec.class_map]},
            assets=(("a.png",b"proof"),("a.txt",b"labels")))
        body, _, _ = association_fixture(project.scope_id)
        body.update(snapshot_id=snapshot.manifest.snapshot_id, experiment_name="Prepared example",
                    split={"kind":"explicit","policy_version":1,"train_member_ids":ids[:1],"validation_member_ids":ids[1:]})
        receipt, _, _ = submissions.accept(store,kind="training",intent=body)
        submissions.transition(store,body["submission_id"],receipt["revision"],"preparing")
        submissions.record_preparation(store,body["submission_id"],identifier,2,2,ready=True)
        rows=storage_resources.inventory(project)["items"]
        prepared=next(row for row in rows if row["kind"]=="provider_publication")
        self.assertEqual(prepared["details"]["name"],"Prepared example")
        self.assertEqual(prepared["details"]["snapshot_id"],snapshot.manifest.snapshot_id)
        self.assertEqual(prepared["details"]["train_count"],1)
        self.assertEqual(prepared["details"]["validation_count"],1)
        self.assertFalse(prepared["reclaimable"])

    def test_unused_snapshot_cleanup_preserves_manifest_and_original_project(self):
        from core.trainer import snapshot_reclamation
        from core.trainer.materialized_snapshot import MaterializationError, load_materialized_snapshot

        snapshot = self.materialize()
        identifier = snapshot.manifest.snapshot_id
        inputs = [(self.dataset / relative, (self.dataset / relative).read_bytes()) for relative in self.images]
        inputs += [(self.annotation_path(relative), self.annotation_path(relative).read_bytes()) for relative in self.images]
        manifest = (snapshot.path/"manifest.json").read_bytes()
        spec = (snapshot.path/"spec.json").read_bytes()
        row, = storage_resources.inventory(self.project_storage)["items"]
        self.assertTrue(row["reclaimable"])
        preview = snapshot_reclamation.preview(self.project_storage, identifier)
        self.assertFalse((self.storage/"runs").exists())
        self.assertEqual(preview["reclaimable_bytes"], sum(row.byte_size for row in snapshot.manifest.files if row.relative_path!="spec.json"))
        with self.assertRaisesRegex(storage_resources.StorageResourceError,"reclamation_preview_stale"):
            snapshot_reclamation.confirm(self.project_storage,identifier,"a"*64)
        outcome=snapshot_reclamation.confirm(self.project_storage,identifier,preview["preview_token"])
        self.assertEqual(outcome["reclaimed_bytes"],preview["reclaimable_bytes"])
        self.assertEqual((snapshot.path/"manifest.json").read_bytes(),manifest)
        self.assertEqual((snapshot.path/"spec.json").read_bytes(),spec)
        self.assertTrue((snapshot.path/snapshot_reclamation.COMPLETE).is_file())
        self.assertTrue(all(path.read_bytes()==data for path,data in inputs))
        for member in snapshot.manifest.members:
            self.assertFalse((snapshot.path/member.image_path).exists())
            self.assertFalse((snapshot.path/member.annotation_path).exists())
        with self.assertRaisesRegex(MaterializationError,"reclaimed"):
            load_materialized_snapshot(self.storage,identifier)
        resource=next(row for row in storage_resources.inventory(self.project_storage)["items"] if row["kind"]=="snapshot")
        self.assertEqual(resource["state"],"reclaimed")
        self.assertFalse(resource["reclaimable"])
        self.assertEqual(resource["details"]["member_count"],2)

    def test_snapshot_cleanup_is_blocked_by_new_and_retained_attempts(self):
        from core.trainer import snapshot_reclamation
        snapshot=self.materialize()
        identifier=snapshot.manifest.snapshot_id
        proposal=snapshot_reclamation.preview(self.project_storage,identifier)
        store=TrainingRunStore.initialize(project=self.project_storage)
        body,_,_=association_fixture(self.project_storage.scope_id)
        body["snapshot_id"]=identifier
        receipt,_,_=submissions.accept(store,kind="training",intent=body)
        with self.assertRaisesRegex(storage_resources.StorageResourceError,"reclamation_preview_stale"):
            snapshot_reclamation.confirm(self.project_storage,identifier,proposal["preview_token"])
        self.assertIn("pending_preparation",snapshot_reclamation.preview(self.project_storage,identifier)["blocking_reasons"])
        # Terminal/failed setups still retain the input for explicit retry.
        submissions.transition(store,body["submission_id"],receipt["revision"],"cancelled")
        blocked=snapshot_reclamation.preview(self.project_storage,identifier)
        self.assertIsNone(blocked["preview_token"])
        self.assertIn("retained_submission_snapshot",blocked["blocking_reasons"])
        self.assertTrue((snapshot.path/snapshot.manifest.members[0].image_path).exists())

    def test_snapshot_cleanup_waits_for_its_prepared_publication(self):
        from core.trainer import snapshot_reclamation
        snapshot=self.materialize()
        identifier=snapshot.manifest.snapshot_id
        store=TrainingRunStore.initialize(project=self.project_storage)
        destination=self.project_storage.provider_dataset_destination()
        pub="b"*64
        ids=[row.stable_image_id for row in snapshot.manifest.members]
        publications.publish(destination,pub,provenance={"dataset_binding":{"population":{
            "snapshot_id":identifier,"train_member_ids":ids[:1],"validation_member_ids":ids[1:]}}},
            assets=(("a.png",b"proof"),))
        blocked=snapshot_reclamation.preview(self.project_storage,identifier)
        self.assertIsNone(blocked["preview_token"])
        self.assertIn("retained_prepared_dataset",blocked["blocking_reasons"])
        proposal=storage_reclamation.preview(self.project_storage,pub)
        storage_reclamation.confirm(self.project_storage,pub,proposal["preview_token"])
        self.assertIsNotNone(snapshot_reclamation.preview(self.project_storage,identifier)["preview_token"])

    def test_snapshot_cleanup_preserves_partition_population_and_derived_snapshots(self):
        from core.trainer import snapshot_reclamation, partition_store
        from core.trainer import partition_planning as planning
        snapshot=self.materialize(self.make_spec(self.images))
        records=partition_store.extract_records(snapshot,planning.DEFAULT_SETTINGS)
        proposal=planning.assign(records,planning.DEFAULT_SETTINGS)
        plan=partition_store.freeze(self.project_storage,snapshot.manifest.snapshot_id,records,proposal,
                                    planning.DEFAULT_SETTINGS,review_confirmed=True)
        for field in ("population_snapshot_id","training_snapshot_id","test_snapshot_id"):
            preview=snapshot_reclamation.preview(self.project_storage,plan[field])
            self.assertIsNone(preview["preview_token"])
            self.assertIn("frozen_partition_snapshot",preview["blocking_reasons"])

    def test_snapshot_cleanup_resumes_only_from_a_new_verified_preview(self):
        from core.trainer import snapshot_reclamation
        snapshot=self.materialize()
        identifier=snapshot.manifest.snapshot_id
        first=snapshot_reclamation.preview(self.project_storage,identifier)
        original=storage_reclamation._remove_asset
        def interrupt(*args):
            original(*args)
            raise OSError("interrupted after owned removal")
        with patch.object(storage_reclamation,"_remove_asset",side_effect=interrupt), self.assertRaisesRegex(
                storage_resources.StorageResourceError,"reclamation_interrupted"):
            snapshot_reclamation.confirm(self.project_storage,identifier,first["preview_token"])
        second=snapshot_reclamation.preview(self.project_storage,identifier)
        self.assertEqual(second["state"],"interrupted")
        self.assertLess(second["reclaimable_bytes"],first["reclaimable_bytes"])
        with self.assertRaisesRegex(storage_resources.StorageResourceError,"reclamation_preview_stale"):
            snapshot_reclamation.confirm(self.project_storage,identifier,first["preview_token"])
        self.assertEqual(snapshot_reclamation.confirm(self.project_storage,identifier,second["preview_token"])["state"],"reclaimed")

    def test_snapshot_cleanup_refuses_replaced_member_bytes(self):
        from core.trainer import snapshot_reclamation
        snapshot=self.materialize()
        identifier=snapshot.manifest.snapshot_id
        first=snapshot_reclamation.preview(self.project_storage,identifier)
        victim=snapshot.path/snapshot.manifest.members[0].image_path
        original=victim.read_bytes()
        external=self.workspace/"external-snapshot-test"
        external.write_bytes(original)
        victim.unlink()
        os.link(external,victim)
        with self.assertRaises((storage_resources.StorageResourceError,publications.PublicationError,TrainingRunError)):
            snapshot_reclamation.confirm(self.project_storage,identifier,first["preview_token"])
        self.assertEqual(external.read_bytes(),original)
        self.assertFalse((snapshot.path/snapshot_reclamation.STARTED).exists())

    def test_scientific_baseline_references_the_registered_version(self):
        baseline = "f" * 64
        references, _ = storage_resources._references((), (), {
            "active": baseline, "baseline": {"version_id": baseline, "evaluation_id": "e" * 64},
            "versions": {}, "events": [{"revision": 2, "previous_active": baseline}],
        })
        self.assertEqual({edge["reason"] for edge in references[("model_version", baseline)]},
                         {"active_selection", "scientific_baseline", "rollback_history"})

    def publication(self, assets=(("a.png", b"proof"), ("b.txt", b"labels"))):
        project = self.project_storage
        store = TrainingRunStore.initialize(project=project)
        destination = project.provider_dataset_destination()
        identity = "b" * 64
        publications.publish(destination, identity, provenance={}, assets=assets)
        stage = self.storage / "provider_datasets" / "v1" / "ultralytics" / identity
        return store, destination, identity, stage

    def test_explicit_cleanup_releases_charged_capacity_and_preserves_receipt(self):
        _, destination, id, stage = self.publication()
        preview = storage_reclamation.preview(self.project_storage, id)
        self.assertEqual(preview["reclaimable_bytes"], len(b"prooflabels"))
        with self.assertRaisesRegex(storage_resources.StorageResourceError, "reclamation_preview_stale"):
            storage_reclamation.confirm(self.project_storage, id, "d" * 64)
        outcome = storage_reclamation.confirm(self.project_storage, id, preview["preview_token"])
        self.assertEqual(outcome["state"], "reclaimed")
        self.assertIsNone(publications.read_publication(destination, id))
        report = publications.diagnose(destination)
        self.assertEqual((report["reservations"], report["reclaimed"], report["charged_bytes"]), (0, 1, 1))
        self.assertTrue((stage / publications.RECLAIMED).is_file())
        self.assertFalse((stage / "a.png").exists())
        retained = next(item for item in storage_resources.inventory(self.project_storage)["items"]
                        if item["kind"] == "provider_publication")
        self.assertEqual(retained["state"], "reclaimed")
        self.assertEqual(retained["retained_bytes"], retained["logical_bytes"])
        self.assertGreater(retained["retained_bytes"], 0)

    def test_successor_selection_requires_the_exact_reclaimed_commitment(self):
        assets = (("a.png", b"proof"), ("b.txt", b"labels"))
        _, destination, original, _ = self.publication(assets)
        preview = storage_reclamation.preview(self.project_storage, original)
        storage_reclamation.confirm(self.project_storage, original, preview["preview_token"])
        submission_id = uuid.uuid4().hex

        def select(*, recorded_id=None, provenance=None, inputs=assets):
            return publications.publication_for_submission(
                destination, original, submission_id=submission_id, recorded_id=recorded_id,
                provenance=provenance if provenance is not None else {}, assets=inputs)

        successor = select()
        self.assertNotEqual(successor, original)
        self.assertEqual(select(recorded_id=successor), successor)
        self.assertEqual(select(recorded_id=original), original)
        for changes in ({"recorded_id": "d" * 64}, {"provenance": {"different": True}},
                        {"inputs": (("a.png", b"proof"), ("b.txt", b"change"))}):
            with self.subTest(changes=changes):
                with self.assertRaisesRegex(publications.PublicationError, "publication_changed"):
                    select(**changes)
        with self.assertRaisesRegex(publications.PublicationError, "publication_conflict"):
            publications.publish(destination, original, provenance={}, assets=assets)
        budget = publications.diagnose(destination)
        self.assertEqual((budget["reservations"], budget["reclaimed"], budget["charged_bytes"]), (0, 1, 1))

    def test_live_preparation_invalidates_a_previous_cleanup_preview(self):
        store, destination, id, _ = self.publication()
        preview = storage_reclamation.preview(self.project_storage, id)
        body, _, _ = association_fixture(self.project_storage.scope_id)
        accepted, _, _ = submissions.accept(store, kind="training", intent=body)
        submissions.transition(store, body["submission_id"], accepted["revision"], "preparing")
        submissions.record_preparation(store, body["submission_id"], id, 1, 2)
        with self.assertRaisesRegex(storage_resources.StorageResourceError, "reclamation_preview_stale"):
            storage_reclamation.confirm(self.project_storage, id, preview["preview_token"])
        blocked = storage_reclamation.preview(self.project_storage, id)
        self.assertIsNone(blocked["preview_token"])
        self.assertIn("pending_preparation", blocked["blocking_reasons"])
        self.assertIsNotNone(publications.read_publication(destination, id))

    def test_interrupted_cleanup_can_resume_only_with_a_new_preview(self):
        _, destination, id, stage = self.publication()
        first = storage_reclamation.preview(self.project_storage, id)
        original = storage_reclamation._remove_asset

        def interrupted(*args):
            original(*args)
            raise OSError("interrupted after owned removal")

        with patch.object(storage_reclamation, "_remove_asset", side_effect=interrupted), self.assertRaisesRegex(
                storage_resources.StorageResourceError, "reclamation_interrupted"):
            storage_reclamation.confirm(self.project_storage, id, first["preview_token"])
        self.assertIsNone(publications.read_publication(destination, id))
        self.assertEqual(publications.diagnose(destination)["reservations"], 1)
        self.assertEqual(publications.publication_for_submission(
            destination, id, submission_id=uuid.uuid4().hex, recorded_id=None, provenance={},
            assets=(("a.png", b"proof"), ("b.txt", b"labels"))), id)
        resume = storage_reclamation.preview(self.project_storage, id)
        self.assertEqual((resume["state"], resume["reclaimable_bytes"]), ("interrupted", len(b"labels")))
        with self.assertRaisesRegex(storage_resources.StorageResourceError, "reclamation_preview_stale"):
            storage_reclamation.confirm(self.project_storage, id, first["preview_token"])
        self.assertEqual(storage_reclamation.confirm(
            self.project_storage, id, resume["preview_token"])["state"], "reclaimed")
        self.assertFalse((stage / "b.txt").exists())

    def test_replaced_leaf_is_refused_without_deleting_external_bytes(self):
        _, _, id, stage = self.publication()
        preview = storage_reclamation.preview(self.project_storage, id)
        external = self.workspace / "external"
        external.write_bytes(b"proof")
        (stage / "a.png").unlink()
        os.link(external, stage / "a.png")
        with self.assertRaises((storage_resources.StorageResourceError, publications.PublicationError, TrainingRunError)):
            storage_reclamation.confirm(self.project_storage, id, preview["preview_token"])
        self.assertEqual(external.read_bytes(), b"proof")
        self.assertFalse((stage / publications.RECLAMATION).exists())

    def test_clear_inputs_preserves_all_checkpoint_roles_and_results(self):
        run_id = uuid.uuid4().hex
        home = self.workspace / run_id
        home.mkdir()
        for part in ("artifacts", "inputs", "cache"):
            (home / part).mkdir()
        for path, data in (("inputs/data.yaml", b"dataset"), ("cache/temp", b"cache"),
                           ("artifacts/best.pt", b"best"), ("artifacts/last.pt", b"last"),
                           ("artifacts/metrics.jsonl", b"metrics")):
            (home / path).write_bytes(data)
        with native._pin(home) as directory:
            owner = {"scope_id": self.project_storage.scope_id, "store_id": uuid.uuid4().hex,
                     "run_id": run_id, "launch_nonce": uuid.uuid4().hex,
                     "controller_id": uuid.uuid4().hex, "request_sha256": "e"*64,
                     "identity": directory.identity}
            workspace._write(directory, "owner.json", domain._canonical(owner))
            run = {"run_id": run_id, "scope_id": owner["scope_id"], "store_id": owner["store_id"],
                   "revision": 7, "state": "SUCCEEDED", "execution_kind": domain.PROVIDER_KIND,
                   "launch": {"nonce": owner["launch_nonce"], "controller_id": owner["controller_id"]},
                   "executor_identity": {"request_sha256": owner["request_sha256"]},
                   "result": {"output_sha256": work_cleanup._digest(workspace.inventory(directory))}}
            encoded, leaves = work_cleanup._capture(directory, run, preserve_weights=True)
            self.assertEqual({row[0] for row in leaves}, {"inputs/data.yaml", "cache/temp"})
            _, evaluation_leaves = work_cleanup._capture(directory, {**run, "evaluation": {}}, preserve_weights=True)
            self.assertEqual({row[0] for row in evaluation_leaves}, {"cache/temp"})
            storage_reclamation._publish_marker(directory, work_cleanup.STARTED, encoded,
                                                pending=work_cleanup.PENDING)
            for path, *binding in leaves:
                with work_cleanup._file_parent(directory, path) as (parent, name):
                    storage_reclamation._remove_asset(parent, name, *binding)
            storage_reclamation._publish_marker(directory, work_cleanup.COMPLETE, encoded,
                                                pending=work_cleanup.PENDING)
            self.assertEqual(work_cleanup.proof(directory, run)[0], "reclaimed")
            self.assertTrue(work_cleanup.preserves_weights(encoded))
            self.assertEqual((home / "artifacts/best.pt").read_bytes(), b"best")
            self.assertEqual((home / "artifacts/last.pt").read_bytes(), b"last")
            self.assertEqual((home / "artifacts/metrics.jsonl").read_bytes(), b"metrics")

    def test_workspace_receipt_preserves_only_verified_historical_evidence(self):
        run_id = uuid.uuid4().hex
        store_id = uuid.uuid4().hex
        home = self.workspace / run_id
        home.mkdir()
        (home / "artifacts").mkdir()
        (home / "inputs").mkdir()
        (home / "inputs" / "data.yaml").write_bytes(b"split")
        (home / "artifacts" / "best.pt").write_bytes(b"checkpoint")
        retained = home / "artifacts" / "metrics.jsonl"
        retained.write_bytes(b"metrics")
        with native._pin(home) as directory:
            owner = {"scope_id": self.project_storage.scope_id, "store_id": store_id, "run_id": run_id,
                     "launch_nonce": uuid.uuid4().hex, "controller_id": uuid.uuid4().hex,
                     "request_sha256": "e" * 64, "identity": directory.identity}
            workspace._write(directory, "owner.json", domain._canonical(owner))
            run = {"run_id": run_id, "scope_id": owner["scope_id"], "store_id": store_id, "revision": 7,
                   "state": "SUCCEEDED", "execution_kind": domain.PROVIDER_KIND,
                   "launch": {"nonce": owner["launch_nonce"], "controller_id": owner["controller_id"]},
                   "executor_identity": {"request_sha256": owner["request_sha256"]},
                   "result": {"output_sha256": work_cleanup._digest(workspace.inventory(directory))}}
            encoded, leaves = work_cleanup._capture(directory, run)
            self.assertEqual([row[0] for row in leaves], ["artifacts/best.pt", "inputs/data.yaml"])
            storage_reclamation._publish_marker(directory, work_cleanup.STARTED, encoded, pending=work_cleanup.PENDING)
            with work_cleanup._file_parent(directory, leaves[0][0]) as (parent, name):
                storage_reclamation._remove_asset(parent, name, *leaves[0][1:])
            self.assertEqual(work_cleanup.proof(directory, run)[0], "interrupted")
            _, remaining = work_cleanup._capture(directory, run)
            self.assertEqual(remaining, leaves[1:])
            for path, *proof in remaining:
                with work_cleanup._file_parent(directory, path) as (parent, name):
                    storage_reclamation._remove_asset(parent, name, *proof)
            storage_reclamation._publish_marker(directory, work_cleanup.COMPLETE, encoded, pending=work_cleanup.PENDING)
            self.assertEqual(work_cleanup.proof(directory, run)[0], "reclaimed")
            self.assertEqual(retained.read_bytes(), b"metrics")
            retained.write_bytes(b"changed")
            with self.assertRaisesRegex(storage_resources.StorageResourceError, "reclamation_object_changed"):
                work_cleanup.proof(directory, run)
