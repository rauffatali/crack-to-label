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
