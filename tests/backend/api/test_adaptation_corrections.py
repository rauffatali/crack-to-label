"""Exercise replay admission and independent test preparation on disposable storage."""

from contextlib import contextmanager
from hashlib import sha256
from io import BytesIO
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import uuid

import numpy as np
from PIL import Image

from core.trainer import annotation_feedback, dataset_split_plan, partition_planning, partition_store
from core.storage import ApplicationStorage
from core.trainer import materialized_snapshot, training_plan, training_plan_builder
from core.trainer.paths import resolve_training_root
from core.trainer.training_run import PROVIDER_KIND
from core.trainer.checkpoint_identity import checkpoint_identity_from_dict
from core.trainer.model_lake import ModelLake
from core.trainer.provider_dataset_publication import PublicationError
from models.ultralytics.train import dataset_preparation
from models.ultralytics.train.checkpoint_catalog import CHECKPOINTS
from tests.backend.api import test_adaptation_native
from tests.backend.api.test_trainer_training_submissions import ApplicationFixture
from tests.core.trainer.test_training_continuation import continuation_plan
from tests.core.trainer.test_training_plan import checkpoint_wire, intent_values, rehash_plan


class AdaptationCorrections(ApplicationFixture, unittest.TestCase):
    source = test_adaptation_native.NativeAdaptation.source

    def setUp(self):
        super().setUp()
        self.headers = {"X-Trainer-Control": self.jobs.token(self.scope)}
        self.params = {"project_scope": self.scope}
        self.lake = ModelLake(self.project_storage)

    def plan(self, snapshot, parent=None):
        split = dataset_split_plan.create_dataset_split_plan(snapshot, {
            "kind": "automatic", "algorithm_version": 1, "seed": 0, "validation_percent": 20,
        }, root=self.storage)["split_plan"]
        values = intent_values(dataset_split_plan.dataset_split_plan_from_dict(split), epochs=1)
        asset = CHECKPOINTS["yolov8n.pt"]
        size, digest = (parent["checkpoint_bytes"], parent["checkpoint_sha256"]) if parent else (
            asset.byte_count, asset.sha256)
        values["checkpoint_identity"] = checkpoint_identity_from_dict(checkpoint_wire(size, digest))
        return training_plan_builder.create_training_plan(
            root=self.storage, **values, initialization=parent, partition_project=self.project_storage,
        )

    def register(self, plan):
        from core.trainer.training_workspace import _write

        run_id = uuid.uuid4().hex
        data = run_id.encode("ascii")
        wire = plan.to_dict()

        @contextmanager
        def capture(project, identifier, role):
            yield {
                "run_id": identifier, "store_id": "00000000000040008000000000000002",
                "role": role, "sha256": sha256(data).hexdigest(), "bytes": len(data),
                "output_sha256": sha256(b"output" + data).hexdigest(), "plan": wire,
                "request_sha256": "2" * 64, "publication_id": "3" * 64, "manifest_sha256": "4" * 64,
                "classes": ["crack"], "platform": "linux", "device": "cpu",
                "execution_profile": "strict-linux-cpu-v1", "recipe_profile": "cpu-smoke-v1",
                "software": {"application_version": "0.2.16.dev0", "python_version": "3.12.8",
                             "torch_version": "2.8.0+cu126", "ultralytics_version": "8.4.2"},
                "train_images": {member: "5" * 64 for member in wire["split_plan"]["train_member_ids"]},
                "epoch": None, "metrics": None, "effective_settings": None,
            }, lambda directory, name: _write(directory, name, data)

        with patch("core.trainer.model_lake.capture_training", capture):
            version = self.lake.register(run_id, "last")
        return self.lake.registered_initialization(version["id"], "last")[0]

    def composition(self, parent, source, *, count=0, corrected=False):
        return self.client.post("/api/trainer/adaptation-compositions", params=self.params, headers=self.headers,
            json={"version_id": parent["version_id"], "role": "last", "sources": [source],
                  "replay_count": count, "replay_seed": 42, "use_corrected_replay": corrected})

    def holdout(self, image, name, **save):
        relative = f"test/images/{name}"
        path = self.dataset / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        image.save(path, **save)
        self.session.images.append(relative)
        self.write_annotation(relative, "0 0.5 0.5 0.25 0.25\n")
        self.approve(relative)
        return self.materialize(self.make_spec([relative]))

    def evaluate(self, plan, selection):
        source = dataset_preparation.prepare_detection_dataset(
            plan, destination=self.project_storage.provider_dataset_destination(), reuse=True, research="local")
        return dataset_preparation.prepare_independent_dataset(
            plan, project=self.project_storage, snapshot_id=selection.manifest.snapshot_id,
            source_dataset=source, research="local")

    def test_catalogue_retains_healthy_sources_when_an_unrelated_partition_is_corrupt(self):
        healthy = self.source(index=1, segment=False)
        damaged = self.source(index=2, segment=False)
        project = ApplicationStorage.open().open_project(damaged["scope"])
        path, = project.root.rglob(damaged["partition_id"] + ".json")
        path.write_text("{}", encoding="utf-8")
        reply = self.client.get("/api/trainer/adaptation-sources", params=self.params, headers=self.headers)
        self.assertEqual(reply.status_code, 200, reply.text)
        self.assertIn(healthy["scope"], [row["scope"] for row in reply.json()["sources"]])
        self.assertEqual(reply.json()["unavailable_scopes"], [damaged["scope"]])

    def test_corrected_replay_replaces_labels_and_revocation_blocks_prepared_reuse(self):
        old = self.materialize()
        historical = self.plan(old.manifest.snapshot_id)
        parent = self.register(historical)
        train_id, = historical.split_plan.train_member_ids
        member = next(row for row in old.manifest.members if row.stable_image_id == train_id)
        name = member.normalized_source_path
        source = self.source(index=1, segment=False)
        self.write_annotation(name, "0 0.25 0.25 0.125 0.125\n")
        self.approve(name)
        denied = self.composition(parent, source, count=1)
        self.assertEqual(denied.status_code, 409, denied.text)
        accepted = self.composition(parent, source, count=1, corrected=True)
        self.assertEqual(accepted.status_code, 200, accepted.text)
        receipt = accepted.json()["composition"]
        replay_id, = [key for key, row in receipt["members"].items()
                      if any(origin["contribution"] == "replay" for origin in row["origins"])]
        self.assertNotEqual(receipt["members"][replay_id]["annotation_sha256"], member.annotation_semantic_digest)
        plan = self.plan(accepted.json()["snapshot_id"], parent)
        destination = self.project_storage.provider_dataset_destination()
        def prepare():
            return dataset_preparation.prepare_detection_dataset(plan, destination=destination, reuse=True, research="local")
        prepared = prepare()
        label_path, = destination._root.rglob(replay_id + ".txt")
        self.assertEqual(label_path.read_text().strip(), "0 0.25 0.25 0.125 0.125")
        self.assertIsNotNone(prepared.publication_id)
        raw = self.lifecycle.current_identity(name).raw_identity_digest
        self.lifecycle.revoke(name, expected_raw_identity=raw)
        with self.assertRaises(PublicationError):
            prepare()
        with self.assertRaisesRegex(partition_planning.PartitionError, "revoked"):
            partition_store.assert_plan_allowed(self.project_storage, plan)

    def test_ordinary_fine_tune_rejects_renamed_reencoded_ancestor_and_accepts_large_clean_test(self):
        image_path = self.dataset / self.images[0]
        with Image.open(image_path) as image:
            marked = image.copy()
        marked.paste((230, 180, 75), (0, 1, 4, 9))
        marked.save(image_path)
        self.approve(self.images[0])
        historical = self.plan(self.materialize(self.make_spec(self.images[:2])).manifest.snapshot_id)
        parent = self.register(historical)
        for index in range(2):
            relative = f"images/new-{index}.png"
            Image.new("RGB", (16, 16), (125 + index, 40, 50)).save(self.dataset / relative)
            self.session.images.append(relative)
            self.write_annotation(relative, "0 0.5 0.5 0.25 0.25\n")
            self.approve(relative)
        child_snapshot = self.materialize(self.make_spec(self.session.images[-2:]))
        plan = self.plan(child_snapshot.manifest.snapshot_id, parent)
        with Image.open(self.dataset / self.images[0]) as image:
            exif = Image.Exif()
            exif[274] = 6
            rotated = image.transpose(Image.Transpose.ROTATE_90)
            self.assertNotEqual(image.tobytes(), rotated.tobytes())
            duplicate = self.holdout(rotated, "renamed.png", compress_level=0, exif=exif)
        with self.assertRaises(PublicationError) as caught:
            self.evaluate(plan, duplicate)
        self.assertEqual(caught.exception.code, "evaluation_dataset_overlap")
        clean = self.holdout(Image.new("RGBA", (2560, 1960), (100, 110, 120, 255)), "large.png")
        self.evaluate(plan, clean)
        jpeg = self.holdout(Image.new("RGB", (16, 16), (125, 40, 50)), "lossy.jpg", quality=65)
        with self.assertRaises(PublicationError) as caught:
            self.evaluate(plan, jpeg)
        self.assertEqual(caught.exception.code, "evaluation_image_match_suspected")

    def test_resume_rechecks_registered_ancestors_and_missing_source_fails_closed(self):
        original = self.plan(self.materialize().manifest.snapshot_id)
        parent = self.register(original)
        for index in range(2):
            relative = f"images/resume-{index}.png"
            Image.new("RGB", (24, 24), (150 + index, 70, 30)).save(self.dataset / relative)
            self.session.images.append(relative)
            self.write_annotation(relative, "0 0.5 0.5 0.25 0.25\n")
            self.approve(relative)
        snapshot = self.materialize(self.make_spec(self.session.images[-2:]))
        ordinary = self.plan(snapshot.manifest.snapshot_id, parent).to_dict()
        source = {**continuation_plan()["initialization"],
                  "project_scope": self.scope, "source_epoch": ordinary["training_config"]["epochs"],
                  "source_plan_digest": ordinary["plan_digest"], "snapshot_id": ordinary["snapshot_id"],
                  "model_digest": ordinary["model_identity"]["model_digest"],
                  "split_plan_digest": ordinary["split_plan"]["split_plan_digest"],
                  "checkpoint_bytes": ordinary["checkpoint_identity"]["byte_count"],
                  "checkpoint_sha256": ordinary["checkpoint_identity"]["sha256"]}
        resumed = training_plan.training_plan_from_dict(rehash_plan({**ordinary, "initialization": source}))
        run = {"state": "SUCCEEDED", "execution_kind": PROVIDER_KIND, "scope_id": self.scope,
               "store_id": source["source_store_id"], "plan": ordinary,
               "executor_identity": {"request_sha256": source["source_request_sha256"]},
               "submission": {"publication_id": source["publication_id"]},
               "submission_admission": {"manifest_sha256": source["manifest_sha256"]},
               "result": {"output_sha256": source["source_output_sha256"],
                          "completed_epochs": source["source_epoch"]}}
        store = SimpleNamespace(get=lambda _: SimpleNamespace(to_dict=lambda: run))
        with Image.open(self.dataset / self.images[0]) as image:
            test = self.holdout(image, "before-resume.png")
        with patch("core.trainer.training_run_store.TrainingRunStore.open", return_value=store):
            finding = dataset_preparation.inspect_evaluation_geometry(
                resumed, project=self.project_storage, snapshot_id=test.manifest.snapshot_id)
            self.assertEqual(finding["issues"][0]["code"], "evaluation_dataset_overlap")
            run["result"]["output_sha256"] = "0" * 64
            finding = dataset_preparation.inspect_evaluation_geometry(
                resumed, project=self.project_storage, snapshot_id=test.manifest.snapshot_id)
            self.assertEqual(finding["issues"][0]["code"], "evaluation_independence_unverified")

    def partition_with_group(self, project, snapshot, grouped_path):
        settings = {**partition_planning.DEFAULT_SETTINGS, "policy": "existing", "capture_metadata": False,
                    "visual_similarity": False, "morphology": False}
        rows = partition_store.extract_records(snapshot, settings)
        groups = {row["id"]: "shared-survey" for row in rows if row["path"] == grouped_path}
        self.assertEqual(len(groups), 1)
        proposal = partition_planning.assign(rows, settings, manual_groups=groups)
        return partition_store.freeze(project, snapshot.manifest.snapshot_id, rows, proposal, settings,
                                      review_confirmed=True, review={
                                          "merges": [], "manual_roles": {}, "manual_groups": groups, "dismissed": [],
                                      })

    def test_plain_frozen_holdout_with_known_acquisition_group_is_rejected(self):
        parent = self.register(self.plan(self.materialize().manifest.snapshot_id))
        source = self.source(index=1, segment=False)
        remote = ApplicationStorage.open().open_project(source["scope"])
        first, = partition_store.list_plans(remote)
        snapshot = materialized_snapshot.load_materialized_snapshot(
            resolve_training_root(project=remote), first["population_snapshot_id"])
        grouped = self.partition_with_group(remote, snapshot, "train/images/1-0.png")
        reply = self.composition(parent, {**source, "partition_id": grouped["partition_id"]})
        self.assertEqual(reply.status_code, 200, reply.text)
        plan = self.plan(reply.json()["snapshot_id"], parent)
        by_role = [("train", 140), ("validation", 160), ("test", 180)]
        names = []
        for role, color in by_role:
            relative = f"{role}/images/new-{role}.png"
            path = self.dataset / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (64, 64), (color, 30, 24)).save(path)
            self.session.images.append(relative)
            names.append(relative)
            self.write_annotation(relative, "0 0.5 0.5 0.25 0.25\n")
            self.approve(relative)
        local = self.partition_with_group(self.project_storage, self.materialize(self.make_spec(names)), names[-1])
        heldout = materialized_snapshot.load_materialized_snapshot(self.storage, local["test_snapshot_id"])
        with self.assertRaises(PublicationError) as caught:
            self.evaluate(plan, heldout)
        self.assertEqual(caught.exception.code, "evaluation_dataset_overlap")
        self.assertIn("group", caught.exception.preparation_geometry_detail)

    def test_current_unresolved_feedback_excludes_otherwise_approved_replay(self):
        snapshot = self.materialize()
        plan = self.plan(snapshot.manifest.snapshot_id)
        parent = self.register(plan)
        member_id, = plan.split_plan.train_member_ids
        member = next(row for row in snapshot.manifest.members if row.stable_image_id == member_id)
        name = member.normalized_source_path
        image_sha = annotation_feedback.file_digest(self.dataset, name)
        save_id = uuid.uuid4().hex
        proposal = annotation_feedback.Proposal(
            image_sha256=image_sha, annotation_revision="d" * 64,
            shape=annotation_feedback.FeedbackShape(kind="box", label="crack", geometry=[3, 3, 9, 9]),
            assignment_labels=["crack"], inference={"runner": {"checkpoint_sha256": "b" * 64}},
        )
        observation = annotation_feedback.Observation(
            request_hash="c" * 64, proposal_id=proposal.id, reviewed_empty=False,
            decision=annotation_feedback.FeedbackDecision(outcome="unresolved"),
            saved_identity=member.expected_raw_identity, image_sha256=image_sha, save_id=save_id,
        )
        journal = annotation_feedback.FeedbackJournal(
            project_scope=self.scope, image=name, save_id=save_id, proposals={proposal.id: proposal},
            observations={uuid.uuid4().hex: observation},
        )
        path = annotation_feedback.journal_path(self.dataset, name)
        path.parent.mkdir(parents=True, exist_ok=True)
        annotation_feedback.write_journal(path, journal)
        source = self.source(index=1, segment=False)
        reply = self.composition(parent, source, count=1, corrected=True)
        self.assertEqual(reply.status_code, 409, reply.text)
        self.assertIn("Resolve current feedback", reply.json()["detail"]["message"])

    def add_approved_image(self, name, image, **save):
        path = self.dataset / name
        path.parent.mkdir(parents=True, exist_ok=True)
        image.save(path, **save)
        self.session.images.append(name)
        self.write_annotation(name, "0 0.5 0.5 0.25 0.25\n")
        self.approve(name)

    def test_distinct_concrete_jpegs_remain_independent_through_sequential_adaptation(self):
        texture = test_adaptation_native.concrete_surface
        names = ["images/survey-a.jpg", "images/survey-b.jpg"]
        for seed, name in enumerate(names):
            self.add_approved_image(name, texture(seed), quality=92)
        v0 = self.plan(self.materialize(self.make_spec(names)).manifest.snapshot_id)
        parent = self.register(v0)
        plans = [v0]
        for stage in (1, 2):
            frozen = self.composition(parent, self.source(index=stage, segment=False))
            self.assertEqual(frozen.status_code, 200, frozen.text)
            child = self.plan(frozen.json()["snapshot_id"], parent)
            plans.append(child)
            parent = self.register(child)
        heldout = self.holdout(texture(72), "same-lighting.jpg", quality=92)
        for plan in plans:
            with self.subTest(plan=plan.to_dict()["plan_digest"]):
                _, selection = self.evaluate(plan, heldout)
                self.assertEqual(selection["member_ids"], [heldout.manifest.members[0].stable_image_id])

    def test_exact_and_lossy_cross_format_copies_have_separate_diagnostics(self):
        texture = test_adaptation_native.concrete_surface
        photo = texture(1)
        names = ["images/source.jpg", "images/other.png"]
        self.add_approved_image(names[0], photo, quality=92)
        self.add_approved_image(names[1], texture(2))
        plan = self.plan(self.materialize(self.make_spec(names)).manifest.snapshot_id)

        with Image.open(self.dataset / names[0]) as canonical:
            exact = self.holdout(canonical, "decoded-source.png")
        with self.assertRaises(PublicationError) as caught:
            self.evaluate(plan, exact)
        self.assertEqual(caught.exception.code, "evaluation_dataset_overlap")
        for quality in (75, 30):
            data = BytesIO()
            photo.save(data, format="JPEG", quality=quality)
            with Image.open(data) as lossy:
                renamed = self.holdout(lossy, f"jpeg-{quality}-then-png.png")
            with self.subTest(quality=quality), self.assertRaises(PublicationError) as caught:
                self.evaluate(plan, renamed)
            self.assertEqual(caught.exception.code, "evaluation_image_match_suspected")
            self.assertIn(names[0], caught.exception.preparation_geometry_detail)
            self.assertIn(f"jpeg-{quality}-then-png.png", caught.exception.preparation_geometry_detail)

    def test_sixteen_bit_values_remain_distinct_and_exact_copies_are_detected(self):
        pixels = np.arange(64 * 64, dtype=np.uint16).reshape(64, 64) + 10000
        names = ["images/precise.png", "images/another.png"]
        self.add_approved_image(names[0], Image.fromarray(pixels))
        self.add_approved_image(names[1], Image.fromarray(pixels + 20000))
        plan = self.plan(self.materialize(self.make_spec(names)).manifest.snapshot_id)
        self.evaluate(plan, self.holdout(Image.fromarray(pixels + 1), "one-unit-different.png"))
        copy = self.holdout(Image.fromarray(pixels), "precise-alias.png", compress_level=0)
        with self.assertRaises(PublicationError) as caught:
            self.evaluate(plan, copy)
        self.assertEqual(caught.exception.code, "evaluation_dataset_overlap")

    def test_revoked_new_source_blocks_existing_plan_and_prepared_publication(self):
        from core.trainer import preparation_diagnostics
        from core.trainer.readiness import AppOutputLifecycle

        parent = self.register(self.plan(self.materialize().manifest.snapshot_id))
        source = self.source(index=1, segment=False)
        reply = self.composition(parent, source, count=1)
        self.assertEqual(reply.status_code, 200, reply.text)
        snapshot = reply.json()["snapshot_id"]
        immutable = materialized_snapshot.load_materialized_snapshot(self.storage, snapshot)
        plan = self.plan(snapshot, parent)
        destination = self.project_storage.provider_dataset_destination()
        dataset_preparation.prepare_detection_dataset(plan, destination=destination, research="local")
        origin = ApplicationStorage.open().open_project(source["scope"])
        lifecycle = AppOutputLifecycle(origin.project_root, ["crack"])
        name = "train/images/1-0.png"
        raw = lifecycle.current_identity(name).raw_identity_digest
        lifecycle.revoke(name, expected_raw_identity=raw)
        with self.assertRaises(partition_planning.PartitionError) as caught:
            partition_store.assert_plan_allowed(self.project_storage, plan)
        failure = preparation_diagnostics.capture(caught.exception)
        self.assertEqual(failure["image_name"], name)
        self.assertEqual(failure["source_scope"], source["scope"])
        self.assertEqual(failure["contribution"], "new")
        with self.assertRaises(PublicationError) as caught:
            dataset_preparation.prepare_detection_dataset(plan, destination=destination, reuse=True, research="local")
        self.assertEqual(caught.exception.code, "composition_eligibility_changed")
        self.assertEqual(materialized_snapshot.load_materialized_snapshot(self.storage, snapshot).manifest,
                         immutable.manifest)

    def test_missing_dataset_directory_is_reported_but_other_sources_remain_available(self):
        healthy = self.source(index=1, segment=False)
        missing = self.source(index=2, segment=False)
        project = ApplicationStorage.open().open_project(missing["scope"])
        project.project_root.rename(self.workspace / "renamed-source")
        response = self.client.get("/api/trainer/adaptation-sources", params=self.params, headers=self.headers)
        self.assertEqual(response.status_code, 200, response.text)
        self.assertIn(healthy["scope"], {row["scope"] for row in response.json()["sources"]})
        self.assertIn(missing["scope"], response.json()["unavailable_scopes"])

    def test_composition_rejects_lossy_copy_of_previously_reserved_test(self):
        parent = self.register(self.plan(self.materialize().manifest.snapshot_id))
        source = self.source(index=1, segment=False)
        origin = ApplicationStorage.open().open_project(source["scope"])
        input_name = "train/images/1-0.png"
        test_name = "test/images/retained.jpg"
        texture = test_adaptation_native.concrete_surface
        names = ["train/images/local-a.png", "validation/images/local-b.png", test_name]
        self.add_approved_image(names[0], texture(410))
        self.add_approved_image(names[1], texture(420))
        with Image.open(origin.project_root / input_name) as image:
            self.add_approved_image(test_name, image, quality=75)
        reserved = self.partition_with_group(self.project_storage, self.materialize(self.make_spec(names)), test_name)
        reply = self.composition(parent, source)
        self.assertEqual(reply.status_code, 409, reply.text)
        message = reply.json()["detail"]["message"]
        self.assertIn("Possible re-encoding", message)
        self.assertIn(test_name, message)
        self.assertIn(input_name, message)
        materialized_snapshot.load_materialized_snapshot(self.storage, reserved["test_snapshot_id"])
