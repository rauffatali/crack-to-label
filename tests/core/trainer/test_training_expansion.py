"""R24.4: expansion is a new phase, not a replacement of frozen evidence."""
import copy
import unittest
from PIL import Image

from core.trainer import dataset_split_plan as splits, partition_planning as planning, partition_store
from core.trainer import training_plan, training_run as d
from tests.core.trainer.test_materialization import SnapshotFixture
from tests.core.trainer.test_training_continuation import continuation_plan
from tests.core.trainer.test_training_plan import rehash_plan


class ExpansionStorageTests(SnapshotFixture, unittest.TestCase):
    def setUp(self):
        super().setUp()
        self.use_project_storage()
        self.source_partition, self.source_split = self.freeze(self.images)
        self.source = {"snapshot_id": self.source_partition["training_snapshot_id"],
                       "split_plan": self.source_split}

    def freeze(self, names, roles=None):
        parent = self.materialize(self.make_spec(names))
        rows = partition_store.extract_records(parent, planning.DEFAULT_SETTINGS)
        roles = roles or {"images/a.png": "train", "images/b.png": "validation",
                          "images/empty.png": "test", "images/extra.png": "train"}
        manual = {row["id"]: roles[row["path"]] for row in rows}
        review = {"manual_roles": manual, "manual_groups": {}, "merges": [], "dismissed": []}
        proposal = planning.assign(rows, planning.DEFAULT_SETTINGS, manual_roles=manual)
        frozen = partition_store.freeze(self.project_storage, parent.manifest.snapshot_id, rows, proposal,
            planning.DEFAULT_SETTINGS, review_confirmed=True, review=review)
        policy = {"kind": "explicit", "policy_version": 1,
                  **{field: sorted(key for key, value in manual.items() if value == role)
                     for role, field in (("train", "train_member_ids"), ("validation", "validation_member_ids"))}}
        split = splits.create_dataset_split_plan(frozen["training_snapshot_id"], policy, root=self.storage)["split_plan"]
        return frozen, split

    def extra(self):
        name = "images/extra.png"
        Image.new("RGB", (16, 16), (93, 41, 12)).save(self.dataset / name)
        self.write_annotation(name, "0 0.5 0.5 0.375 0.375\n")
        self.session.images.append(name)
        self.approve(name)
        return [*self.images, name]

    def describe(self, target, split):
        from core.trainer.training_continuation import describe_expansion
        return describe_expansion(self.project_storage, self.source,
            {"snapshot_id": target["training_snapshot_id"], "split_plan": split},
            source_partition_id=self.source_partition["partition_id"], target_partition_id=target["partition_id"])

    def test_resume_expansion_candidates_match_exact_frozen_roles(self):
        from gui.web.backend.services.training_resume_reads import expansion_options
        target, split = self.freeze(self.extra())
        options = expansion_options(self.project_storage, self.source)
        self.assertEqual(len(options), 1)
        self.assertEqual(options[0]["snapshot_id"], target["training_snapshot_id"])
        self.assertEqual(options[0]["source_partition_id"], self.source_partition["partition_id"])
        self.assertEqual(options[0]["target_partition_id"], target["partition_id"])
        self.assertEqual(options[0]["split"]["train_member_ids"], split["train_member_ids"])
        self.assertEqual(options[0]["split"]["validation_member_ids"], split["validation_member_ids"])
        self.assertEqual(options[0]["added_train_count"], 1)
        self.assertEqual(options[0]["test_count"], 1)

    def test_new_training_members_keep_sealed_originals_and_holdout(self):
        target, split = self.freeze(self.extra())
        result = self.describe(target, split)
        self.assertEqual(result, {
            "source_partition_id": self.source_partition["partition_id"],
            "target_partition_id": target["partition_id"],
            "target_snapshot_id": target["training_snapshot_id"],
            "target_split_plan_digest": split["split_plan_digest"],
            "source_test_snapshot_id": self.source_partition["test_snapshot_id"],
            "target_test_snapshot_id": target["test_snapshot_id"],
            "added_train_count": 1, "validation_count": 1, "test_count": 1})
        self.assertEqual(partition_store.list_plans(self.project_storage),
                         sorted([self.source_partition, target], key=lambda value: value["partition_id"]))

    def test_noop_and_mutated_old_annotations_are_not_expansion(self):
        with self.assertRaises(d.TrainingRunError):
            self.describe(self.source_partition, self.source_split)
        names = self.extra()
        for relative in ("images/a.png", "images/b.png"):
            with self.subTest(relative=relative):
                path = self.annotation_path(relative)
                original = path.read_bytes()
                self.write_annotation(relative, "0 0.6 0.6 0.25 0.25\n")
                self.approve(relative)
                target, split = self.freeze(names)
                with self.assertRaises(d.TrainingRunError):
                    self.describe(target, split)
                path.write_bytes(original)
                self.approve(relative)

    def test_new_test_is_not_expansion(self):
        names = self.extra()
        with self.subTest("new test"):
            roles = {"images/a.png": "train", "images/b.png": "validation",
                     "images/empty.png": "test", "images/extra.png": "test"}
            target, split = self.freeze(names, roles)
            with self.assertRaises(d.TrainingRunError):
                self.describe(target, split)
    def test_removing_old_training_member_is_not_expansion(self):
        names = self.extra()
        target, split = self.freeze([name for name in names if name != "images/a.png"])
        with self.assertRaises(d.TrainingRunError):
            self.describe(target, split)

    def test_changed_test_annotation_is_not_the_original_holdout(self):
        names = self.extra()
        self.write_annotation("images/empty.png", "0 0.5 0.5 0.25 0.25\n")
        self.approve("images/empty.png")
        target, split = self.freeze(names)
        with self.assertRaises(d.TrainingRunError):
            self.describe(target, split)

    def test_rehashed_split_cannot_reference_different_specification(self):
        import hashlib
        target, split = self.freeze(self.extra())
        changed = {**split, "spec_digest": "9"*64}
        payload = {"domain": splits.SPLIT_PLAN_DOMAIN, **{key:value for key,value in changed.items()
                       if key not in ("split_plan_id", "split_plan_digest")}}
        digest = hashlib.sha256(splits.canonical_json(payload)).hexdigest()
        changed.update(split_plan_id=digest, split_plan_digest=digest)
        splits.dataset_split_plan_from_dict(changed)  # internally consistent but false binding
        with self.assertRaises(d.TrainingRunError):
            self.describe(target, changed)


def expanded_plan():
    plan = continuation_plan()
    source = plan["initialization"]
    source["snapshot_id"] = "1" * 64
    source["split_plan_digest"] = "2" * 64
    source["dataset_expansion"] = {
        "source_partition_id": "3" * 64, "target_partition_id": "4" * 64,
        "target_snapshot_id": plan["snapshot_id"],
        "target_split_plan_digest": plan["split_plan"]["split_plan_digest"],
        "source_test_snapshot_id": "5" * 64, "target_test_snapshot_id": "6" * 64,
        "added_train_count": 1, "validation_count": len(plan["split_plan"]["validation_member_ids"]),
        "test_count": 1,
    }
    return rehash_plan(plan)


class ExpansionContractTests(unittest.TestCase):
    def test_expanded_plan_binds_both_populations_and_is_not_interrupted_recovery(self):
        wire = expanded_plan()
        self.assertEqual(training_plan.training_plan_from_dict(wire).to_dict(), wire)
        for key, value in (("target_snapshot_id", "9"*64), ("target_split_plan_digest", "9"*64),
                           ("added_train_count", 0), ("validation_count", 0), ("test_count", 0),
                           ("source_partition_id", "4"*64)):
            changed = copy.deepcopy(wire)
            changed["initialization"]["dataset_expansion"][key] = value
            with self.subTest(key=key), self.assertRaises(training_plan.TrainingPlanError):
                training_plan.training_plan_from_dict(rehash_plan(changed))
        changed = copy.deepcopy(wire)
        source = changed["initialization"]
        source["source_recovery_sha256"] = source.pop("source_output_sha256")
        source["source_target_epoch"] = source["source_epoch"] + changed["training_config"]["epochs"]
        with self.assertRaises(training_plan.TrainingPlanError):
            training_plan.training_plan_from_dict(rehash_plan(changed))

    def test_expansion_requires_explicit_partition_selection_in_intent(self):
        from gui.web.backend.schemas import TrainerStartRequest
        from core.trainer.training_submission_intent import validate_intent, validate_plan_binding
        plan = expanded_plan()
        source, split = plan["initialization"], plan["split_plan"]
        selection = {key: source[key] for key in ("source_run_id", "source_output_sha256")}
        selection.update({key: source["dataset_expansion"][key] for key in ("source_partition_id", "target_partition_id")})
        body = {"project_scope": source["project_scope"], "submission_id": "33333333333343338333333333333333",
                "snapshot_id": plan["snapshot_id"], "split": {**split["split_policy"],
                    "train_member_ids": split["train_member_ids"], "validation_member_ids": split["validation_member_ids"]},
                "model": "yolov8n.pt", "profile": "trusted-local-v1", "workload": "local_research",
                "device": "cpu", "epochs": 3, "batch_size": 2, "training_seed": 7, "resume_source": selection}
        self.assertEqual(TrainerStartRequest.model_validate(body).model_dump(), body)
        validate_intent("training", body)
        validate_plan_binding("training", body, {"scope_id": body["project_scope"], "plan": plan})
        for wrong in ({**selection, "target_partition_id": "0"*64},
                      {key:value for key,value in selection.items() if not key.endswith("partition_id")}):
            with self.assertRaises(d.TrainingRunError):
                validate_plan_binding("training", {**body,"resume_source":wrong}, {"scope_id":body["project_scope"],"plan":plan})

    def test_expanded_phase_evidence_explicitly_requires_phase_local_best(self):
        from core.trainer.training_continuation import validate_output
        source = expanded_plan()["initialization"]
        evidence = {"source_checkpoint_sha256": source["checkpoint_sha256"], "source_epoch": 10,
                    "target_epoch": 13, "optimizer_entries_restored": 2, "ema_updates_restored": 4,
                    "scaler_restored": True, "scheduler_policy": "reconstructed_for_total_epochs",
                    "dataset_policy": "expanded_train_frozen_holdout",
                    "best_fitness_policy": "reset_for_expanded_phase"}
        validate_output(source, evidence, 3)
        for key in ("dataset_policy", "best_fitness_policy"):
            with self.assertRaises(d.TrainingRunError):
                validate_output(source, {k:v for k,v in evidence.items() if k != key}, 3)
