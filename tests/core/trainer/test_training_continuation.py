"""Same-population, stateful continuation is distinct from weights initialization."""
import copy
import json
import tempfile
from pathlib import Path
import unittest

from core.trainer import training_run as d, training_plan, training_runtime
from tests.core.trainer.test_training_plan import literal_wire, rehash_plan
from models.ultralytics.train.staged_output import open_staged_output


def continuation_plan():
    wire = literal_wire()
    wire["training_config"]["epochs"] = 3
    wire["initialization"] = {
        "schema_version": 1, "kind": "resume_training", "project_scope": "a" * 64,
        "source_run_id": "11111111111141118111111111111111",
        "source_store_id": "22222222222242228222222222222222",
        "source_output_sha256": "b" * 64, "source_request_sha256": "c" * 64,
        "source_plan_digest": "d" * 64, "publication_id": "e" * 64,
        "manifest_sha256": "f" * 64, "source_epoch": 10,
        "snapshot_id": wire["snapshot_id"], "split_plan_digest": wire["split_plan"]["split_plan_digest"],
        "model_digest": wire["model_identity"]["model_digest"],
        "checkpoint_bytes": wire["checkpoint_identity"]["byte_count"],
        "checkpoint_sha256": wire["checkpoint_identity"]["sha256"],
        "ultralytics_version": "8.4.2", "torch_version": "2.8.0+cu126",
        "platform": "windows", "device": "cpu",
    }
    return rehash_plan(wire)


class ContinuationContractTests(unittest.TestCase):
    def test_plan_binds_resume_identity_and_cumulative_epoch_limit(self):
        wire = continuation_plan()
        plan = training_plan.training_plan_from_dict(wire)
        self.assertEqual(plan.to_dict(), wire)
        for key, value in (("checkpoint_sha256", "9"*64), ("split_plan_digest", "9"*64),
                           ("snapshot_id", "9"*64), ("source_epoch", 498), ("source_epoch", True),
                           ("torch_version", "9.0"), ("kind", "registered_parent")):
            changed = copy.deepcopy(wire)
            changed["initialization"][key] = value
            with self.subTest(key=key, value=value), self.assertRaises(training_plan.TrainingPlanError):
                training_plan.training_plan_from_dict(rehash_plan(changed))

    def test_phase_metrics_are_relative_but_resume_epoch_is_cumulative(self):
        parent = continuation_plan()["initialization"]
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary).resolve()
            weights = path / "weights"
            weights.mkdir()
            for role in ("last", "resume"):
                (weights / (role + ".pt")).write_bytes(role.encode())
            (path / "args.yaml").write_text("test: true\n")
            (path / "results.csv").write_text("epoch,train/box_loss\n11,0.5\n12,0.4\n13,0.3\n")
            metadata = {"checkpoint_epochs": {"best": None, "last": 3}, "duration_ms": 100,
                        "optimizer_steps": 3, "settings": {"imgsz":"96","optimizer":"SGD","nbs":"2",
                            "warmup_epochs":"0","close_mosaic":"0"}, "resume_epoch": 13,
                        "continuation": {"source_checkpoint_sha256": parent["checkpoint_sha256"],
                            "source_epoch": 10, "target_epoch": 13,
                            "optimizer_entries_restored": 2, "ema_updates_restored": 4,
                            "scaler_restored": True, "scheduler_policy": "reconstructed_for_total_epochs"}}
            limits = {"best": 64, "last": 64, "resume": 64, "metrics": 1024, "summary": 2048}
            def inspect():
                (path / "training-result.json").write_bytes(d._canonical(metadata))
                with training_runtime._pin(path) as folder, open_staged_output(
                        folder, epochs=3, role_limits=limits, trusted_local=True, task="detect",
                        continuation=parent) as result:
                    return json.loads(result.summary), [json.loads(row) for row in result.metrics.splitlines()]
            summary, rows = inspect()
            self.assertEqual([row["epoch"] for row in rows], [1, 2, 3])
            self.assertEqual(summary["resume_state"]["epoch"], 13)
            self.assertEqual(summary["continuation"], metadata["continuation"])
            metadata["continuation"]["optimizer_entries_restored"] = 0
            with self.assertRaises(d.TrainingRunError):
                inspect()
            metadata["continuation"]["optimizer_entries_restored"] = 2
            (path / "results.csv").write_text("epoch,train/box_loss\n1,0.5\n2,0.4\n3,0.3\n")
            with self.assertRaises(d.TrainingRunError):
                inspect()

    def test_submission_source_is_exclusive_and_bound_to_the_plan(self):
        from gui.web.backend.schemas import TrainerStartRequest
        from core.trainer.training_submission_intent import validate_intent, validate_plan_binding
        plan = continuation_plan()
        source = plan["initialization"]
        split = plan["split_plan"]
        body = {
            "project_scope": source["project_scope"], "submission_id": "33333333333343338333333333333333",
            "snapshot_id": plan["snapshot_id"], "split": {**split["split_policy"],
                "train_member_ids": split["train_member_ids"], "validation_member_ids": split["validation_member_ids"]},
            "model": "yolov8n.pt", "profile": "trusted-local-v1", "workload": "local_research",
            "device": "cpu", "epochs": 3, "batch_size": 2, "training_seed": 7,
            "resume_source": {"source_run_id": source["source_run_id"],
                              "source_output_sha256": source["source_output_sha256"]},
        }
        self.assertEqual(TrainerStartRequest.model_validate(body).model_dump(), body)
        validate_intent("training", body)
        header = {"scope_id": body["project_scope"], "plan": plan}
        validate_plan_binding("training", body, header)
        for bad in ({**body, "checkpoint_reference": "managed:" + "1"*32 + ".pt"},
                    {**body, "workload": "research"}, {**body, "profile": "strict-linux-cpu-v1"}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                TrainerStartRequest.model_validate(bad)
            with self.assertRaises(d.TrainingRunError):
                validate_intent("training", bad)
        for bad in ({**body, "resume_source": {**body["resume_source"], "source_output_sha256": "0"*64}},
                    {key: value for key, value in body.items() if key != "resume_source"}):
            with self.assertRaises(d.TrainingRunError):
                validate_plan_binding("training", bad, header)

    def test_verified_reads_require_continuation_evidence(self):
        from types import SimpleNamespace
        from core.trainer.training_verified_output import verify_parent_evidence

        plan = continuation_plan()
        source = plan["initialization"]
        summary = {}
        output = SimpleNamespace(
            execution=lambda run: {"artifact_policy": {"schema_version": 5},
                "software": {key: source[key] for key in ("ultralytics_version", "torch_version")}},
            read=lambda *args, **kwargs: d._canonical(summary))
        run = {"plan": plan, "result": {"completed_epochs": 3}}
        with self.assertRaises(d.TrainingRunError):
            verify_parent_evidence(output, run)
        summary["continuation"] = {"source_checkpoint_sha256": source["checkpoint_sha256"],
            "source_epoch": 10, "target_epoch": 13, "optimizer_entries_restored": 2,
            "ema_updates_restored": 4, "scaler_restored": True,
            "scheduler_policy": "reconstructed_for_total_epochs"}
        verify_parent_evidence(output, run)
        summary["continuation"]["target_epoch"] = 12
        with self.assertRaises(d.TrainingRunError):
            verify_parent_evidence(output, run)

    def test_worker_refuses_weights_only_or_missing_native_state(self):
        from models.ultralytics.train.continuation_worker import continuation_trainer
        source = continuation_plan()["initialization"]
        valid = {"epoch": 9, "version": "8.4.2", "ema": object(), "updates": 4,
                 "optimizer": {"state": {0: {"step": 4}}, "param_groups": [{"params": [0]}]},
                 "scaler": {}, "train_args": {"epochs": 10, "lr0": .001, "warmup_bias_lr": 0.0},
                 "best_fitness": .2}
        for changed in ({"epoch": -1}, {"epoch": 8}, {"optimizer": None}, {"optimizer": {"state": {}}},
                        {"scaler": None}, {"ema": None}, {"updates": 0}, {"train_args": {"epochs": 9}},
                        {"best_fitness": float("inf")}):
            with self.subTest(changed=changed), self.assertRaises(d.TrainingRunError):
                continuation_trainer(object, {**valid, **changed}, source=source,
                                     target_epoch=13, torch=None, evidence={})

    def test_live_observations_report_relative_phase_epoch(self):
        from types import SimpleNamespace
        from models.ultralytics.train.live_monitor import TrainingObservations
        rows = []
        observer = TrainingObservations(lambda value, **kwargs: rows.append(value), lambda: None,
                                       clock=lambda: 1, epoch_offset=10)
        trainer = SimpleNamespace(epoch=10, train_loader=[1], tloss=None,
                                  label_loss_items=lambda _: {}, metrics={})
        observer.epoch_start(trainer)
        observer.batch_end(trainer)
        observer.epoch_end(trainer)
        self.assertEqual([row["epoch"] for row in rows], [1, 1, 1])

    def test_continuation_protects_source_from_history_deletion(self):
        from core.trainer.training_history_archive import _empty
        from core.trainer.training_history_deletion import _blockers
        plan = continuation_plan()
        source = plan["initialization"]
        rid = source["source_run_id"]
        cid = "44444444444444448444444444444444"
        sid = "55555555555545558555555555555555"
        entries = [{"kind": "run", "id": rid}]
        state = _empty(source["project_scope"])
        lake = {"versions": {}}
        pending = {"submission_id": sid, "run_id": None, "kind": "training",
                   "phase": "preparing", "intent": {"resume_source": {"source_run_id": rid}}}
        self.assertEqual(_blockers([], [pending], lake, entries, state),
                         [{"code": "dependent_training", "id": sid}])
        child = {"run_id": cid, "state": "SUCCEEDED", "plan": plan}
        self.assertEqual(_blockers([child], [], lake, entries, state),
                         [{"code": "dependent_training", "id": cid}])
        self.assertEqual(_blockers([child], [], lake,
                         entries + [{"kind": "run", "id": cid}], state), [])


    def test_retained_partition_survives_same_dataset_successors_and_fences_ancestry(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from core.trainer.training_continuation import retained_partition_id, recorded_source_run
        plan = continuation_plan()
        source = plan["initialization"]
        # The immediate parent already completed a previous expansion.
        prior = copy.deepcopy(plan)
        prior["initialization"] = {**source, "source_epoch": 7,
            "dataset_expansion": {"target_partition_id": "7"*64}}
        prior["plan_digest"] = source["source_plan_digest"]
        prior["training_config"]["epochs"] = 3
        record = {"run_id": source["source_run_id"], "state": "SUCCEEDED",
                  "execution_kind": d.PROVIDER_KIND, "scope_id": source["project_scope"],
                  "store_id": source["source_store_id"], "plan": prior,
                  "executor_identity": {"request_sha256": source["source_request_sha256"]},
                  "submission": {"publication_id": source["publication_id"]},
                  "submission_admission": {"manifest_sha256": source["manifest_sha256"]},
                  "result": {"output_sha256": source["source_output_sha256"], "completed_epochs": 3}}
        store = SimpleNamespace(get=lambda rid: SimpleNamespace(to_dict=lambda: record))
        with patch("core.trainer.training_run_store.TrainingRunStore.open", return_value=store):
            self.assertEqual(retained_partition_id(object(), plan), "7"*64)
            self.assertEqual(recorded_source_run(store, source), record)
            for key, value in (("output_sha256", "0"*64), ("completed_epochs", 2)):
                original = record["result"][key]
                record["result"][key] = value
                with self.subTest(key=key), self.assertRaises(d.TrainingRunError):
                    retained_partition_id(object(), plan)
                record["result"][key] = original

    def test_supervisor_revalidates_exact_source_and_same_execution(self):
        import sys
        from types import SimpleNamespace
        from unittest.mock import patch
        from core.trainer.training_continuation import validate_source
        plan = continuation_plan()
        source = plan["initialization"]
        source["platform"] = "windows" if sys.platform == "win32" else sys.platform
        plan = rehash_plan(plan)
        original = copy.deepcopy(plan)
        original["training_config"]["epochs"] = 10
        execution = {"plan": plan, "publication_id": source["publication_id"],
                     "manifest_sha256": source["manifest_sha256"],
                     "software": {key: source[key] for key in ("ultralytics_version", "torch_version")}}
        project = SimpleNamespace(scope_id=source["project_scope"])
        with patch("core.trainer.training_continuation.capture_source",
                   return_value=(copy.deepcopy(source), original, None)) as capture:
            validate_source(project, execution)
            capture.assert_called_once_with(project, source["source_run_id"], source["source_output_sha256"])
            for changed in ({**execution, "publication_id": "0"*64},
                            {**execution, "manifest_sha256": "0"*64},
                            {**execution, "accelerator": {"device_uuid": "GPU-" + "0"*36}},
                            {**execution, "plan": {**plan, "training_config": {
                                **plan["training_config"], "training_seed": 99}}},
                            {**execution, "plan": {**plan, "research_settings": {"changed": True}}}):
                with self.subTest(changed=changed), self.assertRaises(d.TrainingRunError):
                    validate_source(project, changed)
            capture.return_value = ({**source, "source_epoch": 9}, original, None)
            with self.assertRaises(d.TrainingRunError):
                validate_source(project, execution)
