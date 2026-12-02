import importlib.util
import json
import os
from pathlib import Path
import tempfile
import unittest

from core.trainer import evaluation, training_capacity, training_run, training_runtime, training_workspace
from models.ultralytics.train.evaluation_output import read_metrics
from models.ultralytics.train.staged_output import open_staged_output


class ScientificResultsTests(unittest.TestCase):
    def test_scientific_results_publish_separate_checkpoint_roles(self):
        for best in (None, b"best", b"last"):
            with self.subTest(best=best), tempfile.TemporaryDirectory() as temporary:
                path = Path(temporary).resolve()
                weights = path / "weights"
                weights.mkdir()
                (weights / "last.pt").write_bytes(b"last")
                if best is not None:
                    (weights / "best.pt").write_bytes(best)
                (path / "args.yaml").write_text("synthetic: true\n")
                (path / "results.csv").write_text(
                    "epoch,train/box_loss,metrics/mAP50-95(B)\n1,0.5,nan\n2,,0.25\n"
                )
                limits = {"best": 32, "last": 32, "metrics": 1024, "summary": 1024}
                with training_runtime._pin(path) as pin, open_staged_output(
                    pin, epochs=2, role_limits=limits, trusted_local=True, task="detect",
                ) as result:
                    self.assertEqual({checkpoint.role for checkpoint in result.checkpoints},
                                     {"last"} if best is None else {"best", "last"})
                    summary = json.loads(result.summary)
                    self.assertEqual(summary["schema_version"], 2)
                    self.assertEqual(summary["checkpoint_epochs"], {"best": None, "last": None})
                    self.assertEqual([json.loads(row) for row in result.metrics.splitlines()], [
                        {"epoch": 1, "train/box_loss": 0.5, "metrics/mAP50-95(B)": None},
                        {"epoch": 2, "train/box_loss": None, "metrics/mAP50-95(B)": 0.25},
                    ])


    def test_metric_rows_reject_duplicate_epochs_or_invalid_columns(self):
        from models.ultralytics.train.staged_output import _metrics

        for content in (
            b"epoch,train/box_loss\n1,0.5\n1,0.2\n",
            b"epoch,train/box_loss,train/box_loss\n1,0.5,0.4\n2,0.2,0.1\n",
            b"epoch,private/path\n1,0.5\n2,0.3\n",
        ):
            with self.subTest(content=content), self.assertRaises(training_run.TrainingRunError):
                _metrics(content, 2, 1024, scientific=True)

    def test_output_shapes_and_scores_are_validated(self):
        scores = {"precision": 1.0, "recall": 1.0, "map50": .995, "map50_95": .995}
        row = {"class_id": 0, "instances": 1, "box": scores, "mask": None}
        result = {"schema_version": 1, "images": 1, "instances": 1, "classes": [row],
                  "duration_ms": 100, "box": scores, "mask": None}
        encoded = lambda value: training_run._canonical(value) + b"\n"
        self.assertEqual(read_metrics(encoded(result), images=1, segmentation=False), result)
        for changes in ({"images": 2}, {"instances": 0}, {"mask": scores},
                        {"box": {**scores, "recall": 1.01}}, {"classes": [row, row]},
                        {"classes": [{**row, "instances": 2}]}):
            with self.subTest(changes=changes), self.assertRaises(training_run.TrainingRunError):
                read_metrics(encoded({**result, **changes}), images=1, segmentation=False)
        with self.assertRaises(training_run.TrainingRunError):
            read_metrics(encoded(result), images=1, segmentation=True)
        with self.assertRaises(training_run.TrainingRunError):
            read_metrics(encoded(result).replace(b"0.995", b"NaN", 1), images=1, segmentation=False)

    def test_evaluation_settings_enforce_bounded_integer_wire_contract(self):
        evaluation.validate_settings(evaluation.DEFAULT_SETTINGS)
        for changes in ({"image_size": 97}, {"image_size": 640}, {"confidence_ppm": 0},
                        {"iou_ppm": 1.0}, {"batch_size": 3}, {"precision": "fp16"}, {"device": "cuda:1"}):
            with self.subTest(changes=changes), self.assertRaises(training_run.TrainingRunError):
                evaluation.validate_settings({**evaluation.DEFAULT_SETTINGS, **changes})

    def test_retained_budget_includes_both_roles_in_every_envelope(self):
        from models.ultralytics.train import model_support
        from tests.models.ultralytics.train.test_worker_invocation_plan import request_for

        for model in model_support.enumerate_ultralytics_model_targets():
            target = model_support.resolve_model_target(model)
            base = request_for(model, epochs=1)
            wire = base.to_dict()
            envelope = training_capacity.production_envelope(target.resource_name)
            roles = training_capacity.scientific_roles(envelope.checkpoint)
            wire["recipe_profile"] = training_capacity.SMOKE_RECIPE
            wire["producer_staging"] = {"schema_version": 1, "capacity_bytes": envelope.staging,
                                        "inode_limit": training_capacity.PRODUCTION_STAGING_INODES}
            wire["artifact_policy"] = {
                "schema_version": 4, "roles": roles, "aggregate_bytes": sum(roles.values()), "max_artifacts": 4,
                "required_roles": ["metrics", "summary"], "checkpoint_selection": "framework_roles",
                "binding": {"plan_digest": wire["plan"]["plan_digest"], "publication_id": wire["publication_id"],
                            "manifest_sha256": wire["manifest_sha256"],
                            "checkpoint_sha256": wire["plan"]["checkpoint_identity"]["sha256"]},
            }
            with self.subTest(model=target.resource_name):
                request = training_workspace.ExecutionRequest(training_run._canonical(wire), base.inputs)
                budget = training_capacity.production_budget(request)
                self.assertEqual(budget.retained_bytes, sum(roles.values()) + training_capacity.METADATA_BYTES)
                self.assertEqual(budget.staging_bytes, envelope.staging)
                self.assertLessEqual(budget.peak_bytes, envelope.combined)
                roles["last"] += 1
                wire["artifact_policy"]["aggregate_bytes"] += 1
                with self.assertRaises(training_run.TrainingRunError):
                    training_capacity.production_budget(training_workspace.ExecutionRequest(
                        training_run._canonical(wire), base.inputs))

    @unittest.skipUnless(os.environ.get("CTL_QUALIFY_REAL_TRAINING") == "1"
                         and importlib.util.find_spec("ultralytics"), "requires pinned framework")
    def test_one_exact_box_match_and_disjoint_mask_compute_distinct_metrics(self):
        with tempfile.TemporaryDirectory() as settings:
            from unittest.mock import patch
            with patch.dict(os.environ, {"YOLO_CONFIG_DIR": settings, "YOLO_OFFLINE": "true"}):
                import numpy as np
                import torch
                import ultralytics
                from ultralytics.utils.metrics import SegmentMetrics, box_iou, mask_iou
        self.assertEqual(ultralytics.__version__, "8.4.2")
        from models.ultralytics.train.evaluation_worker import collect_metrics

        bounds = torch.tensor([[0., 0., 2., 2.]])
        threshold = torch.linspace(.50, .95, 10)
        box_match = (box_iou(bounds, bounds) >= threshold).numpy()
        left, right = torch.tensor([[1., 0., 0., 0.]]), torch.tensor([[0., 1., 0., 0.]])
        mask_match = (mask_iou(left, right) >= threshold).numpy()
        metrics = SegmentMetrics(names={0: "crack"})
        metrics.update_stats({"tp": box_match, "tp_m": mask_match, "conf": np.array([.99]),
                              "pred_cls": np.array([0]), "target_cls": np.array([0]), "target_img": np.array([0])})
        metrics.process(plot=False)
        result = collect_metrics(metrics, 1, segmentation=True)
        self.assertEqual(result["instances"], 1)
        self.assertAlmostEqual(result["box"]["map50_95"], .995)
        self.assertEqual(result["mask"]["map50_95"], 0)
