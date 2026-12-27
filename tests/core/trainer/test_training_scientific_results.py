import importlib.util
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

from core.trainer import evaluation, training_capacity, training_run, training_runtime, training_workspace
from models.ultralytics.train.evaluation_output import read_metrics
from models.ultralytics.train.staged_output import open_staged_output


class ScientificResultsTests(unittest.TestCase):
    def test_evaluation_aggregates_match_present_class_means(self):
        first = dict(precision=.1, recall=.2, map50=.3, map50_95=.25)
        zero = dict.fromkeys(first, 0)
        second = dict(precision=.5, recall=.4, map50=.1, map50_95=.2)
        for schema in (1, 2):
            report = {"schema_version": schema, "images": 2, "instances": 2, "duration_ms": 100,
                      "box": first, "mask": None,
                      "classes": [{"class_id": 0, "instances": 2, "box": first, "mask": None}]}
            if schema == 2:
                report.update(pixel_rows=None, charts={})

            def read(changes=None, counts=(2,), segmentation=False):
                return read_metrics(training_run._canonical(report | (changes or {})) + b"\n",
                                    images=2, segmentation=segmentation, expected_counts=counts)

            self.assertEqual(read(), report)
            with self.assertRaises(training_run.TrainingRunError):
                read({"box": dict.fromkeys(first, 1.0)})
            with self.assertRaises(training_run.TrainingRunError):
                read({"box": {**first, "precision": None}})
            self.assertEqual(read({"box": {**first, "precision": .1 + 1e-14}})["box"]["recall"], .2)
            rows = [{"class_id": 0, "instances": 2, "box": first, "mask": second},
                    {"class_id": 1, "instances": 0, "box": None, "mask": None},
                    {"class_id": 2, "instances": 8, "box": zero, "mask": second}]
            mean_box = {key: value / 2 for key, value in first.items()}
            changes = {"classes": rows, "instances": 10, "box": mean_box, "mask": second}
            self.assertEqual(read(changes, (2, 0, 8), True)["mask"], second)
            with self.assertRaises(training_run.TrainingRunError):
                read(changes | {"mask": mean_box}, (2, 0, 8), True)
            empty = {"class_id": 0, "instances": 0, "box": None, "mask": None}
            self.assertIsNone(read({"instances": 0, "classes": [empty], "box": None}, (0,))["box"])
            missing = {**first, "precision": None}
            self.assertEqual(read({"box": missing, "classes": [report["classes"][0] | {"box": missing}]})
                             ["box"], missing)

    def test_pinned_ap_threshold_mean_bounds(self):
        from models.ultralytics.train.staged_output import _metrics

        for suffix in ("B", "M"):
            header = f"epoch,metrics/mAP50({suffix}),metrics/mAP50-95({suffix})\n".encode()
            with self.assertRaises(training_run.TrainingRunError):
                _metrics(header + b"1,0.1,0.92\n", 1, 1024, scientific=True)
            with self.assertRaises(training_run.TrainingRunError):
                _metrics(header + b"1,0.5,0.04\n", 1, 1024, scientific=True)
            self.assertTrue(_metrics(header + b"1,0.1,0.9\n", 1, 1024, scientific=True))
            self.assertTrue(_metrics(header + b"1,0.5,0.049995\n", 1, 1024, scientific=True))

    def test_pixel_macro_and_micro_precision_and_recall(self):
        from models.ultralytics.train.pixel_evaluation import summarize

        result = summarize([(2, 4, 2), (8, 2, 1), (0, 2, 0), (2, 0, 0), (0, 0, 0)])
        self.assertAlmostEqual(result["mean_precision"], 1 / 3)
        self.assertAlmostEqual(result["global_precision"], 3 / 8)
        self.assertAlmostEqual(result["mean_recall"], .375)
        self.assertAlmostEqual(result["global_recall"], .25)
        self.assertEqual(result["precision_image_count"], 3)
        self.assertEqual(result["recall_image_count"], 3)
        self.assertAlmostEqual(result["foreground_positive"]["mean_precision"], .5)
        self.assertEqual(result["background_only"]["mean_precision"], 0)
        self.assertIsNone(result["background_only"]["mean_recall"])
        empty = summarize([(0, 0, 0)])
        self.assertIsNone(empty["mean_precision"])
        self.assertIsNone(empty["mean_recall"])
        self.assertEqual(empty["precision_image_count"], 0)
        self.assertEqual(empty["mean_iou"], 1)

    def test_verified_pixel_summaries_keep_class_coverage_separate(self):
        import io
        from PIL import Image
        from models.ultralytics.train.pixel_evaluation import verify_pixels

        png = io.BytesIO()
        Image.new("RGB", (10, 10)).save(png, format="PNG")
        assets = {"first.png": png.getvalue(), "second.png": png.getvalue(),
                  "first.txt": b"0 0 0 .1 0 .1 .1 0 .1\n", "second.txt": b"1 0 0 .2 0 .2 .2 0 .2\n"}
        rows = [{"member_id": "first", "shape": [10, 10], "counts": [[0, 4, 2, 2], [1, 0, 1, 0]]},
                {"member_id": "second", "shape": [10, 10], "counts": [[1, 9, 0, 0]]}]
        population = SimpleNamespace(labels=("crack", "seam"), members=("first", "second"))
        crack, seam = verify_pixels(rows, population, assets.__getitem__)["classes"]
        self.assertEqual((crack["label"], crack["mean_precision"], crack["mean_recall"]), ("crack", 1, .5))
        self.assertEqual((seam["label"], seam["mean_precision"], seam["mean_recall"]), ("seam", 0, 0))
        self.assertIsNone(seam["foreground_positive"]["mean_precision"])
        self.assertIsNone(crack["background_only"]["mean_recall"])

    def test_checkpoint_epochs_match_available_roles_and_last_observation(self):
        from models.ultralytics.train.staged_output import validate_checkpoint_epochs

        for best, last in ((1, 3), (3, 3), (None, 3), (2, None), (None, None)):
            roles = {role for role, value in (("best", best), ("last", last)) if value is not None} or {"last"}
            validate_checkpoint_epochs({"best": best, "last": last}, roles, 3)
        for roles, best, last in ((set(), None, None), ({"best"}, 1, 3), ({"last"}, 1, 3),
                                  ({"best", "last"}, 1, 2), ({"best"}, 4, None)):
            with self.assertRaises(training_run.TrainingRunError):
                validate_checkpoint_epochs({"best": best, "last": last}, roles, 3)

    def test_elapsed_time_advances_across_missing_values_and_exports_nulls(self):
        from models.ultralytics.train.staged_output import _metrics, read_epoch_metrics

        header = b"epoch,time,metrics/precision(B),metrics/recall(B),train/box_loss,lr/pg0\n"
        raw = _metrics(header + b"1,0,0,1,0,0\n2,inf,invalid,,nan,\n3,2,1,0,1,0\n",
                       3, 4096, scientific=True)
        rows = read_epoch_metrics(raw, 3)
        self.assertEqual(rows[1], {key: 2 if key == "epoch" else None for key in rows[0]})
        self.assertEqual(rows[2]["time"], 2)
        with self.assertRaises(training_run.TrainingRunError):
            _metrics(b"epoch,time\n1,2\n2,inf\n3,1\n", 3, 4096, scientific=True)

    def test_population_binds_frozen_members_and_deduplicates_framework_targets(self):
        from models.ultralytics.train.evaluation_population import read_population

        one, two = "1" * 64, "2" * 64
        assets = {"data.yaml": b'{"train":"train.txt","val":"validation.txt","names":["crack","joint"]}',
                  "validation.txt": f"./{one}.png\n./{two}.png\n".encode(),
                  f"{one}.png": b"first", f"{two}.png": b"second", f"{two}.txt": b"",
                  f"{one}.txt": b"0 .1 .1 .8 .1 .8 .8 .1 .8\n0 .1 .1 .8 .1 .8 .8\n"}
        execution = {"evaluation": {"dataset": "training_validation"},
                     "plan": {"split_plan": {"validation_member_ids": [one, two]}},
                     "files": [(key, len(value), hashlib.sha256(value).hexdigest()) for key, value in assets.items()]}
        result = read_population(execution, assets.__getitem__, segmentation=True)
        self.assertEqual((result.members, result.labels), ((one, two), ("crack", "joint")))
        self.assertEqual(result.source_counts, (2, 0))
        self.assertEqual(result.evaluated_counts, (1, 0))
        for key in ("validation.txt", f"{one}.txt"):
            altered = {**assets, key: b""}
            with self.subTest(key=key), self.assertRaises(training_run.TrainingRunError):
                read_population(execution, altered.__getitem__, segmentation=True)

    def test_verified_curves_and_confusion_reject_unknown_or_unbounded_evidence(self):
        from models.ultralytics.train.evaluation_charts import CURVE_NAMES, validate_charts

        population = SimpleNamespace(labels=("crack",), evaluated_counts=(1,), members=("member",))
        curves = {f"box_{name}": [[0, 0], [1, 0]] for name in CURVE_NAMES}
        good = {"schema_version": 1, "confusion_counts": [[0, 0], [1, 0]], "curves": curves}
        validate_charts(good, segmentation=False, population=population, max_detections=2)
        key = "box_precision_recall"
        for modified in ({**good, "curves": {**curves, "unknown": [[0, 0], [1, 0]]}},
                         {**good, "curves": {**curves, key: [[index / 101, 0] for index in range(102)]}},
                         {**good, "curves": {**curves, key: [[0, 0], [.5, 1.1], [1, 0]]}},
                         {**good, "confusion_counts": [[0, 0], [1000, 0]]},
                         {**good, "confusion_counts": [[0, 0], [1, 1]]},
                         {**good, "confusion_counts": [[0, 3], [1, 0]]}):
            with self.assertRaises(training_run.TrainingRunError):
                validate_charts(modified, segmentation=False, population=population, max_detections=2)
        validate_charts({"schema_version": 1, "confusion_counts": [[0, 0], [0, 0]], "curves": {}},
                        segmentation=False, max_detections=2,
                        population=SimpleNamespace(labels=("crack",), evaluated_counts=(0,), members=("member",)))

    def test_comparison_checks_scientific_values_and_discloses_environment(self):
        from copy import deepcopy

        baseline = {"kind": "evaluation", "evaluation": {"checkpoint_role": "best", "source_run_id": "id",
                    "source_output_sha256": "source", "dataset": "training_validation",
                    "settings": {"image_size": 96, "precision": "fp32"}},
                    "population": {"digest": "data", "labels": ["crack"], "target_contract": "pinned"},
                    "algorithm": {"deterministic": False}, "metrics": {"schema_version": 2},
                    "provenance": {"framework_version": "8.4.2", "device": "cpu"}}
        other = deepcopy(baseline)
        other["evaluation"]["checkpoint_role"] = "last"
        other["evaluation"]["settings"] = {"precision": "fp32", "image_size": 96}
        self.assertEqual(evaluation.comparison(baseline, other)["classification"], "strict")
        other["provenance"]["device"] = "cuda"
        self.assertEqual(evaluation.comparison(baseline, other),
                         {"classification": "environment_differences", "differences": ["device"]})
        other["algorithm"]["deterministic"] = True
        self.assertEqual(evaluation.comparison(baseline, other),
                         {"classification": "incompatible", "differences": ["algorithm"]})

    def test_imported_anchor_and_adapted_child_compare_without_claiming_independence(self):
        from copy import deepcopy
        from core.trainer.training_initialization import TENSOR

        scope, intake, original, child = ("a"*64, "b"*64, "c"*64, "d"*64)
        origin = {"kind": TENSOR, "project_scope": scope, "version_id": intake,
                  "checkpoint_sha256": original, "checkpoint_bytes": 100,
                  "model_digest": "1"*64, "class_map_digest": "2"*64,
                  "layout": "3"*64, "blueprint": "4"*64}
        baseline = {"kind": "evaluation", "verification": "verified", "project_scope": scope,
                    "evaluation": {"intake_id": intake, "checkpoint_sha256": original,
                        "checkpoint_bytes": 100, "dataset": "independent_test", "ranking_version": 1,
                        "pixel_mode": "off", "settings": dict(evaluation.DEFAULT_SETTINGS)},
                    "population": {"digest": "5"*64, "labels": ["crack"], "target_contract": "pinned"},
                    "algorithm": {"name": "ultralytics_validation", "version": 2},
                    "metrics": {"schema_version": 4},
                    "provenance": {"initialization": {**origin, "operation": "evaluate"},
                        "framework_version": "8.4.2", "device": "cpu",
                        "task_identity": {"task_kind": "object_detection"},
                        "geometry_policy": {"policy_kind": "detection_boxes_and_polygon_envelopes"}}}
        candidate = deepcopy(baseline)
        candidate["evaluation"].pop("intake_id")
        candidate["evaluation"].update(source_run_id="e"*32, source_output_sha256="f"*64,
            checkpoint_role="last", checkpoint_sha256=child, checkpoint_bytes=110)
        candidate["provenance"]["initialization"]["operation"] = "adapt"
        for left, right in ((baseline, candidate), (candidate, baseline)):
            result = evaluation.comparison(left, right)
            self.assertEqual(result["classification"], "strict")
            self.assertEqual(result["comparison_kind"], "adaptation")
            self.assertEqual(result["independence"], "unknown")
            self.assertEqual(result["retention"], "unknown")
            self.assertFalse(result["eligible"])

        for field, update in (
            ("evaluation", {"checkpoint_sha256": original}),
            ("evaluation", {"dataset": "training_validation"}),
            ("evaluation", {"ranking_version": None}),
            ("population", {"digest": "6"*64}),
            ("metrics", {"schema_version": 2}),
            ("provenance", {"initialization": {**origin, "operation": "adapt", "version_id": "7"*64}}),
        ):
            changed = deepcopy(candidate)
            changed[field].update(update)
            self.assertEqual(evaluation.comparison(baseline, changed)["classification"], "incompatible")
        for changed in ({**candidate, "verification": "recorded"}, {**candidate, "project_scope": "8"*64}):
            self.assertEqual(evaluation.comparison(baseline, changed)["classification"], "incompatible")
        changed = deepcopy(candidate)
        changed["provenance"]["device"] = "different-device"
        result = evaluation.comparison(baseline, changed)
        self.assertEqual(result["classification"], "environment_differences")
        self.assertFalse(result["eligible"])

    def test_registered_child_ranking_intent_supports_both_geometry_modes(self):
        intent = {"schema_version": 3, "source_run_id": "a"*32,
                  "source_output_sha256": "b"*64, "checkpoint_role": "last",
                  "checkpoint_sha256": "c"*64, "checkpoint_bytes": 100,
                  "dataset": "independent_test", "settings": dict(evaluation.DEFAULT_SETTINGS),
                  "selection": {"snapshot_id": "d"*64, "member_ids": ["e"*64]},
                  "pixel_mode": "off", "max_image_pixels": 0, "model_version_id": "f"*64,
                  "ranking_version": 1}
        # The standard UUID wire format includes UUIDv4 version and variant bits.
        intent["source_run_id"] = "00000000000040008000000000000001"
        evaluation.validate_intent(intent)
        evaluation.validate_intent({k: v for k, v in intent.items() if k != "ranking_version"})
        # The wire intent is task-independent; validate_tensor_execution and
        # provider admission reject a mask ranking paired with detection.
        evaluation.validate_intent({**intent,"pixel_mode":"per_class","max_image_pixels":64})
        for changes in ({"ranking_version": 2}, {"pixel_mode": "per_class", "max_image_pixels": 0},
                        {"pixel_mode":"off","max_image_pixels":64}):
            with self.assertRaises(training_run.TrainingRunError):
                evaluation.validate_intent({**intent, **changes})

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

    def test_scientific_metrics_reject_out_of_domain_observations(self):
        from models.ultralytics.train.staged_output import _metrics

        cases = (
            b"epoch,time,metrics/mAP50(B),train/box_loss\n1,-5,1.5,-1\n2,-10,-0.5,-2\n",
            b"epoch,time\n1,2\n2,1\n",
            b"epoch,metrics/precision(B)\n1,1.01\n2,0\n",
            b"epoch,metrics/mAP50(B)\n1,-0.01\n2,1\n",
            b"epoch,train/box_loss\n1,0\n2,-1\n",
            b"epoch,lr/pg0\n1,-0.001\n2,0\n",
            b"epoch,train/custom_loss\n1,-0.001\n2,0\n",
            b"epoch,time\n1.0,0\n2,1\n",
        )
        for raw in cases:
            with self.subTest(raw=raw), self.assertRaises(training_run.TrainingRunError):
                _metrics(raw, 2, 4096, scientific=True)

    def test_successful_scientific_training_requires_a_checkpoint(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary).resolve()
            (path / "weights").mkdir()
            (path / "args.yaml").write_text("synthetic: true\n")
            (path / "results.csv").write_text("epoch,time\n1,1\n")
            limits = {"best": 32, "last": 32, "metrics": 1024, "summary": 1024}
            with training_runtime._pin(path) as pin, self.assertRaises(training_run.TrainingRunError):
                with open_staged_output(pin, epochs=1, role_limits=limits, trusted_local=True, task="detect"):
                    pass

    def test_evaluation_counts_must_match_expected_classes(self):
        scores = {"precision": 0.1, "recall": 0.2, "map50": 0.3, "map50_95": 0.25}
        report = {"schema_version": 1, "images": 2, "instances": 999, "duration_ms": 100,
                  "box": scores, "mask": None,
                  "classes": [{"class_id": 0, "instances": 999, "box": scores, "mask": None}]}
        with self.assertRaises(training_run.TrainingRunError):
            read_metrics(training_run._canonical(report) + b"\n", images=2, segmentation=False,
                         expected_counts=(2,))

    def test_output_shapes_and_scores_are_validated(self):
        scores = {"precision": 1.0, "recall": 1.0, "map50": .995, "map50_95": .995}
        row = {"class_id": 0, "instances": 1, "box": scores, "mask": None}
        result = {"schema_version": 1, "images": 1, "instances": 1, "classes": [row],
                  "duration_ms": 100, "box": scores, "mask": None}
        encoded = lambda value: training_run._canonical(value) + b"\n"
        self.assertEqual(read_metrics(encoded(result), images=1, segmentation=False, expected_counts=(1,)), result)
        for changes in ({"images": 2}, {"instances": 0}, {"mask": scores},
                        {"box": {**scores, "recall": 1.01}}, {"classes": [row, row]},
                        {"classes": [{**row, "instances": 2}]}):
            with self.subTest(changes=changes), self.assertRaises(training_run.TrainingRunError):
                read_metrics(encoded({**result, **changes}), images=1, segmentation=False, expected_counts=(1,))
        with self.assertRaises(training_run.TrainingRunError):
            read_metrics(encoded(result), images=1, segmentation=True, expected_counts=(1,))
        with self.assertRaises(training_run.TrainingRunError):
            read_metrics(encoded(result).replace(b"0.995", b"NaN", 1), images=1, segmentation=False,
                         expected_counts=(1,))

    def test_pixel_geometry_and_aggregation_preserve_empty_and_thin_masks(self):
        import numpy as np
        from models.ultralytics.train.pixel_evaluation import counts, scores, summarize, truth_mask

        truth = truth_mask((5, 5), [np.array([.2, 0, .2, .8, .2, .4])])
        self.assertEqual(int(truth.sum()), 5)
        empty = np.zeros((5, 5), dtype=bool)
        partial = truth.copy()
        partial[0] = False
        disjoint = np.roll(truth, 1, axis=1)
        self.assertEqual(scores(counts(truth, truth))["iou"], 1)
        self.assertEqual(scores(counts(truth, disjoint))["dice"], 0)
        self.assertEqual(scores(counts(truth, partial))["iou"], .8)
        self.assertEqual(scores(counts(empty, empty))["iou"], 1)
        self.assertIsNone(scores(counts(empty, empty))["precision"])
        report = summarize([counts(truth, partial), counts(empty, empty), counts(truth, empty)])
        self.assertAlmostEqual(report["global_iou"], .4)
        self.assertAlmostEqual(report["foreground_positive"]["mean_iou"], .4)
        self.assertEqual(report["zero_prediction_count"], 2)
        with self.assertRaises(training_run.TrainingRunError):
            counts(truth, empty[:-1])

    def test_native_prediction_union_keeps_overlapping_semantic_classes_separate(self):
        import numpy as np
        from models.ultralytics.train.pixel_evaluation import _predictions

        class TensorFixture(np.ndarray):
            def detach(self):
                return self

            def cpu(self):
                return self

            def numpy(self):
                return np.asarray(self)

        masks = np.array([[[1, 1, 0], [0, 0, 0]],
                          [[0, 1, 1], [0, 0, 0]],
                          [[0, 1, 0], [0, 1, 0]]], dtype=np.uint8).view(TensorFixture)
        result = SimpleNamespace(orig_shape=(2, 3), masks=SimpleNamespace(data=masks),
                                 boxes=SimpleNamespace(cls=np.array([0, 0, 1])))
        union = _predictions(result, (2, 3), ("crack", "joint"), 3)
        np.testing.assert_array_equal(union[0], [[True, True, True], [False, False, False]])
        np.testing.assert_array_equal(union[1], [[False, True, False], [False, True, False]])
        self.assertEqual(int((union[0] & union[1]).sum()), 1)
        with self.assertRaises(training_run.TrainingRunError):
            _predictions(result, (3, 2), ("crack", "joint"), 3)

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
            with patch.dict(os.environ, {"YOLO_CONFIG_DIR": settings, "YOLO_OFFLINE": "true",
                                         "XDG_CACHE_HOME": settings, "TORCH_HOME": settings,
                                         "MPLCONFIGDIR": settings, "TMPDIR": settings,
                                         "TMP": settings, "TEMP": settings}):
                import numpy as np
                import torch
                import ultralytics
                from ultralytics.engine.validator import BaseValidator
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
        result["duration_ms"] = 0
        read_metrics(training_run._canonical(result) + b"\n", images=1, segmentation=True, expected_counts=(1,))

        mixed = SegmentMetrics(names={0: "crack", 1: "seam", 2: "absent"})
        mixed.update_stats({"tp": box_match, "tp_m": mask_match, "conf": np.array([.99]),
                            "pred_cls": np.array([0]), "target_cls": np.array([0, 1, 1]),
                            "target_img": np.array([0, 1])})
        mixed.process(plot=False)
        result = collect_metrics(mixed, 1, segmentation=True)
        result["duration_ms"] = 0
        self.assertAlmostEqual(result["box"]["map50_95"], .995 / 2)
        self.assertEqual(result["classes"][1]["box"]["map50_95"], 0)
        self.assertIsNone(result["classes"][2]["box"])
        read_metrics(training_run._canonical(result) + b"\n", images=1, segmentation=True, expected_counts=(1, 2, 0))

        # A lower-index prediction disappears at stricter IoUs, changing which detection gets credit.
        labels, predictions = torch.tensor([0]), torch.tensor([0, 0])
        overlaps = box_iou(bounds, torch.tensor([[0., 0., 1.2, 2.], [0., 0., 2., 2.]]))
        matches = BaseValidator.match_predictions(SimpleNamespace(iouv=threshold), predictions, labels, overlaps)
        switched = SegmentMetrics(names={0: "crack"})
        switched.update_stats({"tp": matches.numpy(), "tp_m": matches.numpy(), "conf": np.array([.2, .9]),
                               "pred_cls": np.array([0, 0]), "target_cls": np.array([0]),
                               "target_img": np.array([0])})
        switched.process(plot=False)
        result = collect_metrics(switched, 1, segmentation=True)
        result["duration_ms"] = 0
        self.assertGreater(result["box"]["map50_95"], result["box"]["map50"])
        read_metrics(training_run._canonical(result) + b"\n", images=1, segmentation=True, expected_counts=(1,))
