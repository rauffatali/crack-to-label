"""Training validation class evidence is bound to saved epochs and the sealed split."""
import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from core.trainer import training_run as d, training_runtime
from core.trainer.output_identity import class_map_digest
from models.ultralytics.train.staged_output import open_staged_output


class TrainingClassMetricsTests(unittest.TestCase):
    labels = ["crack", "joint", "absent"]
    counts = (2, 1, 0)
    best_box = [[800000, 600000, 700000, 400000], [400000, 200000, 300000, 200000], None]
    last_box = [[600000, 400000, 500000, 300000], [200000, 100000, 100000, 100000], None]

    def test_capture_uses_native_class_indices_not_macro_ap_or_missing_class_defaults(self):
        from models.ultralytics.train.training_class_metrics import capture_validation
        box = SimpleNamespace(class_result=lambda i: ((.4,.2,.3,.2),(.8,.6,.7,.4))[i])
        mask = SimpleNamespace(class_result=lambda i: ((.2,.1,.2,.1),(.6,.5,.6,.3))[i])
        validator = SimpleNamespace(training=True, seen=2, names=dict(enumerate(self.labels)),
            metrics=SimpleNamespace(nt_per_class=self.counts, ap_class_index=[1,0], box=box, seg=mask))
        self.assertEqual(capture_validation(validator, self.labels, epoch=1, segmentation=True), {
            "epoch": 1, "images": 2, "instances": list(self.counts),
            "box": self.best_box,
            "mask": [[600000,500000,600000,300000],[200000,100000,200000,100000],None]})
        self.assertEqual(capture_validation(validator, self.labels, epoch=1, segmentation=False)["mask"], None)
        validator.training = False
        with self.assertRaises(d.TrainingRunError):
            capture_validation(validator, self.labels, epoch=1, segmentation=False)

    def fixture(self):
        plan = {"split_plan": {"class_map_digest": class_map_digest(self.labels),
                               "validation_member_ids": ["first", "second"]}}
        population = SimpleNamespace(labels=tuple(self.labels), evaluated_counts=self.counts,
                                     members=("first", "second"))
        evidence = {"schema_version": 1, "labels": self.labels.copy(), "checkpoints": {
            "best": {"epoch": 1, "images": 2, "instances": list(self.counts), "box": copy.deepcopy(self.best_box), "mask": None},
            "last": {"epoch": 2, "images": 2, "instances": list(self.counts), "box": copy.deepcopy(self.last_box), "mask": None}}}
        return plan, population, evidence

    def test_staged_class_evidence_binds_epochs_class_map_counts_and_aggregate(self):
        from models.ultralytics.train.training_class_metrics import project_validation
        plan, population, evidence = self.fixture()
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary).resolve()
            (path / "weights").mkdir()
            for role in ("best", "last"):
                (path / "weights" / (role + ".pt")).write_bytes(role.encode())
            (path / "args.yaml").write_bytes(b"fixture: true\n")
            (path / "results.csv").write_bytes(
                b"epoch,metrics/precision(B),metrics/recall(B),metrics/mAP50(B),metrics/mAP50-95(B)\n"
                b"1,.6,.4,.5,.3\n2,.4,.25,.3,.2\n")
            metadata = {"checkpoint_epochs": {"best":1,"last":2}, "duration_ms": 100,
                        "optimizer_steps": 2, "settings": {"imgsz":"96","optimizer":"SGD","nbs":"2",
                        "warmup_epochs":"0","close_mosaic":"0"}}
            def read(value, limit=16384):
                wire = metadata.copy()
                if value is not None:
                    wire["class_validation"] = value
                (path / "training-result.json").write_bytes(d._canonical(wire))
                with training_runtime._pin(path) as folder, open_staged_output(
                    folder, epochs=2, role_limits={"best":32,"last":32,"metrics":1024,"summary":limit},
                    trusted_local=True, task="detect", class_plan=plan,
                    class_population=lambda:population) as output:
                    return json.loads(output.summary), [json.loads(row) for row in output.metrics.splitlines()]
            summary, rows = read(evidence)
            self.assertEqual(summary["class_validation"], evidence)
            projection = project_validation(summary["class_validation"], plan=plan, observations=rows,
                checkpoint_epochs=summary["checkpoint_epochs"], segmentation=False)
            self.assertEqual(projection["checkpoints"]["best"]["classes"][0],
                             {"class_id":0,"label":"crack","instances":2,
                              "box":{"precision":.8,"recall":.6,"map50":.7,"map50_95":.4},"mask":None})
            self.assertIsNone(projection["checkpoints"]["last"]["classes"][2]["box"])
            self.assertNotIn("class_validation", read(None)[0])
            for mutate in (
                lambda v:v["labels"].reverse(),
                lambda v:v["checkpoints"]["best"].update(epoch=2),
                lambda v:v["checkpoints"]["last"].update(images=3),
                lambda v:v["checkpoints"]["last"]["instances"].__setitem__(0,3),
                lambda v:v["checkpoints"]["last"]["box"].__setitem__(2,[0,0,0,0]),
                lambda v:v["checkpoints"]["best"]["box"][0].__setitem__(0,1000001),
                lambda v:v["checkpoints"]["best"]["box"][0].__setitem__(0,700000),
                lambda v:v["checkpoints"]["best"].update(mask=v["checkpoints"]["best"]["box"]),
                lambda v:v["checkpoints"].update(best=None),
            ):
                changed = copy.deepcopy(evidence)
                mutate(changed)
                with self.subTest(changed=changed), self.assertRaises(d.TrainingRunError):
                    read(changed)

    def test_segmentation_evidence_keeps_box_and_mask_scores_distinct(self):
        from models.ultralytics.train.training_class_metrics import project_validation
        plan, population, evidence = self.fixture()
        rows = []
        for role, epoch in (("best", 1), ("last", 2)):
            record = evidence["checkpoints"][role]
            record["mask"] = [[500000, 300000, 400000, 200000],
                              [300000, 100000, 200000, 100000], None]
            metrics = {"epoch": epoch}
            for group, suffix in (("box", "B"), ("mask", "M")):
                for index, name in enumerate(("precision", "recall", "mAP50", "mAP50-95")):
                    metrics[f"metrics/{name}({suffix})"] = sum(
                        vector[index] for vector in record[group] if vector is not None) / 2000000
            rows.append(metrics)
        kwargs = dict(plan=plan, observations=rows, checkpoint_epochs={"best": 1, "last": 2},
                      segmentation=True, population=population)
        best = project_validation(evidence, **kwargs)["checkpoints"]["best"]["classes"]
        self.assertEqual(best[0]["box"]["map50_95"], .4)
        self.assertEqual(best[0]["mask"]["map50_95"], .2)
        self.assertIsNone(best[2]["box"])
        self.assertIsNone(best[2]["mask"])
        evidence["checkpoints"]["best"]["mask"][0][3] = 300000
        with self.assertRaises(d.TrainingRunError):
            project_validation(evidence, **kwargs)

    def test_capacity_fallback_does_not_claim_metrics_or_expand_policy(self):
        from models.ultralytics.train.training_class_metrics import fit_validation, project_validation
        plan, _, evidence = self.fixture()
        base = {"checkpoint_epochs":{"best":1,"last":2}, "other":"x"*100}
        fallback = {"schema_version":1,"status":"capacity_exceeded"}
        self.assertEqual(fit_validation(base,evidence,300)["class_validation"], fallback)
        self.assertEqual(fit_validation(base,evidence,16384)["class_validation"], evidence)
        self.assertEqual(project_validation(fallback,plan=plan,observations=[],
            checkpoint_epochs=base["checkpoint_epochs"],segmentation=False),fallback)
