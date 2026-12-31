import copy
from unittest import TestCase

import numpy as np

from models.ultralytics.train.rank_evidence import encode_image, validate_image
from core.trainer.training_run import TrainingRunError


class RankEvidenceTests(TestCase):
    def test_dataset_replay_uses_global_order_and_native_ties(self):
        from models.ultralytics.train.rank_evidence import replay_ap, require_capacity
        from ultralytics.utils.metrics import ap_per_class
        scores = np.array([.25, .75, .75, .5], dtype=np.float32)
        labels = np.zeros(4)
        truth = np.zeros((4, 10), dtype=bool)
        truth[0, :7] = True
        truth[2] = True
        rows = [encode_image(str(i)*64, scores[i:i+2], labels[i:i+2], truth[i:i+2], None,
                             np.array([0]), classes=1, max_det=2) for i in (0, 2)]
        expected = ap_per_class(truth, scores, labels, np.array([0, 0]), plot=False)[5]
        np.testing.assert_array_equal(replay_ap(rows, 1, "float32"), expected)
        self.assertFalse(np.array_equal(replay_ap(rows[::-1], 1, "float32"), expected))
        require_capacity(2, 32)
        with self.assertRaises(TrainingRunError):
            require_capacity(95, 300)

    def test_exact_ties_and_per_iou_masks(self):
        confidence = np.array([.25, .25, np.nextafter(.25, .5)], dtype=np.float64)
        flags = np.eye(3, 10, dtype=bool)
        row = encode_image("a"*64, confidence, np.array([0, 0, 1]), flags, ~flags,
                           np.array([0, 0, 1]), classes=2, max_det=3)
        scores = [float.fromhex(detection[1]) for detection in row["predictions"]]
        self.assertEqual(scores, list(confidence))
        self.assertNotEqual(scores[1], scores[2])
        self.assertEqual(row["predictions"][1][2:], [2, 1021])
        self.assertEqual(row["ground_truth"], [2, 1])
        for key, value in [(0, 2), (1, "nan"), (2, 1024), (3, True)]:
            altered = copy.deepcopy(row)
            altered["predictions"][0][key] = value
            with self.assertRaises(TrainingRunError):
                validate_image(altered, "a"*64, (2, 1), max_det=3, segmentation=True)
        with self.assertRaises(TrainingRunError):
            validate_image(row, "b"*64, (2, 1), max_det=3, segmentation=True)

    def test_capture_verifies_multiclass_box_and_mask_ap_separately(self):
        from models.ultralytics.train.evaluation_population import EvaluationPopulation
        from models.ultralytics.train.rank_evidence import commitment, replay_ap, verify_capture

        for segmentation in (False, True):
            with self.subTest(segmentation=segmentation):
                members = ("a"*64, "b"*64)
                labels = ("crack", "patch", "absent")
                intent = {"pixel_mode": "per_class" if segmentation else "off",
                          "settings": {"max_detections": 3}}
                population = EvaluationPopulation(members, labels, (2,1,0), (1,1,0), "c"*64)
                text = (b"0 0.1 0.1 0.3 0.1 0.3 0.3 0.1 0.3\n" if segmentation else b"0 0.2 0.2 0.2 0.2\n")
                other = (b"1 0.4 0.4 0.6 0.4 0.6 0.6 0.4 0.6\n" if segmentation else b"1 0.5 0.5 0.2 0.2\n")
                assets = {members[0]+".txt": text+text, members[1]+".txt": other}
                boxes = np.ones((2,10),dtype=bool)
                boxes[1] = False
                masks = boxes.copy() if segmentation else None
                if segmentation:
                    masks[0] = False
                rows = [
                    encode_image(members[0], np.array([.8,.7],dtype=np.float32), np.array([0,2]),
                                 boxes, masks, np.array([0]), classes=3, max_det=3),
                    encode_image(members[1], np.array([.6],dtype=np.float32), np.array([1]),
                                 np.ones((1,10),dtype=bool),
                                 np.ones((1,10),dtype=bool) if segmentation else None,
                                 np.array([1]), classes=3, max_det=3)]
                def scores(ap):
                    return {"map50": float(ap[0]), "map50_95": float(ap.mean())}
                metrics = {"ranking":{"schema_version":1,"population":population.digest,
                                      "contract":commitment(intent),"rows":rows},
                           "classes":[{"class_id": i, "instances": int(i<2), "box":None, "mask":None}
                                      for i in range(3)], "box":None,"mask":None}
                for name, group in (("box",2),("mask",3)) if segmentation else (("box",2),):
                    ap = replay_ap(rows, 3, "float32", group=group)
                    metrics[name] = {"map50":float(ap[:,0].mean()),"map50_95":float(ap.mean())}
                    for i, row in enumerate(ap):
                        metrics["classes"][i][name] = scores(row)
                verify_capture(metrics, intent, population, assets.__getitem__)
                for name in ("box","mask") if segmentation else ("box",):
                    for altered in ("aggregate", "class"):
                        wrong = copy.deepcopy(metrics)
                        target = wrong[name] if altered=="aggregate" else wrong["classes"][0][name]
                        target["map50"] = .123
                        with self.assertRaises(TrainingRunError):
                            verify_capture(wrong,intent,population,assets.__getitem__)
                wrong = copy.deepcopy(metrics)
                wrong["ranking"]["rows"][0]["ground_truth"] = [2,0,0]
                with self.assertRaises(TrainingRunError):
                    verify_capture(wrong,intent,population,assets.__getitem__)

    def test_exact_capacity_and_population(self):
        from core.trainer.training_capacity import PRODUCTION_ROLE_CEILINGS
        from core.trainer.training_run import _canonical
        from models.ultralytics.train.rank_evidence import validate_ranking

        def witness(n):
            return {"schema_version": 1, "population": "b"*64, "contract": "c"*64, "rows": [
                {"member": f"{i:064x}", "ground_truth": [0],
                 "predictions": [[0, float(.25).hex(), 0, 0] for _ in range(300)]}
                for i in range(n)]}

        def check(value, other):
            validate_ranking(value, population="b"*64, contract="c"*64, max_det=300,
                             counts={row["member"]: (0,) for row in value["rows"]},
                             segmentation=True, other_metric_bytes=other)

        small, large = witness(1), witness(95)
        pair = witness(2)
        ordered = {row["member"]: (0,) for row in pair["rows"]}
        pair["rows"].reverse()
        with self.assertRaises(TrainingRunError):
            validate_ranking(pair, population="b"*64, contract="c"*64, max_det=300,
                             counts=ordered, segmentation=True, other_metric_bytes=0)
        available = PRODUCTION_ROLE_CEILINGS["metrics"] - len(_canonical(small))
        check(small, available)
        with self.assertRaises(TrainingRunError):
            check(small, available + 1)
        with self.assertRaises(TrainingRunError):
            check(large, 0)
        with self.assertRaises(TrainingRunError):
            check(dict(small, contract="d"*64), 0)
        print("AP synthetic witness bytes", len(_canonical(small)), len(_canonical(large)))

    def test_miss_empty_and_excess_matches(self):
        empty = np.zeros(0)
        row = encode_image("a"*64, empty, empty, np.zeros((0,10),dtype=bool), None,
                           np.array([0]), classes=1, max_det=1)
        self.assertEqual(row["ground_truth"], [1])
        self.assertEqual(row["predictions"], [])
        with self.assertRaises(TrainingRunError):
            encode_image("a"*64, np.ones(2), np.zeros(2), np.ones((2,10),dtype=bool), None,
                         np.array([0]), classes=1, max_det=2)
