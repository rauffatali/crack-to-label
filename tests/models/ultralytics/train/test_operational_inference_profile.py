"""Operational inference must use the declared input geometry and NMS policy."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
from PIL import Image


class OperationalInferenceProfileTests(unittest.TestCase):
    def test_profile_is_explicit_and_legacy_settings_are_not_reinterpreted(self):
        from core.trainer.evaluation import DEFAULT_SETTINGS, validate_settings
        from core.trainer.operational_campaign import inference_parameters
        from core.trainer.model_lake import ModelLakeError
        from core.trainer.training_run import TrainingRunError
        from gui.web.backend.schemas import TrainerEvaluationSettings

        old = dict(DEFAULT_SETTINGS)
        validate_settings(old)
        self.assertEqual(TrainerEvaluationSettings(**old).model_dump(), old)
        with self.assertRaises(ModelLakeError):
            inference_parameters(old)
        settings = {**old, "inference_profile": "square_letterbox_v1"}
        validate_settings(settings)
        self.assertEqual(TrainerEvaluationSettings(**settings).model_dump(), settings)
        self.assertEqual(inference_parameters(settings)["rect"], False)
        with self.assertRaises(TrainingRunError):
            validate_settings({**old, "inference_profile": "unknown"})

    def test_actual_validation_dataset_matches_predictor_letterbox(self):
        import cv2
        from ultralytics.models.yolo.detect.val import DetectionValidator
        from ultralytics.engine.predictor import BasePredictor
        from models.ultralytics.train.evaluation_charts import structured_validation
        from models.ultralytics.train.worker import _sealed_dataset_scan

        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "images").mkdir()
            (root / "labels").mkdir()
            for index, (width, height) in enumerate(((160, 160), (157, 101), (83, 55))):
                array = np.arange(width * height * 3, dtype=np.uint32).reshape(height, width, 3)
                array = (array % 251).astype(np.uint8)
                Image.fromarray(array).save(root / "images" / f"image{index}.png")
                (root / "labels" / f"image{index}.txt").write_text("0 .5 .5 .2 .2\n")
            model = SimpleNamespace(task="detect", _smart_load=lambda _: DetectionValidator)
            with _sealed_dataset_scan(lambda: None), structured_validation(model, inference_profile="square_letterbox_v1") as cls:
                validator = cls(args={"task":"detect", "imgsz":160, "batch":2, "workers":0,
                    "rect":False,"plots":False,"device":"cpu","project":str(root/"outputs"),"name":"test"})
                validator.data = {"names":{0:"crack"},"nc":1,"channels":3}
                validator.stride = 32
                dataset = validator.build_dataset(str(root/"images"), batch=2)
                predictor = object.__new__(BasePredictor)
                predictor.imgsz = (160,160)
                predictor.args = SimpleNamespace(rect=False)
                predictor.model = SimpleNamespace(stride=32,pt=True)
                for index, path in enumerate(dataset.im_files):
                    image = cv2.imread(path)
                    self.assertIsNotNone(image)
                    expected = predictor.pre_transform([image])[0][:,:,::-1]
                    actual = dataset[index]["img"].numpy().transpose(1,2,0)
                    self.assertEqual(actual.shape,(160,160,3))
                    np.testing.assert_array_equal(actual,expected)

    def test_operational_nms_matches_single_label_prediction(self):
        import torch
        from ultralytics.models.yolo.detect.val import DetectionValidator
        from ultralytics.models.yolo.segment.val import SegmentationValidator
        from ultralytics.utils import nms,ops
        from models.ultralytics.train.evaluation_charts import structured_validation

        for task, base in (("detect",DetectionValidator),("segment",SegmentationValidator)):
            with self.subTest(task=task), TemporaryDirectory() as directory:
                model = SimpleNamespace(task=task, _smart_load=lambda _: base)
                with structured_validation(model, inference_profile="square_letterbox_v1") as cls:
                    v=cls(args={"task":task,"imgsz":160,"rect":False,"plots":False,
                        "conf":.001,"iou":.45,"max_det":32,"device":"cpu",
                        "project":directory,"name":"test"})
                    v.nc=2
                    v.end2end=False
                    v.process=ops.process_mask
                    pred=torch.tensor([[[80.],[80.],[40.],[40.],[.9],[.8]]])
                    if task=="segment":
                        pred=torch.cat((pred,torch.ones((1,32,1))),dim=1)
                    expected=nms.non_max_suppression(pred.clone(),.001,.45,max_det=32,nc=0 if task=="detect" else 2)[0]
                    if task=="segment":
                        actual=v.postprocess((pred.clone(),torch.ones((1,32,40,40))))[0]
                    else:
                        actual=v.postprocess(pred.clone())[0]
                    self.assertEqual(len(actual["conf"]),1)
                    torch.testing.assert_close(actual["bboxes"],expected[:,:4])
                    torch.testing.assert_close(actual["conf"],expected[:,4])
                    torch.testing.assert_close(actual["cls"],expected[:,5])
