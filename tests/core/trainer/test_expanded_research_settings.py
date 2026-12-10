"""Versioned settings and resolution-bound admission."""
import copy
import unittest

from core.trainer import training_research_settings as settings
from core.trainer import training_capacity as capacity, training_gpu as gpu, training_run as domain
from gui.web.backend.schemas import TrainerResearchSettingsV2
from tests.core.trainer.test_training_capacity import extended_workload
from core.trainer.training_submission_intent import validate_intent


def expanded_settings(size=640):
    return {"schema_version": 2, "image_size": size, "optimizer": "AdamW",
            "learning_rate_ppm": 1000, "horizontal_flip_ppm": 500000,
            "vertical_flip_ppm": 100000, "degrees_ppm": 10000000,
            "translate_ppm": 100000, "scale_ppm": 500000, "mosaic_ppm": 500000,
            "mixup_ppm": 0, "hsv_h_ppm": 15000, "hsv_s_ppm": 700000,
            "hsv_v_ppm": 400000, "momentum_ppm": 937000, "weight_decay_ppm": 500}


class ExpandedResearchSettingsTests(unittest.TestCase):
    def test_rounding_and_exact_effective_augmentation(self):
        value = expanded_settings(720)
        self.assertEqual(TrainerResearchSettingsV2.model_validate(value).model_dump(), value)
        args = settings.framework_arguments(value)
        self.assertEqual(args["imgsz"], 736)
        self.assertEqual(args["flipud"], .1)
        self.assertEqual(args["degrees"], 10.)
        self.assertEqual(args["mosaic"], .5)
        effective = {key: str(setting) for key, setting in
                     {"nbs": 16, "warmup_epochs": 1.0, "close_mosaic": 0,
                      "warmup_bias_lr": 0.0, **args}.items()}
        settings.validate_effective(effective, value)
        with self.assertRaises(domain.TrainingRunError):
            settings.validate_effective({**effective, "imgsz": "720"}, value)
        with self.assertRaises(domain.TrainingRunError):
            settings.validate_effective({**effective, "flipud": "0.0"}, value)

    def test_invalid_or_unversioned_parameters_refused(self):
        for changed in ({"image_size": 721}, {"mosaic_ppm": 1000001}, {"schema_version": 1}, {"degrees_ppm": -1}):
            with self.subTest(changed=changed), self.assertRaises(domain.TrainingRunError):
                settings.validate({**expanded_settings(), **changed})

    def test_expanded_capacity_binds_pixels_batch_model_and_profile(self):
        args = dict(model="yolo11n.pt", settings=expanded_settings(1280), batch=1,
                    images=3, epochs=1, profile="trusted-local-v1", accelerated=False, extended=False)
        capacity.validate_expanded_configuration(**args)
        for changed in ({"batch": 4}, {"images": 96, "epochs": 20}, {"profile": "strict-linux-cpu-v1"}):
            with self.subTest(changed=changed), self.assertRaises(domain.TrainingRunError):
                capacity.validate_expanded_configuration(**{**args, **changed})
        self.assertGreater(gpu.model_memory_requirements("yolo11n.pt", 1, True, image_size=640)[0],
                           gpu.model_memory_requirements("yolo11n.pt", 1, True)[0])

    def test_durable_admission_rejects_oversized_pixels(self):
        body, _ = extended_workload("a" * 64, 8, 24)
        body["research_settings"] = expanded_settings(1280)
        with self.assertRaises(domain.TrainingRunError):
            validate_intent("training", body)
