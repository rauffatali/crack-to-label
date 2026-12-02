"""Opt-in acceptance cases for production provider execution on new platforms."""

import os
import sys
import unittest

from tests.core.trainer import test_provider_native_integration as integration
from tests.models.ultralytics.train.test_dataset_preparation import PreparationFixture


@unittest.skipUnless(os.environ.get("CTL_QUALIFY_REAL_TRAINING") == "1",
                     "explicit platform training qualification")
class PlatformTrainingAcceptance(PreparationFixture, unittest.TestCase):
    _prepare_supervisor = integration.ProviderNativeIntegration._prepare_supervisor
    _genuine_training = integration.ProviderNativeIntegration._genuine_training
    _set_production_budget = staticmethod(integration.ProviderNativeIntegration._set_production_budget)
    production_request = integration.ProviderNativeIntegration.production_request
    start = integration.ProviderNativeIntegration.start
    workspace_path = integration.ProviderNativeIntegration.workspace_path

    def setUp(self):
        super().setUp()
        self._prepare_supervisor()

    @unittest.skipUnless(sys.platform == "linux", "requires native Linux provider")
    def test_linux_cuda_yolov8n_detection(self):
        self._cuda_yolov8n("detect")

    @unittest.skipUnless(sys.platform == "linux", "requires native Linux provider")
    def test_linux_cuda_yolov8n_segmentation(self):
        self._cuda_yolov8n("segment")

    @unittest.skipUnless(sys.platform == "linux", "requires native Linux provider")
    def test_linux_cuda_yolov8n_cancellation(self):
        self._cuda_yolov8n("detect", cancel=True)

    def _cuda_yolov8n(self, task, *, cancel=False):
        device_uuid = os.environ.get("CTL_QUALIFICATION_CUDA_UUID")
        self.assertTrue(device_uuid, "the qualification runner must select a CUDA device UUID")
        self._genuine_training("yolov8", task, cancel=cancel,
                               pretrained=bool(os.environ.get("CTL_QUALIFICATION_WEIGHTS")),
                               accelerator={"kind": "cuda", "device_uuid": device_uuid,
                                            "profile": "wsl-cuda-smoke-v1"})

    @unittest.skipUnless(sys.platform == "win32", "requires native Windows provider")
    def test_windows_cpu_yolov8n_detection(self):
        self._genuine_training("yolov8", "detect", trusted_local=True, pretrained=True)

    @unittest.skipUnless(sys.platform == "win32", "requires native Windows provider")
    def test_windows_cpu_yolov8n_segmentation(self):
        self._genuine_training("yolov8", "segment", trusted_local=True, pretrained=True)

    @unittest.skipUnless(sys.platform == "win32", "requires native Windows provider")
    def test_windows_cpu_cancellation(self):
        self._genuine_training("yolov8", "detect", cancel=True, trusted_local=True, pretrained=True)

    def _trusted_cuda(self, task, *, cancel=False):
        from core.trainer.training_gpu import TRUSTED_PROFILE
        device_uuid = os.environ.get("CTL_QUALIFICATION_CUDA_UUID")
        self.assertTrue(device_uuid, "the qualification runner must select a CUDA device UUID")
        self._genuine_training("yolov8", task, cancel=cancel, pretrained=True, trusted_local=True,
                               accelerator={"kind": "cuda", "device_uuid": device_uuid,
                                            "profile": TRUSTED_PROFILE})

    @unittest.skipUnless(sys.platform == "win32", "requires native Windows provider")
    def test_windows_cuda_yolov8n_detection(self):
        self._trusted_cuda("detect")

    @unittest.skipUnless(sys.platform == "win32", "requires native Windows provider")
    def test_windows_cuda_yolov8n_segmentation(self):
        self._trusted_cuda("segment")

    @unittest.skipUnless(sys.platform == "win32", "requires native Windows provider")
    def test_windows_cuda_cancellation(self):
        self._trusted_cuda("detect", cancel=True)

    @unittest.skipUnless(sys.platform == "linux", "requires native Linux provider")
    def test_linux_trusted_cuda_yolov8n_detection(self):
        self._trusted_cuda("detect")

    @unittest.skipUnless(sys.platform == "linux", "requires native Linux provider")
    def test_linux_trusted_cuda_yolov8n_segmentation(self):
        self._trusted_cuda("segment")

    @unittest.skipUnless(sys.platform == "linux", "requires native Linux provider")
    def test_linux_trusted_cuda_cancellation(self):
        self._trusted_cuda("detect", cancel=True)
