"""Real process quota and lease regressions on disposable local storage."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from gui.web.backend.services import custom_model_uploads as uploads
from gui.web.backend.services import training_checkpoint_acquisition as catalog
from models.ultralytics.train.checkpoint_catalog import CheckpointAsset


_UPLOAD_CHILD = r"""
import asyncio, json, sys, time
from pathlib import Path
from gui.web.backend.services import custom_model_uploads as uploads

root, gate = Path(sys.argv[1]), Path(sys.argv[2])
index = sys.argv[3]
class Upload:
    filename = "fixture.pt"
    headers = {}
    sent = False
    async def read(self, size):
        if not self.sent:
            self.sent = True
            return b"x" * 65536
        (gate / ("ready-" + index)).touch()
        until = time.monotonic() + 20
        while not (gate / "release").exists():
            if time.monotonic() >= until:
                raise TimeoutError("fixture barrier timed out")
            await asyncio.sleep(.01)
        return b""
try:
    result = asyncio.run(uploads.store_custom_weights(
        Upload(), root, policy=uploads.UploadPolicy(max_file_bytes=65536, max_managed_bytes=98304, chunk_bytes=65536)))
    print(json.dumps({"result": "accepted", "size": result.size}), flush=True)
except uploads.UploadPolicyError as error:
    print(json.dumps({"result": "rejected", "status": error.status_code}), flush=True)
finally:
    (gate / ("ready-" + index)).touch()
"""


class SharedCheckpointQuotaTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="ctl-shared-quota-")
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name).resolve()
        self.root = self.base / "managed"
        self.root.mkdir()
        self.gate = self.base / "gate"
        self.gate.mkdir()
        self.children = []
        self.addCleanup(self.stop_children)

    def start_upload(self, index):
        child = subprocess.Popen([sys.executable, "-B", "-c", _UPLOAD_CHILD,
                                  str(self.root), str(self.gate), str(index)],
                                 stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        self.children.append(child)
        return child

    def stop_children(self):
        for child in self.children:
            if child.poll() is None:
                child.kill()
                child.communicate()

    def wait_ready(self, *indices):
        end = time.monotonic() + 20
        while not all((self.gate / ("ready-" + str(i))).exists() for i in indices):
            if time.monotonic() >= end:
                self.fail("Upload fixture did not reach its barrier")
            time.sleep(.01)

    def release(self):
        (self.gate / "release").touch()

    def result(self, child):
        out, err = child.communicate(timeout=20)
        self.assertEqual(child.returncode, 0, err)
        return json.loads(out)

    def test_two_processes_bound_inflight_and_final_bytes(self):
        first, second = self.start_upload(1), self.start_upload(2)
        self.wait_ready(1, 2)
        staged = sum(p.stat().st_size for p in self.root.glob(".ctl-upload-*.tmp"))
        self.release()
        results = [self.result(first), self.result(second)]
        self.assertLessEqual(staged, 98304, "Cross-process in-flight bytes exceeded the shared quota")
        self.assertEqual(sorted(r["result"] for r in results), ["accepted", "rejected"])
        self.assertEqual(next(r["status"] for r in results if r["result"] == "rejected"), 413)
        self.assertEqual(sum(p.stat().st_size for p in self.root.glob("*.pt")), 65536)

    def test_catalog_respects_another_process_inflight_upload(self):
        child = self.start_upload(1)
        self.wait_ready(1)
        self.assertEqual(len(list(self.root.glob(".ctl-upload-*.tmp"))), 1)
        data = b"c" * 65536
        weights = self.base / "pretrained"
        weights.mkdir()
        model = "yolo-fixture.pt"
        (weights / model).write_bytes(data)
        pin = CheckpointAsset(1, len(data), hashlib.sha256(data).hexdigest())
        try:
            with patch.object(catalog, "CHECKPOINTS", {model: pin}), patch.object(
                    uploads, "upload_policy_from_environment",
                    return_value=uploads.UploadPolicy(max_file_bytes=65536, max_managed_bytes=98304)):
                with self.assertRaises(catalog.AcquisitionError) as error:
                    catalog.acquire(model, weights_root=weights, managed_root=self.root)
                self.assertEqual(error.exception.code, "checkpoint_storage_quota")
        finally:
            self.release()
        self.assertEqual(self.result(child)["result"], "accepted")
        self.assertEqual(sum(p.stat().st_size for p in self.root.glob("*.pt")), 65536)

    def test_stale_cleanup_respects_live_process_then_reclaims_crash(self):
        child = self.start_upload(1)
        self.wait_ready(1)
        temp, = self.root.glob(".ctl-upload-*.tmp")
        now = time.time() + 60
        self.assertEqual(uploads.cleanup_stale_upload_temps(self.root, stale_after_seconds=0, now=now), 0)
        self.assertTrue(temp.exists())
        child.kill()
        child.communicate(timeout=10)
        self.assertEqual(uploads.cleanup_stale_upload_temps(self.root, stale_after_seconds=0, now=now), 1)
        self.assertFalse(temp.exists())
