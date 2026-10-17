"""Normal-user native observations of bounded, test-owned harmless children."""

import os
import subprocess
import sys
import unittest
from unittest.mock import patch

from core.trainer import training_process as p
from core.trainer import training_process_linux as linux
from core.trainer import training_process_windows as windows
from core.trainer import training_run as d


class ProcessTests(unittest.TestCase):
    def test_capability_values_are_inert_and_disabled(self):
        with patch("builtins.open", side_effect=AssertionError("IO")), \
             patch("subprocess.Popen", side_effect=AssertionError("launch")):
            value = p.ExecutorAvailability()
        self.assertFalse(value.execution_enabled)
        self.assertFalse(value.can_start_training)
        self.assertFalse(p.availability().launch_containment_verified)
        with patch.object(p.sys, "platform", "darwin"):
            self.assertFalse(p.availability().native_identity_available)
        for name in ("start", "cancel", "reconcile", "terminate", "kill"):
            self.assertFalse(hasattr(p, name))
            self.assertFalse(hasattr(p.VerifiedLiveIdentity, name))

    def test_linux_stat_parser_handles_right_parentheses_and_spaces(self):
        stat = b"17 (odd ) process )) S " + b"0 " * 18 + b"123 0 0"
        self.assertEqual(linux._parse_stat(stat, 17), "123")
        for encoded in (b"17 (x) S 1", stat.replace(b"123", b"0123"), b"x" * 8193):
            with self.assertRaises(d.TrainingRunError):
                linux._parse_stat(encoded, 17)
        with self.assertRaises(d.TrainingRunError):
            linux._parse_stat(stat, 18)

    def _child(self):
        script = "import os,sys,threading;threading.Timer(10,lambda:os._exit(0)).start();print('ready',flush=True);sys.stdin.buffer.read(1);os._exit(0)"
        child = subprocess.Popen([sys.executable, "-B", "-c", script], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        def cleanup():
            child.communicate(input=b"x", timeout=12)
        self.addCleanup(cleanup)
        self.assertEqual(child.stdout.readline(), b"ready\r\n" if sys.platform == "win32" else b"ready\n")
        return child

    @unittest.skipUnless(sys.platform == "win32", "Native Windows handle")
    def test_windows_retained_identity_mismatch_and_close(self):
        child = self._child()
        _, _, k = windows._api()
        handle = k.OpenProcess(0x1000 | 0x100000, False, child.pid)
        self.assertTrue(handle)
        try:
            identity = windows._identity(handle)
        finally:
            windows._close(handle)
        with p.verify_live_identity(p.ClaimedIdentity.from_dict(identity)) as verified:
            self.assertTrue(verified.still_alive())
        self.assertIsNone(verified._handle)
        bad = {**identity, "creation_filetime": str(int(identity["creation_filetime"]) + 1)}
        with self.assertRaises(d.TrainingRunError):
            p.verify_live_identity(p.ClaimedIdentity.from_dict(bad))
        self.assertIsNone(child.poll())
        self.assertTrue(windows._supported())

    @unittest.skipUnless(sys.platform == "linux", "Native Linux pidfd")
    def test_linux_pidfd_identity_mismatch_and_close(self):
        self.assertTrue(linux._supported(), "Required native pidfd API unavailable")
        child = self._child()
        identity = linux._identity(child.pid)
        with p.verify_live_identity(p.ClaimedIdentity.from_dict(identity)) as verified:
            fd = verified._handle
            self.assertTrue(verified.still_alive())
        with self.assertRaises(OSError):
            os.fstat(fd)
        for bad in ({**identity, "start_ticks": str(int(identity["start_ticks"]) + 1)},
                    {**identity, "boot_id": "00000000-0000-0000-0000-000000000000"}):
            with self.assertRaises(d.TrainingRunError):
                p.verify_live_identity(p.ClaimedIdentity.from_dict(bad))
        self.assertIsNone(child.poll())

    def test_unavailable_and_foreign_identity(self):
        with patch.object(linux.sys, "platform", "darwin"):
            self.assertFalse(linux._supported())
        with self.assertRaises(d.TrainingRunError):
            p.verify_live_identity({"pid": os.getpid()})
        with patch.object(windows, "_api", side_effect=OSError("not available")):
            self.assertFalse(windows._supported())
