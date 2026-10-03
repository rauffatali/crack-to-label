"""Backend process identity checks for desktop startup/resume."""

from __future__ import annotations

import importlib
import unittest
import uuid

import gui.web.backend.main as backend_main


class BackendStartupResumeTests(unittest.TestCase):
    def test_health_identity_is_stable_for_one_backend_process(self):
        first = backend_main.health()
        second = backend_main.health()

        self.assertEqual(first["backend_instance_id"], second["backend_instance_id"])
        self.assertEqual(first["status"], "ok")
        self.assertEqual(len(uuid.UUID(hex=first["backend_instance_id"]).hex), 32)

    def test_backend_module_restart_changes_process_identity(self):
        before = backend_main.health()["backend_instance_id"]
        restarted = importlib.reload(backend_main)
        after = restarted.health()["backend_instance_id"]

        self.assertNotEqual(before, after)


if __name__ == "__main__":
    unittest.main()
