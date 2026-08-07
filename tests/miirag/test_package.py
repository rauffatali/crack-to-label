"""Smoke tests for the isolated MIIRAG package."""

from __future__ import annotations

import importlib
import unittest


class MiiragPackageSmokeTests(unittest.TestCase):
    """Verify that the MIIRAG package can be imported without ML dependencies."""

    def test_package_imports_without_side_effects(self) -> None:
        module = importlib.import_module("core.miirag")
        self.assertEqual(module.__name__, "core.miirag")


if __name__ == "__main__":  # pragma: no cover - convenience for local execution
    unittest.main()
