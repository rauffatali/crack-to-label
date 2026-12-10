"""The installable framework version must match the runtime storage contract."""

from pathlib import Path
import re
import tomllib
import unittest

from core.models.ultralytics_config import _FRAMEWORK_VERSION


ROOT = Path(__file__).resolve().parents[2]


def _framework_requirements(entries):
    lines = (entry.split("#", 1)[0].strip() for entry in entries)
    return [line for line in lines
            if re.match(r"^ultralytics(?=$|[\s<>=!~;\[@])", line, re.IGNORECASE)]


class UltralyticsDependencyContractTests(unittest.TestCase):
    def test_application_install_manifests_pin_runtime_version(self):
        project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        requirements = (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
        expected = ["ultralytics==" + _FRAMEWORK_VERSION]
        for name, entries in (("pyproject.toml", project["project"]["dependencies"]),
                              ("requirements.txt", requirements)):
            with self.subTest(manifest=name):
                self.assertEqual(_framework_requirements(entries), expected)

    def test_lock_resolution_and_metadata_match_runtime_version(self):
        lock = tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf-8"))
        packages = lock["package"]
        self.assertEqual([p["version"] for p in packages if p["name"] == "ultralytics"],
                         [_FRAMEWORK_VERSION])
        app, = [p for p in packages if p["name"] == "crack-to-label"]
        self.assertEqual([p for p in app["metadata"]["requires-dist"]
                          if p["name"] == "ultralytics"],
                         [{"name": "ultralytics", "specifier": "==" + _FRAMEWORK_VERSION}])
