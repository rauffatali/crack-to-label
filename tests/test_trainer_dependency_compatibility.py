"""Repository/runtime compatibility guard for the supported OpenCV + NumPy pair."""

from __future__ import annotations

from pathlib import Path
import tomllib
import unittest


ROOT = Path(__file__).resolve().parents[1]


class TrainerDependencyCompatibilityTests(unittest.TestCase):
    def test_declared_dependencies_keep_numpy_below_two(self) -> None:
        project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        dependencies = list(project["project"]["dependencies"])
        numpy_specs = [value for value in dependencies if value.lower().startswith("numpy")]
        opencv_specs = [value for value in dependencies if value.lower().startswith("opencv-python")]
        self.assertEqual(numpy_specs, ["numpy>=1.24.4,<2"])
        self.assertEqual(opencv_specs, ["opencv-python==4.7.0.72"])

        requirements = (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
        self.assertIn("numpy>=1.24.4,<2", requirements)
        self.assertIn("opencv-python==4.7.0.72", requirements)

    def test_installed_numpy_and_opencv_import_together(self) -> None:
        import numpy as np
        import cv2

        major = int(np.__version__.split(".", 1)[0])
        self.assertLess(major, 2, f"Unsupported NumPy ABI for OpenCV 4.7: {np.__version__}")
        self.assertTrue(str(cv2.__version__).startswith("4.7."), cv2.__version__)


if __name__ == "__main__":
    unittest.main()
