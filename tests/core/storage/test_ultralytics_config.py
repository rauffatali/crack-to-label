"""Real framework imports must use the owned config directory, not CWD."""

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from core.storage import ApplicationStorage, StorageError


class UltralyticsConfigTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="ctl-ultralytics-config-")
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name).resolve()
        self.root = self.base / "app"
        self.enterContext(patch.dict(os.environ, {"CRACK_TO_LABEL_APP_ROOT": str(self.root)}))

    def test_config_preparation_uses_owned_root_and_absolute_selector(self):
        from core.models.yolo import configure_ultralytics
        with patch.dict(os.environ, {"YOLO_CONFIG_DIR": "."}):
            config = configure_ultralytics()
            self.assertEqual(config, self.root / "config" / "Ultralytics")
            self.assertEqual(Path(os.environ["YOLO_CONFIG_DIR"]), config.parent)
            self.assertTrue(config.is_dir())
        self.assertEqual(ApplicationStorage.open().root, self.root)

    def test_existing_settings_preserve_preferences_and_are_idempotent(self):
        from core.models.ultralytics_config import configure_ultralytics
        self.enterContext(patch("importlib.metadata.version", return_value="8.4.2"))
        settings = configure_ultralytics() / "settings.json"
        existing = json.loads(settings.read_text(encoding="utf-8"))
        existing.update(api_key="fixture-not-a-credential", sync=False,
                        weights_dir=str(self.base / "old-weights"),
                        datasets_dir=str(self.base / "old-datasets"),
                        runs_dir=str(self.base / "old-runs"))
        settings.write_text(json.dumps(existing), encoding="utf-8")
        self.assertEqual(configure_ultralytics(), settings.parent)
        actual = json.loads(settings.read_text(encoding="utf-8"))
        path_keys = {"weights_dir", "datasets_dir", "runs_dir"}
        self.assertEqual({k:v for k,v in actual.items() if k not in path_keys},
                         {k:v for k,v in existing.items() if k not in path_keys})
        self.assertEqual(Path(actual["weights_dir"]), self.root / "weights" / "pretrained")
        self.assertEqual(Path(actual["datasets_dir"]), settings.parent / "datasets")
        self.assertEqual(Path(actual["runs_dir"]), settings.parent / "runs")
        before = settings.read_bytes(), settings.stat().st_mtime_ns
        configure_ultralytics()
        self.assertEqual((settings.read_bytes(), settings.stat().st_mtime_ns), before)

    def test_unknown_settings_schema_is_not_reset_or_overwritten(self):
        from core.models.ultralytics_config import configure_ultralytics
        self.enterContext(patch("importlib.metadata.version", return_value="8.4.2"))
        settings = configure_ultralytics() / "settings.json"
        raw = b'{"settings_version":"future","unknown":true}'
        settings.write_bytes(raw)
        with self.assertRaises(StorageError) as error:
            configure_ultralytics()
        self.assertEqual(error.exception.code, "unsupported_storage_schema")
        self.assertEqual(settings.read_bytes(), raw)

    def test_unqualified_framework_version_preserves_existing_settings(self):
        from core.models.ultralytics_config import configure_ultralytics
        with patch("importlib.metadata.version", return_value="8.4.2"):
            settings = configure_ultralytics() / "settings.json"
        raw = settings.read_bytes()
        with patch("importlib.metadata.version", return_value="99.0.0"):
            with self.assertRaises(StorageError) as error:
                configure_ultralytics()
        self.assertEqual(error.exception.code, "unsupported_storage_schema")
        self.assertEqual(settings.read_bytes(), raw)

    @unittest.skipUnless(importlib.util.find_spec("ultralytics"), "Ultralytics is unavailable")
    def test_real_annotator_import_does_not_create_framework_directory_in_cwd(self):
        repo = Path(__file__).resolve().parents[3]
        cwd = self.base / "cwd"
        cwd.mkdir()
        code = """
import os
from pathlib import Path
from models.yolo import YOLOModelRunner
from ultralytics.utils import USER_CONFIG_DIR, SETTINGS_FILE, SETTINGS, WEIGHTS_DIR, DATASETS_DIR, RUNS_DIR
root = Path(os.environ["CRACK_TO_LABEL_APP_ROOT"])
assert USER_CONFIG_DIR == root / "config" / "Ultralytics", USER_CONFIG_DIR
assert SETTINGS_FILE.is_file()
assert Path(SETTINGS["weights_dir"]) == root / "weights" / "pretrained"
assert WEIGHTS_DIR == root / "weights" / "pretrained", WEIGHTS_DIR
assert DATASETS_DIR == USER_CONFIG_DIR / "datasets", DATASETS_DIR
assert RUNS_DIR == USER_CONFIG_DIR / "runs", RUNS_DIR
assert not (Path.cwd() / "Ultralytics").exists()
assert not (Path.cwd() / "weights").exists()
"""
        result = subprocess.run([sys.executable, "-B", "-c", code], cwd=cwd,
                                env={**os.environ, "PYTHONPATH": str(repo), "YOLO_CONFIG_DIR": ".",
                                     "YOLO_OFFLINE": "true", "YOLO_AUTOINSTALL": "false"},
                                capture_output=True, text=True, timeout=90)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertTrue((self.root / "config" / "Ultralytics" / "settings.json").is_file())
