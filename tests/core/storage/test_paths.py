"""Pure project identity and safe root selection, using only injected roots."""

from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from core.storage import StorageError, resolve_application_root
from core.storage import paths


class PathTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="ctl-storage-paths-")
        self.addCleanup(self.temp.cleanup)
        self.workspace = Path(self.temp.name).resolve()
        self.env = patch.dict(os.environ, {}, clear=False)
        self.env.start(); self.addCleanup(self.env.stop)
        os.environ.pop("CRACK_TO_LABEL_APP_ROOT", None)

    def error(self, code, action):
        with self.assertRaises(StorageError) as caught:
            action()
        self.assertEqual(caught.exception.code, code)
        self.assertEqual(str(caught.exception), str(StorageError(code)))

    def test_default_home_without_creation(self):
        with patch.object(Path, "home", return_value=self.workspace):
            self.assertEqual(resolve_application_root(), self.workspace / ".crack-to-label")
        self.assertEqual(list(self.workspace.iterdir()), [])

    def test_platform_default_home_fixtures(self):
        for platform, home, expected in (("windows", "C:/Users/Example", "C:/Users/Example/.crack-to-label"),
                                         ("linux", "/home/example", "/home/example/.crack-to-label")):
            self.assertEqual(paths.canonical_path_text(home + "/.crack-to-label", platform), expected)

    def test_macos_platform_and_marker_contract(self):
        from core.storage import ownership
        from uuid import UUID
        with patch.object(sys, "platform", "darwin"):
            self.assertEqual(paths.platform_name(), "macos")
        root = "/Users/Example/.crack-to-label"
        marker = {"schema_version": 1,
                  "application_id": UUID("11111111-1111-4111-8111-111111111111").hex,
                  "platform": "macos", "root_path": root,
                  "directory_identity": {"platform": "macos", "device": "1", "inode": "2"}}
        self.assertEqual(ownership.decode_marker(paths.canonical_json(marker), "application"), marker)
        source = "/Users/Example/Research"
        scope = paths.project_scope_id(source, "macos")
        project = {"schema_version": 1, "application_id": marker["application_id"],
                   "platform": "macos", "project_root": source, "scope_id": scope}
        self.assertEqual(ownership.decode_marker(paths.canonical_json(project), "project"), project)
        self.assertNotEqual(scope, paths.project_scope_id(source, "linux"))
        for value in ("/Users/Example/../unsafe", "//server/share", "/Users/Example/.crack_to_label_training"):
            self.error("unsafe_path", lambda: paths.canonical_path_text(value, "macos"))

    def test_macos_storage_does_not_enable_native_trainer(self):
        from gui.web.backend.services import training_submissions as service
        with patch.object(sys, "platform", "darwin"), \
                patch.object(service, "_framework_site", return_value=object()), \
                patch.object(service, "native_availability", side_effect=AssertionError("native launcher probed")), \
                patch.object(service.gpu, "discover_devices", side_effect=AssertionError("CUDA probed")), \
                patch.object(service, "_host_hardware", return_value={}):
            caps = service.capabilities()
        self.assertEqual(caps["host"], "darwin")
        self.assertFalse(caps["native_launcher_available"])
        self.assertEqual(caps["devices"], [])
        self.assertTrue(all(not ids for ids in caps["profiles"].values()))

    @unittest.skipUnless(os.name != "nt", "POSIX filesystem fixture; native macOS still requires acceptance")
    def test_macos_owned_resources_roundtrip_on_posix(self):
        from core.storage import ApplicationStorage
        from core.storage.resources import resource_directory
        root = self.workspace / "app"
        source = self.workspace / "source"
        source.mkdir()
        with patch.object(sys, "platform", "darwin"), patch.dict(os.environ, {"CRACK_TO_LABEL_APP_ROOT": str(root)}):
            weights = resource_directory("pretrained", create=True)
            self.assertEqual(weights, root / "weights" / "pretrained")
            app = ApplicationStorage.open()
            self.assertEqual(app.to_dict()["platform"], "macos")
            project = app.register_project(source)
            self.assertEqual(app.open_project(project.scope_id).to_dict(), project.to_dict())

    def test_explicit_and_environment(self):
        target = self.workspace / "app"
        self.assertEqual(resolve_application_root(root_override=target), target)
        with patch.dict(os.environ, {"CRACK_TO_LABEL_APP_ROOT": str(target)}):
            self.assertEqual(resolve_application_root(), target)
            self.assertEqual(resolve_application_root(root_override=target), target)
            self.error("conflicting_root_selectors", lambda: resolve_application_root(root_override=self.workspace / "other"))
        self.assertFalse(target.exists())

    def test_no_native_or_trainer_environment_fallback(self):
        with patch.dict(os.environ, {"LOCALAPPDATA": str(self.workspace / "local"),
                                    "XDG_DATA_HOME": str(self.workspace / "xdg"),
                                    "CRACK_TO_LABEL_TRAINING_ROOT": str(self.workspace / "old")}), \
                patch.object(Path, "home", return_value=self.workspace):
            self.assertEqual(resolve_application_root(), self.workspace / ".crack-to-label")

    def test_missing_unusable_home(self):
        with patch.object(Path, "home", side_effect=RuntimeError("private error")):
            self.error("storage_unavailable", resolve_application_root)
        with patch.object(Path, "home", return_value=None):
            self.error("storage_unavailable", resolve_application_root)
        with patch.object(Path, "home", return_value=self.workspace / "missing-home"):
            self.error("storage_unavailable", resolve_application_root)

    def test_invalid_root_forms(self):
        for value in ("relative", str(self.workspace) + "/./app", str(self.workspace) + "/../app",
                      "//server/share", "\\\\?\\C:\\app", str(self.workspace / ".crack_to_label_training"),
                      str(self.workspace / "CON"), str(self.workspace / "bad."), str(self.workspace / "bad "),
                      str(self.workspace / "bad:name"), "/" + "x" * 4096, "/bad\ud800"):
            with self.subTest(value=repr(value)):
                self.error("unsafe_path", lambda: resolve_application_root(root_override=value))

    def test_foreign_values_do_not_call_hooks(self):
        calls = []
        class Foreign:
            def __fspath__(self): calls.append("path"); return str(self.workspace)
            def __str__(self): calls.append("str"); return "bad"
            def __eq__(self, other): calls.append("eq"); return False
            def to_dict(self): calls.append("export"); return {}
        foreign = Foreign()
        for action in (lambda: resolve_application_root(root_override=foreign),
                       lambda: paths.validate_scope_id(foreign),
                       lambda: paths.project_scope_id("/work/project", foreign)):
            self.error("invalid_storage_value", action)
        self.assertEqual(calls, [])

    def test_path_subclasses_rejected(self):
        class ForeignPath(type(Path())):
            def __str__(self): raise AssertionError("foreign path")
        self.error("invalid_storage_value", lambda: resolve_application_root(root_override=ForeignPath(self.workspace)))

    def test_file_root_rejected(self):
        source = self.workspace / "file"; source.write_bytes(b"data")
        self.error("unsafe_path", lambda: resolve_application_root(root_override=source))
        self.error("unsafe_path", lambda: resolve_application_root(root_override=source / "child"))

    def test_scope_reference_fixtures(self):
        fixtures = (("linux", "/work/project", "352acda6554b0a372bb457ed4a92e40295ae091cc224c87d71253098da183d8d"),
                    ("windows", "C:/Users/Example/Project", "5291ac6312da93412116b9966353c76b4e73311b9355348054f5fa8439a169d2"))
        for platform, root, golden in fixtures:
            wire = json.dumps({"platform": platform, "project_root": root}, sort_keys=True,
                              ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()
            expected = hashlib.sha256(b"crack_to_label_project_scope_v1\0" + wire).hexdigest()
            self.assertEqual(expected, golden)
            self.assertEqual(paths.project_scope_id(root, platform), expected)
            self.assertNotEqual(expected, hashlib.sha256(b"trainer_training_run_scope_v1\0" + wire).hexdigest())

    def test_scope_case_unicode_and_separators(self):
        self.assertEqual(paths.canonical_path_text("c:\\Users\\Example\\Project\\", "windows"), "C:/Users/Example/Project")
        self.assertNotEqual(paths.project_scope_id("/work/Project", "linux"), paths.project_scope_id("/work/project", "linux"))
        self.assertNotEqual(paths.project_scope_id("/work/é", "linux"), paths.project_scope_id("/work/e\u0301", "linux"))

    def test_scope_invalid_spellings(self):
        for value in (None, True, "a" * 63, "A" * 64, "a" * 64 + "/child", "../" + "a" * 64):
            self.error("invalid_storage_value", lambda: paths.validate_scope_id(value))

    def test_zero_physical_identity_rejected(self):
        from types import SimpleNamespace
        with patch.object(paths, "inspect_path", return_value=SimpleNamespace(st_mode=0o40700, st_dev=1, st_ino=0)):
            self.error("unsafe_path", lambda: paths.directory_identity(self.workspace))

    def test_symlink_rejected_when_available(self):
        target = self.workspace / "target"; target.mkdir()
        link = self.workspace / "link"
        try:
            link.symlink_to(target, target_is_directory=True)
        except OSError:
            self.skipTest("Native symlink creation is unavailable; reparse and junction tests cover Windows separately")
        self.error("unsafe_path", lambda: resolve_application_root(root_override=link / "app"))

    def test_inspection_checks_every_ancestor_without_rebuilding_paths(self):
        target = self.workspace / "directory" / "file"
        target.parent.mkdir()
        target.write_bytes(b"fixture")
        expected = [*reversed(target.parents), target]
        visited = []
        original = Path.lstat
        def inspect(path):
            visited.append(path)
            return original(path)
        with patch.object(Path, "lstat", inspect), patch.object(
                Path, "__truediv__", side_effect=AssertionError("rebuilding path ancestry")):
            info = paths.inspect_path(target)
        self.assertEqual(visited, expected)
        self.assertEqual(info.st_size, len(b"fixture"))
        missing = target.parent / "missing" / "child"
        visited.clear()
        with patch.object(Path, "lstat", inspect):
            self.assertIsNone(paths.inspect_path(missing))
        self.assertEqual(visited, [*reversed(missing.parent.parents), missing.parent])

    def test_reparse_attribute_rejected(self):
        original = Path.lstat
        from types import SimpleNamespace
        def fake(path):
            info = original(path)
            if path == self.workspace:
                return SimpleNamespace(st_mode=info.st_mode, st_file_attributes=0x400)
            return info
        with patch.object(Path, "lstat", fake):
            self.error("unsafe_path", lambda: resolve_application_root(root_override=self.workspace / "app"))

    @unittest.skipUnless(os.name == "nt", "Windows junction fixture")
    def test_native_windows_junction(self):
        target = self.workspace / "target"; target.mkdir()
        link = self.workspace / "junction"
        result = subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(target)], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        try:
            self.error("unsafe_path", lambda: resolve_application_root(root_override=link / "app"))
        finally:
            link.rmdir()

    def test_fresh_import_has_no_side_effects(self):
        code = r'''
import importlib.abc,os,sys,socket,subprocess,uuid,sqlite3,secrets
from contextlib import ExitStack
from unittest.mock import patch
class Guard(importlib.abc.MetaPathFinder):
 def find_spec(self,name,path=None,target=None):
  if name.split('.')[0] in {'torch','numpy','PIL','fastapi','gui','huggingface_hub','ultralytics'}:
   raise AssertionError(name)
sys.meta_path.insert(0,Guard())
before=dict(os.environ)
with ExitStack() as stack:
 for name in ('builtins.open','io.open','os.open','os.stat','os.lstat','os.scandir','os.listdir',
              'pathlib.Path.home','pathlib.Path.stat','pathlib.Path.lstat','os.urandom',
              'uuid.uuid4','secrets.token_bytes','socket.socket','socket.create_connection',
              'sqlite3.connect','subprocess.Popen','os.system'):
  stack.enter_context(patch(name,side_effect=AssertionError(name)))
 import core.storage
 import core.storage.paths,core.storage.ownership,core.storage.application_storage,core.storage.project_storage
assert before==dict(os.environ)
assert not any(n.startswith('core.trainer') for n in sys.modules)
'''
        result = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
