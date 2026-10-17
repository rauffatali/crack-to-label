"""Run ownership fixtures never use real home storage or live user projects."""

from contextlib import ExitStack
from contextlib import contextmanager
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from core.storage import ApplicationStorage, StorageError
from core.trainer import training_run as d
from core.trainer import training_run_paths as p
from core.trainer.training_run_store import TrainingRunStore


class StoreFixture:
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="ctl-run-")
        self.addCleanup(self.temp.cleanup)
        self.workspace = Path(self.temp.name).resolve()
        self.source = self.workspace / "source"
        self.source.mkdir()
        self.app_root = self.workspace / "application"
        env = patch.dict(os.environ, {"CRACK_TO_LABEL_APP_ROOT": str(self.app_root)})
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop("CRACK_TO_LABEL_TRAINING_ROOT", None)
        home = patch.object(Path, "home", side_effect=AssertionError("real home forbidden"))
        home.start()
        self.addCleanup(home.stop)
        self.app = ApplicationStorage.initialize(root_override=self.app_root)
        self.project = self.app.register_project(self.source)
        self.root = self.project.trainer_root / "runs" / "v1"

    def error(self, code, action):
        with self.assertRaises((d.TrainingRunError, StorageError)) as caught:
            action()
        self.assertEqual(caught.exception.code, code)

    def inventory(self):
        return {str(path.relative_to(self.workspace)): path.read_bytes()
                for path in self.workspace.rglob("*") if path.is_file()}


class PathTests(StoreFixture, unittest.TestCase):
    def test_executor_namespace_is_noncreating_and_not_recursively_read(self):
        TrainingRunStore.initialize(project=self.project)
        (self.root / 'data').mkdir()
        (self.root / '.executor.lock').write_bytes(b'\0')
        (self.root / 'data' / 'foreign-sentinel').write_bytes(b'preserve')
        before = self.inventory()
        original = Path.iterdir
        def bounded(path):
            if path == self.root / 'data':
                raise AssertionError('historical read traversed runtime')
            return original(path)
        with patch.object(Path, 'iterdir', bounded):
            self.assertEqual(TrainingRunStore.open(project=self.project).list_runs(), ())
        self.assertEqual(self.inventory(), before)

    def test_absent_reads_do_not_create_and_owner_types_are_exact(self):
        before = self.inventory()
        self.error("run_store_not_found", lambda: TrainingRunStore.open(project=self.project))
        self.assertEqual(self.inventory(), before)
        class Foreign:
            def __fspath__(self):
                raise AssertionError("foreign path hook")
        self.error("invalid_training_run", lambda: TrainingRunStore.initialize(project=Foreign()))

    def test_exact_marker_layout_and_nonwriting_reads(self):
        TrainingRunStore.initialize(project=self.project)
        marker = json.loads((self.root / "store.json").read_bytes())
        self.assertEqual(set(marker), set(p._MARKER_FIELDS))
        self.assertEqual(marker["scope_id"], self.project.scope_id)
        self.assertEqual(marker["application_id"], self.app.application_id)
        self.assertEqual(marker["directory_identity"], p.paths.directory_identity(self.root))
        golden = d._canonical({"schema_version": 1, "database_schema_version": 1,
            "store_id": marker["store_id"], "application_id": self.app.application_id,
            "scope_id": self.project.scope_id, "platform": p.paths.platform_name(),
            "root_path": p.paths.canonical_path_text(str(self.root), p.paths.platform_name()),
            "directory_identity": p.paths.directory_identity(self.root)})
        self.assertEqual((self.root / "store.json").read_bytes(), golden)
        self.assertEqual({x.name for x in self.root.iterdir()}, {"store.json", ".storage.lock", "runs.sqlite3"})
        before = self.inventory()
        original = os.open
        def no_create(path, flags, *args, **kwargs):
            self.assertFalse(flags & (os.O_CREAT | os.O_TRUNC | os.O_APPEND))
            return original(path, flags, *args, **kwargs)
        with ExitStack() as stack:
            stack.enter_context(patch.object(os, "open", no_create))
            for name in ("os.write", "os.mkdir", "os.replace", "os.unlink", "os.fsync"):
                stack.enter_context(patch(name, side_effect=AssertionError(name)))
            store = TrainingRunStore.open(project=self.project)
            self.assertEqual(store.list_runs(), ())
        self.assertEqual(self.inventory(), before)

    def test_partial_initialization_never_adopted(self):
        self.root.mkdir(parents=True)
        (self.root / ".storage.lock").write_bytes(b"\0")
        before = self.inventory()
        self.error("run_store_unavailable", lambda: TrainingRunStore.open(project=self.project))
        self.error("run_store_unavailable", lambda: TrainingRunStore.initialize(project=self.project))
        self.assertEqual(self.inventory(), before)

    def test_abandoned_zero_byte_lock_is_not_repaired(self):
        self.root.mkdir(parents=True)
        (self.root / ".storage.lock").write_bytes(b"")
        before = self.inventory()
        self.error("run_store_unavailable", lambda: TrainingRunStore.initialize(project=self.project))
        self.assertEqual(self.inventory(), before)
        self.assertEqual({path.name for path in self.root.iterdir()}, {".storage.lock"})

    def test_publication_failure_preserves_partial_store(self):
        with patch.object(p.os, "replace", side_effect=OSError("private")):
            self.error("run_store_unavailable", lambda: TrainingRunStore.initialize(project=self.project))
        self.assertFalse((self.root / "store.json").exists())
        before = self.inventory()
        self.error("run_store_unavailable", lambda: TrainingRunStore.initialize(project=self.project))
        self.assertEqual(self.inventory(), before)

    def test_corrupt_marker_and_missing_lock_fail_without_repair(self):
        TrainingRunStore.initialize(project=self.project)
        marker_path = self.root / "store.json"
        original = marker_path.read_bytes()
        for malformed in (b"{", b" " + original, d._canonical({**json.loads(original), "extra": 1})):
            marker_path.write_bytes(malformed)
            self.error("store_binding_mismatch", lambda: TrainingRunStore.open(project=self.project))
        marker_path.write_bytes(original)
        (self.root / ".storage.lock").unlink()
        self.error("run_store_unavailable", lambda: TrainingRunStore.open(project=self.project))
        self.assertFalse((self.root / ".storage.lock").exists())

    def test_copied_store_and_foreign_entries_rejected(self):
        TrainingRunStore.initialize(project=self.project)
        target = self.workspace / "copy"
        shutil.copytree(self.root, target)
        original = self.root.with_name("original")
        self.root.rename(original)
        target.rename(self.root)
        self.error("store_binding_mismatch", lambda: TrainingRunStore.open(project=self.project))
        shutil.rmtree(self.root)
        original.rename(self.root)
        (self.root / "foreign").write_bytes(b"keep")
        self.error("store_binding_mismatch", lambda: TrainingRunStore.open(project=self.project))
        self.assertEqual((self.root / "foreign").read_bytes(), b"keep")

    def test_legacy_selector_conflict_precedes_run_creation(self):
        with patch.dict(os.environ, {"CRACK_TO_LABEL_TRAINING_ROOT": str(self.workspace / "legacy")}):
            self.error("legacy_training_root_conflict", lambda: TrainingRunStore.initialize(project=self.project))
        self.assertFalse(self.root.exists())

    def test_database_hardlink_and_symlink_rejected(self):
        TrainingRunStore.initialize(project=self.project)
        try:
            os.link(self.root / "runs.sqlite3", self.workspace / "alias")
        except PermissionError:
            self.skipTest("Sandbox denies native hardlink creation; requires unrestricted Windows CI.")
        self.error("unsafe_path", lambda: TrainingRunStore.open(project=self.project))
        (self.workspace / "alias").unlink()
        link = self.root / "runs.sqlite3-wal"
        try:
            link.symlink_to(self.workspace / "missing")
        except OSError:
            self.skipTest("Native symlink creation privilege is unavailable; hardlink rejection passed.")
        self.error("unsafe_path", lambda: TrainingRunStore.open(project=self.project))

    @unittest.skipUnless(sys.platform == "win32", "Native Windows junction")
    def test_native_windows_junction_store_rejected(self):
        self.root.parent.mkdir(parents=True)
        target = self.workspace / "junction-target"
        target.mkdir()
        result = subprocess.run(["cmd", "/c", "mklink", "/J", str(self.root), str(target)], capture_output=True, text=True)
        if result.returncode and "denied" in result.stderr.lower():
            self.skipTest("Sandbox denies native junction creation; requires unrestricted Windows CI.")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.addCleanup(os.rmdir, self.root)
        self.error("unsafe_path", lambda: TrainingRunStore.initialize(project=self.project))

    def test_two_process_initializers_wait_for_last_marker_publication(self):
        ready, release = self.workspace / "init-ready", self.workspace / "init-release"
        script = r'''
import sys,time
from pathlib import Path
from core.storage import ApplicationStorage
from core.trainer import training_run_paths as p
from core.trainer.training_run_store import TrainingRunStore
app,scope,ready,release=sys.argv[1:]
project=ApplicationStorage.open(root_override=Path(app)).open_project(scope)
publish=p._publish
def delayed(root,marker):
 Path(ready).write_bytes(b'ready')
 deadline=time.monotonic()+15
 while not Path(release).exists():
  if time.monotonic()>deadline:raise RuntimeError('Initializer release timed out')
  time.sleep(.005)
 publish(root,marker)
p._publish=delayed
store=TrainingRunStore.initialize(project=project)
print(store._marker.decode())
'''
        child = subprocess.Popen([sys.executable, "-B", "-c", script, str(self.app_root),
                                  self.project.scope_id, str(ready), str(release)],
                                 stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        boundary, attempted, finished = threading.Event(), threading.Event(), threading.Event()
        result = {}
        lock = p._lock

        @contextmanager
        def observed_lock(root, **kwargs):
            attempted.set()
            boundary.set()
            with lock(root, **kwargs):
                yield

        def second():
            try:
                result["marker"] = TrainingRunStore.initialize(project=self.project)._marker
            except Exception as exc:
                result["error"] = getattr(exc, "code", type(exc).__name__)
            finally:
                finished.set()
                boundary.set()

        thread = threading.Thread(target=second)
        try:
            deadline = time.monotonic() + 10
            while not ready.exists():
                self.assertLess(time.monotonic(), deadline, "First initializer did not reach publication barrier")
                time.sleep(.005)
            with patch.object(p, "_lock", observed_lock):
                thread.start()
                self.assertTrue(boundary.wait(5))
                reached_lock, finished_before_release = attempted.is_set(), finished.is_set()
                release.write_bytes(b"go")
                thread.join(10)
            out, err = child.communicate(timeout=10)
            self.assertEqual(child.returncode, 0, err)
            self.assertFalse(thread.is_alive())
            self.assertTrue(reached_lock, result)
            self.assertFalse(finished_before_release, result)
            self.assertEqual(result, {"marker": out.strip().encode()})
            self.assertEqual(TrainingRunStore.open(project=self.project)._marker, result["marker"])
        finally:
            release.write_bytes(b"go")
            if thread.ident is not None:
                thread.join(10)
            if child.poll() is None:
                child.kill()
            child.communicate()
