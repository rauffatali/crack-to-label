"""Real SQLite transactions, process races and crash recovery in disposable stores."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import shutil
import subprocess
import sys
import threading
import time
import unittest
from unittest.mock import patch
import uuid

from core.storage import ApplicationStorage
from core.trainer import training_plan
from core.trainer import training_run as d
from core.trainer import training_run_store as s
from tests.core.trainer.test_training_run import header, NONCE, CONTROLLER, IDENTITY, WORKER
from tests.core.trainer.test_training_run_paths import StoreFixture


CHILD = r'''
import json,os,sys,time,sqlite3
from pathlib import Path
from core.storage import ApplicationStorage,ownership
from core.trainer import training_run_store as s
from core.trainer.training_run import TrainingRunError
root,scope,run_id,action,ready,gate=sys.argv[1:]
project=ApplicationStorage.open(root_override=Path(root)).open_project(scope)
store=s.TrainingRunStore.initialize(project=project)
Path(ready).write_bytes(b'ready')
deadline=time.monotonic()+25
while not Path(gate).exists():
 if time.monotonic()>deadline:raise RuntimeError('fixture deadline')
 time.sleep(.005)
if action=='cancel':
 try:
  run=store.request_cancel(run_id,expected_revision=1)
  print(json.dumps({'code':'ok','revision':run.revision}))
 except TrainingRunError as exc:print(json.dumps({'code':exc.code}))
elif action=='native_lock':
 with ownership.initialization_lock(store._root):
  Path(ready).write_bytes(b'locked')
  time.sleep(7)
elif action=='sqlite_lock':
 c=sqlite3.connect(store._root/'runs.sqlite3',isolation_level=None)
 c.execute('BEGIN IMMEDIATE')
 Path(ready).write_bytes(b'locked')
 time.sleep(7)
 c.rollback();c.close()
elif action.startswith('crash_'):
 if action in ('crash_pre_event','crash_mid_transaction'):
  append=s._append_event
  def fault(*args):
   if action=='crash_mid_transaction':append(*args)
   os._exit(0)
  s._append_event=fault
  store.request_cancel(run_id,expected_revision=1)
 elif action=='crash_checkpoint':
  s._checkpoint=lambda connection:os._exit(0)
  store.request_cancel(run_id,expected_revision=1)
 elif action=='crash_close':
  s._close=lambda connection:os._exit(0)
  store.request_cancel(run_id,expected_revision=1)
 else:
  with store._session(write=True) as c:
   c.execute("UPDATE runs SET projection_sha256=? WHERE run_id=?",('0'*64,run_id))
   os._exit(0)
'''


class StoreTests(StoreFixture, unittest.TestCase):
    def setUp(self):
        super().setUp()
        self.clock_value = datetime(2026, 10, 16, tzinfo=timezone.utc)
        self.store = s.TrainingRunStore.initialize(project=self.project, clock=lambda: self.clock_value)
        self.plan = training_plan.training_plan_from_dict(header()["plan"])
        self.run = self.store._create(self.plan)

    def child(self, action, name):
        ready, gate = self.workspace / (name + ".ready"), self.workspace / (name + ".gate")
        child = subprocess.Popen([sys.executable, "-B", "-c", CHILD, str(self.app_root), self.project.scope_id,
                                  self.run.run_id, action, str(ready), str(gate)],
                                 stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        def cleanup():
            if child.poll() is None:
                child.kill()
            child.communicate()
        self.addCleanup(cleanup)
        self.wait(ready)
        return child, ready, gate

    def wait(self, path, content=None):
        deadline = time.monotonic() + 25
        while not path.exists() or (content is not None and path.read_bytes() != content):
            if time.monotonic() > deadline:
                self.fail("Disposable child did not reach fixture barrier")
            time.sleep(.005)

    def result(self, child):
        out, err = child.communicate(timeout=30)
        self.assertEqual(child.returncode, 0, err)
        return json.loads(out) if out.strip() else None

    def mutate_sql(self, sql, args=()):
        with self.store._session(write=True) as connection:
            connection.execute(sql, args)
            connection.commit()

    def test_read_transaction_verifies_before_during_and_after_lock(self):
        from core.trainer import training_run_paths as paths
        with patch.object(paths, "_verify", wraps=paths._verify) as verify:
            with s.TrainingRunStore._read_transaction(project=self.project) as (store, connection):
                self.assertEqual(s._load(connection, self.run.run_id, store._marker), self.run)
            self.assertEqual([call.kwargs.get("coordinated", False) for call in verify.call_args_list],
                             [False, True, True])
        # A fresh read never reuses a successful verification after corruption.
        self.mutate_sql("UPDATE events SET event_sha256=?", ("0" * 64,))
        with self.assertRaises(d.TrainingRunError) as error:
            with s.TrainingRunStore._read_transaction(project=self.project) as (store, connection):
                s._load(connection, self.run.run_id, store._marker)
        self.assertEqual(error.exception.code, "run_record_corrupt")

    def test_create_reopen_history_and_paging(self):
        other = self.store._create(self.plan)
        self.assertNotEqual(other.run_id, self.run.run_id)
        reader = s.TrainingRunStore.open(project=self.project)
        self.assertEqual(reader.get(self.run.run_id), self.run)
        listed = reader.list_runs(limit=1)
        self.assertEqual(len(listed), 1)
        self.assertEqual(len(reader.list_runs(after_run_id=listed[0].run_id)), 1)
        events = reader.events(self.run.run_id)
        self.assertEqual(events[0].to_dict()["kind"], "created")
        self.assertEqual(reader.events(self.run.run_id, after_sequence=1), ())
        self.assertEqual(reader.events(self.run.run_id, after_sequence=65535), ())
        self.error("run_store_read_only", lambda: reader.request_cancel(self.run.run_id, expected_revision=1))
        self.error("run_not_found", lambda: reader.get(uuid.uuid4().hex))
        for bad in (True, 0, 1001):
            self.error("invalid_training_run", lambda: reader.list_runs(limit=bad))

    def test_offline_scope_reopen_and_no_source_writes(self):
        self.assertEqual(list(self.source.iterdir()), [])
        self.source.rmdir()
        original = Path.lstat
        def trap(path):
            if path == self.source or self.source in path.parents:
                raise AssertionError("offline source access")
            return original(path)
        with patch.object(Path, "lstat", trap):
            project = ApplicationStorage.open(root_override=self.app_root).open_project(self.project.scope_id)
            self.assertEqual(s.TrainingRunStore.open(project=project).get(self.run.run_id), self.run)

    def test_stale_cas_before_idempotence_and_backward_clock(self):
        self.clock_value = datetime(2020, 1, 1, tzinfo=timezone.utc)
        end = self.store.request_cancel(self.run.run_id, expected_revision=1)
        self.assertEqual((end.state, end.revision), ("CANCELLED", 2))
        self.assertEqual(end.to_dict()["finished_at"], self.run.to_dict()["created_at"])
        self.error("run_conflict", lambda: self.store.request_cancel(self.run.run_id, expected_revision=1))
        self.assertEqual(self.store.request_cancel(self.run.run_id, expected_revision=2), end)
        self.assertEqual(len(self.store.events(self.run.run_id)), 2)

    def test_run_uuid_collision_and_invalid_injections(self):
        store = s.TrainingRunStore.initialize(project=self.project, uuid_factory=lambda: uuid.UUID(hex=self.run.run_id))
        self.error("run_conflict", lambda: store._create(self.plan))
        object.__setattr__(store, "_clock", lambda: datetime(2026, 1, 1))
        self.error("invalid_training_run", lambda: store._create(self.plan))
        self.assertEqual(len(store.list_runs()), 1)

    def test_transaction_failure_before_and_after_event_rolls_back(self):
        original = s._append_event
        def append_then_fail(*args):
            original(*args)
            raise OSError("private fault")
        for fail in (lambda *args: (_ for _ in ()).throw(OSError("private")), append_then_fail):
            with patch.object(s, "_append_event", fail):
                self.error("run_store_unavailable", lambda: self.store.request_cancel(self.run.run_id, expected_revision=1))
            self.assertEqual(self.store.get(self.run.run_id), self.run)
            self.assertEqual(len(self.store.events(self.run.run_id)), 1)

    def test_checkpoint_and_close_failure_do_not_claim_rollback(self):
        for seam in ("_checkpoint", "_close"):
            run = self.store._create(self.plan)
            original = getattr(s, seam)
            def fail(connection):
                original(connection)
                raise OSError("after commit")
            with patch.object(s, seam, fail):
                self.error("run_store_unavailable", lambda: self.store.request_cancel(run.run_id, expected_revision=1))
            reopened = s.TrainingRunStore.initialize(project=self.project)
            self.assertEqual((reopened.get(run.run_id).state, reopened.get(run.run_id).revision), ("CANCELLED", 2))

    def test_commit_fault_before_and_after_commit(self):
        for committed in (False, True):
            run = self.store._create(self.plan)
            original = s._commit
            def fail(connection):
                if committed:
                    original(connection)
                raise OSError("commit response lost")
            with patch.object(s, "_commit", fail):
                self.error("run_store_unavailable", lambda: self.store.request_cancel(run.run_id, expected_revision=1))
            current = self.store.get(run.run_id)
            self.assertEqual((current.state, current.revision), ("CANCELLED", 2) if committed else ("CREATED", 1))
            self.assertEqual(len(self.store.events(run.run_id)), current.revision)

    def test_corrupt_projection_history_and_unknown_schema(self):
        db = self.root / "runs.sqlite3"
        original = db.read_bytes()
        mutations = [
            ("UPDATE runs SET projection_sha256=?", ("0" * 64,)),
            ("UPDATE events SET previous_sha256=?", ("f" * 64,)),
            ("UPDATE events SET event=?", (b"{}",)),
            ("DELETE FROM events", ()),
            ("UPDATE runs SET header=?", (b"{}",)),
        ]
        for sql, args in mutations:
            self.mutate_sql(sql, args)
            self.error("run_record_corrupt", lambda: self.store.get(self.run.run_id))
            db.write_bytes(original)
        self.mutate_sql("PRAGMA user_version=2")
        self.error("run_record_corrupt", lambda: s.TrainingRunStore.open(project=self.project))
        db.write_bytes(original)
        self.mutate_sql("PRAGMA user_version=3")
        self.error("unsupported_run_store_schema", lambda: s.TrainingRunStore.open(project=self.project))

    def test_extra_schema_and_marker_database_binding(self):
        self.mutate_sql("CREATE TABLE foreign_table (x INTEGER)")
        self.error("run_record_corrupt", lambda: s.TrainingRunStore.open(project=self.project))

    def test_two_real_processes_cas_one_winner(self):
        first, _, gate1 = self.child("cancel", "first")
        second, _, gate2 = self.child("cancel", "second")
        gate1.write_bytes(b"go")
        gate2.write_bytes(b"go")
        results = [self.result(first), self.result(second)]
        self.assertEqual(sorted(x["code"] for x in results), ["ok", "run_conflict"])
        self.assertEqual(self.store.get(self.run.run_id).revision, 2)
        self.assertEqual(len(self.store.events(self.run.run_id)), 2)

    def test_threads_cas_one_winner(self):
        def cancel():
            try:
                return self.store.request_cancel(self.run.run_id, expected_revision=1).state
            except d.TrainingRunError as exc:
                return exc.code
        with ThreadPoolExecutor(max_workers=2) as pool:
            self.assertEqual(sorted(pool.map(lambda _: cancel(), range(2))), ["CANCELLED", "run_conflict"])

    def test_real_native_lock_timeout(self):
        child, ready, gate = self.child("native_lock", "native")
        gate.write_bytes(b"go")
        self.wait(ready, b"locked")
        before = time.monotonic()
        self.error("run_store_busy", lambda: self.store.request_cancel(self.run.run_id, expected_revision=1))
        self.assertGreaterEqual(time.monotonic() - before, 4.5)
        self.result(child)
        self.assertEqual(self.store.get(self.run.run_id), self.run)

    def test_real_sqlite_timeout(self):
        child, ready, gate = self.child("sqlite_lock", "sqlite")
        gate.write_bytes(b"go")
        self.wait(ready, b"locked")
        before = time.monotonic()
        self.error("run_store_busy", lambda: self.store.request_cancel(self.run.run_id, expected_revision=1))
        self.assertGreaterEqual(time.monotonic() - before, 4.5)
        self.result(child)
        self.assertEqual(self.store.get(self.run.run_id), self.run)

    def test_crash_before_commit_rolls_back_and_owned_recovery(self):
        child, _, gate = self.child("crash_transaction", "rollback")
        gate.write_bytes(b"go")
        self.result(child)
        recovered = s.TrainingRunStore.initialize(project=self.project)
        self.assertEqual(recovered.get(self.run.run_id), self.run)

    def test_real_crashes_before_event_and_mid_transaction_leave_no_partial_event(self):
        for action in ("crash_pre_event", "crash_mid_transaction"):
            child, _, gate = self.child(action, action)
            gate.write_bytes(b"go")
            self.result(child)
            recovered = s.TrainingRunStore.initialize(project=self.project)
            self.assertEqual(recovered.get(self.run.run_id), self.run)
            self.assertEqual(len(recovered.events(self.run.run_id)), 1)

    def test_committed_wal_read_refused_without_writes_then_explicit_recovery(self):
        child, _, gate = self.child("crash_checkpoint", "committed")
        gate.write_bytes(b"go")
        self.result(child)
        self.assertGreater((self.root / "runs.sqlite3-wal").stat().st_size, 0)
        before = self.inventory()
        with patch.object(os, "write", side_effect=AssertionError("read write")), patch.object(os, "fsync", side_effect=AssertionError("read fsync")):
            self.error("run_store_unavailable", lambda: s.TrainingRunStore.open(project=self.project))
        self.assertEqual(self.inventory(), before)
        recovered = s.TrainingRunStore.initialize(project=self.project)
        self.assertEqual((recovered.get(self.run.run_id).state, recovered.get(self.run.run_id).revision), ("CANCELLED", 2))

    def test_crash_after_checkpoint_before_close_remains_readable(self):
        child, _, gate = self.child("crash_close", "closed")
        gate.write_bytes(b"go")
        self.result(child)
        self.assertEqual(s.TrainingRunStore.open(project=self.project).get(self.run.run_id).state, "CANCELLED")

    def test_typed_facts_replay_with_nonce_and_worker_predicates(self):
        run = self.store._claim_launch(self.run.run_id, expected_revision=1, nonce=NONCE, controller_id=CONTROLLER)
        self.assertEqual(self.store.recovery_view(run.run_id)["execution_status"], "unverified")
        kwargs = {"nonce": NONCE, "controller_id": CONTROLLER}
        platform = "windows" if sys.platform == "win32" else "linux"
        runtime = {**IDENTITY, "platform": platform}
        worker = WORKER if platform == "windows" else {"platform": "linux", "pid": 17,
            "boot_id": "11111111-1111-1111-1111-111111111111", "start_ticks": "123"}
        run = self.store._register_runtime(run.run_id, expected_revision=run.revision, runtime_identity=runtime, **kwargs)
        run = self.store._worker_ready(run.run_id, expected_revision=run.revision, worker_identity=worker, **kwargs)
        kwargs["worker_identity"] = worker
        run = self.store._admit_worker(run.run_id, expected_revision=run.revision, **kwargs)
        run = self.store._progress(run.run_id, expected_revision=run.revision, progress=d.TrainingRunProgress(completed=1), **kwargs)
        run = self.store._terminal(run.run_id, expected_revision=run.revision, state="SUCCEEDED", result=dict(d._RESULT), **kwargs)
        self.assertEqual(self.store.get(run.run_id), run)
        self.error("run_conflict", lambda: self.store._observe_exit(run.run_id, expected_revision=run.revision,
            nonce=NONCE, controller_id=CONTROLLER, worker_identity={**worker, "pid": 99}, exit_code=1))
        run = self.store._observe_exit(run.run_id, expected_revision=run.revision, exit_code=1, **kwargs)
        self.assertEqual(self.store.get(run.run_id), run)
        self.clock_value = datetime(2027, 1, 1, tzinfo=timezone.utc)
        self.assertEqual(self.store._observe_exit(run.run_id, expected_revision=run.revision, exit_code=1, **kwargs), run)
        self.assertEqual(self.store.recovery_view(run.run_id)["execution_status"], "terminal")

    def test_foreign_database_and_committed_wal_rejected_without_mutation(self):
        other_source = self.workspace / "foreign-source"
        other_source.mkdir()
        other_project = self.app.register_project(other_source)
        other = s.TrainingRunStore.initialize(project=other_project)
        foreign_run = other._create(self.plan)
        script = r'''
import os,sys
from pathlib import Path
from core.storage import ApplicationStorage
from core.trainer import training_run_store as s
app,scope,run_id=sys.argv[1:]
project=ApplicationStorage.open(root_override=Path(app)).open_project(scope)
store=s.TrainingRunStore.initialize(project=project)
commit=s._commit
def mark_and_commit(connection):
 connection.execute('UPDATE store_meta SET marker=? WHERE singleton=1',(store._marker,))
 commit(connection)
s._commit=mark_and_commit
s._checkpoint=lambda connection:os._exit(0)
store.request_cancel(run_id,expected_revision=1)
'''
        child = subprocess.run([sys.executable, "-B", "-c", script, str(self.app_root),
                                other_project.scope_id, foreign_run.run_id],
                               capture_output=True, text=True, timeout=20)
        self.assertEqual(child.returncode, 0, child.stderr)
        self.assertGreater((other._root / "runs.sqlite3-wal").stat().st_size, 0)
        original_base = (self.root / "runs.sqlite3").read_bytes()
        names = ("runs.sqlite3", "runs.sqlite3-wal", "runs.sqlite3-shm")

        def fingerprint():
            return {name: hashlib.sha256((self.root / name).read_bytes()).hexdigest()
                    if (self.root / name).exists() else None for name in names}

        for mixed_base in (False, True):
            with self.subTest(owned_base_with_foreign_wal=mixed_base):
                for name in names:
                    shutil.copyfile(other._root / name, self.root / name)
                if mixed_base:
                    (self.root / "runs.sqlite3").write_bytes(original_base)
                before = fingerprint()
                with self.assertRaises(d.TrainingRunError) as caught:
                    s.TrainingRunStore.initialize(project=self.project)
                self.assertIn(caught.exception.code, ("store_binding_mismatch", "run_record_corrupt")
                              if mixed_base else ("store_binding_mismatch",))
                after = fingerprint()
                print("FOREIGN_WAL_FINGERPRINTS", json.dumps({"mixed_base": mixed_base,
                      "error": caught.exception.code, "before": before, "after": after}, sort_keys=True), flush=True)
                self.assertEqual(after, before)
                self.assertEqual({path.name for path in self.root.iterdir()},
                                 {"store.json", ".storage.lock", *names})
        recovered = s.TrainingRunStore.initialize(project=other_project)
        self.assertEqual((recovered.get(foreign_run.run_id).state,
                          recovered.get(foreign_run.run_id).revision), ("CANCELLED", 2))
        self.assertEqual(len(recovered.events(foreign_run.run_id)), 2)

    def test_reader_waits_for_cooperating_checkpoint_before_sidecar_inspection(self):
        checkpoint_ready = self.workspace / "checkpoint-ready"
        release_writer = self.workspace / "checkpoint-release"
        writer_done = self.workspace / "checkpoint-done"
        reader_boundary = threading.Event()
        local = threading.local()
        results = {}
        original_regular, original_lock = s.p._regular, s.p._lock
        script = r'''
import sys,time
from pathlib import Path
from core.storage import ApplicationStorage
from core.trainer import training_run_store as s
app,scope,run_id,ready,release,done=sys.argv[1:]
project=ApplicationStorage.open(root_override=Path(app)).open_project(scope)
store=s.TrainingRunStore.initialize(project=project)
checkpoint=s._checkpoint
def delayed(connection):
 Path(ready).write_bytes(b'ready')
 deadline=time.monotonic()+15
 while not Path(release).exists():
  if time.monotonic()>deadline:raise RuntimeError('Checkpoint release timed out')
  time.sleep(.005)
 checkpoint(connection)
s._checkpoint=delayed
run=store.request_cancel(run_id,expected_revision=1)
Path(done).write_text(str(run.revision))
print(run.revision)
'''
        child = subprocess.Popen([sys.executable, "-B", "-c", script, str(self.app_root),
            self.project.scope_id, self.run.run_id, str(checkpoint_ready), str(release_writer), str(writer_done)],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

        @contextmanager
        def lock(root, **kwargs):
            reader_boundary.set()
            with original_lock(root, **kwargs):
                local.locked = True
                try:
                    yield
                finally:
                    local.locked = False

        def regular(path, **kwargs):
            if (threading.current_thread().name == "checkpoint-reader"
                    and Path(path) == self.root / "runs.sqlite3-wal"
                    and not getattr(local, "locked", False)):
                reader_boundary.set()
                self.wait(writer_done)
            return original_regular(path, **kwargs)

        def reader():
            try:
                results["reader"] = self.store.get(self.run.run_id).revision
            except Exception as exc:
                results["reader"] = getattr(exc, "code", type(exc).__name__)

        thread = threading.Thread(target=reader, name="checkpoint-reader")
        try:
            self.wait(checkpoint_ready)
            with patch.object(s.p, "_regular", regular), patch.object(s.p, "_lock", lock):
                try:
                    thread.start()
                    self.assertTrue(reader_boundary.wait(5))
                finally:
                    release_writer.write_bytes(b"go")
                    thread.join(15)
                    self.assertFalse(thread.is_alive())
            out, err = child.communicate(timeout=15)
            self.assertEqual(child.returncode, 0, err)
            results["writer"] = int(out.strip())
        finally:
            release_writer.write_bytes(b"go")
            if thread.ident is not None:
                thread.join(15)
            if child.poll() is None:
                child.kill()
            child.communicate()
        self.assertEqual(results, {"writer": 2, "reader": 2})
        before = self.inventory()
        self.assertEqual(self.store.get(self.run.run_id).revision, 2)
        self.assertEqual(self.inventory(), before)

    def test_invalid_wal_is_not_silently_discarded_during_ownership_check(self):
        (self.root / "runs.sqlite3-wal").write_bytes(b"not an owned SQLite WAL" * 3)
        before = self.inventory()
        self.error("run_record_corrupt", lambda: s.TrainingRunStore.initialize(project=self.project))
        self.assertEqual(self.inventory(), before)
        self.assertEqual({path.name for path in self.root.iterdir()},
                         {"store.json", ".storage.lock", "runs.sqlite3", "runs.sqlite3-wal"})

    def test_owned_committed_wal_with_partial_tail_recovers_without_read_writes(self):
        child, _, gate = self.child("crash_checkpoint", "partial-tail")
        gate.write_bytes(b"go")
        self.result(child)
        with (self.root / "runs.sqlite3-wal").open("ab") as stream:
            stream.write(b"incomplete next frame")
        before = self.inventory()
        self.error("run_store_unavailable", lambda: s.TrainingRunStore.open(project=self.project))
        self.assertEqual(self.inventory(), before)
        recovered = s.TrainingRunStore.initialize(project=self.project)
        self.assertEqual(recovered.get(self.run.run_id).revision, 2)
        self.assertEqual(len(recovered.events(self.run.run_id)), 2)

    def _staging_substitution(self, late):
        child, _, gate = self.child("crash_checkpoint", "containment")
        gate.write_bytes(b"go")
        self.result(child)
        target = self.workspace / "foreign-target"
        target.mkdir()
        (target / "keep.txt").write_bytes(b"foreign sentinel")

        def inventory(root):
            return {x.name: hashlib.sha256(x.read_bytes()).hexdigest()
                    for x in root.iterdir() if x.is_file()}

        before_original = inventory(self.root)
        expected_target = inventory(target)
        links = []

        def link(path):
            if sys.platform == "win32":
                result = subprocess.run(["cmd", "/c", "mklink", "/J", str(path), str(target)],
                                        capture_output=True, text=True, timeout=10)
                self.assertEqual(result.returncode, 0, result.stderr)
            else:
                path.symlink_to(target, target_is_directory=True)
            links.append(path)

        def cleanup_links():
            for path in reversed(links):
                if path.is_symlink():
                    path.unlink()
                elif path.exists():
                    os.rmdir(path)
        self.addCleanup(cleanup_links)
        link(self.workspace / "native-link-proof")
        saved = []

        def substitute(stage):
            nonlocal expected_target
            if late:
                for name in ("runs.sqlite3", "runs.sqlite3-wal"):
                    shutil.copyfile(stage / name, target / name)
                expected_target = inventory(target)
            retired = self.workspace / "retired-owned-stage"
            self.assertIn(self.workspace, stage.parents)
            stage.rename(retired)
            saved.append(retired)
            link(stage)

        copy = getattr(s.p, "_copy_verification_file", None)
        connect = sqlite3.connect

        def copying(source, destination):
            if not late and not saved:
                substitute(destination.parent)
            return copy(source, destination)

        memory_opens = []
        def connecting(database, *args, **kwargs):
            if database == ":memory:":
                memory_opens.append(database)
            elif late and ".binding-check-" in str(database) and "mode=rw" in str(database) and not saved:
                from urllib.parse import unquote, urlsplit
                decoded = unquote(urlsplit(str(database)).path)
                substitute(Path(decoded.lstrip("/") if sys.platform == "win32" else decoded).parent)
            return connect(database, *args, **kwargs)

        with patch.object(s.p, "_copy_verification_file", copying, create=True), patch.object(sqlite3, "connect", connecting):
            try:
                recovered = s.TrainingRunStore.initialize(project=self.project)
            except (d.TrainingRunError, s.p.StorageError) as exc:
                self.assertEqual(exc.code, "unsafe_path")
                self.assertEqual(inventory(self.root), before_original)
            else:
                self.assertEqual(recovered.get(self.run.run_id).revision, 2)
                self.assertTrue(memory_opens, "Verification must have no pathname-backed output")
                self.assertFalse(saved)
        after_target = inventory(target)
        print("CONTAINMENT_FINGERPRINTS", json.dumps({"late": late, "before": expected_target,
              "after": after_target, "original_before": before_original,
              "original_after": inventory(self.root), "memory_verification": bool(memory_opens)}, sort_keys=True), flush=True)
        self.assertEqual(after_target, expected_target)

    @unittest.skipUnless(sys.platform == "win32", "Native Windows junction")
    def test_windows_junction_substitution_before_verification_copy(self):
        self._staging_substitution(False)

    @unittest.skipUnless(sys.platform == "win32", "Native Windows junction")
    def test_windows_junction_substitution_before_verification_sqlite_open(self):
        self._staging_substitution(True)

    @unittest.skipUnless(sys.platform == "linux", "Native Linux symlink")
    def test_linux_symlink_substitution_before_verification_copy(self):
        self._staging_substitution(False)

    @unittest.skipUnless(sys.platform == "linux", "Native Linux symlink")
    def test_linux_symlink_substitution_before_verification_sqlite_open(self):
        self._staging_substitution(True)

    def test_verification_has_no_filesystem_output_or_cleanup_at_any_phase(self):
        child, _, gate = self.child("crash_checkpoint", "read-only-proof")
        gate.write_bytes(b"go")
        self.result(child)
        verify, opening, connect = s._verify_recovery_binding, os.open, sqlite3.connect
        observed = []

        def readonly(path, flags, *args, **kwargs):
            self.assertFalse(flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND))
            return opening(path, flags, *args, **kwargs)

        def connecting(database, *args, **kwargs):
            observed.append(database)
            self.assertTrue(database == ":memory:" or str(database).endswith("?mode=ro&immutable=1"))
            return connect(database, *args, **kwargs)

        def proof(root, marker):
            def inventory():
                return {x.name: x.read_bytes() for x in root.iterdir() if x.name != ".storage.lock"}
            before = inventory()
            with ExitStack() as stack:
                stack.enter_context(patch.object(os, "open", readonly))
                stack.enter_context(patch.object(sqlite3, "connect", connecting))
                for name in ("os.mkdir", "os.write", "os.unlink", "os.replace", "os.rmdir", "os.fsync",
                             "tempfile.mkdtemp", "shutil.rmtree"):
                    stack.enter_context(patch(name, side_effect=AssertionError(name)))
                verify(root, marker)
            self.assertEqual(inventory(), before)

        with patch.object(s, "_verify_recovery_binding", proof):
            recovered = s.TrainingRunStore.initialize(project=self.project)
        self.assertIn(":memory:", observed)
        self.assertEqual(recovered.get(self.run.run_id).revision, 2)

    def test_capture_deserialize_and_close_failures_preserve_originals(self):
        child, _, gate = self.child("crash_checkpoint", "verification-failure")
        gate.write_bytes(b"go")
        self.result(child)
        before = self.inventory()
        verify, reading, connect, fdopen = s._verify_recovery_binding, s.p._read_file, sqlite3.connect, os.fdopen
        for fault in ("partial_capture", "capture_close", "deserialize", "memory_close"):
            with self.subTest(fault=fault):
                class MemoryConnection:
                    def __init__(self, connection):
                        self.connection = connection
                    def __getattr__(self, name):
                        return getattr(self.connection, name)
                    def deserialize(self, image):
                        if fault == "deserialize":
                            raise OSError("injected deserialize failure")
                        self.connection.deserialize(image)
                    def close(self):
                        self.connection.close()
                        if fault == "memory_close":
                            raise OSError("injected memory close failure")

                class Capture:
                    def __init__(self, stream):
                        self.stream = stream
                    def __enter__(self):
                        return self.stream
                    def __exit__(self, *args):
                        self.stream.close()
                        raise OSError("injected capture close failure")

                def read_then_fail(*args):
                    reading(*args)
                    raise OSError("injected partial capture failure")

                def connecting(database, *args, **kwargs):
                    connection = connect(database, *args, **kwargs)
                    return MemoryConnection(connection) if database == ":memory:" else connection

                def proof(root, marker):
                    with ExitStack() as stack:
                        stack.enter_context(patch.object(sqlite3, "connect", connecting))
                        if fault == "partial_capture":
                            stack.enter_context(patch.object(s.p, "_read_file", read_then_fail))
                        if fault == "capture_close":
                            stack.enter_context(patch.object(os, "fdopen", lambda *a, **k: Capture(fdopen(*a, **k))))
                        verify(root, marker)

                with patch.object(s, "_verify_recovery_binding", proof):
                    self.error("run_store_unavailable", lambda: s.TrainingRunStore.initialize(project=self.project))
                self.assertEqual(self.inventory(), before)

    def test_committed_memory_image_matches_sqlite_growth_rewrites_and_truncation(self):
        database = self.workspace / "overlay.sqlite3"
        connection = sqlite3.connect(database, isolation_level=None)
        self.addCleanup(connection.close)
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("CREATE TABLE sample (id INTEGER PRIMARY KEY, payload BLOB)")
        connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        for phase in ("grow", "rewrite", "truncate"):
            if phase == "grow":
                connection.executemany("INSERT INTO sample VALUES (?,?)", [(n, b"x" * 5000) for n in range(12)])
            elif phase == "rewrite":
                connection.execute("UPDATE sample SET payload=? WHERE id%2=0", (b"y" * 7000,))
            else:
                connection.execute("DELETE FROM sample WHERE id>1")
                connection.execute("VACUUM")
            image = s._committed_image(database.read_bytes(), database.with_name(database.name + "-wal").read_bytes())
            with s._memory_database(image) as memory:
                self.assertEqual(memory.execute("PRAGMA quick_check").fetchall(), [("ok",)])
                self.assertEqual(memory.execute("SELECT * FROM sample ORDER BY id").fetchall(),
                                 connection.execute("SELECT * FROM sample ORDER BY id").fetchall())

    def _crashed_reader_sidecars(self, wal_state):
        script = "import os,sqlite3,sys;c=sqlite3.connect(sys.argv[1]);c.execute('SELECT * FROM runs').fetchall();os._exit(0)"
        child = subprocess.run([sys.executable, "-B", "-c", script, str(self.root / "runs.sqlite3")],
                               capture_output=True, text=True, timeout=15)
        self.assertEqual(child.returncode, 0, child.stderr)
        self.assertEqual((self.root / "runs.sqlite3-wal").stat().st_size, 0)
        self.assertGreater((self.root / "runs.sqlite3-shm").stat().st_size, 0)
        if wal_state != "empty":
            (self.root / "runs.sqlite3-wal").unlink()
        if wal_state == "absent":
            (self.root / "runs.sqlite3-shm").unlink()

    def _restore_base_fixture(self, encoded):
        for name in ("runs.sqlite3-wal", "runs.sqlite3-shm"):
            path = self.root / name
            if path.exists():
                path.unlink()
        (self.root / "runs.sqlite3").write_bytes(encoded)

    def test_corrupt_base_with_empty_or_absent_wal_rejected_before_writable_open(self):
        original = (self.root / "runs.sqlite3").read_bytes()
        database = s._database
        names = ("runs.sqlite3", "runs.sqlite3-wal", "runs.sqlite3-shm")

        def fingerprint():
            return {name: {"bytes": (self.root / name).stat().st_size,
                           "sha256": hashlib.sha256((self.root / name).read_bytes()).hexdigest()}
                    if (self.root / name).exists() else None for name in names}

        for corruption, sql in (("projection", "UPDATE runs SET projection_sha256=?"),
                                ("history", "UPDATE events SET event_sha256=?")):
            for wal_state in ("empty", "absent_with_shm", "absent"):
                with self.subTest(corruption=corruption, wal=wal_state):
                    self._restore_base_fixture(original)
                    self.mutate_sql(sql, ("0" * 64,))
                    self._crashed_reader_sidecars(wal_state)
                    before, namespace = fingerprint(), {p.name for p in self.root.iterdir()}
                    writable = []

                    @contextmanager
                    def observed(root, **kwargs):
                        if root == self.root and kwargs.get("write"):
                            writable.append(True)
                        with database(root, **kwargs) as connection:
                            yield connection

                    with patch.object(s, "_database", observed):
                        self.error("run_record_corrupt", lambda: s.TrainingRunStore.initialize(project=self.project))
                    after = fingerprint()
                    print("EMPTY_WAL_CORRUPTION", json.dumps({"corruption": corruption, "wal": wal_state,
                          "error": "run_record_corrupt", "before": before, "after": after,
                          "original_writable_opens": len(writable)}, sort_keys=True), flush=True)
                    self.assertEqual(after, before)
                    self.assertEqual({p.name for p in self.root.iterdir()}, namespace)
                    self.assertEqual(writable, [])

    def test_valid_base_with_empty_or_absent_wal_remains_writable(self):
        original = (self.root / "runs.sqlite3").read_bytes()
        for wal_state in ("empty", "absent_with_shm", "absent"):
            with self.subTest(wal=wal_state):
                self._restore_base_fixture(original)
                self._crashed_reader_sidecars(wal_state)
                store = s.TrainingRunStore.initialize(project=self.project)
                self.assertEqual(store._marker, self.store._marker)
                self.assertEqual(store.get(self.run.run_id), self.run)
                cancelled = store.request_cancel(self.run.run_id, expected_revision=1)
                self.assertEqual((cancelled.state, cancelled.revision), ("CANCELLED", 2))
                self.assertEqual(len(store.events(self.run.run_id)), 2)
