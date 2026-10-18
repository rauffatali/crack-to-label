"""Exclusive runtime publication and lifetime leases in disposable owned stores."""

import hashlib
from contextlib import contextmanager
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import unittest
from unittest.mock import patch

from core.trainer import training_run as d
from core.trainer import training_run_store as s
from core.trainer import training_runtime as r
from core.trainer import training_plan
from tests.core.trainer.test_training_run import header, NONCE, CONTROLLER
from tests.core.trainer.test_training_run_paths import StoreFixture


class RuntimeTests(StoreFixture, unittest.TestCase):
    def setUp(self):
        super().setUp()
        self.store = s.TrainingRunStore.initialize(project=self.project)
        self.run = self.store._create(training_plan.training_plan_from_dict(header()["plan"]))

    def claim(self):
        return self.store._claim_launch(self.run.run_id, expected_revision=1, nonce=NONCE, controller_id=CONTROLLER)

    def provision(self):
        with r._prepare_lease(self.store) as prepared, prepared.acquire() as lease:
            return r._provision(self.store, self.run.run_id, nonce=NONCE, lease=lease)

    def test_claim_binding_exclusive_provision_and_no_facts(self):
        with r._prepare_lease(self.store) as prepared, prepared.acquire() as lease:
            self.error("run_conflict", lambda:r._provision(self.store,self.run.run_id,nonce=NONCE,lease=lease))
        self.assertFalse((self.root / "data").exists())
        self.claim()
        before = self.store.get(self.run.run_id)
        binding = self.provision()
        self.assertEqual(binding, r._verify_runtime(self.store,self.run.run_id,nonce=NONCE))
        self.assertEqual(self.store.get(self.run.run_id), before)
        self.assertEqual(binding.to_dict()["run_id"], self.run.run_id)
        self.assertEqual(len((self.root / ".executor.lock").read_bytes()), 1)
        self.error("runtime_conflict", self.provision)

    def test_owner_canonical_corpus_and_binding(self):
        self.claim(); binding = self.provision()
        owner = self.root / "data" / self.run.run_id / "owner.json"
        encoded = owner.read_bytes()
        value = binding.to_dict()
        for bad in (b" "+encoded, b"\xef\xbb\xbf"+encoded, b"x"*8193,
                    encoded[:-1]+b',"schema_version":1}',
                    d._canonical({**value,"schema_version":True}),
                    d._canonical({**value,"extra":1}),
                    d._canonical({**value,"directory_identity":{**value["directory_identity"],"inode":"01"}})):
            owner.write_bytes(bad)
            self.error("runtime_conflict",lambda:r._verify_runtime(self.store,self.run.run_id,nonce=NONCE))
        for field, wrong in (("store_id",CONTROLLER),("run_id",CONTROLLER),
                             ("scope_id","0"*64),("launch_nonce",CONTROLLER)):
            owner.write_bytes(d._canonical({**value,field:wrong}))
            self.error("runtime_conflict",lambda:r._verify_runtime(self.store,self.run.run_id,nonce=NONCE))
        owner.write_bytes(encoded)
        alias = self.workspace / "alias"
        os.link(owner, alias)
        self.error("unsafe_path",lambda:r._verify_runtime(self.store,self.run.run_id,nonce=NONCE))
        self.assertEqual(alias.read_bytes(), encoded)

    def test_partial_and_foreign_runtime_are_not_repaired(self):
        self.claim()
        data = self.root / "data"; data.mkdir()
        runtime = data / self.run.run_id; runtime.mkdir()
        sentinel = runtime / "keep"; sentinel.write_bytes(b"foreign")
        before = self.inventory()
        with r._prepare_lease(self.store) as prepared, prepared.acquire() as lease:
            self.error("runtime_conflict",lambda:r._provision(self.store,self.run.run_id,nonce=NONCE,lease=lease))
        after = self.inventory()
        self.assertEqual({k:v for k,v in after.items() if not k.endswith(".executor.lock")}, before)
        self.assertEqual(sentinel.read_bytes(), b"foreign")

    def test_bad_lock_and_unknown_namespace(self):
        lock = self.root / ".executor.lock"; lock.write_bytes(b"")
        before = self.inventory()
        self.error("run_store_unavailable",lambda:r._prepare_lease(self.store))
        self.assertEqual(self.inventory(),before)
        lock.write_bytes(b"\0")
        os.link(lock,self.workspace/"lock-alias")
        self.error("unsafe_path",lambda:r._prepare_lease(self.store))

    def test_prepare_lease_closes_duplicate_after_post_dup_verification_failure(self):
        original_dup = os.dup
        original_same_file = r._Directory.same_file
        for _ in range(3):
            duplicates = []

            def duplicate(fd):
                retained = original_dup(fd)
                duplicates.append(retained)
                return retained

            def verify(directory, name, fd):
                if name == ".executor.lock" and duplicates:
                    raise OSError("injected post-duplication verification failure")
                return original_same_file(directory, name, fd)

            try:
                with patch.object(os, "dup", side_effect=duplicate), \
                        patch.object(r._Directory, "same_file", verify):
                    self.error("runtime_conflict", lambda: r._prepare_lease(self.store))
                self.assertEqual(len(duplicates), 1)
                with self.assertRaises(OSError):
                    os.fstat(duplicates[0])
            finally:
                # The failing pre-fix implementation must not leak its test descriptor.
                for fd in duplicates:
                    try:
                        os.close(fd)
                    except OSError:
                        pass

        with r._prepare_lease(self.store) as prepared:
            self.assertEqual(os.fstat(prepared.fd).st_size, 1)
            with prepared.acquire(timeout=.1):
                pass
        self.assertIsNone(prepared.fd)

    def test_publication_failure_retains_partial_and_preserves_external(self):
        self.claim()
        sentinel = self.workspace / "external"; sentinel.write_bytes(b"preserve")
        with patch.object(r._Directory,"publish",side_effect=OSError("fault")):
            self.error("runtime_conflict",self.provision)
        runtime = self.root / "data" / self.run.run_id
        self.assertTrue((runtime / f".owner.{NONCE}.pending").is_file())
        self.assertFalse((runtime / "owner.json").exists())
        self.error("runtime_conflict",self.provision)
        self.assertEqual(sentinel.read_bytes(),b"preserve")

    def test_native_lease_exclusion_and_release(self):
        script = r'''
import json,sys
from pathlib import Path
from core.storage import ApplicationStorage
from core.trainer.training_run_store import TrainingRunStore
from core.trainer import training_runtime as r
from core.trainer.training_run import TrainingRunError
store=TrainingRunStore.initialize(project=ApplicationStorage.open(root_override=Path(sys.argv[1])).open_project(sys.argv[2]))
try:
 with r._prepare_lease(store) as prepared,prepared.acquire(timeout=.1):print('owned',flush=True)
except TrainingRunError as exc:print(exc.code,flush=True)
'''
        def child():
            result=subprocess.run([sys.executable,"-B","-c",script,str(self.app_root),self.project.scope_id],
                capture_output=True,text=True,timeout=10)
            self.assertEqual(result.returncode,0,result.stderr)
            return result.stdout.strip()
        with r._prepare_lease(self.store) as prepared,prepared.acquire():
            self.assertEqual(child(),"run_store_busy")
        self.assertEqual(child(),"owned")
        self.assertEqual((self.root/".executor.lock").read_bytes(),b"\0")

    @contextmanager
    def lock_holder(self, kind):
        script = r'''
import os,sys,threading
from pathlib import Path
from core.storage import ApplicationStorage
from core.trainer import training_runtime as r,training_run_paths as p
from core.trainer.training_run_store import TrainingRunStore
timer=threading.Timer(25,lambda:os._exit(91));timer.daemon=True;timer.start()
if sys.argv[1]=='run':
 with p._lock(Path(sys.argv[2])):
  print('held',flush=True);assert sys.stdin.buffer.read(1)==b'x'
else:
 store=TrainingRunStore.initialize(project=ApplicationStorage.open(root_override=Path(sys.argv[2])).open_project(sys.argv[3]))
 with r._prepare_lease(store) as prepared,prepared.acquire():
  print('held',flush=True);assert sys.stdin.buffer.read(1)==b'x'
timer.cancel();print('released',flush=True)
'''
        child = subprocess.Popen([sys.executable, "-B", "-c", script, kind,
            str(self.root if kind == "run" else self.app_root), self.project.scope_id],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        try:
            self.assertEqual(child.stdout.readline().strip(), b"held")
            yield child
        finally:
            if child.stdin is not None and not child.stdin.closed:
                output, errors = child.communicate(b"x", timeout=27)
                self.assertIn(b"released", output, errors)
            self.assertEqual(child.returncode, 0)

    @unittest.skipUnless(sys.platform == "win32", "Native Windows run-lock contention")
    def test_run_lock_contention_resolves_with_lifetime_lease(self):
        import msvcrt
        self.claim()
        before = self.store.get(self.run.run_id)
        sentinel = self.workspace / "external-lock-sentinel"
        sentinel.write_bytes(b"preserve")
        external = (sentinel.stat().st_ino, sentinel.read_bytes())
        contention = threading.Event()
        release_errors = []
        waits = []
        storage_inode = (self.root / ".storage.lock").stat().st_ino
        original = msvcrt.locking
        with r._prepare_lease(self.store) as prepared, prepared.acquire() as lease:
            with self.lock_holder("run") as child:
                def locking(fd, mode, length):
                    try:
                        return original(fd, mode, length)
                    except OSError:
                        if mode == msvcrt.LK_NBLCK and os.fstat(fd).st_ino == storage_inode:
                            waits.append(prepared.locked)
                            contention.set()
                        raise

                def release():
                    try:
                        if not contention.wait(8):
                            raise AssertionError("native contention barrier not reached")
                        output, errors = child.communicate(b"x", timeout=27)
                        if child.returncode != 0 or b"released" not in output:
                            raise AssertionError((output, errors, child.returncode))
                    except BaseException as exc:
                        release_errors.append(exc)

                thread = threading.Thread(target=release)
                thread.start()
                try:
                    with patch.object(msvcrt, "locking", side_effect=locking):
                        binding = r._provision(self.store, self.run.run_id, nonce=NONCE, lease=lease)
                    self.assertTrue(prepared.locked)
                    self.assertEqual(binding, r._verify_runtime(self.store, self.run.run_id, nonce=NONCE))
                finally:
                    thread.join(28)
                self.assertFalse(thread.is_alive())
                self.assertFalse(release_errors)
        self.assertTrue(waits)
        self.assertTrue(all(waits))
        self.assertEqual(self.store.get(self.run.run_id), before)
        self.assertEqual((sentinel.stat().st_ino, sentinel.read_bytes()), external)
        with r._prepare_lease(self.store) as prepared, prepared.acquire(timeout=.1):
            pass

    @unittest.skipUnless(sys.platform == "win32", "Native Windows run-lock deadline")
    def test_run_lock_timeout_releases_capabilities_without_facts(self):
        self.claim()
        before = self.store.get(self.run.run_id)
        with r._prepare_lease(self.store) as prepared:
            with prepared.acquire() as lease, self.lock_holder("run"):
                started = time.monotonic()
                self.error("run_store_busy", lambda:r._provision(
                    self.store, self.run.run_id, nonce=NONCE, lease=lease))
                elapsed = time.monotonic() - started
                self.assertGreaterEqual(elapsed, 4.5)
                self.assertLess(elapsed, 10)
                self.assertTrue(prepared.locked)
                self.assertFalse((self.root / "data").exists())
            self.assertFalse(prepared.locked)
            with prepared.acquire(timeout=.1):
                pass
        self.assertEqual(self.store.get(self.run.run_id), before)

    @unittest.skipUnless(sys.platform == "win32", "Native Windows lifetime lease")
    def test_lease_wait_has_released_run_lock(self):
        from core.trainer import training_run_paths as paths
        depth = [0]
        attempts = []
        original_lock, original_native = paths._lock, r._native_lock

        @contextmanager
        def short_lock(*args, **kwargs):
            with original_lock(*args, **kwargs):
                depth[0] += 1
                try:
                    yield
                finally:
                    depth[0] -= 1

        def native(fd, acquire):
            if acquire:
                attempts.append(depth[0])
                self.assertEqual(depth[0], 0, "lifetime acquisition under the run lock")
            return original_native(fd, acquire)

        with patch.object(paths, "_lock", short_lock), patch.object(r, "_native_lock", side_effect=native):
            with r._prepare_lease(self.store) as prepared, self.lock_holder("lease"):
                self.error("run_store_busy", lambda:prepared.acquire(timeout=.1).__enter__())
                self.assertFalse(prepared.locked)
            with r._prepare_lease(self.store) as prepared, prepared.acquire(timeout=.1):
                pass
        self.assertTrue(attempts)
        self.assertEqual(set(attempts), {0})

    @unittest.skipUnless(sys.platform == "win32", "Native Windows exclusive publication")
    def test_native_marker_collisions_preserve_target_and_external(self):
        for kind in ("canonical", "wrong", "partial", "hardlink"):
            with self.subTest(kind=kind):
                root = self.workspace / ("collision-" + kind)
                root.mkdir()
                sentinel = self.workspace / ("sentinel-" + kind)
                sentinel.write_bytes(b"external-preserve")
                pending = root / f".owner.{NONCE}.pending"
                pending.write_bytes(b"fully-flushed-candidate")
                target = root / "owner.json"
                if kind == "hardlink":
                    os.link(sentinel, target)
                elif kind == "canonical":
                    value = self.run.to_dict()
                    target.write_bytes(d._canonical({"schema_version": 1,
                        "store_id": value["store_id"], "scope_id": value["scope_id"],
                        "run_id": self.run.run_id, "launch_nonce": NONCE,
                        "directory_identity": r.p.paths.directory_identity(root)}))
                else:
                    target.write_bytes(b"wrong" if kind == "wrong" else b"")
                before = (target.stat().st_ino, target.stat().st_nlink, target.read_bytes(),
                          sentinel.stat().st_ino, sentinel.read_bytes())
                with r._pin(root) as directory:
                    with directory.file(pending.name, os.O_RDWR) as fd:
                        os.fsync(fd)
                        identity = r._identity(os.fstat(fd))
                    with self.assertRaises(OSError) as caught:
                        directory.publish(pending.name, "owner.json", identity=identity)
                    self.assertEqual(caught.exception.winerror, 183)
                self.assertEqual((target.stat().st_ino, target.stat().st_nlink, target.read_bytes(),
                    sentinel.stat().st_ino, sentinel.read_bytes()), before)
                self.assertEqual(pending.read_bytes(), b"fully-flushed-candidate")

    @unittest.skipUnless(sys.platform == "win32", "Native Windows early junction substitution")
    def test_early_runtime_junction_substitution_fails_closed(self):
        self.claim()
        external = self.workspace / "early-external"
        external.mkdir()
        sentinel = external / "keep"
        sentinel.write_bytes(b"external-preserve")
        before = (sentinel.stat().st_ino, sentinel.read_bytes())
        runtime = self.root / "data" / self.run.run_id
        original = r._pin
        substitutions = []

        @contextmanager
        def substitute(path, **kwargs):
            if path == runtime:
                path.rmdir()
                result = subprocess.run(["cmd", "/c", "mklink", "/J", str(path), str(external)],
                    capture_output=True, text=True, timeout=5)
                self.assertEqual(result.returncode, 0, result.stderr)
                substitutions.append(path)
            with original(path, **kwargs) as directory:
                yield directory

        try:
            with patch.object(r, "_pin", substitute):
                self.error("unsafe_path", self.provision)
            self.assertEqual(substitutions, [runtime])
            self.assertEqual({entry.name for entry in external.iterdir()}, {"keep"})
            self.assertEqual((sentinel.stat().st_ino, sentinel.read_bytes()), before)
        finally:
            if substitutions:
                os.rmdir(runtime)

    @unittest.skipUnless(sys.platform == "win32", "Native Windows retained publication pins")
    def test_pending_and_publish_keep_pins_and_reopen_by_capability(self):
        from core.trainer import training_process_windows as win
        self.claim()
        external = self.workspace / "late-external"
        external.mkdir()
        sentinel = external / "keep"
        sentinel.write_bytes(b"external-preserve")
        before = (sentinel.stat().st_ino, sentinel.read_bytes())
        runtime = self.root / "data" / self.run.run_id
        stages = []
        original_open, original_publish = win._open_marker, win._publish

        def attack(stage):
            for directory in (self.root, self.root / "data", runtime):
                with self.assertRaises(OSError) as caught:
                    directory.rename(external / (stage + "-moved"))
                self.assertEqual(caught.exception.winerror, 32)
            c, _, kernel = win._api()
            handle = kernel.CreateFileW(str(runtime), 0x40000000, 7, None, 3, 0x02200000, None)
            if handle != c.c_void_p(-1).value:
                win._close(handle)
                self.fail("pinned directory allowed the write handle needed for reparse mutation")
            self.assertEqual(handle, c.c_void_p(-1).value)
            self.assertEqual(c.get_last_error(), 32)
            stages.append(stage)

        def marker(handle, name, flags, **kwargs):
            expected = r.p.paths.directory_identity(runtime)
            self.assertEqual(win._file_identity(handle), (int(expected["device"]), int(expected["inode"])))
            if flags & os.O_EXCL:
                attack("pending")
            if name == "owner.json":
                attack("readback")
            fd = original_open(handle, name, flags, **kwargs)
            return fd

        def publish(handle, pending, target, identity):
            attack("publish")
            return original_publish(handle, pending, target, identity)

        with patch.object(win, "_open_marker", side_effect=marker), patch.object(win, "_publish", side_effect=publish):
            binding = self.provision()
        self.assertEqual(stages, ["pending", "publish", "readback"])
        self.assertEqual(binding, r._verify_runtime(self.store, self.run.run_id, nonce=NONCE))
        self.assertEqual({entry.name for entry in external.iterdir()}, {"keep"})
        self.assertEqual((sentinel.stat().st_ino, sentinel.read_bytes()), before)

    @unittest.skipUnless(sys.platform == "win32", "Native Windows pending hardlink containment")
    def test_linked_pending_rejected_before_native_publication(self):
        from core.trainer import training_process_windows as win
        from types import SimpleNamespace
        self.claim()
        durable = self.store.get(self.run.run_id)
        external = self.workspace / "hardlink-external"
        external.mkdir()
        sentinel = external / "keep"
        sentinel.write_bytes(b"external-preserve")
        sentinel_before = (sentinel.stat().st_ino, sentinel.read_bytes())
        runtime = self.root / "data" / self.run.run_id
        pending = runtime / f".owner.{NONCE}.pending"
        alias = external / "injected-alias"
        captured, linked = threading.Barrier(2, timeout=8), threading.Barrier(2, timeout=8)
        state, errors, flushed, native_results = {}, [], [], []
        original_open, original_native, original_flush = win._open_marker, win._native_files, os.fsync
        self.hardlink_evidence = {"native_results": native_results}

        def attacker():
            try:
                captured.wait()
                os.link(pending, alias)
                source, outside = os.fstat(state["fd"]), alias.stat()
                self.assertEqual((source.st_dev, source.st_ino), (outside.st_dev, outside.st_ino))
                self.assertGreaterEqual(source.st_nlink, 2)
                self.assertGreaterEqual(outside.st_nlink, 2)
                state["alias_identity"] = (outside.st_dev, outside.st_ino, outside.st_nlink)
                linked.wait()
            except BaseException as exc:
                errors.append(exc)
                captured.abort()
                linked.abort()

        def flush(fd):
            original_flush(fd)
            info = os.fstat(fd)
            flushed.append((info.st_dev, info.st_ino))

        def marker(handle, name, flags, **kwargs):
            fd = original_open(handle, name, flags, **kwargs)
            if kwargs.get("delete"):
                try:
                    state["fd"] = fd
                    info = os.fstat(fd)
                    self.assertIn((info.st_dev, info.st_ino), flushed)
                    state["source_identity"] = (info.st_dev, info.st_ino)
                    captured.wait()
                    linked.wait()
                    encoded = os.read(fd, 8193)
                    os.lseek(fd, 0, os.SEEK_SET)
                    self.assertEqual(r._decode_owner(encoded)["launch_nonce"], NONCE)
                    state["encoded"] = encoded
                    state["alias_hash_before"] = hashlib.sha256(encoded).hexdigest()
                except BaseException:
                    os.close(fd)
                    raise
            return fd

        def native():
            c, w, api, status = original_native()
            def rename(*args):
                result = api.NtSetInformationFile(*args)
                native_results.append(result)
                return result
            return c, w, SimpleNamespace(NtCreateFile=api.NtCreateFile,
                NtSetInformationFile=rename, RtlNtStatusToDosError=api.RtlNtStatusToDosError), status

        with r._prepare_lease(self.store) as prepared:
            with prepared.acquire() as lease:
                thread = threading.Thread(target=attacker)
                thread.start()
                try:
                    with patch.object(win, "_open_marker", side_effect=marker), \
                            patch.object(win, "_native_files", side_effect=native), \
                            patch.object(os, "fsync", side_effect=flush):
                        self.error("unsafe_path", lambda:r._provision(
                            self.store, self.run.run_id, nonce=NONCE, lease=lease))
                finally:
                    thread.join(9)
                    captured.abort()
                    linked.abort()
                    if thread.is_alive():
                        thread.join(1)
                self.assertFalse(thread.is_alive())
                self.assertFalse(errors)
                with self.assertRaises(OSError):
                    os.fstat(state["fd"])
                self.assertEqual(native_results, [])
                self.assertFalse((runtime / "owner.json").exists())
            self.assertFalse(prepared.locked)
            self.assertFalse(lease.active)
        self.assertIsNone(prepared.fd)
        self.assertEqual(self.store.get(self.run.run_id), durable)
        source, outside = pending.stat(), alias.stat()
        self.assertEqual((source.st_dev, source.st_ino), state["source_identity"])
        self.assertEqual((outside.st_dev, outside.st_ino, outside.st_nlink), state["alias_identity"])
        self.assertEqual(pending.read_bytes(), state["encoded"])
        self.assertEqual(alias.read_bytes(), state["encoded"])
        self.assertEqual(hashlib.sha256(alias.read_bytes()).hexdigest(), state["alias_hash_before"])
        self.assertEqual({entry.name for entry in external.iterdir()}, {"keep", "injected-alias"})
        self.assertEqual({entry.name for entry in runtime.iterdir()}, {pending.name})
        self.assertEqual((sentinel.stat().st_ino, sentinel.read_bytes()), sentinel_before)
        with r._prepare_lease(self.store) as retry, retry.acquire(timeout=.1) as lease:
            self.error("runtime_conflict", lambda:r._provision(
                self.store, self.run.run_id, nonce=NONCE, lease=lease))
        self.assertEqual(alias.read_bytes(), state["encoded"])
        self.hardlink_evidence.update(source_identity=state["source_identity"],
            alias_identity=state["alias_identity"], alias_hash_before=state["alias_hash_before"],
            alias_hash_after=hashlib.sha256(alias.read_bytes()).hexdigest(),
            sentinel_identity=sentinel.stat().st_ino,
            sentinel_hash_before=hashlib.sha256(sentinel_before[1]).hexdigest(),
            sentinel_hash_after=hashlib.sha256(sentinel.read_bytes()).hexdigest(),
            external_inventory=sorted(entry.name for entry in external.iterdir()),
            runtime_inventory=sorted(entry.name for entry in runtime.iterdir()),
            error="unsafe_path", partial_retry="runtime_conflict", source_fd_closed=True)

    @unittest.skipUnless(sys.platform == "win32", "Native Windows marker fault boundaries")
    def test_marker_faults_return_no_authority_and_preserve_external(self):
        from core.trainer import training_process_windows as win
        from types import SimpleNamespace
        sentinel = self.workspace / "fault-sentinel"
        sentinel.write_bytes(b"external-preserve")
        before = (sentinel.stat().st_ino, sentinel.read_bytes())
        original_open, original_native, original_read, original_close = (
            win._open_marker, win._native_files, r._Directory.read, os.close)
        for stage in ("create", "flush", "rename", "readback", "identity", "close"):
            with self.subTest(stage=stage):
                if stage != "create":
                    self.run = self.store._create(training_plan.training_plan_from_dict(header()["plan"]))
                self.claim()
                durable = self.store.get(self.run.run_id)
                renamed = [False]
                closed = []

                def marker(handle, name, flags, **kwargs):
                    if (stage == "create" and flags & os.O_EXCL) or (stage == "readback" and name == "owner.json"):
                        raise OSError("injected marker open failure")
                    return original_open(handle, name, flags, **kwargs)

                def native():
                    c, w, api, status = original_native()
                    def rename(*args):
                        if stage == "rename":
                            return -1073741790  # STATUS_ACCESS_DENIED
                        result = api.NtSetInformationFile(*args)
                        renamed[0] = result == 0
                        return result
                    return c, w, SimpleNamespace(NtCreateFile=api.NtCreateFile,
                        NtSetInformationFile=rename, RtlNtStatusToDosError=api.RtlNtStatusToDosError), status

                def read(directory, name, **kwargs):
                    if stage == "identity":
                        kwargs["expected_identity"] = {**kwargs["expected_identity"], "inode": "0"}
                    return original_read(directory, name, **kwargs)

                def close(fd):
                    original_close(fd)
                    if stage == "close" and renamed[0] and not closed:
                        closed.append(fd)
                        raise OSError("injected post-close error")

                with r._prepare_lease(self.store) as prepared, prepared.acquire() as lease:
                    with patch.object(win, "_open_marker", side_effect=marker), \
                            patch.object(win, "_native_files", side_effect=native), \
                            patch.object(r._Directory, "read", read), \
                            patch.object(os, "close", side_effect=close):
                        if stage == "flush":
                            with patch.object(os, "fsync", side_effect=OSError("injected flush error")):
                                self.error("runtime_conflict", lambda:r._provision(
                                    self.store, self.run.run_id, nonce=NONCE, lease=lease))
                        else:
                            self.error("unsafe_path" if stage == "identity" else "runtime_conflict",
                                lambda:r._provision(self.store, self.run.run_id, nonce=NONCE, lease=lease))
                if stage == "close":
                    self.assertEqual(len(closed), 1)
                self.assertEqual(self.store.get(self.run.run_id), durable)
                self.error("runtime_conflict", self.provision)
                self.assertEqual((sentinel.stat().st_ino, sentinel.read_bytes()), before)

    @unittest.skipUnless(sys.platform == "win32", "Native Windows unavailable API")
    def test_missing_native_rename_export_has_no_path_fallback(self):
        import ctypes
        from core.trainer import training_process_windows as win
        self.claim()
        real_loader = ctypes.WinDLL
        native = real_loader("ntdll", use_last_error=True)

        class MissingRename:
            def __getattr__(self, name):
                if name == "NtSetInformationFile":
                    raise AttributeError(name)
                return getattr(native, name)

        def load(name, *args, **kwargs):
            return MissingRename() if name == "ntdll" else real_loader(name, *args, **kwargs)

        with r._prepare_lease(self.store) as prepared, prepared.acquire() as lease:
            with patch.object(ctypes, "WinDLL", side_effect=load), \
                    patch.object(win, "_open_file", side_effect=AssertionError("pathname fallback")):
                self.error("executor_unavailable", lambda:r._provision(
                    self.store, self.run.run_id, nonce=NONCE, lease=lease))
        self.assertFalse((self.root / "data" / self.run.run_id / "owner.json").exists())

    @unittest.skipUnless(sys.platform == "win32", "Native Windows retained lease handle")
    def test_prepared_lease_identity_cannot_be_replaced(self):
        lock = self.root / ".executor.lock"
        with r._prepare_lease(self.store) as prepared:
            before = (lock.stat().st_ino, lock.read_bytes())
            with self.assertRaises(OSError) as caught:
                lock.rename(self.workspace / "replaced-lock")
            self.assertEqual(caught.exception.winerror, 32)
            self.assertEqual((lock.stat().st_ino, lock.read_bytes()), before)
            with prepared.acquire(timeout=.1):
                pass

    @unittest.skipUnless(sys.platform=="win32","Native Windows directory handle")
    def test_windows_pinned_parent_refuses_rename(self):
        with r._pin(self.root):
            with self.assertRaises(OSError):
                self.root.rename(self.workspace/"moved")
        self.assertTrue(self.root.is_dir())

    @unittest.skipUnless(sys.platform=="linux","Native Linux dirfd")
    def test_linux_replaced_lease_is_rejected(self):
        with r._prepare_lease(self.store) as prepared:
            (self.root/".executor.lock").rename(self.workspace/"old-lock")
            (self.root/".executor.lock").write_bytes(b"\0")
            self.error("unsafe_path",lambda:prepared.acquire().__enter__())

    def test_linked_data_rejected_without_external_writes(self):
        self.claim()
        target = self.workspace/"foreign";target.mkdir()
        sentinel = target/"keep";sentinel.write_bytes(b"sentinel")
        link=self.root/"data"
        if sys.platform=="win32":
            result=subprocess.run(["cmd","/c","mklink","/J",str(link),str(target)],capture_output=True,text=True,timeout=5)
            self.assertEqual(result.returncode,0,result.stderr)
            self.addCleanup(os.rmdir,link)
        else:
            link.symlink_to(target,target_is_directory=True)
            self.addCleanup(link.unlink)
        before=hashlib.sha256(sentinel.read_bytes()).hexdigest()
        self.error("unsafe_path",self.provision)
        self.assertEqual(hashlib.sha256(sentinel.read_bytes()).hexdigest(),before)
        self.assertEqual({p.name for p in target.iterdir()},{"keep"})


class RetainedRuntimeTests(StoreFixture, unittest.TestCase):
    def setUp(self):
        super().setUp()
        self.store = s.TrainingRunStore.initialize(project=self.project)
        self.run = self.store._create(training_plan.training_plan_from_dict(header()["plan"]))

    claim = RuntimeTests.claim
    provision = RuntimeTests.provision

    @contextmanager
    def retained(self):
        with r._prepare_lease(self.store) as prepared, prepared.acquire() as lease:
            run = self.claim()
            marker = r._provision(self.store, run.run_id, nonce=NONCE, lease=lease)
            run = self.store._register_runtime(run.run_id, expected_revision=run.revision,
                nonce=NONCE, controller_id=CONTROLLER,
                runtime_identity=marker.to_dict()["directory_identity"])
            with r._hold_runtime(self.store, run.run_id, nonce=NONCE, lease=lease) as cap:
                yield cap, lease, run

    def bootstrap(self, run, **changes):
        from core.trainer.training_executor_protocol import Bootstrap
        return Bootstrap.create(**{"store_id":run.to_dict()["store_id"], "scope_id":run.to_dict()["scope_id"],
            "run_id":run.run_id, "launch_nonce":NONCE, "controller_id":CONTROLLER, **changes})

    def test_noncreating_prepare_missing_lock_preserves_every_byte(self):
        before = self.inventory()
        with patch.object(os, "write", side_effect=AssertionError("write")), \
                patch.object(os, "mkdir", side_effect=AssertionError("mkdir")):
            self.error("runtime_missing", lambda:r._prepare_lease(self.store, create=False))
        self.assertEqual(self.inventory(), before)
        self.assertFalse((self.root / ".executor.lock").exists())

    def test_noncreating_existing_lock_is_unchanged_and_acquirable(self):
        with r._prepare_lease(self.store):
            pass
        before = self.inventory()
        with patch.object(os, "write", side_effect=AssertionError("write")), \
                patch.object(os, "fsync", side_effect=AssertionError("fsync")):
            with r._prepare_lease(self.store, create=False) as prepared, prepared.acquire(timeout=0):
                pass
        self.assertEqual(self.inventory(), before)

    def test_noncreating_prepare_never_repairs_zero_short_coordination_lock(self):
        with r._prepare_lease(self.store):
            pass
        short=self.root/".storage.lock";short.write_bytes(b"")
        before=self.inventory()
        with patch.object(os,"write",side_effect=AssertionError("repair write")), \
                patch.object(os,"fsync",side_effect=AssertionError("repair fsync")):
            self.error("run_store_unavailable",lambda:r._prepare_lease(self.store,create=False))
        self.assertEqual(self.inventory(),before)

    def test_retained_physical_marker_binding_expiry_and_single_use(self):
        with self.retained() as (cap, lease, run):
            cap._check()
            self.assertTrue(lease.active)
            self.assertEqual(r._identity(os.fstat(cap._marker_fd)), cap._marker_identity)
            self.assertEqual(os.fstat(cap._marker_fd).st_nlink, 1)
            self.assertEqual(cap._binding["controller_id"], CONTROLLER)
            for field in ("store_id", "run_id", "launch_nonce", "controller_id"):
                self.error("runtime_conflict", lambda:cap._consume(self.bootstrap(run, **{field:"55555555555545558555555555555555"})))
            cap._consume(self.bootstrap(run))
            cap._authorize_creation()
            self.error("runtime_conflict", cap._authorize_creation)
            self.error("runtime_conflict", lambda:cap._consume(self.bootstrap(run)))
        self.error("runtime_conflict", cap._check)
        self.assertFalse(lease.active)
        with self.assertRaises(OSError):
            os.fstat(cap._marker_fd)

    def test_runtime_requires_registered_claim_and_exact_live_lease(self):
        with r._prepare_lease(self.store) as prepared, prepared.acquire() as lease:
            self.claim()
            self.error("run_conflict", lambda:r._hold_runtime(self.store,self.run.run_id,nonce=NONCE,lease=lease).__enter__())
        self.error("runtime_conflict", lambda:r._hold_runtime(self.store,self.run.run_id,nonce=NONCE,lease=lease).__enter__())
        self.error("runtime_conflict", lambda:r.VerifiedRuntime(None,None,None,None,None,None,None))

    def test_cross_thread_check_never_transfers_lease(self):
        with self.retained() as (cap, _, run):
            failures=[]
            def foreign():
                try:
                    cap._consume(self.bootstrap(run))
                except d.TrainingRunError as error:
                    failures.append(error.code)
            thread=threading.Thread(target=foreign);thread.start();thread.join(5)
            self.assertFalse(thread.is_alive())
            self.assertEqual(failures,["runtime_conflict"])
            self.assertFalse(cap._used)

    def test_retained_marker_bytes_and_hardlink_revalidated(self):
        with self.retained() as (cap, _, _):
            owner=self.root/"data"/self.run.run_id/"owner.json"
            original=owner.read_bytes()
            try:
                owner.write_bytes(b"wrong")
            except PermissionError as error:
                self.assertEqual(sys.platform,"win32")
                self.assertEqual(error.winerror,32)
                self.assertEqual(owner.read_bytes(),original)
            else:
                try:
                    self.error("runtime_conflict", cap._check)
                finally:
                    owner.write_bytes(original)
            cap._check()

    def test_linked_marker_cannot_mint_retained_authority(self):
        with r._prepare_lease(self.store) as prepared,prepared.acquire() as lease:
            run=self.claim()
            marker=r._provision(self.store,run.run_id,nonce=NONCE,lease=lease)
            self.store._register_runtime(run.run_id,expected_revision=run.revision,nonce=NONCE,
                controller_id=CONTROLLER,runtime_identity=marker.to_dict()["directory_identity"])
        owner=self.root/"data"/run.run_id/"owner.json";alias=self.workspace/"marker-alias"
        os.link(owner,alias)
        before=alias.read_bytes()
        try:
            with r._prepare_lease(self.store,create=False) as prepared,prepared.acquire() as lease:
                self.error("unsafe_path",lambda:r._hold_runtime(self.store,run.run_id,nonce=NONCE,lease=lease).__enter__())
                self.assertEqual(alias.read_bytes(),before)
        finally:
            alias.unlink()

    def test_no_short_store_lock_or_transaction_survives_yield(self):
        depth=[0]
        session=s.TrainingRunStore._session
        @contextmanager
        def observed(store, **kwargs):
            with session(store, **kwargs) as connection:
                depth[0]+=1
                try:
                    yield connection
                finally:
                    depth[0]-=1
        with patch.object(s.TrainingRunStore,"_session",observed):
            with self.retained() as (cap, _, _):
                self.assertEqual(depth[0],0)
                cap._check()
                self.assertEqual(depth[0],0)

    def test_native_runtime_directory_pins_or_substitution_fail_closed(self):
        with self.retained() as (cap, _, _):
            directory=self.root/"data"/self.run.run_id
            retired=self.workspace/"retired-runtime"
            if sys.platform=="win32":
                with self.assertRaises(OSError):
                    directory.rename(retired)
            else:
                directory.rename(retired)
                directory.mkdir()
                try:
                    self.error("unsafe_path",cap._check)
                finally:
                    directory.rmdir();retired.rename(directory)
