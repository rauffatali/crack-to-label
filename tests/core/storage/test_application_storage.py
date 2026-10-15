"""Owned application marker validation, publication and real-process races."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
import uuid
from unittest.mock import patch

from core.storage import ApplicationStorage, ProjectStorage, StorageError
from core.storage import ownership, paths


FIXED_ID = uuid.UUID("11111111-1111-4111-8111-111111111111")


def race(workspace, root, project=None):
    gate = workspace / "gate"
    code = '''
import json,sys,time
from pathlib import Path
from core.storage import ApplicationStorage
gate=Path(sys.argv[2])
deadline=time.monotonic()+20
while not gate.exists():
 if time.monotonic()>deadline:raise RuntimeError('test gate timeout')
 time.sleep(.005)
app=ApplicationStorage.initialize(root_override=sys.argv[1])
value=app.register_project(sys.argv[3]).to_dict() if len(sys.argv)>3 else app.to_dict()
print(json.dumps(value,sort_keys=True))
'''
    args = [sys.executable, "-B", "-c", code, str(root), str(gate)]
    if project is not None:
        args.append(str(project))
    children = [subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) for _ in range(2)]
    try:
        gate.write_bytes(b"ready")
        results = []
        for child in children:
            out, err = child.communicate(timeout=25)
            if child.returncode != 0:
                raise AssertionError(err)
            results.append(json.loads(out))
        return results
    finally:
        for child in children:
            if child.poll() is None:
                child.kill(); child.communicate()


class ApplicationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="ctl-storage-app-")
        self.addCleanup(self.temp.cleanup)
        self.workspace = Path(self.temp.name).resolve()
        self.root = self.workspace / "app"
        self.env = patch.dict(os.environ, {}, clear=False)
        self.env.start(); self.addCleanup(self.env.stop)
        os.environ.pop("CRACK_TO_LABEL_APP_ROOT", None)

    def error(self, code, action):
        with self.assertRaises(StorageError) as caught:
            action()
        self.assertEqual(caught.exception.code, code)
        self.assertEqual(str(caught.exception), str(StorageError(code)))

    def initialize(self):
        return ApplicationStorage.initialize(root_override=self.root, uuid_factory=lambda: FIXED_ID)

    def test_initialize_open_idempotence_and_canonical_marker(self):
        app = self.initialize()
        marker = self.root / "application.json"
        before = marker.read_bytes(), marker.stat().st_mtime_ns
        self.assertEqual(before[0], paths.canonical_json(app.to_dict()))
        self.assertEqual(set(app.to_dict()), {"schema_version", "application_id", "platform", "root_path", "directory_identity"})
        self.assertEqual(app.application_id, FIXED_ID.hex)
        again = ApplicationStorage.initialize(root_override=self.root, uuid_factory=lambda: self.fail("must not mint another identity"))
        self.assertEqual(again, app)
        self.assertEqual(ApplicationStorage.open(root_override=self.root), app)
        self.assertEqual((marker.read_bytes(), marker.stat().st_mtime_ns), before)
        self.assertEqual({p.name for p in self.root.iterdir()}, {"application.json", ".storage.lock"})

    def test_empty_existing_root(self):
        self.root.mkdir()
        self.assertEqual(self.initialize().root, self.root)

    def test_owner_construction_and_defensive_exports(self):
        for cls in (ApplicationStorage, ProjectStorage):
            with self.assertRaises(TypeError): cls()
            with self.assertRaises(TypeError): type("Foreign", (cls,), {})
        app = self.initialize()
        exported = app.to_dict()
        exported["directory_identity"]["inode"] = "0"
        self.assertNotEqual(app.to_dict(), exported)
        self.assertEqual(app.to_json().encode(), (self.root / "application.json").read_bytes())

    def test_open_missing_does_not_create(self):
        self.error("storage_unavailable", lambda: ApplicationStorage.open(root_override=self.root))
        self.assertFalse(self.root.exists())

    def test_foreign_nonempty_root_is_not_modified(self):
        self.root.mkdir(); sentinel = self.root / "foreign"; sentinel.write_bytes(b"preserve")
        self.error("application_binding_mismatch", self.initialize)
        self.assertEqual(list(self.root.iterdir()), [sentinel])
        self.assertEqual(sentinel.read_bytes(), b"preserve")

    def test_partial_root_is_not_repaired(self):
        self.root.mkdir(); (self.root / ".storage.lock").write_bytes(b"\0")
        self.error("storage_unavailable", self.initialize)
        self.assertFalse((self.root / "application.json").exists())

    def test_missing_coordination_file_is_not_repaired(self):
        self.initialize()
        lock = self.root / ".storage.lock"
        lock.unlink()
        self.error("storage_unavailable", lambda:ApplicationStorage.open(root_override=self.root))
        self.error("storage_unavailable", self.initialize)
        self.assertFalse(lock.exists())

    def test_noncallable_uuid_generator_rejected_before_creation(self):
        self.error("invalid_storage_value", lambda:ApplicationStorage.initialize(
            root_override=self.root, uuid_factory=True))
        self.assertFalse(self.root.exists())

    def test_publication_failure_never_acknowledges_marker(self):
        with patch.object(ownership.os, "replace", side_effect=OSError("private path/error")):
            self.error("storage_unavailable", self.initialize)
        self.assertFalse((self.root / "application.json").exists())
        self.assertTrue((self.root / ".application.json.pending").exists())
        self.error("storage_unavailable", self.initialize)

    def test_fsync_failure_never_acknowledges_marker(self):
        with patch.object(ownership.os, "fsync", side_effect=OSError("private disk")):
            self.error("storage_unavailable", self.initialize)
        self.assertFalse((self.root / "application.json").exists())

    def test_moved_and_copied_root_rejected(self):
        self.initialize()
        copied = self.workspace / "copied"; shutil.copytree(self.root, copied)
        self.error("application_binding_mismatch", lambda: ApplicationStorage.open(root_override=copied))
        marker = json.loads((copied / "application.json").read_bytes())
        marker["root_path"] = paths.canonical_path_text(str(copied), paths.platform_name())
        (copied / "application.json").write_bytes(paths.canonical_json(marker))
        self.error("application_binding_mismatch", lambda: ApplicationStorage.open(root_override=copied))
        moved = self.workspace / "moved"; self.root.rename(moved)
        self.error("application_binding_mismatch", lambda: ApplicationStorage.open(root_override=moved))

    def test_context_rechecks_replaced_marker(self):
        app = self.initialize()
        marker = app.to_dict(); marker["application_id"] = uuid.uuid4().hex
        (self.root / "application.json").write_bytes(paths.canonical_json(marker))
        self.error("application_binding_mismatch", lambda: app.open_project("a" * 64))

    def test_marker_shape_negative_corpus(self):
        marker = self.initialize().to_dict()
        cases = [([], "invalid_storage_value"), ({**marker, "extra": 1}, "invalid_storage_value"),
                 ({k:v for k,v in marker.items() if k != "application_id"}, "invalid_storage_value"),
                 ({**marker, "schema_version": True}, "invalid_storage_value"),
                 ({**marker, "schema_version": 2, "extra": 1}, "unsupported_storage_schema"),
                 ({**marker, "application_id": "1" * 32}, "invalid_storage_value"),
                 ({**marker, "application_id": "aaaaaaaaaaaa4aaa8aaaaaaaaaaaaaaa".upper()}, "invalid_storage_value"),
                 ({**marker, "platform": True}, "invalid_storage_value"),
                 ({**marker, "root_path": True}, "invalid_storage_value")]
        for value, code in cases:
            with self.subTest(value=value):
                self.error(code, lambda: ownership.decode_marker(paths.canonical_json(value), "application"))

    def test_physical_identity_negative_corpus(self):
        marker = self.initialize().to_dict()
        for identity in (None, {}, {"platform":"linux","device":1,"inode":"2"},
                         {"platform":"linux","device":"01","inode":"2"},
                         {"platform":"linux","device":"1","inode":"0"},
                         {"platform":"linux","device":"1","inode":str(2**128)},
                         {"platform":"linux","device":"1","inode":"2","extra":False}):
            with self.subTest(identity=identity):
                self.error("invalid_storage_value", lambda: ownership.decode_marker(paths.canonical_json(
                    {**marker,"directory_identity":identity}), "application"))

    def test_marker_encoding_negative_corpus(self):
        encoded = paths.canonical_json(self.initialize().to_dict())
        values = [b"\xef\xbb\xbf"+encoded, b"\xff", encoded+b"\n", b" "+encoded,
                  encoded.replace(b'"schema_version":1',b'"schema_version":1,"schema_version":1'),
                  b"{"+b" "*ownership.APPLICATION_MARKER_LIMIT+b"}",
                  b'{"schema_version":NaN}', b'{"schema_version":1.0}', b"["*100+b"]"*100]
        for value in values:
            self.error("invalid_storage_value", lambda: ownership.decode_marker(value,"application"))

    def test_marker_foreign_values_never_invoke_callbacks(self):
        calls=[]
        class Foreign:
            def __str__(self): calls.append("str"); return "bad"
            def __eq__(self,other): calls.append("eq"); return False
            def to_dict(self): calls.append("export"); return {}
        marker=self.initialize().to_dict()
        for name in marker:
            self.error("invalid_storage_value",lambda:ownership.validate_marker({**marker,name:Foreign()},"application"))
        self.assertEqual(calls,[])

    def test_marker_hardlink_rejected(self):
        self.initialize(); marker=self.root/"application.json"
        os.link(marker,self.workspace/"alias")
        self.error("unsafe_path",lambda:ApplicationStorage.open(root_override=self.root))

    def test_marker_link_rejected_without_reading_target(self):
        self.initialize(); marker=self.root/"application.json"; original=marker.read_bytes(); marker.unlink()
        target=self.workspace/"foreign.json"; target.write_bytes(original)
        try: marker.symlink_to(target)
        except OSError: self.skipTest("Symlink creation is unavailable")
        self.error("unsafe_path",lambda:ApplicationStorage.open(root_override=self.root))
        self.assertEqual(target.read_bytes(),original)

    def test_marker_file_type_rejected(self):
        self.initialize(); marker=self.root/"application.json"; marker.unlink(); marker.mkdir()
        self.error("unsafe_path",lambda:ApplicationStorage.open(root_override=self.root))

    def test_invalid_uuid_generator_has_no_completed_marker(self):
        self.error("invalid_storage_value",lambda:ApplicationStorage.initialize(root_override=self.root,uuid_factory=lambda:True))
        self.assertFalse((self.root/"application.json").exists())

    def test_real_two_process_initialization(self):
        for index in range(5):
            workspace = self.workspace / str(index)
            workspace.mkdir()
            root = workspace / "app"
            first,second=race(workspace,root)
            self.assertEqual(first,second)
            self.assertEqual(ApplicationStorage.open(root_override=root).to_dict(),first)

    def test_real_waiter_overtakes_lock_creator(self):
        ready = self.workspace / "ready"
        release = self.workspace / "release"
        code = '''
import json,sys,time
from pathlib import Path
from core.storage import ApplicationStorage,ownership
root,ready,release=map(Path,sys.argv[1:])
original=ownership.os.open
def delayed(path,flags,*args,**kwargs):
 fd=original(path,flags,*args,**kwargs)
 if Path(path)==root/'.storage.lock' and flags & ownership.os.O_CREAT:
  ready.write_bytes(b'ready')
  deadline=time.monotonic()+15
  while not release.exists():
   if time.monotonic()>deadline:raise RuntimeError('gate timeout')
   time.sleep(.005)
 return fd
ownership.os.open=delayed
print(json.dumps(ApplicationStorage.initialize(root_override=root).to_dict()))
'''
        child = subprocess.Popen([sys.executable,"-B","-c",code,str(self.root),str(ready),str(release)],
                                 stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
        try:
            import time
            deadline = time.monotonic() + 15
            while not ready.exists():
                if time.monotonic() > deadline:
                    self.fail("creator did not reach gate")
                time.sleep(.005)
            original_sleep = time.sleep
            def release_creator(seconds):
                release.write_bytes(b'release')
                original_sleep(seconds)
            from core.storage import application_storage
            with patch.object(application_storage.time,"sleep",release_creator):
                app = ApplicationStorage.initialize(root_override=self.root)
            out,err = child.communicate(timeout=15)
            self.assertEqual(child.returncode,0,err)
            self.assertEqual(json.loads(out),app.to_dict())
        finally:
            if child.poll() is None:
                child.kill();child.communicate()

    def test_real_process_busy_timeout(self):
        self.initialize()
        code='''
import sys
from pathlib import Path
from core.storage.ownership import initialization_lock
with initialization_lock(Path(sys.argv[1])):
 print('locked',flush=True)
 sys.stdin.readline()
'''
        child=subprocess.Popen([sys.executable,"-B","-c",code,str(self.root)],stdin=subprocess.PIPE,
                               stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
        try:
            self.assertEqual(child.stdout.readline().strip(),"locked")
            self.error("storage_busy",self.initialize)
        finally:
            child.communicate("release\n",timeout=10)
        self.assertEqual(child.returncode,0)

    def test_coordination_close_error_is_safe(self):
        self.initialize()
        original = ownership.os.close
        def fail_close(fd):
            original(fd)
            raise OSError("private OS detail")
        with patch.object(ownership.os,"close",fail_close):
            self.error("storage_unavailable",self.initialize)

    @unittest.skipUnless(os.name != "nt", "POSIX permission fixture")
    def test_private_posix_permissions(self):
        self.initialize()
        self.assertEqual(self.root.stat().st_mode & 0o777,0o700)
        self.assertEqual((self.root/"application.json").stat().st_mode & 0o777,0o600)
