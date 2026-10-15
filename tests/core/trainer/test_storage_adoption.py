"""Managed snapshot writes use owned project storage without changing sealed bytes."""

from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time
import unittest
from unittest.mock import patch

from core.storage import ApplicationStorage, StorageError
from core.trainer.materialization import materialize_snapshot
from core.trainer.materialized_snapshot import MaterializationError, load_materialized_snapshot
from core.trainer.paths import prepare_training_project, resolve_training_root, snapshot_base, validate_training_root
from tests.core.trainer.test_materialization import SnapshotFixture


CHILD = r'''
import json,os,sys,threading,time
from pathlib import Path
from types import SimpleNamespace
from core.trainer import materialization as engine
from core.trainer.snapshot_spec import snapshot_spec_from_dict
from core.trainer.materialized_snapshot import MaterializationError
request=json.loads(Path(sys.argv[1]).read_bytes())
session=SimpleNamespace(dataset_path=Path(request['dataset']),images=request['images'],labels=['crack'],
                        app_state=object(),_lock=threading.RLock(),can_start_training=False)
def wait(path):
 deadline=time.monotonic()+25
 while not Path(path).exists():
  if time.monotonic()>deadline:raise RuntimeError('test gate timeout')
  time.sleep(.005)
if request.get('gate'):wait(request['gate'])
if request.get('hold'):
 original=engine._materialize
 def hold(*args,**kwargs):
  Path(request['ready']).write_bytes(b'ready')
  wait(request['release'])
  return original(*args,**kwargs)
 engine._materialize=hold
try:
 snapshot=engine.materialize_snapshot(session,snapshot_spec_from_dict(request['spec']))
 print(json.dumps({'code':'ok','snapshot_id':snapshot.manifest.snapshot_id,'spec':snapshot.spec.to_dict()}))
except MaterializationError as exc:
 print(json.dumps({'code':exc.code}))
'''


class StorageAdoptionTests(SnapshotFixture, unittest.TestCase):
    def setUp(self):
        super().setUp()
        self.use_project_storage()
        self.app_root = self.workspace / "app"

    def tree(self, root):
        return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in root.rglob("*") if p.is_file()}

    def managed(self, **kwargs):
        with patch.object(Path, "home", side_effect=AssertionError("real home forbidden")):
            return materialize_snapshot(self.session, self.spec, **kwargs)

    def child(self, name, spec=None, **extra):
        path = self.workspace / (name + ".json")
        path.write_text(json.dumps({"dataset":str(self.dataset),"images":self.images,
                                   "spec":(spec or self.spec).to_dict(),**extra}), encoding="utf-8")
        child = subprocess.Popen([sys.executable,"-B","-c",CHILD,str(path)],
                                 stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
        def cleanup():
            if child.poll() is None:
                child.kill();child.communicate()
        self.addCleanup(cleanup)
        return child

    def result(self, child):
        out,err = child.communicate(timeout=30)
        self.assertEqual(child.returncode,0,err)
        return json.loads(out)

    def wait(self, path):
        deadline = time.monotonic() + 20
        while not path.exists():
            if time.monotonic() > deadline:
                self.fail("writer did not reach test gate")
            time.sleep(.01)

    def test_project_root_and_snapshot_layout(self):
        root = self.app_root / "projects" / "v1" / self.project_storage.scope_id / "trainer"
        self.assertEqual(resolve_training_root(project=self.project_storage),root)
        self.assertFalse(root.exists())
        snapshot = self.managed()
        self.assertEqual(snapshot.path,snapshot_base(root)/snapshot.manifest.snapshot_id)
        self.assertEqual({p.name for p in root.iterdir()},{"snapshots",".storage.lock"})

    def test_no_source_or_output_mutation(self):
        before = self.tree(self.dataset)
        self.managed()
        self.assertEqual(self.tree(self.dataset),before)
        self.assertFalse((self.dataset/"trainer").exists())
        self.assertFalse((self.dataset/".crack-to-label").exists())

    def test_explicit_realization_and_legacy_read_bytes_identical(self):
        legacy = self.workspace / "explicit"
        explicit = materialize_snapshot(self.session,self.spec,root=legacy)
        managed = self.managed()
        self.assertEqual(validate_training_root(legacy),legacy)
        self.assertEqual(load_materialized_snapshot(legacy,explicit.manifest.snapshot_id).manifest,managed.manifest)
        self.assertEqual(self.tree(explicit.path),self.tree(managed.path))
        self.assertEqual(explicit.spec.to_dict(),managed.spec.to_dict())

    def test_legacy_selector_conflict_before_initialization(self):
        other = self.workspace / "fresh-app"
        with patch.dict(os.environ,{"CRACK_TO_LABEL_APP_ROOT":str(other),
                                    "CRACK_TO_LABEL_TRAINING_ROOT":str(self.workspace/"old")}):
            with self.assertRaises(MaterializationError) as caught:
                self.managed()
        self.assertEqual(caught.exception.code,"legacy_training_root_conflict")
        self.assertFalse(other.exists())
        self.assertFalse((self.workspace/"old").exists())

    def test_matching_legacy_selector_cannot_choose_another_root(self):
        with patch.dict(os.environ,{"CRACK_TO_LABEL_TRAINING_ROOT":str(self.storage)}):
            self.assertEqual(self.managed().path.parent,snapshot_base(self.storage))

    def test_wrong_project_or_ambiguous_selectors_rejected(self):
        source = self.workspace / "other-source";source.mkdir()
        other = ApplicationStorage.open(root_override=self.app_root).register_project(source)
        for kwargs in ({"project":other},{"project":self.project_storage,"root":self.storage}):
            with self.assertRaises(MaterializationError) as caught:
                self.managed(**kwargs)
            self.assertEqual(caught.exception.code,"unsafe_path")
        self.assertFalse(self.storage.exists())

    def test_foreign_context_never_invokes_export_or_path_hooks(self):
        calls=[]
        class Foreign:
            def __fspath__(self):calls.append("path");return str(self.storage)
            def to_dict(self):calls.append("export");return {}
        with self.assertRaises(StorageError):resolve_training_root(project=Foreign())
        with self.assertRaises(ValueError):validate_training_root(Foreign())
        self.assertEqual(calls,[])

    def test_offline_owned_context_and_explicit_reader(self):
        snapshot = self.managed()
        shutil.rmtree(self.dataset)
        original = Path.lstat
        def trap(path):
            if path==self.dataset or self.dataset in path.parents:
                raise AssertionError("offline source inspected")
            return original(path)
        with patch.object(Path,"lstat",trap):
            project = ApplicationStorage.open(root_override=self.app_root).open_project(self.project_storage.scope_id)
            self.assertTrue(load_materialized_snapshot(resolve_training_root(project=project),snapshot.manifest.snapshot_id))
        self.assertFalse(self.dataset.exists())

    def test_two_process_distinct_publications_are_sealed(self):
        gate = self.workspace / "go"
        first = self.child("first",gate=str(gate))
        second_spec = replace(self.spec,created_at="2027-01-01T00:00:00Z")
        second = self.child("second",spec=second_spec,gate=str(gate))
        gate.write_bytes(b"go")
        results = [self.result(first),self.result(second)]
        self.assertEqual([r["code"] for r in results],["ok","ok"])
        self.assertNotEqual(results[0]["snapshot_id"],results[1]["snapshot_id"])
        for result in results:
            snapshot = load_materialized_snapshot(self.storage,result["snapshot_id"])
            self.assertEqual(snapshot.spec.to_dict(),result["spec"])
        self.assertEqual(list((snapshot_base(self.storage)/".staging").iterdir()),[])

    def test_busy_writer_does_not_block_sealed_readers_or_delete_foreign_staging(self):
        snapshot = self.managed()
        stage = snapshot_base(self.storage)/".staging"/"foreign-attempt";stage.mkdir()
        sentinel=stage/"keep";sentinel.write_bytes(b"preserve")
        ready,release=self.workspace/"ready",self.workspace/"release"
        holder=self.child("holder",hold=True,ready=str(ready),release=str(release))
        try:
            self.wait(ready)
            self.assertEqual(load_materialized_snapshot(self.storage,snapshot.manifest.snapshot_id).manifest,snapshot.manifest)
            blocked=self.child("blocked",spec=replace(self.spec,created_at="2027-01-01T00:00:00Z"))
            self.assertEqual(self.result(blocked)["code"],"storage_busy")
            self.assertEqual(sentinel.read_bytes(),b"preserve")
        finally:
            release.write_bytes(b"release")
        self.assertEqual(self.result(holder)["code"],"ok")

    def test_trainer_path_import_is_pure(self):
        code = r'''
import os,sqlite3,socket,subprocess,uuid
from contextlib import ExitStack
from unittest.mock import patch
with ExitStack() as stack:
 for name in ('builtins.open','io.open','os.open','os.stat','os.lstat','os.scandir','os.listdir',
              'pathlib.Path.home','os.urandom','uuid.uuid4','socket.socket','sqlite3.connect','subprocess.Popen'):
  stack.enter_context(patch(name,side_effect=AssertionError(name)))
 import core.trainer.paths
 import core.storage
'''
        result=subprocess.run([sys.executable,"-B","-c",code],capture_output=True,text=True)
        self.assertEqual(result.returncode,0,result.stderr)
