"""Scope-bound registration and offline reopening never write source projects."""

import json
from contextlib import contextmanager
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from core.storage import ApplicationStorage, StorageError
from core.storage import ownership, paths
from tests.core.storage.test_application_storage import race


class ProjectTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(prefix="ctl-storage-project-")
        self.addCleanup(self.temp.cleanup)
        self.workspace=Path(self.temp.name).resolve()
        self.root=self.workspace/"app"
        self.source=self.workspace/"source";self.source.mkdir()
        self.env=patch.dict(os.environ,{},clear=False)
        self.env.start();self.addCleanup(self.env.stop)
        os.environ.pop("CRACK_TO_LABEL_APP_ROOT",None)
        self.app=ApplicationStorage.initialize(root_override=self.root)

    def error(self,code,action):
        with self.assertRaises(StorageError) as caught: action()
        self.assertEqual(caught.exception.code,code)
        self.assertEqual(str(caught.exception),str(StorageError(code)))

    def test_register_open_roundtrip_and_no_source_writes(self):
        sentinel=self.source/"annotation.txt";sentinel.write_bytes(b"preserve")
        before=sentinel.read_bytes(),self.source.stat().st_mtime_ns
        project=self.app.register_project(self.source)
        self.assertEqual(set(project.to_dict()),{"schema_version","application_id","scope_id","platform","project_root"})
        self.assertEqual(project.root,self.root/"projects"/"v1"/project.scope_id)
        self.assertEqual(project.project_root,self.source)
        self.assertEqual(self.app.open_project(project.scope_id),project)
        self.assertEqual((project.root/"project.json").read_bytes(),project.to_json().encode())
        exported=project.to_dict();exported["project_root"]="/changed"
        self.assertNotEqual(project.to_dict(),exported)
        self.assertEqual(list(self.source.iterdir()),[sentinel])
        self.assertEqual((sentinel.read_bytes(),self.source.stat().st_mtime_ns),before)
        self.assertEqual({p.name for p in project.root.iterdir()},{"project.json"})

    def test_provider_destination_is_noncreating_and_revalidates_project(self):
        from core.trainer import provider_dataset_publication as publication
        project = self.app.register_project(self.source)
        with self.assertRaises(publication.PublicationError):
            project.provider_dataset_destination()
        self.assertFalse(project.trainer_root.exists())
        project.trainer_root.mkdir()
        capability = project.provider_dataset_destination()
        self.assertEqual(publication.validate_destination(capability), project)
        self.assertEqual(list(project.trainer_root.iterdir()), [])
        marker = project.root / "project.json"
        marker.write_bytes(b"foreign")
        with self.assertRaises(publication.PublicationError):
            publication.validate_destination(capability)

    def test_repeated_registration_does_not_rewrite(self):
        project=self.app.register_project(self.source);marker=project.root/"project.json"
        before=marker.read_bytes(),marker.stat().st_mtime_ns
        self.assertEqual(self.app.register_project(self.source),project)
        self.assertEqual((marker.read_bytes(),marker.stat().st_mtime_ns),before)

    def test_scope_independent_of_application_root_and_uuid(self):
        a=self.app.register_project(self.source)
        other=ApplicationStorage.initialize(root_override=self.workspace/"other")
        b=other.register_project(self.source)
        self.assertNotEqual(self.app.application_id,other.application_id)
        self.assertEqual(a.scope_id,b.scope_id)

    def test_same_basename_different_path(self):
        other=self.workspace/"nested"/"source";other.mkdir(parents=True)
        self.assertNotEqual(self.app.register_project(self.source).scope_id,self.app.register_project(other).scope_id)

    def test_offline_open_does_not_stat_or_recreate_source(self):
        project=self.app.register_project(self.source);shutil.rmtree(self.source)
        original=Path.lstat
        def trap(path):
            if path==self.source or self.source in path.parents: raise AssertionError("source stat")
            return original(path)
        with patch.object(Path,"lstat",trap):
            reopened=self.app.open_project(project.scope_id)
            self.assertEqual(reopened.project_root,self.source)
        self.assertFalse(self.source.exists())

    def test_renamed_source_history_still_opens(self):
        project=self.app.register_project(self.source);renamed=self.workspace/"renamed";self.source.rename(renamed)
        self.assertEqual(self.app.open_project(project.scope_id).project_root,self.source)
        self.assertNotEqual(self.app.register_project(renamed).scope_id,project.scope_id)

    def test_unknown_scope_no_discovery_or_creation(self):
        with patch.object(Path,"iterdir",side_effect=AssertionError("no project discovery")):
            self.error("project_not_found",lambda:self.app.open_project("a"*64))
        self.assertFalse((self.root/"projects").exists())

    def test_invalid_scope_precedes_filesystem(self):
        with patch.object(paths,"inspect_path",side_effect=AssertionError("no path access")):
            for scope in (True,None,"../bad","A"*64,"a"*63):
                self.error("invalid_storage_value",lambda:self.app.open_project(scope))

    def test_overlap_both_directions_no_registration(self):
        self.error("unsafe_path",lambda:self.app.register_project(self.workspace))
        child=self.root/"inside";child.mkdir()
        self.error("unsafe_path",lambda:self.app.register_project(child))
        self.assertFalse((self.root/"projects").exists())

    def test_unavailable_source(self):
        self.error("storage_unavailable",lambda:self.app.register_project(self.workspace/"missing"))
        self.assertFalse((self.root/"projects").exists())

    def test_foreign_project_directory_is_not_adopted(self):
        scope=paths.project_scope_id(paths.canonical_path_text(str(self.source),paths.platform_name()),paths.platform_name())
        target=self.root/"projects"/"v1"/scope;target.mkdir(parents=True)
        sentinel=target/"foreign";sentinel.write_bytes(b"preserve")
        self.error("project_scope_mismatch",lambda:self.app.register_project(self.source))
        self.assertEqual(list(target.iterdir()),[sentinel])

    def test_conflicting_application_binding(self):
        project=self.app.register_project(self.source);marker=project.to_dict()
        marker["application_id"]="11111111111141118111111111111111"
        (project.root/"project.json").write_bytes(paths.canonical_json(marker))
        self.error("project_scope_mismatch",lambda:self.app.open_project(project.scope_id))
        self.error("project_scope_mismatch",lambda:self.app.register_project(self.source))

    def test_project_marker_scope_mismatch(self):
        project=self.app.register_project(self.source);marker=project.to_dict();marker["scope_id"]="a"*64
        (project.root/"project.json").write_bytes(paths.canonical_json(marker))
        self.error("project_scope_mismatch",lambda:self.app.open_project(project.scope_id))

    def test_project_marker_strict_corpus(self):
        project=self.app.register_project(self.source);marker=project.to_dict()
        for value,code in (({**marker,"extra":None},"invalid_storage_value"),
                           ({**marker,"schema_version":False},"invalid_storage_value"),
                           ({**marker,"schema_version":2},"unsupported_storage_schema"),
                           ({**marker,"scope_id":True},"invalid_storage_value"),
                           ({**marker,"project_root":False},"invalid_storage_value")):
            self.error(code,lambda:ownership.decode_marker(paths.canonical_json(value),"project"))
        encoded=paths.canonical_json(marker)
        for value in (encoded+b"\n",b"\xff",b"\xef\xbb\xbf"+encoded,
                      encoded.replace(b'"schema_version":1',b'"schema_version":1,"schema_version":1'),
                      b" "*(ownership.PROJECT_MARKER_LIMIT+1)):
            self.error("invalid_storage_value",lambda:ownership.decode_marker(value,"project"))

    def test_project_publication_failure_is_not_adopted(self):
        with patch.object(ownership.os,"replace",side_effect=OSError("private")):
            self.error("storage_unavailable",lambda:self.app.register_project(self.source))
        self.error("project_scope_mismatch",lambda:self.app.register_project(self.source))
        self.assertEqual(list(self.source.iterdir()),[])

    def test_real_two_process_registration(self):
        first,second=race(self.workspace,self.root,self.source)
        self.assertEqual(first,second)
        self.assertEqual(self.app.open_project(first["scope_id"]).to_dict(),first)

    def test_source_sentinel_does_not_coerce(self):
        calls=[]
        class Foreign:
            def __fspath__(self): calls.append("path");return str(self.source)
            def __str__(self): calls.append("str");return "bad"
        self.error("invalid_storage_value",lambda:self.app.register_project(Foreign()))
        self.assertEqual(calls,[])

    def test_source_replaced_while_waiting_is_rejected(self):
        @contextmanager
        def replace_source(*args, **kwargs):
            self.source.rename(self.workspace / "original")
            self.source.mkdir()
            yield
        with patch.object(ownership, "initialization_lock", replace_source):
            self.error("project_scope_mismatch", lambda:self.app.register_project(self.source))
        self.assertFalse((self.root / "projects").exists())

    def test_project_directory_junction_rejected(self):
        if os.name != "nt":
            self.skipTest("Windows junction fixture")
        import subprocess
        project = self.app.register_project(self.source)
        target = self.workspace / "foreign-project"
        project.root.rename(target)
        result = subprocess.run(["cmd", "/c", "mklink", "/J", str(project.root), str(target)],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        try:
            self.error("unsafe_path", lambda:self.app.open_project(project.scope_id))
        finally:
            project.root.rmdir()

    def test_project_marker_link_rejected(self):
        project=self.app.register_project(self.source);marker=project.root/"project.json"
        target=self.workspace/"foreign.json";target.write_bytes(marker.read_bytes());marker.unlink()
        try:marker.symlink_to(target)
        except OSError:self.skipTest("Symlink creation is unavailable")
        self.error("unsafe_path",lambda:self.app.open_project(project.scope_id))
