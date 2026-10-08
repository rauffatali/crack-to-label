from __future__ import annotations

from dataclasses import FrozenInstanceError
import hashlib
import json
import os
from pathlib import Path
import stat
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from core.trainer import checkpoint_identity as engine
from gui.web.backend.services.custom_model_uploads import resolve_managed_checkpoint_reference


GOLDEN_BYTES = b"opaque checkpoint golden\x00\xff\n"
GOLDEN_SHA = "3973ee265897cf092c038030d8d351cbdf8069330a82693efd7db06b3f985201"
GOLDEN_DIGEST = "37ce4cd1761dad040f5a87c69aad063b899ed5b2d393a73adae477639c174b05"


class CheckpointFixture:
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.reference = "managed:" + "1" * 32 + ".pt"
        self.path = self.root / self.reference.removeprefix("managed:")
        self.path.write_bytes(GOLDEN_BYTES)

    def resolve(self, reference):
        return resolve_managed_checkpoint_reference(reference, self.root)

    def identify(self, reference=None, resolver=None):
        return engine.identify_managed_checkpoint(
            self.reference if reference is None else reference,
            resolve_reference=self.resolve if resolver is None else resolver)

    def error(self, action, code):
        with self.assertRaises(engine.CheckpointIdentityError) as caught:
            action()
        self.assertEqual(caught.exception.code, code)
        self.assertNotIn(str(self.root), str(caught.exception))


class ManagedCheckpointIdentityTests(CheckpointFixture, unittest.TestCase):
    def test_golden_independent_standard_library(self):
        sha = hashlib.sha256(GOLDEN_BYTES).hexdigest()
        payload = {"domain": "trainer_managed_checkpoint_content_identity_v1",
                   "schema_version": 1, "artifact_kind": "opaque_checkpoint_file",
                   "byte_count": 27, "sha256": sha}
        descriptor = hashlib.sha256(json.dumps(payload, ensure_ascii=False, allow_nan=False,
                                              sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
        self.assertEqual(sha, GOLDEN_SHA)
        self.assertEqual(descriptor, GOLDEN_DIGEST)
        identity = self.identify()
        self.assertEqual(identity.byte_count, 27)
        self.assertEqual(identity.sha256, GOLDEN_SHA)
        self.assertEqual(identity.checkpoint_content_digest, GOLDEN_DIGEST)
        self.assertEqual(identity.checkpoint_content_id, GOLDEN_DIGEST)

    def test_repeat_same_bytes(self):
        self.assertEqual(self.identify(), self.identify())

    def test_different_bytes_same_length(self):
        before = self.identify()
        self.path.write_bytes(b"x" * len(GOLDEN_BYTES))
        after = self.identify()
        self.assertEqual(before.byte_count, after.byte_count)
        self.assertNotEqual(before.sha256, after.sha256)
        self.assertNotEqual(before.checkpoint_content_id, after.checkpoint_content_id)

    def test_different_byte_count_descriptor(self):
        value = self.identify().to_dict()
        value["byte_count"] += 1
        self.error(lambda: engine.checkpoint_identity_from_dict(value), "checkpoint_identity_digest_mismatch")

    def test_reference_and_extension_excluded(self):
        other = "managed:" + "2" * 32 + ".pth"
        (self.root / other.removeprefix("managed:")).write_bytes(GOLDEN_BYTES)
        self.assertEqual(self.identify(), self.identify(other))
        self.assertEqual(set(self.identify().to_dict()), engine._FIELDS)
        self.assertNotIn("managed:", json.dumps(self.identify().to_dict()))

    def test_mtime_excluded(self):
        before = self.identify()
        os.utime(self.path, ns=(1_000_000_000, 2_000_000_000))
        self.assertEqual(before, self.identify())

    def test_empty_file(self):
        self.path.write_bytes(b"")
        identity = self.identify()
        self.assertEqual(identity.byte_count, 0)
        self.assertEqual(identity.sha256, hashlib.sha256(b"").hexdigest())
        self.assertEqual(engine.checkpoint_identity_from_dict(identity.to_dict()), identity)

    def test_frozen_and_canonical_sha(self):
        identity = self.identify()
        with self.assertRaises(FrozenInstanceError):
            identity.byte_count = 8
        self.assertRegex(identity.sha256, r"^[0-9a-f]{64}$")
        self.assertEqual(identity.checkpoint_content_id, identity.checkpoint_content_digest)

    def test_round_trip_without_file_access(self):
        identity = self.identify()
        with patch.object(engine.os, "open", side_effect=AssertionError("Decoder must be inert")):
            self.assertEqual(engine.checkpoint_identity_from_dict(identity.to_dict()), identity)
            self.assertEqual(engine.checkpoint_identity_from_json(engine.canonical_json(identity.to_dict())), identity)

    def invalid_field(self, key, values, code="invalid_checkpoint_identity"):
        for value in values:
            with self.subTest(key=key, value=value):
                data = self.identify().to_dict()
                data[key] = value
                self.error(lambda: engine.checkpoint_identity_from_dict(data), code)

    def test_missing_fields(self):
        for key in engine._FIELDS:
            data = self.identify().to_dict()
            del data[key]
            self.error(lambda: engine.checkpoint_identity_from_dict(data), "invalid_checkpoint_identity")

    def test_extra_field(self):
        data = {**self.identify().to_dict(), "managed_reference": self.reference}
        self.error(lambda: engine.checkpoint_identity_from_dict(data), "invalid_checkpoint_identity")

    def test_wrong_container(self):
        for value in (None, [], "identity", 1, True):
            self.error(lambda: engine.checkpoint_identity_from_dict(value), "invalid_checkpoint_identity")

    def test_unsupported_schema(self):
        self.invalid_field("schema_version", [0, 2, -1], "unsupported_checkpoint_identity_schema")

    def test_schema_primitive_types(self):
        self.invalid_field("schema_version", [True, 1.0, "1", None])

    def test_artifact_kind(self):
        self.invalid_field("artifact_kind", ["weights", "opaque_file", None, 1])

    def test_byte_count_primitive_types_and_negative(self):
        self.invalid_field("byte_count", [True, False, 27.0, "27", -1, None, float("nan"), float("inf")])

    def test_sha_format(self):
        self.invalid_field("sha256", [GOLDEN_SHA.upper(), "a" * 63, "a" * 65, "g" * 64,
                                      GOLDEN_SHA + "\n", None, 42])

    def test_id_and_digest_format(self):
        for key in ("checkpoint_content_id", "checkpoint_content_digest"):
            self.invalid_field(key, ["a" * 63, "G" * 64, GOLDEN_DIGEST + "\n", None, 42])

    def test_digest_and_id_mismatch(self):
        for key in ("checkpoint_content_id", "checkpoint_content_digest", "sha256"):
            self.invalid_field(key, ["0" * 64], "checkpoint_identity_digest_mismatch")

    def test_duplicate_json_keys(self):
        raw = json.dumps(self.identify().to_dict())
        self.error(lambda: engine.checkpoint_identity_from_json(raw[:-1] + ',"byte_count":27}'),
                   "invalid_checkpoint_identity")

    def test_malformed_json_and_nonfinite(self):
        for raw in ("{", b"\xff", "null", "[]", '{"byte_count":NaN}', '{"byte_count":Infinity}',
                    '{"byte_count":-Infinity}', "[" * 2000,
                    json.dumps(self.identify().to_dict()).encode("utf-16")):
            self.error(lambda: engine.checkpoint_identity_from_json(raw), "invalid_checkpoint_identity")

    def test_numeric_overflow(self):
        raw = json.dumps(self.identify().to_dict()).replace('"byte_count": 27', '"byte_count": 1e400')
        self.error(lambda: engine.checkpoint_identity_from_json(raw), "invalid_checkpoint_identity")
        data = self.identify().to_dict()
        data["byte_count"] = 10 ** 5000
        self.error(lambda: engine.checkpoint_identity_from_dict(data), "invalid_checkpoint_identity")

    def test_large_file_bounded_streaming(self):
        payload = b"abcdef\x00\xff" * (engine.CHUNK_BYTES // 2)
        self.path.write_bytes(payload)
        requests = []
        original = engine.os.fdopen

        class BoundedReader:
            def __init__(self, stream):
                self.stream = stream
            def __enter__(self):
                return self
            def __exit__(self, *args):
                self.stream.close()
            def fileno(self):
                return self.stream.fileno()
            def read(self, size):
                requests.append(size)
                if not 0 < size <= engine.CHUNK_BYTES:
                    raise AssertionError("Unbounded read")
                return self.stream.read(size)

        with patch.object(engine.os, "fdopen", side_effect=lambda *a: BoundedReader(original(*a))):
            identity = self.identify()
        self.assertGreater(len(requests), 3)
        self.assertEqual(identity.byte_count, len(payload))
        self.assertEqual(identity.sha256, hashlib.sha256(payload).hexdigest())

    def test_streamed_count_must_match_metadata(self):
        original = engine.os.fdopen

        class ShortReader:
            def __init__(self, stream):
                self.stream = stream
            def __enter__(self):
                return self
            def __exit__(self, *args):
                self.stream.close()
            def fileno(self):
                return self.stream.fileno()
            def read(self, size):
                self.stream.read(size)
                return b""

        with patch.object(engine.os, "fdopen", side_effect=lambda *a: ShortReader(original(*a))):
            self.error(self.identify, "checkpoint_changed_during_identity")

    def test_invalid_reference_and_traversal(self):
        for reference in ("unknown", str(self.path), "managed:../outside.pt", "managed:" + "A" * 32 + ".pt",
                          "managed:" + "1" * 32 + ".onnx", self.reference + "\n", " " + self.reference,
                          None, 42, "managed:" + "1" * 32 + ".pt/../file"):
            self.error(lambda: self.identify(reference, resolver=self.resolve) if reference is not None
                       else self.resolve(None), "invalid_checkpoint_reference")

    def test_missing_file(self):
        self.error(lambda: self.identify("managed:" + "f" * 32 + ".pt"), "checkpoint_not_found")

    def test_directory_target(self):
        self.path.unlink()
        self.path.mkdir()
        self.error(self.identify, "checkpoint_not_regular_file")

    def test_symlink_escape_inspection(self):
        original = Path.lstat
        def inspect(path, *args, **kwargs):
            if path == self.path:
                return SimpleNamespace(st_mode=stat.S_IFLNK | 0o777, st_file_attributes=0)
            return original(path, *args, **kwargs)
        with patch.object(Path, "lstat", inspect):
            self.error(self.identify, "unsafe_path")

    def test_junction_reparse_ancestor_inspection(self):
        original = Path.lstat
        def inspect(path, *args, **kwargs):
            if path == self.root:
                return SimpleNamespace(st_mode=stat.S_IFDIR | 0o777, st_file_attributes=0x400)
            return original(path, *args, **kwargs)
        with patch.object(Path, "lstat", inspect):
            self.error(self.identify, "unsafe_path")

    def test_nonregular_target(self):
        original = Path.lstat
        def inspect(path, *args, **kwargs):
            if path == self.path:
                return SimpleNamespace(st_mode=stat.S_IFIFO | 0o600, st_file_attributes=0)
            return original(path, *args, **kwargs)
        with patch.object(Path, "lstat", inspect):
            self.error(self.identify, "checkpoint_not_regular_file")

    def test_inspection_failure(self):
        with patch.object(Path, "lstat", side_effect=PermissionError("private filesystem detail")):
            self.error(self.identify, "unsafe_path")

    def test_relative_root_rejected(self):
        self.error(lambda: resolve_managed_checkpoint_reference(self.reference, Path("relative")), "unsafe_path")

    def test_unreadable_open(self):
        with patch.object(engine.os, "open", side_effect=PermissionError(str(self.path))):
            self.error(self.identify, "checkpoint_unreadable")

    def race_during_read(self, mutation):
        self.path.write_bytes(b"a" * (engine.CHUNK_BYTES * 2 + 3))
        original = engine.os.fdopen
        target = self.path

        class MutatingReader:
            def __init__(self, stream):
                self.stream, self.done = stream, False
            def __enter__(self):
                return self
            def __exit__(self, *args):
                self.stream.close()
            def fileno(self):
                return self.stream.fileno()
            def read(self, size):
                result = self.stream.read(size)
                if not self.done:
                    self.done = True
                    mutation(target)
                return result

        with patch.object(engine.os, "fdopen", side_effect=lambda *a: MutatingReader(original(*a))):
            self.error(self.identify, "checkpoint_changed_during_identity")

    def test_mutation_during_hash(self):
        def mutate(path):
            before = path.stat()
            with path.open("r+b") as stream:
                stream.write(b"b")
            os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns + 1_000_000_000))
        self.race_during_read(mutate)

    def test_truncation_during_hash(self):
        self.race_during_read(lambda path: path.write_bytes(b"short"))

    def test_growth_during_hash(self):
        def grow(path):
            with path.open("ab") as stream:
                stream.write(b"grown")
        self.race_during_read(grow)

    def test_replacement_between_check_and_open(self):
        other = self.root / ("3" * 32 + ".pt")
        other.write_bytes(GOLDEN_BYTES)
        original = engine.os.open
        with patch.object(engine.os, "open", side_effect=lambda path, flags: original(other, flags)):
            self.error(self.identify, "checkpoint_changed_during_identity")

    def test_replacement_after_open(self):
        original_lstat, original_fdopen = Path.lstat, engine.os.fdopen
        replaced = False
        def inspect(path, *args, **kwargs):
            info = original_lstat(path, *args, **kwargs)
            if replaced and path == self.path:
                return SimpleNamespace(st_dev=info.st_dev, st_ino=info.st_ino + 1,
                                       st_mode=info.st_mode, st_size=info.st_size,
                                       st_mtime_ns=info.st_mtime_ns, st_ctime_ns=info.st_ctime_ns,
                                       st_file_attributes=0)
            return info
        def opened(*args):
            nonlocal replaced
            stream = original_fdopen(*args)
            replaced = True
            return stream
        with patch.object(Path, "lstat", inspect), patch.object(engine.os, "fdopen", side_effect=opened):
            self.error(self.identify, "checkpoint_changed_during_identity")

    def test_fdopen_failure_closes_descriptor(self):
        original_close = engine.os.close
        with patch.object(engine.os, "fdopen", side_effect=OSError("Cannot wrap handle")), \
             patch.object(engine.os, "close", wraps=original_close) as close:
            self.error(self.identify, "checkpoint_unreadable")
        close.assert_called_once()

    def final_race(self, mutation):
        calls = 0
        def resolve(reference):
            nonlocal calls
            calls += 1
            if calls == 2:
                mutation()
            return self.resolve(reference)
        self.error(lambda: self.identify(resolver=resolve), "checkpoint_changed_during_identity")

    def test_mutation_before_final_validation(self):
        self.final_race(lambda: self.path.write_bytes(b"changed"))

    def test_replacement_before_final_validation(self):
        other = self.root / ("4" * 32 + ".pt")
        other.write_bytes(GOLDEN_BYTES)
        calls = 0
        def resolve(reference):
            nonlocal calls
            calls += 1
            return self.resolve(reference) if calls == 1 else other
        self.error(lambda: self.identify(resolver=resolve), "checkpoint_changed_during_identity")

    def test_disappearance_before_final_validation(self):
        calls = 0
        def resolve(reference):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise engine.CheckpointIdentityError("checkpoint_not_found", "Gone")
            return self.resolve(reference)
        self.error(lambda: self.identify(resolver=resolve), "checkpoint_changed_during_identity")

    def test_path_becomes_alias_before_final_validation(self):
        calls = 0
        def resolve(reference):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise engine.CheckpointIdentityError("unsafe_path", "Aliased")
            return self.resolve(reference)
        self.error(lambda: self.identify(resolver=resolve), "checkpoint_changed_during_identity")

    def test_disappearance_between_resolve_and_open(self):
        with patch.object(engine.os, "open", side_effect=FileNotFoundError(str(self.path))):
            self.error(self.identify, "checkpoint_changed_during_identity")

    def test_read_error(self):
        with patch.object(engine.os, "fstat", side_effect=OSError(str(self.path))):
            self.error(self.identify, "checkpoint_unreadable")

    def test_read_only_open_and_no_file_mutation(self):
        original = engine.os.open
        before = self.path.stat()
        def read_only(path, flags):
            self.assertEqual(flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC), 0)
            for option in ("O_NOFOLLOW", "O_NONBLOCK"):
                value = getattr(os, option, 0)
                self.assertEqual(flags & value, value)
            return original(path, flags)
        with patch.object(engine.os, "open", side_effect=read_only):
            self.identify()
        after = self.path.stat()
        self.assertEqual(before.st_size, after.st_size)
        self.assertEqual(before.st_mtime_ns, after.st_mtime_ns)
        self.assertEqual(self.path.read_bytes(), GOLDEN_BYTES)
        self.assertEqual(list(self.root.iterdir()), [self.path])

    def late_handle_race(self, stage, *, mutation="same_size", restore_mtime=True):
        original_lstat, original_fstat = Path.lstat, engine.os.fstat
        original_binding = engine._binding_state
        initial = self.path.lstat()
        creation_ctime = initial.st_ctime_ns
        handle_ctime = creation_ctime + 1000
        changed = False
        resolved_final = False
        resolution_count = 0
        final_path_sample = None
        handles = []

        def snapshot(info, ctime):
            return SimpleNamespace(st_dev=info.st_dev, st_ino=info.st_ino,
                                   st_mode=info.st_mode, st_size=info.st_size,
                                   st_mtime_ns=info.st_mtime_ns, st_ctime_ns=ctime,
                                   st_file_attributes=getattr(info, "st_file_attributes", 0))

        def mutate():
            nonlocal changed
            if changed:
                return
            changed = True
            size = len(GOLDEN_BYTES) + (1 if mutation == "grow" else -1 if mutation == "truncate" else 0)
            self.path.write_bytes(b"x" * size)
            os.utime(self.path, ns=(initial.st_atime_ns,
                     initial.st_mtime_ns if restore_mtime else initial.st_mtime_ns + 1_000_000_000))

        def path_stat(path, *args, **kwargs):
            nonlocal final_path_sample
            info = original_lstat(path, *args, **kwargs)
            if path != self.path:
                return info
            info = snapshot(info, creation_ctime)
            if resolved_final:
                final_path_sample = info
                if stage == "after_final_path_stat":
                    mutate()
            return info

        def handle_stat(descriptor):
            handles.append(descriptor)
            info = snapshot(original_fstat(descriptor), handle_ctime + (1000 if changed else 0))
            if len(handles) == 2 and stage == "after_post_hash_stat":
                mutate()
            if len(handles) == 3 and stage == "final_handle_error":
                raise PermissionError("Final handle cannot be inspected")
            return info

        def resolve(reference):
            nonlocal resolution_count, resolved_final
            resolution_count += 1
            path = self.resolve(reference)
            resolved_final = resolution_count == 2
            return path

        def binding_state(info):
            if stage == "before_final_path_comparison" and info is final_path_sample:
                mutate()
            return original_binding(info)

        with patch.object(Path, "lstat", path_stat), \
             patch.object(engine.os, "fstat", side_effect=handle_stat), \
             patch.object(engine, "_binding_state", side_effect=binding_state):
            if stage == "none":
                identity = self.identify(resolver=resolve)
                self.assertEqual(identity.sha256, GOLDEN_SHA)
                self.assertEqual(identity.checkpoint_content_digest, GOLDEN_DIGEST)
                self.assertEqual(len(handles), 3)
                self.assertEqual(len(set(handles)), 1)
                self.assertNotEqual(creation_ctime, handle_ctime)
            else:
                self.error(lambda: self.identify(resolver=resolve),
                           "checkpoint_unreadable" if stage == "final_handle_error"
                           else "checkpoint_changed_during_identity")

    def test_windows_restored_mtime_after_post_hash_stat(self):
        self.late_handle_race("after_post_hash_stat")

    def test_restored_mtime_after_final_path_stat(self):
        self.late_handle_race("after_final_path_stat")

    def test_restored_mtime_before_final_path_comparison(self):
        self.late_handle_race("before_final_path_comparison")

    def test_ordinary_late_mutation(self):
        self.late_handle_race("after_final_path_stat", restore_mtime=False)

    def test_late_growth_and_truncation(self):
        for mutation in ("grow", "truncate"):
            with self.subTest(mutation=mutation):
                self.path.write_bytes(GOLDEN_BYTES)
                self.late_handle_race("after_final_path_stat", mutation=mutation)

    def test_windows_ctime_channels_and_same_final_handle(self):
        self.late_handle_race("none")

    def test_final_handle_inspection_error(self):
        self.late_handle_race("final_handle_error")
