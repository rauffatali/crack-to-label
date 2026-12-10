"""Retained reservations, durable resource charging and immutable commit visibility."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
import hashlib
import json
import multiprocessing
import os
import sys
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

from core.storage import ApplicationStorage
from core.trainer import provider_dataset_publication as p


def publish_child(root, scope, identifier, ready, start, results):
    try:
        project = ApplicationStorage.open(root_override=root).open_project(scope)
        destination = project.provider_dataset_destination()
        ready.put(True)
        if not start.wait(15):
            raise RuntimeError("fixture start timeout")
        p.publish(destination, identifier, provenance={}, assets=(("data.txt", b"fixture"),))
        results.put("committed")
    except p.PublicationError as error:
        results.put(error.code)
    except BaseException as error:
        results.put(type(error).__name__)


class PublicationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="ctl-provider-budget-")
        self.addCleanup(self.temp.cleanup)
        self.workspace = Path(self.temp.name).resolve()
        self.root = self.workspace / "app"
        self.source = self.workspace / "source"
        self.source.mkdir()
        env = patch.dict(os.environ, {"CRACK_TO_LABEL_APP_ROOT": str(self.root)})
        env.start(); self.addCleanup(env.stop)
        app = ApplicationStorage.initialize(root_override=self.root)
        self.project = app.register_project(self.source)
        self.project.trainer_root.mkdir()
        self.destination = self.project.provider_dataset_destination()
        self.base = self.project.trainer_root / "provider_datasets" / "v1" / "ultralytics"
        self.sentinel = self.workspace / "sentinel"
        self.sentinel.write_bytes(b"preserve")
        self.addCleanup(lambda: self.assertEqual(self.sentinel.read_bytes(), b"preserve"))

    def publish(self, number=1, assets=(("data.txt", b"fixture"),)):
        return p.publish(self.destination, f"{number:064x}", provenance={}, assets=assets)

    def error(self, code, action):
        with self.assertRaises(p.PublicationError) as caught:
            action()
        self.assertEqual(caught.exception.code, code)

    def test_local_research_commits_six_hundred_image_label_pairs(self):
        from core.trainer import training_capacity as capacity
        assets = tuple((f"{index:064x}.{ext}", b"fixture")
                       for index in range(600) for ext in ("png", "txt"))
        self.error("invalid_assets", lambda: p.publish(
            self.destination, "a"*64, provenance={}, assets=assets, research=True))
        result = p.publish(self.destination, "b"*64, provenance={}, assets=assets,
                           research="local", include_assets=False)
        self.assertEqual(len(json.loads(result.manifest)["files"]), 1200)
        self.assertEqual(p.read_publication(self.destination, result.publication_id,
                                           include_assets=False), result)
        accounting = p.diagnose(self.destination)
        self.assertEqual(accounting["charged_bytes"], accounting["observed_bytes"])
        self.assertLess(accounting["charged_bytes"], capacity.LOCAL_DATA_BYTES)

    def test_publication_rejections_record_capacity_and_disk_evidence(self):
        from core.trainer.preparation_diagnostics import capture
        for number in range(1, p.MAX_RESERVATIONS+1):
            self.publish(number)
        with self.assertRaises(p.PublicationError) as full:
            self.publish(100)
        self.assertEqual(capture(full.exception), {"schema_version": 1, "kind": "publication_count",
            "code": "publication_capacity", "current_count": p.MAX_RESERVATIONS, "limit_count": p.MAX_RESERVATIONS})
        with patch("shutil.disk_usage", return_value=type("Disk", (), {"free": 1})()):
            with self.assertRaises(p.PublicationError) as disk:
                p.publish(self.destination, "a"*64, provenance={}, assets=(("data.txt", b"fixture"),), research="local")
        self.assertEqual(capture(disk.exception)["available_bytes"], 1)
        self.assertGreater(capture(disk.exception)["required_bytes"], p.LOCAL_DISK_HEADROOM)
        self.assertFalse((self.base / ("a"*64)).exists())

    def test_local_capacity_accounts_actual_bytes_and_disk_without_four_slot_limit(self):
        for number in range(1, 7):
            p.publish(self.destination, f"{number:064x}", provenance={},
                      assets=(("data.txt", b"fixture"),), research="local")
        state = p.diagnose(self.destination)
        self.assertEqual(state["reservations"], 6)
        self.assertEqual(state["charged_bytes"], state["observed_bytes"])
        self.assertLess(state["charged_bytes"], 1 << 20)
        self.error("publication_capacity", lambda: self.publish(100))
        with patch("shutil.disk_usage", return_value=type("Disk", (), {"free": 0})()):
            self.error("local_insufficient_disk", lambda: p.publish(self.destination, "a"*64,
                provenance={}, assets=(("data.txt", b"fixture"),), research="local"))
        self.assertFalse((self.base / ("a"*64)).exists())

    def test_destination_is_noncreating_bound_and_unforgeable(self):
        self.assertFalse(self.base.exists())
        with self.assertRaises(TypeError):
            p.DatasetDestination()
        fake = object.__new__(p.DatasetDestination)
        self.error("invalid_destination", lambda: p.validate_destination(fake))
        self.error("invalid_destination", lambda: p.validate_destination(str(self.base)))
        self.assertFalse(self.base.exists())

    def test_invalid_assets_and_ids_do_not_create_namespace(self):
        for assets in ((("../escape", b"x"),), (("owner.json", b"x"),),
                       (("data.txt", b"a"), ("data.txt", b"b"))):
            self.error("invalid_assets", lambda: self.publish(assets=assets))
        self.error("invalid_publication_id", lambda: p.publish(
            self.destination, "../escape", provenance={}, assets=(("data.txt", b"x"),)))
        self.assertFalse(self.base.exists())

    def test_commit_deep_read_collision_and_no_absolute_path(self):
        result = self.publish()
        self.assertEqual(result.assets, (("data.txt", b"fixture"),))
        self.assertEqual(p.read_publication(self.destination, result.publication_id), result)
        self.assertNotIn(str(self.workspace).encode(), result.manifest)
        self.error("publication_conflict", lambda: self.publish(assets=(("data.txt", b"other"),)))
        self.assertEqual(p.read_publication(self.destination, result.publication_id), result)

    def test_streamed_publication_can_verify_without_retaining_asset_bytes(self):
        requests = []

        def capture(name, data):
            requests.append(name)
            return data

        first, second = b"first image", b"second image"
        assets = (
            ("a.png", p.AssetSource(len(first), p.digest(first), lambda: capture("a.png", first))),
            ("b.png", p.AssetSource(len(second), p.digest(second), lambda: capture("b.png", second))),
        )
        identity = f"{1:064x}"
        result = p.publish(self.destination, identity, provenance={}, assets=assets, include_assets=False)
        self.assertEqual(requests, ["a.png", "b.png"])
        self.assertEqual(result.assets, ())
        self.assertEqual(p.read_publication(self.destination, identity, expected_assets=assets, include_assets=False), result)
        self.assertEqual(requests, ["a.png", "b.png"])
        self.assertEqual(p.read_publication(self.destination, identity).assets,
                         (("a.png", first), ("b.png", second)))

    def test_incomplete_is_invisible_and_restart_charges_retention(self):
        original = p._write
        def interrupted(directory, name, data, owned):
            value = original(directory, name, data, owned)
            if name == "data.txt":
                raise RuntimeError("simulated interruption")
            return value
        with patch.object(p, "_write", side_effect=interrupted):
            with self.assertRaisesRegex(RuntimeError, "simulated interruption"):
                self.publish()
        self.assertIsNone(p.read_publication(self.destination, f"{1:064x}"))
        reopened = ApplicationStorage.open(root_override=self.root).open_project(self.project.scope_id)
        state = p.diagnose(reopened.provider_dataset_destination())
        self.assertEqual((state["reservations"], state["uncommitted"], state["charged_bytes"]),
                         (1, 1, 1 + p.MAX_BYTES))
        self.assertTrue((self.base / f"{1:064x}" / "data.txt").exists())

    def test_explicit_resume_verifies_existing_assets_and_intent_before_reuse(self):
        identity = f"{1:064x}"
        assets = (("a.png", b"first"), ("b.png", b"second"))
        options = {"provenance": {"plan": "original"}, "assets": assets, "resumable": True}
        original = p._publish_staged_asset

        def interrupted(directory, name, data, fact, owned, pending):
            result = original(directory, name, data, fact, owned, pending)
            if name == "a.png":
                raise RuntimeError("interrupted during preparation")
            return result

        with patch.object(p, "_publish_staged_asset", side_effect=interrupted):
            with self.assertRaisesRegex(RuntimeError, "interrupted during preparation"):
                p.publish(self.destination, identity, **options)
        self.assertIsNone(p.read_publication(self.destination, identity))
        self.error("publication_conflict", lambda: p.publish(self.destination, identity, **options))
        self.error("publication_changed", lambda: p.publish(
            self.destination, identity, **(options | {"provenance": {"plan": "changed"}}), resume=True))
        starting = (self.base / identity / "a.png").stat()
        observed = []
        result = p.publish(self.destination, identity, **options, resume=True,
                           progress=lambda completed, total: observed.append((completed, total)))
        self.assertEqual(observed, [(1, 2), (2, 2)])
        self.assertEqual(result.assets, assets)
        after = (self.base / identity / "a.png").stat()
        self.assertEqual((after.st_ino, after.st_mtime_ns), (starting.st_ino, starting.st_mtime_ns))
        self.assertEqual(p.diagnose(self.destination)["committed_markers"], 1)

    def test_interruption_after_pending_asset_fsync_recovers_only_exact_asset(self):
        source = b"next verified asset"
        assets = (("a.png", source),)
        original = p._write
        for number, mutate in ((1, False), (2, True)):
            identity = f"{number:064x}"
            options = {"provenance": {"version": number}, "assets": assets, "resumable": True}

            def interrupted(directory, name, data, owned):
                result = original(directory, name, data, owned)
                if name == p._ASSET_PENDING and data == source:
                    raise RuntimeError("interrupted before asset publication")
                return result

            with patch.object(p, "_write", side_effect=interrupted):
                with self.assertRaises(RuntimeError):
                    p.publish(self.destination, identity, **options)
            self.assertIsNone(p.read_publication(self.destination, identity))
            pending = self.base / identity / p._ASSET_PENDING
            if mutate:
                pending.write_bytes(b"x" * len(source))
                self.error("publication_changed", lambda: p.publish(self.destination, identity, **options, resume=True))
                self.assertEqual(pending.read_bytes(), b"x" * len(source))
                self.assertIsNone(p.read_publication(self.destination, identity))
            else:
                result = p.publish(self.destination, identity, **options, resume=True)
                self.assertEqual(result.assets, assets)
                self.assertFalse(pending.exists())

    def test_commit_marker_is_last_and_lost_reply_is_verified(self):
        original = p.native._Directory.publish
        def lost(directory, pending, target, **kwargs):
            self.assertIsNone(p.read_publication(self.destination, f"{1:064x}"))
            original(directory, pending, target, **kwargs)
            raise OSError("lost native completion")
        with patch.object(p.native._Directory, "publish", lost):
            result = self.publish()
        self.assertIsNotNone(result)
        self.assertEqual(p.diagnose(self.destination)["committed_markers"], 1)

    def test_partial_write_is_retained_and_never_unlinked(self):
        original = p._write
        def partial(directory, name, data, owned):
            if name == "data.txt":
                original(directory, name, data[:2], owned)
                raise RuntimeError("partial write")
            return original(directory, name, data, owned)
        with patch.object(p, "_write", side_effect=partial), patch.object(
                os, "unlink", side_effect=AssertionError("product must not delete")):
            with self.assertRaisesRegex(RuntimeError, "partial write"):
                self.publish()
        self.assertEqual((self.base / f"{1:064x}" / "data.txt").read_bytes(), b"fi")
        self.assertGreaterEqual(p.diagnose(self.destination)["observed_bytes"], 2)

    def test_substituted_foreign_leaf_survives_interruption_without_cleanup(self):
        original = p._write
        sentinel_identity = self.sentinel.lstat()
        sentinel_bytes = self.sentinel.read_bytes()
        phases, errors, directories, handles = [], {}, [], []
        current_action = [None]
        unlink_calls = []

        def record(phase, error=None, **observations):
            phases.append(phase)
            value = {"phase": phase, **observations}
            if error is not None:
                value.update(exception=type(error).__name__,
                             winerror=getattr(error, "winerror", None),
                             errno=getattr(error, "errno", None))
                contexts = []
                context = error.__context__
                while context is not None and len(contexts) < 4:
                    contexts.append({"exception": type(context).__name__,
                                     "winerror": getattr(context, "winerror", None),
                                     "errno": getattr(context, "errno", None)})
                    context = context.__context__
                value["contexts"] = contexts
            print(json.dumps(value, sort_keys=True), flush=True)

        def observed(phase, action):
            previous = current_action[0]
            current_action[0] = phase
            try:
                value = action()
            except BaseException as error:
                errors[phase] = error
                record(phase + "_failed", error)
                raise
            finally:
                current_action[0] = previous
            record(phase + "_returned")
            return value

        # Runs after the fixture's existing cleanup; this observer deletes nothing.
        self._cleanups.insert(0, (lambda: record(
            "fixture_cleanup_observed", disposable_root_absent=not self.workspace.exists()), (), {}))

        original_pin = p.native._pin

        @contextmanager
        def observe_pin(*args, **kwargs):
            with original_pin(*args, **kwargs) as directory:
                directories.append(directory)
                yield directory

        original_unlink = os.unlink

        def observe_unlink(*args, **kwargs):
            self.assertEqual(current_action[0], "leaf_unlink", "unexpected product deletion")
            unlink_calls.append(True)
            return original_unlink(*args, **kwargs)

        def substitute(directory, name, data, owned):
            if name == "data.txt":
                record("injection_entered")
                value = observed("real_write", lambda: original(directory, name, data, owned))
                leaf = directory.path / name
                observed("leaf_unlink", leaf.unlink)  # disposable fixture operation
                observed("hardlink", lambda: os.link(self.sentinel, leaf))
                record("injected_runtime_error_reached")
                raise RuntimeError("substituted fixture")
            return observed("other_write", lambda: original(directory, name, data, owned))

        with ExitStack() as observers:
            observers.enter_context(patch.object(p.native, "_pin", observe_pin))
            observers.enter_context(patch.object(os, "unlink", observe_unlink))
            if sys.platform == "win32":
                from core.trainer import training_process_windows as win
                original_directory_pin = win._pin_directory

                @contextmanager
                def observe_directory_pin(*args, **kwargs):
                    with original_directory_pin(*args, **kwargs) as value:
                        handles.append(value[2])
                        yield value

                observers.enter_context(patch.object(win, "_pin_directory", observe_directory_pin))
            observers.enter_context(patch.object(p, "_write", side_effect=substitute))
            if sys.platform == "win32":
                with self.assertRaises(p.PublicationError) as caught:
                    observed("publication", self.publish)
                self.assertEqual(caught.exception.code, "unsafe_publication")
                self.assertEqual(str(caught.exception), "unsafe_publication")
                self.assertIsNone(getattr(caught.exception, "winerror", None))
                self.assertIsInstance(errors.get("hardlink"), PermissionError)
                self.assertEqual(errors["hardlink"].winerror, 32)
                self.assertEqual(errors["hardlink"].errno, 13)
                self.assertIn("hardlink_failed", phases)
                self.assertNotIn("hardlink_returned", phases)
                self.assertNotIn("injected_runtime_error_reached", phases)
            else:
                self.assertEqual(sys.platform, "linux", "native replacement proof requires Linux")
                with self.assertRaisesRegex(RuntimeError, "substituted fixture"):
                    observed("publication", self.publish)
                self.assertIn("hardlink_returned", phases)
                self.assertIn("injected_runtime_error_reached", phases)
                self.assertNotIn("hardlink_failed", phases)

        for phase in ("injection_entered", "real_write_returned", "leaf_unlink_returned"):
            self.assertIn(phase, phases)
        self.assertEqual(len(unlink_calls), 1)
        self.assertTrue(directories)
        self.assertTrue(all(not directory.active for directory in directories))
        if sys.platform == "win32":
            c, w, kernel = win._api()
            kernel.GetHandleInformation.argtypes = [w.HANDLE, c.POINTER(w.DWORD)]
            kernel.GetHandleInformation.restype = w.BOOL
            self.assertTrue(handles)
            for handle in handles:
                flags = w.DWORD()
                self.assertFalse(kernel.GetHandleInformation(handle, c.byref(flags)))
                self.assertEqual(c.get_last_error(), 6)
        else:
            import errno
            for directory in directories:
                with self.assertRaises(OSError) as caught:
                    os.fstat(directory.fd)
                self.assertEqual(caught.exception.errno, errno.EBADF)
        record("retained_resources_closed", directory_count=len(directories), handle_count=len(handles))

        current = self.sentinel.lstat()
        self.assertEqual((current.st_dev, current.st_ino),
                         (sentinel_identity.st_dev, sentinel_identity.st_ino))
        self.assertEqual(self.sentinel.read_bytes(), sentinel_bytes)
        reservation = self.base / f"{1:064x}"
        leaf = reservation / "data.txt"
        if sys.platform == "win32":
            self.assertFalse(leaf.exists())
        else:
            substitute_identity = leaf.lstat()
            self.assertEqual((substitute_identity.st_dev, substitute_identity.st_ino),
                             (current.st_dev, current.st_ino))
            self.assertEqual(leaf.read_bytes(), sentinel_bytes)
        self.assertFalse((reservation / "owner.json").exists())
        self.assertIsNone(p.read_publication(self.destination, f"{1:064x}"))
        record_bytes = (reservation / "reservation.json").read_bytes()
        self.assertEqual(json.loads(record_bytes)["charge"], p.MAX_BYTES)

        reopened = ApplicationStorage.open(root_override=self.root).open_project(self.project.scope_id)
        destination = reopened.provider_dataset_destination()
        if sys.platform == "win32":
            state = p.diagnose(destination)
            self.assertEqual((state["reservations"], state["uncommitted"], state["charged_bytes"]),
                             (1, 1, 1 + p.MAX_BYTES))
            for number in range(2, p.MAX_RESERVATIONS + 1):
                self.publish(number)
            self.error("publication_capacity", lambda: self.publish(100))
            self.assertEqual(p.diagnose(destination)["charged_bytes"], p.MAX_TOTAL_BYTES)
        else:
            # A foreign hardlink makes byte ownership unclassifiable: no repair,
            # quota credit or new admission is permitted after reopening.
            self.error("unsafe_publication", lambda: p.diagnose(destination))
            self.error("unsafe_publication", lambda: self.publish(2))
            self.error("unsafe_publication", lambda: self.publish(3))
            self.assertEqual(leaf.read_bytes(), sentinel_bytes)
        self.assertEqual((reservation / "reservation.json").read_bytes(), record_bytes)
        self.assertIsNone(p.read_publication(destination, f"{1:064x}"))
        self.assertEqual(self.sentinel.read_bytes(), sentinel_bytes)
        record("retention_nonpublication_and_admission_verified", platform=sys.platform)

    @unittest.skipUnless(sys.platform == "linux", "POSIX unprivileged symlink fixture")
    def test_symlinked_namespace_never_writes_external_directory(self):
        external = self.workspace / "foreign"
        external.mkdir()
        link = self.project.trainer_root / "provider_datasets"
        link.symlink_to(external, target_is_directory=True)
        self.error("unsafe_publication", self.publish)
        self.assertEqual(list(external.iterdir()), [])

    def test_changed_destination_root_is_not_adopted(self):
        original = self.project.trainer_root
        retired = original.with_name("retired-trainer")
        original.rename(retired)
        original.mkdir()
        self.error("invalid_destination", self.publish)
        self.assertEqual(list(original.iterdir()), [])

    def test_capacity_exact_count_boundary_and_one_over(self):
        for number in range(p.MAX_RESERVATIONS):
            self.publish(number)
        state = p.diagnose(self.destination)
        self.assertEqual(state["charged_bytes"], p.MAX_TOTAL_BYTES)
        self.error("publication_capacity", lambda: self.publish(100))
        self.assertFalse((self.base / f"{100:064x}").exists())

    def test_byte_capacity_precedes_count_and_cannot_change_ids_to_bypass(self):
        with patch.object(p, "MAX_TOTAL_BYTES", 1 + p.MAX_BYTES):
            self.publish()
            self.error("publication_capacity", lambda: self.publish(2))
            self.error("publication_capacity", lambda: self.publish(3))
        self.assertEqual(p.diagnose(self.destination)["reservations"], 1)

    def test_payload_bound_includes_metadata_before_any_write(self):
        self.error("publication_too_large", lambda: self.publish(
            assets=(("data.txt", b"x" * p.MAX_BYTES),)))
        self.assertFalse(self.base.exists())

    def test_unknown_reservation_and_foreign_entries_block_admission(self):
        self.publish()
        foreign = self.base / f"{2:064x}"
        foreign.mkdir()
        keep = foreign / "keep"
        keep.write_bytes(b"foreign")
        self.error("unsafe_publication", lambda: self.publish(3))
        self.assertEqual(keep.read_bytes(), b"foreign")
        self.assertFalse((self.base / f"{3:064x}").exists())

    def test_tampering_and_hardlinks_are_not_consumed_or_removed(self):
        self.publish()
        data = self.base / f"{1:064x}" / "data.txt"
        data.write_bytes(b"tampered")
        self.error("publication_corrupt", lambda: p.read_publication(self.destination, f"{1:064x}"))
        data.unlink()  # disposable test-owned fixture manipulation only
        os.link(self.sentinel, data)
        self.error("unsafe_publication", lambda: p.read_publication(self.destination, f"{1:064x}"))
        self.assertTrue(data.exists())

    def test_same_id_threads_only_one_commits(self):
        for marker_first, number in ((False, 1), (True, 2)):
            with self.subTest(marker_first=marker_first):
                ready, contender, release = (threading.Event() for _ in range(3))
                original_write = p._write
                original_publish = p.native._Directory.publish
                original_lock = p.ownership.initialization_lock
                original_entries = p._entries
                observations = []

                def write(directory, name, data, owned):
                    result = original_write(directory, name, data, owned)
                    if name.startswith(".owner.") and not marker_first:
                        ready.set()
                        self.assertTrue(release.wait(15))
                    return result

                def publish(directory, pending, target, **kwargs):
                    if marker_first:
                        ready.set()
                        self.assertTrue(contender.wait(15))
                    return original_publish(directory, pending, target, **kwargs)

                @contextmanager
                def lock(*args, **kwargs):
                    if threading.current_thread().name == "publication-loser":
                        contender.set()
                    with original_lock(*args, **kwargs):
                        yield

                def entries(directory):
                    actual = original_entries(directory)
                    if (threading.current_thread().name == "publication-loser"
                            and directory.path.name == f"{number:064x}"):
                        observations.append("committed" if "owner.json" in actual else "pending")
                    return actual

                def producer(role):
                    threading.current_thread().name = "publication-" + role
                    try:
                        self.publish(number, assets=(("data.txt", role.encode("ascii")),))
                        return "committed"
                    except p.PublicationError as error:
                        return error.code
                    finally:
                        if role == "loser":
                            release.set()

                with patch.object(p, "_write", side_effect=write), patch.object(
                        p.native._Directory, "publish", publish), patch.object(
                        p.ownership, "initialization_lock", lock), patch.object(
                        p, "_entries", side_effect=entries), ThreadPoolExecutor(max_workers=2) as pool:
                    winner = pool.submit(producer, "winner")
                    try:
                        self.assertTrue(ready.wait(15))
                        loser = pool.submit(producer, "loser")
                        outcomes = [winner.result(timeout=20), loser.result(timeout=20)]
                    finally:
                        release.set()
                        contender.set()
                self.assertEqual(outcomes, ["committed", "publication_conflict"])
                self.assertTrue(observations)
                self.assertEqual(set(observations), {"committed" if marker_first else "pending"})
                committed = p.read_publication(self.destination, f"{number:064x}")
                self.assertEqual(committed.assets, (("data.txt", b"winner"),))
                print(json.dumps({"phase": "same_id_contention_verified", "platform": sys.platform,
                                  "marker_first": marker_first, "outcomes": outcomes}), flush=True)
        reopened = ApplicationStorage.open(root_override=self.root).open_project(self.project.scope_id)
        state = p.diagnose(reopened.provider_dataset_destination())
        self.assertEqual((state["reservations"], state["committed_markers"], state["charged_bytes"]),
                         (2, 2, 1 + 2 * p.MAX_BYTES))

    def test_same_id_foreign_reservation_still_fails_closed(self):
        self.publish()
        data = self.base / f"{1:064x}" / "data.txt"
        data.unlink()  # disposable fixture substitution
        os.link(self.sentinel, data)
        self.error("unsafe_publication", self.publish)
        self.assertEqual(data.read_bytes(), b"preserve")
        self.assertEqual(data.stat().st_ino, self.sentinel.stat().st_ino)
        self.assertEqual(self.sentinel.read_bytes(), b"preserve")

    def test_cross_process_final_capacity_slot_has_one_winner(self):
        for number in range(p.MAX_RESERVATIONS - 1):
            self.publish(number)
        context = multiprocessing.get_context("spawn")
        ready, results, start = context.Queue(), context.Queue(), context.Event()
        processes = [context.Process(target=publish_child, args=(str(self.root),
            self.project.scope_id, f"{number:064x}", ready, start, results)) for number in (100, 101)]
        try:
            for process in processes:
                process.start()
            for _ in processes:
                self.assertTrue(ready.get(timeout=20))
            start.set()
            outcomes = [results.get(timeout=20) for _ in processes]
            for process in processes:
                process.join(20)
                self.assertFalse(process.is_alive())
                self.assertEqual(process.exitcode, 0)
            self.assertCountEqual(outcomes, ["committed", "publication_capacity"])
            self.assertEqual(p.diagnose(self.destination)["reservations"], p.MAX_RESERVATIONS)
        finally:
            for process in processes:
                if process.is_alive():
                    process.terminate(); process.join(5)
            ready.close(); results.close()
