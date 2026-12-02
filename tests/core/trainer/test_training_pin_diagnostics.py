"""Synthetic ancestor failures preserve native-like errors and retained-pin cleanup."""

from contextlib import ExitStack, contextmanager
import json
from pathlib import Path
import sys
from types import ModuleType
import unittest
from unittest.mock import patch

from core.trainer import provider_dataset_publication as publication
from core.trainer import training_runtime as runtime


class _PinObserver:
    """Count fake close outcomes separately from context exit and body exceptions."""

    def __init__(self, total):
        self.total, self.events = total, []

    def record(self, ordinal, outcome):
        self.events.append({"ordinal": ordinal, "total": self.total,
                            "role": "ancestor", "outcome": outcome})

    def observe(self, ordinal, context):
        observer = self

        class Observed:
            def __enter__(self):
                observer.record(ordinal, "attempted")
                try:
                    value = context.__enter__()
                except BaseException:
                    observer.record(ordinal, "acquisition-failed")
                    raise
                observer.record(ordinal, "acquired")
                return value

            def __exit__(self, kind, error, trace):
                observer.record(ordinal, "unwind" if kind is not None else "normal-exit")
                try:
                    result = context.__exit__(kind, error, trace)
                except BaseException:
                    observer.record(ordinal, "exit-raised")
                    raise
                observer.record(ordinal, "exit-returned")
                return result

        return Observed()

    def ordinals(self, outcome):
        return [row["ordinal"] for row in self.events if row["outcome"] == outcome]

    def verdict(self):
        if any(self.ordinals(event) for event in ("close-failed", "duplicate-close", "exit-raised")):
            return "FAIL"
        acquired, closed = self.ordinals("acquired"), self.ordinals("close-succeeded")
        if sorted(acquired) != sorted(closed) or len(closed) != len(set(closed)):
            return "INCONCLUSIVE"
        return "PASS"


class _NativePinObservation:
    """Observe delegated closes; retained-context exit alone supplies no close proof."""

    def __init__(self, target, fixture):
        self._components = list(reversed(target.parents)) + [target]
        self._fixture, self._handles = fixture, {}
        self.attempted, self.acquired, self.closes, self.errors = [], [], [], []

    def label(self, component):
        try:
            ordinal = self._components.index(component) + 1
        except ValueError:
            ordinal = 0
        classification = "unknown"
        if component == Path(component.anchor):
            classification = "drive_root"
        elif self._fixture is not None:
            if component == self._fixture:
                classification = "fixture_root"
            elif component.is_relative_to(self._fixture):
                classification = "fixture_descendant"
            else:
                classification = "outside_disposable_fixture"
        return {"ordinal": ordinal, "total": len(self._components), "classification": classification}

    @contextmanager
    def pin(self, component, context):
        label = self.label(component)
        self.attempted.append(label)
        try:
            with context as value:
                self._handles[value[2]] = label
                self.acquired.append(label)
                yield value
        except OSError as error:
            self.errors.append(error)
            raise

    def api(self, factory):
        c, w, kernel = factory()
        observer = self

        class KernelProxy:
            def __getattr__(self, name):
                return getattr(kernel, name)

            def CloseHandle(self, handle):
                result = kernel.CloseHandle(handle)
                error = c.get_last_error() if not result else None
                label = observer._handles.get(handle)
                if label is not None:
                    duplicate = any(row["ordinal"] == label["ordinal"] for row in observer.closes)
                    observer.closes.append({**label, "bool_result": int(result),
                                            "last_error": error, "duplicate": duplicate})
                return result

        return c, w, KernelProxy()

    def verdict(self):
        if any(not row["bool_result"] or row["duplicate"] for row in self.closes):
            return "FAIL"
        if (not self.acquired or any(row["ordinal"] == 0 for row in self.acquired)
                or sorted(row["ordinal"] for row in self.acquired) !=
                sorted(row["ordinal"] for row in self.closes)):
            return "INCONCLUSIVE"
        return "OBTAINED"


class NativeObservationSyntheticTests(unittest.TestCase):
    def observation(self):
        fixture = Path.cwd() / "synthetic-fixture"
        return _NativePinObservation(fixture / "app" / "trainer", fixture)

    def test_close_proxy_delegates_once_preserves_bool_and_immediate_error(self):
        for result in (1, 0):
            with self.subTest(bool_result=result):
                observer, calls = self.observation(), []
                handle = object()
                observer._handles[handle] = {"ordinal": 1, "total": 12, "classification": "drive_root"}
                observer.acquired.append(observer._handles[handle])
                class Kernel:
                    def CloseHandle(self, value):
                        calls.append(("close", value))
                        return result
                class Errors:
                    def get_last_error(self):
                        calls.append(("error", None))
                        return 6
                errors, marker, kernel = Errors(), object(), Kernel()
                c, w, proxy = observer.api(lambda: (errors, marker, kernel))
                self.assertIs(c, errors)
                self.assertIs(w, marker)
                self.assertEqual(proxy.CloseHandle(handle), result)
                self.assertEqual(calls, [("close", handle)] + ([("error", None)] if not result else []))
                self.assertEqual(observer.closes[0]["last_error"], None if result else 6)
                self.assertEqual(observer.verdict(), "OBTAINED" if result else "FAIL")
                if result:
                    proxy.CloseHandle(handle)
                    self.assertTrue(observer.closes[-1]["duplicate"])
                    self.assertEqual(observer.verdict(), "FAIL")

    def test_native_observer_does_not_infer_close_from_unwinding(self):
        observer = self.observation()
        original = PermissionError(13, "private synthetic denial")
        original.winerror = 5
        component = observer._components[1]
        @contextmanager
        def fake_context():
            yield 7, 9, object()
        with self.assertRaises(PermissionError) as caught:
            with observer.pin(component, fake_context()):
                raise original
        self.assertIs(caught.exception, original)
        self.assertIs(observer.errors[0], original)
        self.assertEqual(caught.exception.winerror, 5)
        self.assertEqual(observer.closes, [])
        self.assertEqual(observer.verdict(), "INCONCLUSIVE")

    def test_classification_and_reports_use_only_in_memory_context(self):
        observer = self.observation()
        fixture = observer._fixture
        for component, classification in ((Path(fixture.anchor), "drive_root"),
                (fixture.parent, "outside_disposable_fixture"), (fixture, "fixture_root"),
                (fixture / "app", "fixture_descendant")):
            label = observer.label(component)
            self.assertEqual(label["classification"], classification)
            self.assertEqual(set(label), {"ordinal", "total", "classification"})
            self.assertNotIn(str(fixture), json.dumps(label))
        observer._fixture = None
        self.assertEqual(observer.label(fixture)["classification"], "unknown")


class _FakePin:
    def __init__(self, observer, ordinal, *, enter_error=None, close_error=None, exit_error=None):
        self.observer, self.ordinal = observer, ordinal
        self.enter_error, self.close_error, self.exit_error = enter_error, close_error, exit_error
        self.acquired = self.closed = False

    def __enter__(self):
        if self.enter_error is not None:
            raise self.enter_error
        self.acquired = True
        return self

    def close(self):
        self.observer.record(self.ordinal, "close-attempted")
        if not self.acquired or self.closed:
            self.observer.record(self.ordinal, "duplicate-close")
            raise RuntimeError("synthetic invalid close")
        if self.close_error is not None:
            self.observer.record(self.ordinal, "close-failed")
            raise self.close_error
        self.closed = True
        self.observer.record(self.ordinal, "close-succeeded")

    def __exit__(self, kind, error, trace):
        self.close()
        if self.exit_error is not None:
            raise self.exit_error
        return False


class ObserverAccountingTests(unittest.TestCase):
    def test_ordinal_three_of_twelve_denial_unwinds_two_then_one(self):
        observer = _PinObserver(12)
        denial = PermissionError(13, "synthetic denial with private/path/token")
        denial.winerror = 5
        with self.assertRaises(PermissionError) as caught:
            with ExitStack() as stack:
                for ordinal in range(1, 13):
                    stack.enter_context(observer.observe(ordinal, _FakePin(observer, ordinal,
                        enter_error=denial if ordinal == 3 else None)))
        self.assertIs(caught.exception, denial)
        self.assertEqual(caught.exception.winerror, 5)
        self.assertEqual(observer.ordinals("attempted"), [1, 2, 3])
        self.assertEqual(observer.ordinals("acquired"), [1, 2])
        self.assertEqual(observer.ordinals("acquisition-failed"), [3])
        self.assertEqual(observer.ordinals("unwind"), [2, 1])
        self.assertEqual(observer.ordinals("close-attempted"), [2, 1])
        self.assertEqual(observer.ordinals("close-succeeded"), [2, 1])
        self.assertEqual(observer.ordinals("exit-returned"), [2, 1])
        self.assertEqual(observer.verdict(), "PASS")
        self.assertTrue(all(set(row) == {"ordinal", "total", "role", "outcome"}
                            and row["role"] == "ancestor" for row in observer.events))
        report = json.dumps(observer.events)
        for forbidden in ("private", "path", "token", str(denial), str(Path.cwd())):
            self.assertNotIn(forbidden, report)
        print("SYNTHETIC_PIN_OBSERVER " + json.dumps({"attempted": [1, 2, 3],
            "acquired": [1, 2], "closed": observer.ordinals("close-succeeded"),
            "total": 12, "role": "ancestor", "verdict": observer.verdict()}))

    def test_normal_completion_and_body_exception_both_close_lifo(self):
        for failing in (False, True):
            with self.subTest(body_exception=failing):
                observer = _PinObserver(2)
                original = RuntimeError("synthetic body failure")
                seen = None
                try:
                    with ExitStack() as stack:
                        for ordinal in (1, 2):
                            stack.enter_context(observer.observe(ordinal, _FakePin(observer, ordinal)))
                        if failing:
                            raise original
                except RuntimeError as error:
                    seen = error
                self.assertIs(seen, original if failing else None)
                self.assertEqual(observer.ordinals("close-succeeded"), [2, 1])
                self.assertEqual(observer.ordinals("unwind" if failing else "normal-exit"), [2, 1])
                self.assertEqual(observer.verdict(), "PASS")

    def test_first_acquisition_failure_has_no_close(self):
        observer, original = _PinObserver(12), PermissionError(13, "synthetic denial")
        with self.assertRaises(PermissionError) as caught:
            with ExitStack() as stack:
                stack.enter_context(observer.observe(1, _FakePin(observer, 1, enter_error=original)))
        self.assertIs(caught.exception, original)
        self.assertEqual(observer.ordinals("acquired"), [])
        self.assertEqual(observer.ordinals("close-attempted"), [])
        self.assertEqual(observer.verdict(), "PASS")

    def test_exit_raising_after_close_is_not_observer_pass(self):
        observer, original = _PinObserver(2), RuntimeError("synthetic exit failure")
        with self.assertRaises(RuntimeError) as caught:
            with ExitStack() as stack:
                stack.enter_context(observer.observe(1, _FakePin(observer, 1)))
                stack.enter_context(observer.observe(2, _FakePin(observer, 2, exit_error=original)))
        self.assertIs(caught.exception, original)
        self.assertEqual(observer.ordinals("close-succeeded"), [2, 1])
        self.assertEqual(observer.ordinals("exit-raised"), [2])
        self.assertEqual(observer.ordinals("unwind"), [1])
        self.assertEqual(observer.verdict(), "FAIL")

    def test_failed_close_and_duplicate_close_are_not_passes(self):
        observer, original = _PinObserver(2), OSError("synthetic close failure")
        with self.assertRaises(OSError) as caught:
            with ExitStack() as stack:
                stack.enter_context(observer.observe(1, _FakePin(observer, 1)))
                stack.enter_context(observer.observe(2, _FakePin(observer, 2, close_error=original)))
        self.assertIs(caught.exception, original)
        self.assertEqual(observer.ordinals("close-succeeded"), [1])
        self.assertEqual(observer.ordinals("close-failed"), [2])
        self.assertEqual(observer.verdict(), "FAIL")
        observer = _PinObserver(1)
        fake = _FakePin(observer, 1)
        with observer.observe(1, fake):
            pass
        with self.assertRaises(RuntimeError):
            fake.close()
        self.assertEqual(observer.ordinals("close-succeeded"), [1])
        self.assertEqual(observer.ordinals("duplicate-close"), [1])
        self.assertEqual(observer.verdict(), "FAIL")

    def test_exit_return_without_observable_close_is_inconclusive(self):
        observer = _PinObserver(1)
        class UnobservedClose:
            def __enter__(self): return self
            def __exit__(self, *error): return False
        with observer.observe(1, UnobservedClose()):
            pass
        self.assertEqual(observer.ordinals("exit-returned"), [1])
        self.assertEqual(observer.ordinals("close-succeeded"), [])
        self.assertEqual(observer.verdict(), "INCONCLUSIVE")


class PinDiagnosticTests(unittest.TestCase):
    def exercise(self, *, denied=None, public=False, body_failure=False):
        path = Path.cwd() / "private-user" / "private-token" / "trainer"
        components = list(reversed(path.parents)) + [path]
        entered, closed, errors = [], [], []
        original = PermissionError(13, "synthetic pin denied")
        original.winerror = 5
        original_text = str(original)
        windows = ModuleType("core.trainer.training_process_windows")

        @contextmanager
        def fake_pin(component):
            ordinal = components.index(component) + 1
            if ordinal == denied:
                raise original
            entered.append(ordinal)
            try:
                yield 7, 9, object()
            finally:
                closed.append(ordinal)

        windows._pin_directory = fake_pin
        identity = {"platform": "windows", "device": "7", "inode": "9"}

        def operation():
            with runtime._pin(path) as directory:
                self.assertEqual(directory.identity, identity)
                self.assertTrue(directory.active)
                if body_failure:
                    raise original
                return directory

        invoke = publication._errors(operation) if public else operation
        with patch.dict(sys.modules, {windows.__name__: windows}), patch.object(sys, "platform", "win32"), \
                patch.object(runtime.p.paths, "directory_identity", return_value=identity):
            try:
                result = invoke()
            except (OSError, publication.PublicationError) as error:
                if error is original:
                    self.assertEqual(str(error), original_text)
                errors.append(error)
                result = None
        self.assertEqual(closed, list(reversed(entered)))
        self.assertEqual(len(closed), len(set(closed)))
        return path, components, original, result, errors

    def test_intermediate_denial_preserves_error_traceback_and_closes_prior_pins(self):
        for denied in (2, 3):
            with self.subTest(denied=denied):
                path, components, original, _, errors = self.exercise(denied=denied)
                self.assertEqual(errors, [original])
                self.assertIs(errors[0], original)
                self.assertEqual(original.winerror, 5)
                self.assertEqual(original._ctl_pin_context, (denied, len(components), "ancestor"))
                names, trace = [], original.__traceback__
                while trace:
                    names.append(trace.tb_frame.f_code.co_name)
                    trace = trace.tb_next
                self.assertEqual(names.count("_pin"), 1)
                self.assertIn("fake_pin", names)
                diagnostic = json.dumps(original._ctl_pin_context)
                self.assertNotIn(str(path), diagnostic)
                self.assertNotIn("private-user", diagnostic)
                self.assertNotIn("private-token", diagnostic)
                self.assertEqual(original.args, (13, "synthetic pin denied"))

    def test_root_and_target_roles_are_bounded_and_deterministic(self):
        _, components, _, _, _ = self.exercise()
        for denied, role in ((1, "volume-root"), (len(components), "target-directory")):
            _, _, original, _, errors = self.exercise(denied=denied)
            self.assertIs(errors[0], original)
            self.assertEqual(original._ctl_pin_context, (denied, len(components), role))

    def test_public_failure_stays_sanitized_and_internal_error_keeps_context(self):
        _, components, original, _, errors = self.exercise(denied=2, public=True)
        error = errors[0]
        self.assertIsInstance(error, publication.PublicationError)
        self.assertEqual(error.code, "unsafe_publication")
        self.assertEqual(str(error), "unsafe_publication")
        self.assertTrue(error.__suppress_context__)
        self.assertIs(error.__context__, original)
        self.assertEqual(original._ctl_pin_context, (2, len(components), "ancestor"))
        self.assertFalse(hasattr(error, "_ctl_pin_context"))
        self.assertFalse(hasattr(error, "winerror"))

    def test_success_and_body_error_have_unchanged_unwinding(self):
        _, _, _, directory, errors = self.exercise()
        self.assertEqual(errors, [])
        self.assertFalse(directory.active)
        _, _, original, _, errors = self.exercise(body_failure=True)
        self.assertIs(errors[0], original)
        self.assertFalse(hasattr(original, "_ctl_pin_context"))
