"""Portable Trainer CI suite runner.

Runs the full Trainer unittest discovery on the host platform while skipping
only tests that cannot be exercised faithfully away from Windows. Those
Windows process/diagnostic regressions remain in the original Trainer suite
and are mandatory during real-Windows platform acceptance rather than being
simulated through incompatible pathlib/process semantics on Linux or macOS.
"""

from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
import io
from pathlib import Path
import sys
import unittest


# Running this file directly makes ``tests/`` Python's first import root.
# Add the repository root explicitly so the suite sees ``core``, ``models``
# and ``gui`` exactly as it does when invoked through unittest from the repo
# root. Keep ``tests/`` on sys.path as well because several Trainer tests
# intentionally import shared sibling fixtures by module name.
REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))


WINDOWS_ONLY_TEST_SUFFIXES = {
    "test_forced_windows_process_tree_cancellation_is_allowlisted",
    "test_allowlisted_diagnostic_fault_preserves_authenticated_import_failure",
}


def iter_cases(suite: unittest.TestSuite):
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            yield from iter_cases(item)
        else:
            yield item


def main() -> int:
    discovered = unittest.defaultTestLoader.discover("tests", pattern="test_trainer*.py")
    selected = unittest.TestSuite()
    skipped: list[str] = []
    for case in iter_cases(discovered):
        test_id = case.id()
        method_name = test_id.rsplit(".", 1)[-1]
        if sys.platform != "win32" and method_name in WINDOWS_ONLY_TEST_SUFFIXES:
            skipped.append(test_id)
            continue
        selected.addTest(case)

    for test_id in skipped:
        print(f"CI platform skip: {test_id} (requires real Windows process/diagnostic semantics)")

    # Some runtime tests intentionally exercise third-party frameworks which
    # can be chatty even when they pass. Capture that noise so a failing CI run
    # exposes the actual unittest traceback instead of hundreds of framework
    # progress lines. Successful runs print only the compact unittest summary.
    runner_output = io.StringIO()
    incidental_output = io.StringIO()
    with redirect_stdout(incidental_output), redirect_stderr(incidental_output):
        result = unittest.TextTestRunner(stream=runner_output, verbosity=1).run(selected)

    print(runner_output.getvalue(), end="")
    if not result.wasSuccessful():
        failed_ids = [case.id() for case, _traceback in [*result.failures, *result.errors]]
        print("\nTrainer CI failed tests:")
        for test_id in failed_ids:
            print(f"- {test_id}")
        captured = incidental_output.getvalue()
        if captured:
            # Keep enough context for framework/subprocess diagnostics without
            # allowing a noisy dependency to hide the failing assertions.
            print("\nCaptured test output (tail):")
            print(captured[-12000:])
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
