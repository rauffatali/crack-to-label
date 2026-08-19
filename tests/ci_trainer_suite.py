"""Portable Trainer CI suite runner.

Runs the full Trainer unittest discovery on the host platform while skipping
only tests that cannot be exercised faithfully away from Windows. Those
Windows process/diagnostic regressions remain in the original Trainer suite
and are mandatory during real-Windows platform acceptance rather than being
simulated through incompatible pathlib/process semantics on Linux or macOS.
"""

from __future__ import annotations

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

    # Compact output keeps successful runs readable as the integration suite
    # grows; unittest still prints complete tracebacks for every failure/error.
    result = unittest.TextTestRunner(verbosity=1).run(selected)
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
