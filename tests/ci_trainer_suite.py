"""Portable Trainer CI suite runner.

Runs the full Trainer unittest discovery on the host platform while skipping
only tests that are explicitly impossible to execute faithfully on that host.
The skipped Windows process-tree cancellation case is exercised on real
Windows during platform acceptance instead of patching pathlib/os semantics on
Linux or macOS.
"""

from __future__ import annotations

import sys
import unittest


WINDOWS_ONLY_TEST_SUFFIXES = {
    "test_forced_windows_process_tree_cancellation_is_allowlisted",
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
        print(f"CI platform skip: {test_id} (requires real Windows pathlib/process semantics)")

    result = unittest.TextTestRunner(verbosity=2).run(selected)
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
