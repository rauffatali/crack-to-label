"""Run one Trainer unittest module in a fresh process for portable CI."""

from __future__ import annotations

import argparse
import importlib
from pathlib import Path
import sys
import unittest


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
    parser = argparse.ArgumentParser()
    parser.add_argument("module")
    args = parser.parse_args()
    module = importlib.import_module(args.module)
    discovered = unittest.defaultTestLoader.loadTestsFromModule(module)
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
    result = unittest.TextTestRunner(verbosity=1).run(selected)
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
