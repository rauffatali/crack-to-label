"""Run one Trainer unittest file in a fresh process for portable CI."""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path
import sys
import unittest


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
TEST_ROOT = REPOSITORY_ROOT / "tests"
for import_root in (REPOSITORY_ROOT, TEST_ROOT):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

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


def load_test_file(path: Path):
    resolved = path.resolve()
    try:
        resolved.relative_to(TEST_ROOT.resolve())
    except ValueError as exc:
        raise RuntimeError(f"Trainer CI test path must stay below {TEST_ROOT}: {resolved}") from exc
    if not resolved.is_file() or resolved.suffix != ".py":
        raise RuntimeError(f"Trainer CI test file does not exist: {resolved}")
    module_name = resolved.stem
    spec = importlib.util.spec_from_file_location(module_name, resolved)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to create import specification for {resolved}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("test_file")
    args = parser.parse_args()
    path = Path(args.test_file)
    if not path.is_absolute():
        path = REPOSITORY_ROOT / path
    module = load_test_file(path)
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
