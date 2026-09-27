"""Run one Trainer test file in a fresh process with pytest.

The Trainer suite deliberately launches every ``test_trainer*.py`` module in
its own Python process so backend singletons and durable-service state cannot
leak between files. Pytest is the collection engine because the inventory
contains both ``unittest.TestCase`` classes and ordinary pytest test functions.
Using unittest discovery here silently skipped pytest-style regressions.
"""

from __future__ import annotations

from pathlib import Path
import sys


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
TEST_ROOT = REPOSITORY_ROOT / "tests"

# Running this file directly sets ``sys.path[0]`` to tests/, not the repository
# root. Preserve the import contract of the old isolated runner so application
# packages (core/, gui/, models/) and sibling test helpers remain importable
# while pytest performs collection inside this same process.
for import_root in (REPOSITORY_ROOT, TEST_ROOT):
    value = str(import_root)
    if value not in sys.path:
        sys.path.insert(0, value)

import pytest


WINDOWS_ONLY_TEST_NAMES = (
    "test_forced_windows_process_tree_cancellation_is_allowlisted",
    "test_allowlisted_diagnostic_fault_preserves_authenticated_import_failure",
)


def validated_test_file(value: str) -> Path:
    """
    Resolve and validate a Trainer test file path.
    
    Parameters:
        value (str): Relative or absolute path to the test file.
    
    Returns:
        Path: The resolved path to an existing Python file within the test directory.
    
    Raises:
        RuntimeError: If the path is outside the test directory, does not exist, or is not a Python file.
    """
    path = Path(value)
    if not path.is_absolute():
        path = REPOSITORY_ROOT / path
    resolved = path.resolve()
    try:
        resolved.relative_to(TEST_ROOT.resolve())
    except ValueError as exc:
        raise RuntimeError(
            f"Trainer CI test path must stay below {TEST_ROOT}: {resolved}"
        ) from exc
    if not resolved.is_file() or resolved.suffix != ".py":
        raise RuntimeError(f"Trainer CI test file does not exist: {resolved}")
    return resolved


def main() -> int:
    """
    Run the specified Trainer test file with pytest and return its exit code.
    
    Returns:
    	int: The pytest exit code, or 2 when the required test-file argument is missing.
    """
    if len(sys.argv) != 2:
        print("usage: python tests/ci_trainer_module.py tests/test_trainer_*.py")
        return 2

    test_file = validated_test_file(sys.argv[1])
    pytest_args = [str(test_file), "-q"]

    if sys.platform != "win32":
        expression = " and ".join(f"not {name}" for name in WINDOWS_ONLY_TEST_NAMES)
        pytest_args.extend(["-k", expression])
        for name in WINDOWS_ONLY_TEST_NAMES:
            print(f"CI platform deselection: {name} (requires real Windows semantics)")

    # pytest exit code 5 (no tests collected) is intentionally propagated.
    # A file named test_trainer*.py must never pass CI while executing zero
    # tests; this is the guard that closes the previous collection blind spot.
    return int(pytest.main(pytest_args))


if __name__ == "__main__":
    raise SystemExit(main())
