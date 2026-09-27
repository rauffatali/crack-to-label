"""Portable Trainer CI suite orchestrator.

Every ``test_trainer*.py`` file runs in a fresh Python process. This keeps
backend singleton/service state from one API test from leaking into unrelated
modules while preserving the complete portable regression inventory. The
file runner handles the real-Windows exclusions used by the integration
branch; original tests remain unchanged for Windows acceptance.

Set ``TRAINER_COVERAGE=1`` to wrap every isolated file with ``coverage run``.
Parallel coverage data are intentionally left for the workflow to combine with
MIIRAG and other Python regression data after the suite completes.
"""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
TEST_ROOT = REPOSITORY_ROOT / "tests"
MODULE_RUNNER = TEST_ROOT / "ci_trainer_module.py"
COVERAGE_ENABLED = os.environ.get("TRAINER_COVERAGE", "").strip() == "1"
COVERAGE_SOURCE = "core,models,gui"


def trainer_files() -> list[Path]:
    """Return the sorted Trainer test files found in the test directory.
    
    Returns:
    	list[Path]: Paths matching the `test_trainer*.py` filename pattern.
    """
    return sorted(TEST_ROOT.glob("test_trainer*.py"))


def command_for(relative_path: Path) -> list[str]:
    """Build the subprocess command for running a Trainer test file.
    
    Parameters:
    	relative_path (Path): Path to the Trainer test file relative to the repository root.
    
    Returns:
    	list[str]: Command arguments for running the test, optionally with coverage collection enabled.
    """
    if COVERAGE_ENABLED:
        return [
            sys.executable,
            "-m",
            "coverage",
            "run",
            "--parallel-mode",
            f"--source={COVERAGE_SOURCE}",
            str(MODULE_RUNNER),
            str(relative_path),
        ]
    return [sys.executable, str(MODULE_RUNNER), str(relative_path)]


def main() -> int:
    """
    Run all discovered Trainer test files in isolated subprocesses.
    
    Returns:
        int: 1 if no test files are found or any test fails; otherwise, 0.
    """
    test_files = trainer_files()
    if not test_files:
        print("No Trainer test files were discovered.")
        return 1
    failures: list[str] = []
    for path in test_files:
        relative_path = path.relative_to(REPOSITORY_ROOT)
        print(f"\n=== {relative_path.as_posix()} ===", flush=True)
        result = subprocess.run(
            command_for(relative_path),
            cwd=REPOSITORY_ROOT,
            check=False,
        )
        if result.returncode != 0:
            failures.append(relative_path.as_posix())
    print(f"\nTrainer portable test files: {len(test_files)}")
    if failures:
        print("Failed test files:")
        for path in failures:
            print(f"- {path}")
        return 1
    print("All Trainer portable test files passed in isolated processes.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
