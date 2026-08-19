"""Portable Trainer CI suite orchestrator.

Every ``test_trainer*.py`` module runs in a fresh Python process. This keeps
backend singleton/service state from one API test from leaking into unrelated
modules while preserving the complete portable regression inventory. The
module runner retains the real-Windows exclusions used by the integration
branch; original tests remain unchanged for Windows acceptance.
"""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
TEST_ROOT = REPOSITORY_ROOT / "tests"
MODULE_RUNNER = TEST_ROOT / "ci_trainer_module.py"


def trainer_modules() -> list[str]:
    return [
        f"tests.{path.stem}"
        for path in sorted(TEST_ROOT.glob("test_trainer*.py"))
    ]


def main() -> int:
    modules = trainer_modules()
    if not modules:
        print("No Trainer test modules were discovered.")
        return 1
    failures: list[str] = []
    for module in modules:
        print(f"\n=== {module} ===", flush=True)
        result = subprocess.run(
            [sys.executable, str(MODULE_RUNNER), module],
            cwd=REPOSITORY_ROOT,
            check=False,
        )
        if result.returncode != 0:
            failures.append(module)
    print(f"\nTrainer portable modules: {len(modules)}")
    if failures:
        print("Failed modules:")
        for module in failures:
            print(f"- {module}")
        return 1
    print("All Trainer portable modules passed in isolated processes.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
