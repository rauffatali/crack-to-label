from __future__ import annotations

from pathlib import Path
import subprocess
import sys


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
RUNNER = REPOSITORY_ROOT / "tests" / "ci_trainer_module.py"


def _run_probe(path: Path) -> subprocess.CompletedProcess[str]:
    """
    Run the CI trainer against a probe file.
    
    Parameters:
    	path (Path): Path to the probe file within the repository.
    
    Returns:
    	subprocess.CompletedProcess[str]: The completed process result, including its captured output and exit status.
    """
    return subprocess.run(
        [sys.executable, str(RUNNER), str(path.relative_to(REPOSITORY_ROOT))],
        cwd=REPOSITORY_ROOT,
        text=True,
        capture_output=True,
        check=False,
    )


def test_ci_runner_executes_plain_pytest_functions(tmp_path: Path) -> None:
    # The runner deliberately accepts only files below tests/, so create the
    # short-lived probe there rather than weakening its path-containment guard.
    probe = REPOSITORY_ROOT / "tests" / "test_trainer__collection_probe.py"
    try:
        probe.write_text(
            "def test_plain_pytest_function_is_collected():\n"
            "    assert 6 * 7 == 42\n",
            encoding="utf-8",
        )
        result = _run_probe(probe)
    finally:
        probe.unlink(missing_ok=True)

    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    assert "1 passed" in output


def test_ci_runner_preserves_repository_and_test_import_roots(tmp_path: Path) -> None:
    probe = REPOSITORY_ROOT / "tests" / "test_trainer__repository_import_probe.py"
    try:
        probe.write_text(
            "import core.trainer.path_identity\n"
            "import test_trainer_path_identity\n\n"
            "def test_repository_imports_are_available():\n"
            "    assert core.trainer.path_identity is not None\n",
            encoding="utf-8",
        )
        result = _run_probe(probe)
    finally:
        probe.unlink(missing_ok=True)

    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    assert "1 passed" in output


def test_ci_runner_fails_when_a_trainer_test_file_collects_nothing(tmp_path: Path) -> None:
    probe = REPOSITORY_ROOT / "tests" / "test_trainer__empty_collection_probe.py"
    try:
        probe.write_text("VALUE = 1\n", encoding="utf-8")
        result = _run_probe(probe)
    finally:
        probe.unlink(missing_ok=True)

    output = result.stdout + result.stderr
    assert result.returncode != 0, output
    assert "no tests ran" in output.lower() or "collected 0 items" in output.lower()
