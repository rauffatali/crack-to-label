from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
PROGRESS_COMPONENT = (
    REPO_ROOT
    / "gui"
    / "web"
    / "frontend"
    / "src"
    / "components"
    / "trainer"
    / "TrainerPreparationProgress.tsx"
)


def _source() -> str:
    return PROGRESS_COMPONENT.read_text(encoding="utf-8")


def test_progress_control_does_not_use_mutation_observer_loop() -> None:
    source = _source()
    assert "new MutationObserver" not in source
    assert "observer.observe(document.body" not in source


def test_progress_control_uses_bounded_idempotent_sync() -> None:
    source = _source()
    assert "window.setInterval(lock, 750)" in source
    assert "candidate.textContent?.trim() !== 'Validation in progress…'" in source
    assert "window.clearInterval(timer)" in source


def test_progress_polling_remains_available_during_heavy_work() -> None:
    source = _source()
    assert "'/api/trainer/preparation-progress'" in source
    assert "window.setInterval(() => { void refresh() }, 600)" in source
    assert "if (!progress?.active) return null" in source
