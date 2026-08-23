from pathlib import Path


SOURCE = Path("gui/web/frontend/src/pages/TrainerPageV2Scrollable.tsx")


def test_trainer_page_is_primary_landing_surface() -> None:
    text = SOURCE.read_text(encoding="utf-8")
    trainer_index = text.index("<TrainerPageV2 key={trainerRevision} />")
    recovery_index = text.index("Recovery & prepared training data")
    assert trainer_index < recovery_index
    assert "<WorkflowStatusCard" not in text
    assert "Set up Human Loop" not in text


def test_recovery_and_snapshot_tools_are_progressively_disclosed() -> None:
    text = SOURCE.read_text(encoding="utf-8")
    assert '<details className="rounded-xl border border-gray-700/80 bg-gray-800/45">' in text
    assert "Open only when you need to resume previous work." in text
    assert "<TrainingRecoveryPanel" in text
    assert "Open snapshots" in text


def test_human_loop_context_only_renders_for_real_handoff() -> None:
    text = SOURCE.read_text(encoding="utf-8")
    assert "{humanLoopHandoff && (" in text
    assert "Human Loop candidate training." in text
    assert "human-loop-handoff-locked" in text
