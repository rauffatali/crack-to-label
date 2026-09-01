from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "gui" / "web" / "frontend" / "src" / "App.tsx"
HUMAN_LOOP_ENTRY = ROOT / "gui" / "web" / "frontend" / "src" / "pages" / "HumanLoopEntryPage.tsx"
SESSION_RESTORE = ROOT / "gui" / "web" / "frontend" / "src" / "lib" / "sessionRestore.ts"


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def test_first_backend_handshake_rehydrates_backend_dataset_session() -> None:
    app = _read(APP)
    restore = _read(SESSION_RESTORE)

    # A populated browser store is not proof that the current backend process
    # owns the same in-memory dataset session. The first health handshake must
    # replay the persisted dataset just like a detected backend restart does.
    assert "tryRestoreWebSession({ force: firstReady || processChanged })" in app
    assert "tryRestoreWebSession({ force: processChanged })" not in app

    # Forced restore must bypass the browser-only shortcut and reach /dataset/load.
    assert "if (!options.force && useStore.getState().images.length > 0)" in restore
    assert "const r = await api.loadDataset(snap.datasetPath" in restore


def test_human_loop_repairs_only_the_matching_setup_dataset() -> None:
    source = _read(HUMAN_LOOP_ENTRY)

    # Human Loop may be entered during the few seconds between a backend restart
    # and the global health poll. It should repair the process-local dataset
    # session instead of bouncing the user back to Setup.
    assert "!next.dataset_loaded && next.dataset_available && next.dataset_path" in source
    assert "const saved = loadWebSession()" in source
    assert "comparableDatasetPath(saved.datasetPath)" in source
    assert "comparableDatasetPath(next.dataset_path)" in source
    assert "tryRestoreWebSession({ force: true })" in source
    assert "if (restore.status === 'restored')" in source
    assert "next = await fetchWorkflowState()" in source

    # The saved Setup path must match the workflow dataset before any automatic
    # repair. This prevents an older configured dataset from being loaded silently.
    comparison = "comparableDatasetPath(saved.datasetPath)\n          === comparableDatasetPath(next.dataset_path)"
    assert comparison in source
