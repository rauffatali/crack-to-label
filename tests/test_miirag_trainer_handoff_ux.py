from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
FRONTEND = ROOT / "gui" / "web" / "frontend" / "src"


def _read(relative: str) -> str:
    return (FRONTEND / relative).read_text(encoding="utf-8")


def test_adaptation_binds_frozen_feedback_only_to_trainer_context():
    api = _read("api/miirag.ts")
    start = api.index("export async function prepareMiiragAdaptation")
    section = api[start:api.index("export async function adoptMiiragCandidateFromTrainer", start)]
    assert "data.training_dataset_path" in section
    assert "'/trainer/dataset-context'" in section
    assert "source_dataset_path: data.source_dataset_path" in section
    assert "role: 'human-loop-feedback'" in section
    # The frozen feedback batch must never replace Setup/Annotator's global dataset.
    assert "http.post('/dataset/load'" not in section


def test_handoff_locks_training_data_to_source_dataset_and_auto_selects_membership():
    panel = _read("components/trainer/TrainingDataPanel.tsx")
    wrapper = _read("pages/TrainerPageV2Scrollable.tsx")
    # Durable workflow state, not a mount-time browser flag, owns whether the
    # Human Loop handoff is active. Resync must release the lock after cancel/finalize.
    assert "currentHumanLoopHandoffId" in panel
    assert "const initialHandoffId" in panel
    assert "setHumanLoopHandoff(active)" in panel
    assert "setSource('source_dataset')" in panel
    assert "TRAINER_RESYNC_EVENT" in panel
    assert "api.getTrainingSelection('source_dataset', 'all')" in panel
    assert "Frozen Human Loop feedback selected automatically" in panel
    assert "disabled={humanLoopHandoff || selectionBusy" in panel
    assert 'human-loop-handoff-locked [data-testid="training-bulk-actions"]' in wrapper
    assert 'human-loop-handoff-locked [data-testid="training-subset-actions"]' in wrapper


def test_handoff_exposes_only_segmentation_family_and_exact_parent_checkpoint():
    wrapper = _read("pages/TrainerPageV2Scrollable.tsx")
    assert "HumanLoopTrainerPolicy" in wrapper
    assert "family.family_id === 'yolo11-segmentation'" in wrapper
    assert "handoff.parent_checkpoint_registry_id" in wrapper
    assert "response.checkpoints.filter((item) => item.registry_id === parentId)" in wrapper
    assert "getTrainerCapabilities = originalCapabilities" in wrapper
    assert "getTrainingBaseCheckpoints = originalCheckpoints" in wrapper


def test_handoff_cannot_escape_to_unrelated_existing_snapshot_workspace():
    wrapper = _read("pages/TrainerPageV2Scrollable.tsx")
    assert "!humanLoopHandoff && workspace === 'snapshots'" in wrapper
    assert "Human Loop candidate training." in wrapper
    assert "frozen feedback dataset" in wrapper
    assert "exact parent checkpoint" in wrapper
    assert "!humanLoopHandoff && hasRecoveryData" in wrapper


def test_workflow_routes_candidate_training_with_handoff_identity():
    workflow = (ROOT / "core" / "miirag" / "workflow_state.py").read_text(encoding="utf-8")
    assert 'pending_handoff.get("handoff_id")' in workflow
    assert 'f"/trainer?handoff={quote(handoff_id' in workflow


def test_trainer_handoff_opens_directly_in_candidate_wizard_and_locks_purpose():
    trainer = _read("pages/TrainerPageV2.tsx")
    assert "readTrainerEntryIntent" in trainer
    assert "params.get('handoff')" in trainer
    assert "purpose: 'miirag-v1'" in trainer
    assert "initialEntryIntent ? 'wizard' : 'library'" in trainer
    assert "lockedPurpose={entryIntent?.handoffId ? 'miirag-v1' : null}" in trainer
    assert "Human Loop candidate adaptation" in trainer
    assert 'to="/human-loop"' in trainer


def test_handoff_keeps_single_outer_trainer_scroll_owner():
    wrapper = _read("pages/TrainerPageV2Scrollable.tsx")
    assert "trainer-scroll-frame h-full min-h-0 overflow-y-auto" in wrapper
    assert wrapper.count("trainer-scroll-frame h-full min-h-0 overflow-y-auto") == 1


def test_handoff_assistant_never_reloads_the_global_annotator_dataset():
    assistant = _read("components/miirag/HumanLoopTrainerHandoff.tsx")
    api = _read("api/miirag.ts")
    assert "ensureMiiragTrainerDatasetContext(handoff)" in assistant
    assert "api.loadDataset" not in assistant
    assert "api.getDatasetInfo" not in assistant
    ensure_start = api.index("export async function ensureMiiragTrainerDatasetContext")
    ensure_end = api.index("export async function prepareMiiragAdaptation", ensure_start)
    ensure_section = api[ensure_start:ensure_end]
    assert "'/trainer/dataset-context'" in ensure_section
    assert "http.get" in ensure_section
    assert "http.post" in ensure_section
    assert "'/dataset/load'" not in ensure_section

