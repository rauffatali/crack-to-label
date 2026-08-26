from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def read(relative: str) -> str:
    return (ROOT / relative).read_text(encoding="utf-8")


def test_workflow_is_anchored_to_experiment_service_not_current_review_dataset():
    source = read("gui/web/backend/api/miirag_workflow.py")
    assert "service = experiment_service()" in source
    assert "ReviewCampaignStore(service.root)" in source
    assert "campaign_id=campaign.campaign_id" in source
    assert '"schema_version": 2' in source


def test_workflow_exposes_multidataset_campaign_progress():
    backend = read("gui/web/backend/api/miirag_workflow.py")
    frontend = read("gui/web/frontend/src/components/miirag/WorkflowStatusCard.tsx")
    for field in (
        "campaign_id",
        "campaign_dataset_count",
        "campaign_remaining",
        "campaign_current_dataset_compatible",
        "campaign_current_dataset_enrolled",
    ):
        assert field in backend
        assert field in frontend
    assert "Current dataset enrolled" in frontend
    assert "Current dataset incompatible" in frontend


def test_prediction_diagnostics_preserve_annotator_contract_and_log_threshold_context():
    diagnostics = read("gui/web/backend/prediction_diagnostics.py")
    main = read("gui/web/backend/main.py")
    assert 'str(scope.get("path", "")) == "/api/ai/predict"' in diagnostics
    assert "await send(message)" in diagnostics
    assert 'settings.get("confidence", 0.25)' in diagnostics
    assert 'settings.get("iou_threshold", 0.45)' in diagnostics
    assert 'settings.get("min_area", 500)' in diagnostics
    assert 'config.get("custom_path")' in diagnostics
    assert "AI prediction produced no detections" in diagnostics
    assert "app.add_middleware(PredictionDiagnosticsMiddleware)" in main


def test_campaign_adaptation_freezes_exact_campaign_records_with_source_provenance():
    source = read("core/miirag/project_adaptation.py")
    assert "prepare_multisource_feedback_yolo_dataset" in source
    assert "campaign_id=campaign_id" in source
    assert "record.campaign_id != campaign_id" in source
    assert "source_dataset_ids" in source
    assert "campaign_store.freeze(active_campaign.campaign_id)" in source
