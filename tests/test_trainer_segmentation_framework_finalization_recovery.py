from types import SimpleNamespace

from models.train.ultralytics.ultralytics_segmentation_training_worker import (
    _recoverable_framework_finalization_failure,
)


def _model_with_completed_state(
    tmp_path,
    *,
    epoch: int = 49,
    epochs: int = 50,
    include_last: bool = True,
    include_metrics: bool = True,
):
    weights = tmp_path / "weights"
    weights.mkdir()
    last = weights / "last.pt"
    best = weights / "best.pt"
    if include_last:
        last.write_bytes(b"last-checkpoint")
    best.write_bytes(b"best-checkpoint")

    metrics = (
        {
            "metrics/precision(M)": 0.55,
            "metrics/recall(M)": 0.44,
            "metrics/mAP50(M)": 0.33,
            "metrics/mAP50-95(M)": 0.22,
        }
        if include_metrics
        else {}
    )
    trainer = SimpleNamespace(
        epoch=epoch,
        args=SimpleNamespace(epochs=epochs),
        last=last,
        best=best,
        metrics=metrics,
        validator=None,
        loss_names=(),
        loss_items=None,
    )
    return SimpleNamespace(trainer=trainer)


def test_recovers_file_not_found_only_after_all_epochs_and_verified_evidence(tmp_path):
    model = _model_with_completed_state(tmp_path)

    recovery = _recoverable_framework_finalization_failure(
        model,
        FileNotFoundError("post-training checkpoint reload failed"),
    )

    assert recovery is not None
    assert recovery["recovered"] is True
    assert recovery["completed_epochs"] == 50
    assert recovery["expected_epochs"] == 50
    assert recovery["last_checkpoint_bytes"] > 0
    assert recovery["best_checkpoint_present"] is True


def test_does_not_recover_file_not_found_before_requested_epochs_complete(tmp_path):
    model = _model_with_completed_state(tmp_path, epoch=48, epochs=50)

    recovery = _recoverable_framework_finalization_failure(
        model,
        FileNotFoundError("dataset file disappeared during training"),
    )

    assert recovery is None


def test_does_not_recover_without_required_last_checkpoint(tmp_path):
    model = _model_with_completed_state(tmp_path, include_last=False)

    recovery = _recoverable_framework_finalization_failure(
        model,
        FileNotFoundError("post-training checkpoint reload failed"),
    )

    assert recovery is None


def test_does_not_recover_without_final_segmentation_metrics(tmp_path):
    model = _model_with_completed_state(tmp_path, include_metrics=False)

    recovery = _recoverable_framework_finalization_failure(
        model,
        FileNotFoundError("post-training checkpoint reload failed"),
    )

    assert recovery is None


def test_does_not_recover_unrelated_exception_even_after_completed_training(tmp_path):
    model = _model_with_completed_state(tmp_path)

    recovery = _recoverable_framework_finalization_failure(
        model,
        RuntimeError("some unrelated finalization error"),
    )

    assert recovery is None
