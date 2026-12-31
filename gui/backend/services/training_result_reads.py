"""Result display reads. Recorded projections are not fresh artifact custody."""
from fastapi import HTTPException

from core.storage import StorageError
from core.trainer import training_run as domain, training_submission_store as submissions
from core.trainer.training_history_archive import assert_retained, HistoryArchiveError
from core.trainer.training_run_store import TrainingRunStore, _load, _memoized_read
from core.trainer.training_result_manifest import open_recorded_output, remember
from core.trainer.training_verified_output import open_verified_output
from core.trainer.training_scientific_results import UnverifiedEvaluation, read_verified_result
from . import training_run_reads as reads


def result_for(store, run, *, backfill=False, full=False, recorded_reader=None):
    """Return a result projection and its verification scope."""
    if not full:
        opened = open_recorded_output(store, run) if recorded_reader is None else recorded_reader(run)
        with opened as output:
            value = read_verified_result(run, output) if output is not None else None
        if value is not None:
            if recorded_reader is None:
                assert_retained(store, run_id=run["run_id"])
            return {**value, "verification": "recorded"}, "recorded"
        if not backfill:
            return None, "pending"
    with open_verified_output(store, run, allow_reclaimed=True) as output:
        value = read_verified_result(run, output)
        if not output.reclamation:
            remember(store._project, run, [(name, size, digest) for name, (size, digest) in output.rows.items()])
    assert_retained(store, run_id=run["run_id"])
    return value, "verified"


def read_context_record(store, connection, wire):
    commitment = wire.get("submission")
    if not commitment:
        return None
    # _load has already validated the reciprocal association in this transaction.
    receipt = submissions._read(connection, store._marker, commitment["submission_id"])
    if receipt is None or receipt["run_id"] != wire["run_id"]:
        domain._fail("submission_corrupt")
    intent = receipt["intent"]
    return {key: intent[key] for key in ("experiment_name", "experiment_description") if key in intent}


def read_view(project, run_id, *, full):
    try:
        with TrainingRunStore._read_transaction(project=project) as (store, connection), _memoized_read(connection):
            run = _load(connection, run_id, store._marker).to_dict()
            metadata = read_context_record(store, connection, run)
        if run["state"] != "SUCCEEDED" or run["execution_kind"] != domain.PROVIDER_KIND:
            domain._fail("run_not_found")
        result, verification = result_for(store, run, full=full)
        return {"project_scope": project.scope_id, "run": reads.project_run_wire(run).model_dump(mode="json"),
                "result": result, "verification": verification, "metadata": metadata}
    except UnverifiedEvaluation as exc:
        raise HTTPException(409, detail={"code": "evaluation_metrics_unverified"}) from exc
    except (StorageError, domain.TrainingRunError, HistoryArchiveError) as exc:
        reads._error(exc)
    except OSError as exc:
        raise HTTPException(409, detail={"code": "run_storage_conflict"}) from exc
