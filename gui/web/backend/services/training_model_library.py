"""Read-only, paginated projections for the Trainer model library.

Completion and registration are independent. Verify scientific artifacts with
the same readers used by the results workspace; never infer checkpoint roles
from a successful execution or trust a cached frontend score.
"""
from contextlib import nullcontext

from fastapi import HTTPException

from core.storage import StorageError
from core.trainer.model_lake_metrics import epoch_validation_scores
from core.trainer import training_run as domain, training_submission_store as submissions
from core.trainer.training_history_archive import HistoryArchiveError

from . import training_run_reads as reads
from .training_test_comparison import project_test_result

_MAX_SCAN = 25
_MAX_VERIFICATIONS = 8


def _matches_run(run, result, *, allow_recorded=False):
    return (result is not None and (result.get("verification") == "verified"
                                   or (allow_recorded and result.get("verification") == "recorded"))
            and result["run_id"] == run["run_id"] and result["project_scope"] == run["scope_id"]
            and result["output_sha256"] == run["result"]["output_sha256"])


def _completed(store, run, result, *, metadata=None, summary=False, pending=False):
    plan = run["plan"]
    row = {
        "run_id": run["run_id"], "output_sha256": run["result"]["output_sha256"],
        "model": plan["model_identity"], "task": plan["task_identity"]["task_kind"],
        "finished_at": run["finished_at"], "completed_epochs": run["progress"]["completed"],
        "total_epochs": plan["training_config"]["epochs"],
        "result_kind": "unavailable", "checkpoints": [],
    }
    if summary:
        if metadata and metadata.get("experiment_name"):
            row["experiment_name"] = metadata["experiment_name"]
        if pending:
            row["result_kind"] = "pending"
            return row
    elif commitment := run.get("submission"):
        # The persisted reciprocal binding validates display metadata. It is
        # not used to select checkpoint bytes or derive scientific metrics.
        record, associated = submissions.get(store, commitment["submission_id"])
        if (record is not None and associated is not None and associated.run_id == run["run_id"]
                and record["scope_id"] == run["scope_id"]):
            if name := record["intent"].get("experiment_name"):
                row["experiment_name"] = name
    if not _matches_run(run, result, allow_recorded=summary):
        return row
    if result["kind"] not in ("training", "historical_training"):
        return row
    row["result_kind"] = result["kind"]
    if summary:
        row["verification"] = result["verification"]
    if "workspace_state" in result:
        row["workspace_state"] = result["workspace_state"]
    if "artifact_cleanup_state" in result:
        row["artifact_cleanup_state"] = result["artifact_cleanup_state"]
    if result["kind"] == "historical_training":
        row["checkpoints"] = [
            {**item, "epoch": None, "validation": None}
            for item in result["artifacts"] if item["role"] == "checkpoint"]
        return row
    if state := result.get("resume_state"):
        row["resume_state"] = state
    if continuation := result.get("continuation"):
        row["continuation"] = continuation
    for role in ("best", "last"):
        checkpoint = result["checkpoints"].get(role)
        if checkpoint is None:
            continue
        epoch = result["best"] if role == "best" else result["final"]
        validation = None
        if checkpoint["epoch"] is not None and epoch is not None and epoch["epoch"] == checkpoint["epoch"]:
            validation = epoch_validation_scores(epoch)
        row["checkpoints"].append({**checkpoint, "validation": validation})
    return row


def read_page(scope, cursor, limit, *, project=None, summary=False, backfill=False, source_run_id=None,
              include_validation=False):
    requested, _ = reads.validate(scope, run_id=source_run_id, cursor=cursor, limit=limit)
    if source_run_id is not None and not summary:
        reads.invalid()
    max_verified = min(requested, _MAX_VERIFICATIONS)
    try:
        from core.trainer import training_history_archive as archive
        from core.trainer.training_run_store import TrainingRunStore, _load, _memoized_read
        from core.trainer.training_result_manifest import _recorded_batch
        from .training_result_reads import result_for as display_result, read_context_record

        metadata = {}
        source_wire = None
        if summary:
            with archive._directory(project) as directory:
                with TrainingRunStore._read_transaction(project=project) as (store, connection), _memoized_read(connection):
                    archive_state = archive._public(archive._read(project, store, directory))
                    removed, _ = archive.deleted_ids(archive_state)
                    if source_run_id is None:
                        records = [record.to_dict() for record in store._recent_page(connection, cursor, _MAX_SCAN + 1)]
                        for run in records:
                            if run["run_id"] not in removed and run["state"] == "SUCCEEDED" and not run.get("evaluation"):
                                metadata[run["run_id"]] = read_context_record(store, connection, run)
                    else:
                        source_wire = _load(connection, source_run_id, store._marker).to_dict()
                        if (source_run_id in removed or source_wire["state"] != "SUCCEEDED"
                                or source_wire["execution_kind"] != domain.PROVIDER_KIND or source_wire.get("evaluation")):
                            domain._fail("run_not_found")
                        records = [record.to_dict() for record in
                                   store._test_evaluation_page(connection, source_run_id, cursor, _MAX_SCAN + 1,
                                                               include_validation=include_validation)]
        else:
            store = reads._store(scope)
            removed, _ = archive.deleted_ids(archive.snapshot(store._project, store=store))
            records = [record.to_dict() for record in store.list_recent_runs(after_run_id=cursor, limit=_MAX_SCAN + 1)]
        known = {run["run_id"]: run for run in records}
        if source_wire is not None:
            known[source_run_id] = source_wire
        items, tests, validation, unavailable = [], [], [], []
        verified = {}
        attempts = 0

        def result_for(run_id):
            if run_id not in verified:
                try:
                    if summary:
                        from core.trainer.training_scientific_results import UnverifiedEvaluation

                        try:
                            run = known.get(run_id) or store.get(run_id).to_dict()
                            known[run_id] = run
                            value, status = display_result(store, run, backfill=backfill, recorded_reader=reader)
                            verified[run_id] = (value, "summary_pending" if status == "pending" else None)
                        except (domain.TrainingRunError, HistoryArchiveError, StorageError, OSError, UnverifiedEvaluation):
                            verified[run_id] = (None, "unverified")
                    else:
                        verified[run_id] = (reads.read_results(scope, run_id), None)
                except HTTPException as error:
                    code = error.detail.get("code", "unverified") if isinstance(error.detail, dict) else "unverified"
                    verified[run_id] = (None, code)
            return verified[run_id]

        with (_recorded_batch(store, archive_state) if summary else nullcontext(None)) as reader:
            scanned = 0
            for run in records[:_MAX_SCAN]:
                intent = run.get("evaluation")
                if run["run_id"] in removed or (intent and ("intake_id" in intent or intent["source_run_id"] in removed)):
                    scanned += 1
                    continue
                eligible = (run["state"] == "SUCCEEDED" and run["execution_kind"] == domain.PROVIDER_KIND
                            and (intent is None or intent["dataset"] == "independent_test" or
                                 include_validation and intent["dataset"] == "training_validation"))
                if eligible and attempts >= max_verified:
                    break
                scanned += 1
                if not eligible:
                    continue
                attempts += 1
                result, error = result_for(run["run_id"])
                if intent is None:
                    items.append(_completed(store, run, result, metadata=metadata.get(run["run_id"]),
                                            summary=summary, pending=error == "summary_pending"))
                elif _matches_run(run, result, allow_recorded=summary) and result.get("evaluation") == intent:
                    source, _ = result_for(intent["source_run_id"])
                    committed_source = known.get(intent["source_run_id"])
                    if committed_source is not None and (
                            committed_source["state"] != "SUCCEEDED" or committed_source.get("evaluation")
                            or committed_source["result"]["output_sha256"] != intent["source_output_sha256"]):
                        unavailable.append({"evaluation_run_id": run["run_id"], "code": "checkpoint_identity_mismatch"})
                        continue
                    if source is not None:
                        checkpoint = (source.get("checkpoints") or {}).get(intent["checkpoint_role"])
                        if (source.get("project_scope") != scope or source.get("run_id") != intent["source_run_id"]
                                or source.get("output_sha256") != intent["source_output_sha256"]
                                or checkpoint is None or checkpoint["sha256"] != intent["checkpoint_sha256"]):
                            unavailable.append({"evaluation_run_id": run["run_id"], "code": "checkpoint_identity_mismatch"})
                            continue
                    test = project_test_result(result, source, allow_recorded=summary,
                                               include_validation=include_validation,
                                               include_instance_classes=source_run_id is not None)
                    if test is not None and summary:
                        test["verification"] = result["verification"]
                    if test is not None:
                        (tests if intent["dataset"] == "independent_test" else validation).append(test)
                    else:
                        unavailable.append({"evaluation_run_id": run["run_id"], "code": "unverified"})
                else:
                    unavailable.append({"evaluation_run_id": run["run_id"], "code": error or "unverified"})
        if source_run_id is not None:
            # Even an empty page must not report a deleted source as retained.
            archive.assert_retained(store, run_id=source_run_id)
        return {
            "project_scope": scope, "items": items, "test_results": tests,
            **({"validation_results": validation} if include_validation else {}),
            **({"pending_summaries": sum(row["result_kind"] == "pending" for row in items) +
                sum(row["code"] == "summary_pending" for row in unavailable)} if summary else {}),
            "unavailable_tests": unavailable,
            "next_after_run_id": records[scanned - 1]["run_id"] if scanned and len(records) > scanned else None,
        }
    except (StorageError, domain.TrainingRunError, HistoryArchiveError) as error:
        reads._error(error)
