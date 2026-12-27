"""Noncreating adapters over the existing persisted TrainingRun authority."""


import csv
import io

from fastapi import HTTPException
from core.storage import ApplicationStorage, StorageError
from core.storage import paths
from core.trainer import training_run as domain
from core.trainer.training_run_store import TrainingRunStore
from core.trainer.training_history_archive import HistoryArchiveError
from ..schemas import TrainerRunRecord, TrainerRunEvent


def invalid():
    raise HTTPException(422, detail={"code": "invalid_run_query",
                                    "message": "The run query is invalid."})


def validate(scope, run_id=None, cursor=None, limit="100", sequence="0"):
    if type(scope) is not str or not domain._SHA.fullmatch(scope):
        invalid()
    for value in (run_id, cursor):
        if value is not None and (type(value) is not str or not domain._UUID.fullmatch(value)):
            invalid()
    for value, low, high in ((limit, 1, 100), (sequence, 0, 65535)):
        if (type(value) is not str or len(value) > 5
                or not value.isascii() or not value.isdecimal()
                or str(int(value)) != value or not low <= int(value) <= high):
            invalid()
    return int(limit), int(sequence)


def _error(exc):
    code = exc.code
    if code in {"project_not_found", "run_store_not_found", "run_not_found"}:
        status, public = 404, "run_not_found"
    elif code in {"storage_unavailable", "run_store_unavailable"}:
        status, public = 503, "run_storage_unavailable"
    else:
        status, public = 409, "run_storage_conflict"
    raise HTTPException(status, detail={"code": public,
                                       "message": "Run history cannot be read."}) from exc


def _store(scope):
    root = paths.resolve_application_root()
    if paths.inspect_path(root) is None:
        raise HTTPException(404, detail={"code": "run_not_found",
                                        "message": "Run history cannot be read."})
    application = ApplicationStorage.open(root_override=root)
    project = application.open_project(scope)
    try:
        return TrainingRunStore.open(project=project)
    except domain.TrainingRunError as error:
        if error.code != "run_store_unavailable":
            raise
        try:
            return TrainingRunStore.open(project=project, inspect_pending=True)
        except domain.TrainingRunError:
            raise error from None


def project_run(run):
    return project_run_wire(run.to_dict())


def project_run_wire(value):
    """Project a freshly validated local wire without reparsing its plan."""
    names = ("run_id", "execution_kind", "state", "revision", "last_event_sequence",
             "created_at", "updated_at", "started_at", "finished_at",
             "cancel_requested_at", "progress", "result", "error")
    projected = {name: value[name] for name in names}
    projected["plan_id"] = value["plan"]["plan_id"]
    if "submission" in value:
        projected["submission_id"] = value["submission"]["submission_id"]
        projected["retry_of"] = value["submission"]["retry_of"]
    if "evaluation" in value:
        intent = value["evaluation"]
        if "intake_id" in intent:
            projected["evaluation_intake_id"] = intent["intake_id"]
        else:
            projected["evaluation_source_run_id"] = intent["source_run_id"]
            projected["evaluation_checkpoint_role"] = intent["checkpoint_role"]
        projected["evaluation_dataset"] = intent["dataset"]
    projected["process_exit"] = value["launch"]["process_exit"] if value["launch"] else None
    from core.trainer.training_interruption import eligible, latest, recovery_id
    from core.trainer.training_continuation import continuation_of
    continuation = continuation_of(value["plan"])
    if "evaluation" not in value and continuation is not None:
        projected["continuation"] = {
            "source_run_id": continuation["source_run_id"], "source_epoch": continuation["source_epoch"],
            "target_epoch": continuation["source_epoch"] + value["progress"]["total"],
            "mode": "expanded" if "dataset_expansion" in continuation else
                    "recovery" if "source_recovery_sha256" in continuation else "same_dataset"}
    if "evaluation" not in value and value["execution_kind"] == domain.PROVIDER_KIND:
        from core.trainer.training_capacity import LOCAL_RESEARCH_RECIPE
        projected["resume_candidate"] = (value["state"] == "SUCCEEDED" and
            (value.get("submission_admission") or {}).get("recipe") == LOCAL_RESEARCH_RECIPE and
            (continuation or {}).get("source_epoch", 0) + value["progress"]["completed"] < 500) or eligible(value)
    fact = latest(value)
    if fact is not None and value["state"] != "SUCCEEDED":
        continuation = continuation_of(value["plan"])
        offset = continuation["source_epoch"] if continuation else 0
        projected["recovery_checkpoint"] = {**fact,
            "cumulative_epoch": offset + fact["phase_epoch"],
            "target_epoch": offset + value["progress"]["total"],
            "source_recovery_sha256": recovery_id(value),
            "cessation_recorded": eligible(value)}
    if value["state"] in {"SUCCEEDED", "FAILED", "CANCELLED"}:
        projected["archive_eligible"] = value["launch"] is None or value["launch"]["process_exit"] is not None
    else:
        projected["archive_eligible"] = False
    return TrainerRunRecord.model_validate(projected)


def project_event(event):
    value = event.to_dict()
    kind = value["kind"]
    allowed = {"progress_updated": ("progress",), "execution_terminal": ("state", "result", "error"),
               "process_exit_observed": ("process_exit",)}.get(kind, ())
    return TrainerRunEvent.model_validate({
        **{name: value[name] for name in ("run_id", "sequence", "timestamp", "kind")},
        "payload": {name: value["payload"][name] for name in allowed},
    })


def read_runs(scope, *, run_id=None, cursor=None, limit="100", sequence="0", events=False, recent=False):
    size, after = validate(scope, run_id, cursor, limit, sequence)
    try:
        store = _store(scope)
        if run_id is None:
            listing = store.list_recent_runs if recent else store.list_runs
            rows = listing(after_run_id=cursor, limit=size + 1)
            from core.trainer.training_history_archive import snapshot, deleted_ids

            removed, _ = deleted_ids(snapshot(store._project, store=store))
            items = [project_run(row) for row in rows[:size] if row.run_id not in removed]
            return {"project_scope": scope, "items": items, "has_more": len(rows) > size,
                    "next_after_run_id": rows[size-1].run_id if len(rows) > size else None}
        from core.trainer.training_history_archive import assert_retained

        assert_retained(store, run_id=run_id)
        if not events:
            return {"project_scope": scope, "run": project_run(store.get(run_id))}
        rows = store.events(run_id, after_sequence=after, limit=size + 1)
        items = [project_event(row) for row in rows[:size]]
        return {"project_scope": scope, "run_id": run_id, "items": items,
                "has_more": len(rows) > size,
                "next_after_sequence": items[-1].sequence if len(rows) > size else None}
    except (StorageError, domain.TrainingRunError, HistoryArchiveError) as exc:
        _error(exc)


def read_live_monitor(scope, run_id):
    from core.trainer.training_live_monitor import snapshot_for

    validate(scope, run_id)
    try:
        from core.trainer.training_history_archive import assert_retained

        store = _store(scope)
        assert_retained(store, run_id=run_id)
        run = store.get(run_id)
        return {"project_scope": scope, "run": project_run(run), "live": snapshot_for(run)}
    except (StorageError, domain.TrainingRunError, HistoryArchiveError) as exc:
        _error(exc)


def read_artifacts(scope, run_id):
    from core.trainer.training_verified_output import open_verified_output

    validate(scope, run_id)
    try:
        store = _store(scope)
        run = store.get(run_id).to_dict()
        if run["state"] != "SUCCEEDED" or run["execution_kind"] != domain.PROVIDER_KIND:
            raise HTTPException(404, detail={"code": "artifacts_not_found"})
        with open_verified_output(store, run, allow_reclaimed=True) as verified:
            return {"output_sha256": run["result"]["output_sha256"], "items": verified.artifacts()}
    except (StorageError, domain.TrainingRunError, HistoryArchiveError) as exc:
        _error(exc)
    except OSError as exc:
        raise HTTPException(409, detail={"code": "run_storage_conflict"}) from exc

def read_results(scope, run_id):
    from core.trainer.training_scientific_results import UnverifiedEvaluation, read_verified_result
    from core.trainer.training_verified_output import open_verified_output

    validate(scope, run_id)
    try:
        store = _store(scope)
        run = store.get(run_id).to_dict()
        with open_verified_output(store, run, allow_reclaimed=True) as verified:
            return read_verified_result(run, verified)
    except UnverifiedEvaluation as exc:
        raise HTTPException(409, detail={"code": "evaluation_metrics_unverified",
            "message": "Retained evaluation metrics failed scientific validation."}) from exc
    except (StorageError, domain.TrainingRunError, HistoryArchiveError) as exc:
        _error(exc)
    except OSError as exc:
        raise HTTPException(409, detail={"code": "run_storage_conflict"}) from exc


def export_results(value):
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer)
    if value["kind"] in ("training", "historical_training") and value.get("epochs"):
        keys = ["epoch", *sorted(set().union(*(row.keys() for row in value["epochs"])) - {"epoch"})]
        prefix = ["run_id", "output_sha256"]
        identity = [value["run_id"], value["output_sha256"]]
        if value["kind"] == "historical_training":
            prefix.append("checkpoint_sha256")
            identity.append(next((item["sha256"] for item in value["artifacts"] if item["role"] == "checkpoint"),
                                 None))
        writer.writerow([*prefix, *keys])
        for observation in value["epochs"]:
            writer.writerow([*identity, *(observation.get(key) for key in keys)])
    elif value["kind"] == "evaluation":
        keys = ("precision", "recall", "map50", "map50_95")
        shape = (value.get("pixel_metrics") or {}).get("shape_profile")
        extra = ["shape_metric", "shape_value", "shape_status", "normalized_value", "defined_count",
                 "boundary_tolerance_px", "shape_profile_version"] if shape else []
        writer.writerow(["run_id", "output_sha256", "class_id", "instances", "metric_group", *keys,
                         "member_id", "truth_pixels", "predicted_pixels", "intersection_pixels", "union_pixels", "iou",
                         "dice", "image_count", "precision_image_count", "recall_image_count", *extra])
        def emit(row):
            writer.writerow([*row, *([None] * len(extra))])
        for row in (value["metrics"], *value["metrics"]["classes"]):
            for group in ("box", "mask"):
                if row[group] is not None:
                    emit([value["run_id"], value["output_sha256"], row.get("class_id", "all"),
                                     row["instances"], group, *(row[group][key] for key in keys), *([None] * 10)])
        for cls in (value.get("pixel_metrics") or {}).get("classes", []):
            prefix = [value["run_id"], value["output_sha256"], cls["class_id"], None]
            for row in cls["per_image"]:
                emit([*prefix, "pixel",
                                 row["precision"], row["recall"], None, None, row["member_id"],
                                 *(row[key] for key in ("truth", "predicted", "intersection", "union", "iou", "dice")),
                                 None, None, None])
            for group, stats in (("pixel_macro", cls), ("pixel_foreground_macro", cls["foreground_positive"]),
                                 ("pixel_background_macro", cls["background_only"])):
                emit([*prefix, group, stats["mean_precision"], stats["mean_recall"], None, None,
                                 *([None] * 5), stats["mean_iou"], stats["mean_dice"], stats["image_count"],
                                 stats["precision_image_count"], stats["recall_image_count"]])
            emit([*prefix, "pixel_micro", cls["global_precision"], cls["global_recall"], None, None, None,
                             *(cls[f"global_{metric}"] for metric in ("truth", "predicted", "intersection", "union",
                                                                       "iou", "dice")),
                             cls["image_count"], None, None])
            if shape:
                tolerance = shape["boundary_tolerance_pixels"]
                for row in cls["per_image"]:
                    for metric, observation in row["shape_metrics"].items():
                        radius = tolerance * (2 if metric.endswith("sensitivity") else 1) if metric.startswith("boundary") else None
                        writer.writerow([*prefix, "shape", *([None]*4), row["member_id"], *([None]*9),
                            metric, observation["value"], observation["status"], observation.get("normalized_value"),
                            None, radius, shape["schema_version"]])
                for subset, metrics in cls["shape_metrics"].items():
                    for metric, summary in metrics.items():
                        radius = tolerance * (2 if metric.endswith("sensitivity") else 1) if metric.startswith("boundary") else None
                        writer.writerow([*prefix, "shape_"+subset+"_macro", *([None]*11),
                            summary["image_count"], None, None, metric, summary["mean"], None,
                            summary.get("mean_normalized"), summary["defined_count"], radius, shape["schema_version"]])
    else:
        writer.writerow(["run_id", "output_sha256", "role", "bytes", "sha256"])
        for artifact in value["artifacts"]:
            writer.writerow([value["run_id"], value["output_sha256"], artifact["role"],
                             artifact["bytes"], artifact["sha256"]])
    return buffer.getvalue()
