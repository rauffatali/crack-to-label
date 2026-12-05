"""Noncreating adapters over the existing persisted TrainingRun authority."""


import csv
import io

from fastapi import HTTPException
from core.storage import ApplicationStorage, StorageError
from core.storage import paths
from core.trainer import training_run as domain
from core.trainer.training_run_store import TrainingRunStore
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
    value = run.to_dict()
    names = ("run_id", "execution_kind", "state", "revision", "last_event_sequence",
             "created_at", "updated_at", "started_at", "finished_at",
             "cancel_requested_at", "progress", "result", "error")
    projected = {name: value[name] for name in names}
    projected["plan_id"] = run.plan_id
    if "submission" in value:
        projected["submission_id"] = value["submission"]["submission_id"]
        projected["retry_of"] = value["submission"]["retry_of"]
    if "evaluation" in value:
        projected["evaluation_source_run_id"] = value["evaluation"]["source_run_id"]
    projected["process_exit"] = value["launch"]["process_exit"] if value["launch"] else None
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


def read_runs(scope, *, run_id=None, cursor=None, limit="100", sequence="0", events=False):
    size, after = validate(scope, run_id, cursor, limit, sequence)
    try:
        store = _store(scope)
        if run_id is None:
            rows = store.list_runs(after_run_id=cursor, limit=size + 1)
            items = [project_run(row) for row in rows[:size]]
            return {"project_scope": scope, "items": items, "has_more": len(rows) > size,
                    "next_after_run_id": items[-1].run_id if len(rows) > size else None}
        if not events:
            return {"project_scope": scope, "run": project_run(store.get(run_id))}
        rows = store.events(run_id, after_sequence=after, limit=size + 1)
        items = [project_event(row) for row in rows[:size]]
        return {"project_scope": scope, "run_id": run_id, "items": items,
                "has_more": len(rows) > size,
                "next_after_sequence": items[-1].sequence if len(rows) > size else None}
    except (StorageError, domain.TrainingRunError) as exc:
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
    except (StorageError, domain.TrainingRunError) as exc:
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
    except (StorageError, domain.TrainingRunError) as exc:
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
        writer.writerow(["run_id", "output_sha256", "class_id", "instances", "metric_group", *keys,
                         "member_id", "truth_pixels", "predicted_pixels", "intersection_pixels", "union_pixels", "iou",
                         "dice", "image_count", "precision_image_count", "recall_image_count"])
        for row in (value["metrics"], *value["metrics"]["classes"]):
            for group in ("box", "mask"):
                if row[group] is not None:
                    writer.writerow([value["run_id"], value["output_sha256"], row.get("class_id", "all"),
                                     row["instances"], group, *(row[group][key] for key in keys), *([None] * 10)])
        for cls in (value.get("pixel_metrics") or {}).get("classes", []):
            prefix = [value["run_id"], value["output_sha256"], cls["class_id"], None]
            for row in cls["per_image"]:
                writer.writerow([*prefix, "pixel",
                                 row["precision"], row["recall"], None, None, row["member_id"],
                                 *(row[key] for key in ("truth", "predicted", "intersection", "union", "iou", "dice")),
                                 None, None, None])
            for group, stats in (("pixel_macro", cls), ("pixel_foreground_macro", cls["foreground_positive"]),
                                 ("pixel_background_macro", cls["background_only"])):
                writer.writerow([*prefix, group, stats["mean_precision"], stats["mean_recall"], None, None,
                                 *([None] * 5), stats["mean_iou"], stats["mean_dice"], stats["image_count"],
                                 stats["precision_image_count"], stats["recall_image_count"]])
            writer.writerow([*prefix, "pixel_micro", cls["global_precision"], cls["global_recall"], None, None, None,
                             *(cls[f"global_{metric}"] for metric in ("truth", "predicted", "intersection", "union",
                                                                       "iou", "dice")),
                             cls["image_count"], None, None])
    else:
        writer.writerow(["run_id", "output_sha256", "role", "bytes", "sha256"])
        for artifact in value["artifacts"]:
            writer.writerow([value["run_id"], value["output_sha256"], artifact["role"],
                             artifact["bytes"], artifact["sha256"]])
    return buffer.getvalue()
