"""Noncreating adapters over the existing persisted TrainingRun authority."""


from datetime import datetime
import csv
import io
import json
import math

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
    return TrainingRunStore.open(project=application.open_project(scope))


def project_run(run):
    value = run.to_dict()
    names = ("run_id", "execution_kind", "state", "revision", "last_event_sequence",
             "created_at", "updated_at", "started_at", "finished_at",
             "cancel_requested_at", "progress", "result", "error")
    projected = {name: value[name] for name in names}
    projected["plan_id"] = run.plan_id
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
        with open_verified_output(store, run) as verified:
            return {"output_sha256": run["result"]["output_sha256"], "items": verified.artifacts()}
    except (StorageError, domain.TrainingRunError) as exc:
        _error(exc)
    except OSError as exc:
        raise HTTPException(409, detail={"code": "run_storage_conflict"}) from exc

def _epoch_rows(data, epochs):
    from models.ultralytics.train.staged_output import METRIC_FIELD

    rows = []
    for epoch, encoded in enumerate(data.splitlines(keepends=True), 1):
        try:
            row = json.loads(encoded)
            if type(row) is not dict or domain._canonical(row) + b"\n" != encoded:
                domain._fail("provider_output_invalid")
        except (ValueError, RecursionError, UnicodeError):
            domain._fail("provider_output_invalid")
        domain._integer(row.get("epoch"), epoch, epoch)
        for key, value in row.items():
            if key != "epoch" and (not METRIC_FIELD.fullmatch(key) or value is not None
                                    and (type(value) not in (int, float) or not math.isfinite(value))):
                domain._fail("provider_output_invalid")
        rows.append(row)
    if len(rows) != epochs:
        domain._fail("provider_output_invalid")
    return rows


def _seconds(start, finish):
    if start is None or finish is None:
        return None
    return (datetime.fromisoformat(finish) - datetime.fromisoformat(start)).total_seconds()


def read_results(scope, run_id):
    from core.trainer.training_verified_output import open_verified_output
    from models.ultralytics.train.evaluation_output import read_metrics

    validate(scope, run_id)
    try:
        store = _store(scope)
        run = store.get(run_id).to_dict()
        with open_verified_output(store, run) as verified:
            execution = verified.execution(run)
            artifacts = verified.artifacts()
            plan = run["plan"]
            value = {"schema_version": 1, "kind": "historical_training", "run_id": run_id,
                     "project_scope": scope, "created_at": run["created_at"], "started_at": run["started_at"],
                     "finished_at": run["finished_at"], "elapsed_seconds": _seconds(run["started_at"], run["finished_at"]),
                     "state": run["state"], "exit_code": run["launch"]["process_exit"]["exit_code"],
                     "verification": "verified",
                     "provenance": {key: plan[key] for key in ("plan_id", "plan_digest", "snapshot_id", "split_plan",
                                                             "model_identity", "task_identity", "training_config",
                                                             "adapter_identity", "geometry_policy")},
                     "artifacts": artifacts, "output_sha256": run["result"]["output_sha256"]}
            value["provenance"]["initial_checkpoint"] = {
                key: plan["checkpoint_identity"][key] for key in ("byte_count", "sha256")}
            if execution is None or execution.get("artifact_policy", {}).get("schema_version") != 4:
                return value
            value["schema_version"] = 2
            value["provenance"].update(
                request_sha256=run["result"]["request_sha256"],
                publication_id=execution["publication_id"], manifest_sha256=execution["manifest_sha256"],
                execution_profile=execution.get("execution_profile") or "strict-linux-cpu-v1",
                device=execution.get("accelerator", {}).get("device_uuid", "cpu"),
                recipe_profile=execution["recipe_profile"], software=execution.get("software"),
                platform=run["launch"]["worker_identity"]["platform"],
                framework_version="8.4.2", torch_version="2.8.0+cu126")
            raw = verified.read("artifacts", "metrics.jsonl", limit=524288)
            summary = domain._decode(verified.read("artifacts", "summary.json", limit=16384))
            if "evaluation" in run:
                if summary.get("evaluation") != run["evaluation"]:
                    domain._fail("provider_output_invalid")
                images = len(plan["split_plan"]["validation_member_ids"])
                metrics = read_metrics(raw, images=images,
                                       segmentation=plan["task_identity"]["task_kind"] == "instance_segmentation")
                return {**value, "kind": "evaluation", "evaluation": run["evaluation"], "metrics": metrics,
                        "algorithm": {"name": "ultralytics_validation", "split": "val",
                                      "overlap_thresholds": [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95],
                                      "workers": 0, "deterministic": False, "precision": "fp32"}}
            epochs = run["result"]["completed_epochs"]
            if summary["schema_version"] != 2 or summary["completed_epochs"] != epochs:
                domain._fail("provider_output_invalid")
            observations = _epoch_rows(raw, epochs)
            by_role = {item["role"]: item for item in artifacts}
            checkpoint_epochs = summary["checkpoint_epochs"]
            checkpoints = {role: ({**by_role[role], "epoch": checkpoint_epochs[role]}
                                   if role in by_role else None) for role in ("best", "last")}
            best_epoch = checkpoint_epochs["best"]
            return {**value, "kind": "training", "completed_epochs": epochs, "checkpoints": checkpoints,
                    "selection": summary["checkpoint_selection"], "epochs": observations,
                    "training_duration_ms": summary.get("duration_ms"), "optimizer_steps": summary.get("optimizer_steps"),
                    "effective_training_settings": summary.get("effective_settings"),
                    "final": observations[-1], "best": observations[best_epoch - 1] if best_epoch is not None else None,
                    "metric_units": {"time": "seconds", "train/*": "framework_loss", "val/*": "framework_loss",
                                     "metrics/*": "fraction", "lr/*": "optimizer_learning_rate"}}
    except (StorageError, domain.TrainingRunError) as exc:
        _error(exc)
    except OSError as exc:
        raise HTTPException(409, detail={"code": "run_storage_conflict"}) from exc


def export_results(value):
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer)
    if value["kind"] == "training":
        keys = ["epoch", *sorted(set().union(*(row.keys() for row in value["epochs"])) - {"epoch"})]
        writer.writerow(["run_id", "output_sha256", *keys])
        for observation in value["epochs"]:
            writer.writerow([value["run_id"], value["output_sha256"], *(observation.get(key) for key in keys)])
    elif value["kind"] == "evaluation":
        keys = ("precision", "recall", "map50", "map50_95")
        writer.writerow(["run_id", "output_sha256", "class_id", "instances", "metric_group", *keys])
        for row in (value["metrics"], *value["metrics"]["classes"]):
            for group in ("box", "mask"):
                if row[group] is not None:
                    writer.writerow([value["run_id"], value["output_sha256"], row.get("class_id", "all"),
                                     row["instances"], group, *(row[group][key] for key in keys)])
    else:
        writer.writerow(["run_id", "output_sha256", "role", "bytes", "sha256"])
        for artifact in value["artifacts"]:
            writer.writerow([value["run_id"], value["output_sha256"], artifact["role"],
                             artifact["bytes"], artifact["sha256"]])
    return buffer.getvalue()
