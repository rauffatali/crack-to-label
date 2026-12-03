"""Noncreating adapters over the existing persisted TrainingRun authority."""


from datetime import datetime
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

def _seconds(start, finish):
    if start is None or finish is None:
        return None
    return (datetime.fromisoformat(finish) - datetime.fromisoformat(start)).total_seconds()


def read_results(scope, run_id):
    from core.trainer.training_verified_output import open_verified_output
    from models.ultralytics.train.evaluation_output import read_metrics, verify_extensions
    from models.ultralytics.train.evaluation_population import read_population
    from models.ultralytics.train.staged_output import read_epoch_metrics, validate_checkpoint_epochs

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
            if execution is not None:
                accelerator = execution.get("accelerator", {})
                value["provenance"].update(
                    request_sha256=run["result"]["request_sha256"],
                    publication_id=execution["publication_id"], manifest_sha256=execution["manifest_sha256"],
                    execution_profile=execution.get("execution_profile") or accelerator.get("profile") or "strict-linux-cpu-v1",
                    device=accelerator.get("device_uuid", "cpu"), recipe_profile=execution.get("recipe_profile"),
                    software=execution.get("software"), platform=run["launch"]["worker_identity"]["platform"],
                    framework_version="8.4.2" if execution.get("software") else None,
                    torch_version="2.8.0+cu126" if execution.get("software") else None)
            policy = (execution or {}).get("artifact_policy", {}).get("schema_version")
            if policy != 4:
                if policy == 3 and "artifacts/metrics.jsonl" in verified.rows:
                    raw = verified.read("artifacts", "metrics.jsonl", limit=524288)
                    try:
                        rows = read_epoch_metrics(raw, run["result"]["completed_epochs"], historical=True)
                    except domain.TrainingRunError:
                        return {**value, "metrics_status": "unavailable"}
                    if rows and len(rows[0]) > 1:
                        return {**value, "metrics_status": "available", "epochs": rows, "final": rows[-1]}
                return value
            value["schema_version"] = 2
            raw = verified.read("artifacts", "metrics.jsonl", limit=524288)
            summary = domain._decode(verified.read("artifacts", "summary.json", limit=16384))
            if "evaluation" in run:
                if summary.get("evaluation") != run["evaluation"]:
                    domain._fail("provider_output_invalid")
                segmentation = plan["task_identity"]["task_kind"] == "instance_segmentation"
                def read_asset(name):
                    return verified.read("inputs", name, limit=48 << 20)
                population = read_population(execution, read_asset, segmentation=segmentation)
                if summary.get("schema_version") == 2 and summary.get("population") != population.to_dict():
                    domain._fail("provider_output_invalid")
                try:
                    metrics = read_metrics(raw, images=len(population.members), segmentation=segmentation,
                                           expected_counts=population.evaluated_counts)
                except domain.TrainingRunError as exc:
                    raise HTTPException(409, detail={"code": "evaluation_metrics_unverified",
                        "message": "Retained evaluation metrics failed scientific validation."}) from exc
                pixels = verify_extensions(metrics, run["evaluation"], population, read_asset)
                metrics.pop("pixel_rows", None)
                for row, label in zip(metrics["classes"], population.labels, strict=True):
                    row["label"] = label
                confidence = run["evaluation"]["settings"]["confidence_ppm"]
                confusion = ({"match_iou_ppm": 450000, "confidence_ppm": 250000 if confidence == 1000 else confidence}
                             if (metrics.get("charts") or {}).get("confusion_counts") is not None else None)
                return {**value, "kind": "evaluation", "evaluation": run["evaluation"], "metrics": metrics,
                        "population": population.to_dict(), "pixel_metrics": pixels,
                        "algorithm": {"name": "ultralytics_validation", "version": run["evaluation"]["schema_version"],
                                      "split": run["evaluation"]["dataset"],
                                      "overlap_thresholds": [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95],
                                      "workers": 0, "deterministic": False, "precision": "fp32",
                                      "confusion_matrix": confusion}}
            epochs = run["result"]["completed_epochs"]
            if summary["schema_version"] != 2 or summary["completed_epochs"] != epochs:
                domain._fail("provider_output_invalid")
            observations = read_epoch_metrics(raw, epochs)
            by_role = {item["role"]: item for item in artifacts}
            checkpoint_epochs = summary["checkpoint_epochs"]
            validate_checkpoint_epochs(checkpoint_epochs, by_role.keys() & {"best", "last"}, epochs)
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
