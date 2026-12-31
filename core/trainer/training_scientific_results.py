"""Shared verification of committed Trainer scientific results."""

from datetime import datetime

from . import training_run as domain
from models.ultralytics.train.evaluation_output import read_metrics, verify_extensions
from models.ultralytics.train.evaluation_population import read_population
from models.ultralytics.train.staged_output import read_epoch_metrics, validate_checkpoint_epochs


class UnverifiedEvaluation(ValueError):
    pass


def _seconds(start, finish):
    if start is None or finish is None:
        return None
    return (datetime.fromisoformat(finish) - datetime.fromisoformat(start)).total_seconds()


def read_verified_result(run, verified):
    scope, run_id = run["scope_id"], run["run_id"]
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
    if getattr(verified, "artifact_cleanup_state", None):
        value["artifact_cleanup_state"] = verified.artifact_cleanup_state
    elif getattr(verified, "reclamation", None):
        value["workspace_state"] = verified.reclamation[0]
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
        if "cpu_policy" in execution:
            value["provenance"]["cpu_policy"] = execution["cpu_policy"]
    policy = (execution or {}).get("artifact_policy", {}).get("schema_version")
    if policy not in (4, 5):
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
        if execution.get("evaluation") != run["evaluation"] or summary.get("evaluation") != run["evaluation"]:
            domain._fail("provider_output_invalid")
        if "intake_id" in run["evaluation"] or run["evaluation"].get("ranking_version") == 1:
            value["provenance"]["initialization"] = plan["initialization"]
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
            raise UnverifiedEvaluation() from exc
        pixels = verify_extensions(metrics, run["evaluation"], population, read_asset)
        metrics.pop("pixel_rows", None)
        for row, label in zip(metrics["classes"], population.labels, strict=True):
            row["label"] = label
        confidence = run["evaluation"]["settings"]["confidence_ppm"]
        confusion = ({"match_iou_ppm": 450000, "confidence_ppm": 250000 if confidence == 1000 else confidence}
                     if (metrics.get("charts") or {}).get("confusion_counts") is not None else None)
        return {**value, "kind": "evaluation", "evaluation": run["evaluation"], "metrics": metrics,
                "population": population.to_dict(), "pixel_metrics": pixels,
                "algorithm": {"name": "ultralytics_validation", "version": min(run["evaluation"]["schema_version"], 2),
                              "split": run["evaluation"]["dataset"],
                              "overlap_thresholds": [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95],
                              "workers": 0, "deterministic": False, "precision": "fp32",
                              "confusion_matrix": confusion}}
    epochs = run["result"]["completed_epochs"]
    if summary["schema_version"] != 2 or summary["completed_epochs"] != epochs:
        domain._fail("provider_output_invalid")
    from .training_initialization import weight_parent, validate_parent_output

    parent = weight_parent(plan)
    validate_parent_output(parent, summary.get("parent_checkpoint"), settings=plan.get("research_settings"))
    if parent is not None:
        value["provenance"]["initialization"] = parent
        value["provenance"]["parent_checkpoint"] = summary["parent_checkpoint"]
    if requested := plan.get("research_settings"):
        from .training_research_settings import validate_effective

        validate_effective(summary.get("effective_settings"), requested)
        value["provenance"]["research_settings"] = requested
    observations = read_epoch_metrics(raw, epochs)
    by_role = {item["role"]: item for item in artifacts}
    checkpoint_epochs = summary["checkpoint_epochs"]
    validate_checkpoint_epochs(checkpoint_epochs, by_role.keys() & {"best", "last"}, epochs)
    checkpoints = {role: ({**by_role[role], "epoch": checkpoint_epochs[role]}
                           if role in by_role else None) for role in ("best", "last")}
    best_epoch = checkpoint_epochs["best"]
    from .training_continuation import continuation_of, validate_output
    continuation = continuation_of(plan)
    validate_output(continuation, summary.get("continuation"), epochs)
    if continuation is not None:
        value["provenance"]["initialization"] = continuation
        value["continuation"] = summary["continuation"]
    if "class_validation" in summary:
        from models.ultralytics.train.training_class_metrics import project_validation
        value["class_validation"] = project_validation(summary["class_validation"], plan=plan,
            observations=observations, checkpoint_epochs=checkpoint_epochs,
            segmentation=plan["task_identity"]["task_kind"] == "instance_segmentation")
    target_epoch = epochs + (continuation["source_epoch"] if continuation else 0)
    if policy == 5:
        if (summary.get("resume_state") != {"format": "ultralytics-native-v1", "epoch": target_epoch}
                or checkpoint_epochs["last"] != epochs or "resume" not in by_role
                or by_role["resume"]["bytes"] <= 0):
            domain._fail("provider_output_invalid")
        value["resume_state"] = {**by_role["resume"], **summary["resume_state"]}
    elif "resume" in by_role or "resume_state" in summary:
        domain._fail("provider_output_invalid")
    return {**value, "kind": "training", "completed_epochs": epochs, "checkpoints": checkpoints,
            "selection": summary["checkpoint_selection"], "epochs": observations,
            "training_duration_ms": summary.get("duration_ms"), "optimizer_steps": summary.get("optimizer_steps"),
            "effective_training_settings": summary.get("effective_settings"),
            "final": observations[-1], "best": observations[best_epoch - 1] if best_epoch is not None else None,
            "metric_units": {"time": "seconds", "train/*": "framework_loss", "val/*": "framework_loss",
                             "metrics/*": "fraction", "lr/*": "optimizer_learning_rate"}}
