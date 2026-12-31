"""Compact, verified cross-run comparison projections. No metric cache/database."""
from hashlib import sha256
from fastapi import HTTPException
from core.trainer import training_run as domain
from core.trainer.training_history_archive import HistoryArchiveError
from core.storage import StorageError
from . import training_run_reads as reads


def project_test_result(result, source=None, *, allow_recorded=False, include_validation=False,
                        include_instance_classes=False):
    verification = {"verified", "recorded"} if allow_recorded else {"verified"}
    if (result.get("kind") != "evaluation" or result.get("verification") not in verification
            or result["evaluation"]["dataset"] not in (("independent_test", "training_validation") if include_validation else ("independent_test",))):
        return None
    intent, metrics, provenance = result["evaluation"], result["metrics"], result["provenance"]
    population, pixels = result["population"], result.get("pixel_metrics")
    # Cross-model comparisons require identical input commitments, task,
    # metric geometry, implementation and evaluation settings. Model family,
    # checkpoint lineage and hardware are not comparison-group dimensions.
    contract = {"population":population["digest"], "target_contract":population["target_contract"],
                "labels":population["labels"], "task":provenance["task_identity"],
                "geometry":provenance["geometry_policy"], "settings":intent["settings"],
                "algorithm":result["algorithm"], "metric_schema":metrics["schema_version"],
                "framework":provenance["framework_version"],
                "pixel_contract":None if pixels is None else {key:pixels[key] for key in
                    ("schema_version","mode","geometry","prediction")}}
    group = sha256(domain._canonical(contract)).hexdigest()
    val = None
    if (source is not None and source.get("kind") == "training"
            and source.get("verification") in verification
            and source["output_sha256"] == intent["source_output_sha256"]):
        checkpoint = source["checkpoints"].get(intent["checkpoint_role"])
        if checkpoint and checkpoint["sha256"] == intent["checkpoint_sha256"]:
            epoch = source["best"] if intent["checkpoint_role"] == "best" else source["final"]
            if epoch is not None:
                val = {"box":epoch.get("metrics/mAP50-95(B)"), "mask":epoch.get("metrics/mAP50-95(M)")}
    return {
        "evaluation_run_id":result["run_id"], "source_run_id":intent["source_run_id"],
        "source_output_sha256":intent["source_output_sha256"],
        "created_at":result["created_at"], "checkpoint_role":intent["checkpoint_role"],
        "checkpoint_sha256":intent["checkpoint_sha256"],
        "dataset":intent["dataset"],
        "snapshot_id":intent["selection"]["snapshot_id"] if intent["selection"] is not None else provenance["snapshot_id"],
        "population_digest":population["digest"], "comparison_group":group,
        "task":provenance["task_identity"]["task_kind"], "model":provenance["model_identity"],
        "device":provenance.get("device"), "platform":provenance.get("platform"),
        "execution_profile":provenance.get("execution_profile"),
        "settings":intent["settings"], "images":metrics["images"], "labels":population["labels"],
        "box":metrics["box"], "mask":metrics["mask"], "validation":val,
        # Instance metrics are distinct from the pixel/shape comparison projection.
        # Only source-specific detail reads request them; the library stays compact.
        **({"instance_classes": metrics["classes"]} if include_instance_classes else {}),
        "classes": [] if pixels is None else [{"class_id":row["class_id"],"label":row["label"],
            "foreground_positive":row["foreground_positive"], "global_iou":row["global_iou"],
            "global_dice":row["global_dice"], "shape":(row.get("shape_metrics") or {}).get("foreground_positive")}
            for row in pixels["classes"]],
    }


def read_page(scope, cursor, limit):
    size,_=reads.validate(scope,cursor=cursor,limit=limit)
    # Bound verification cost: at most one page of run records, no repeated
    # eager scientific read on the ordinary three-second history poll.
    size=min(size,25)
    try:
        store=reads._store(scope)
        from core.trainer.training_history_archive import snapshot, deleted_ids

        removed,_=deleted_ids(snapshot(store._project,store=store))
        records=store.list_runs(after_run_id=cursor,limit=size+1)
        items, unavailable=[],[]
        sources={}
        for record in records[:size]:
            run=record.to_dict()
            intent=run.get("evaluation")
            if (run["run_id"] in removed or run["state"]!="SUCCEEDED" or not intent
                    or "intake_id" in intent or intent["source_run_id"] in removed or intent["dataset"]!="independent_test"):
                continue
            try:
                result=reads.read_results(scope,run["run_id"])
                source_id=intent["source_run_id"]
                if source_id not in sources:
                    try:
                        sources[source_id]=reads.read_results(scope,source_id)
                    except HTTPException:
                        sources[source_id]=None
                row=project_test_result(result,sources[source_id])
                if row is not None:
                    items.append(row)
            except HTTPException as error:
                unavailable.append({"evaluation_run_id":run["run_id"],"code":(error.detail.get("code","unverified")
                    if isinstance(error.detail,dict) else "unverified")})
        return {"project_scope":scope,"items":items,"unavailable":unavailable,
                "next_after_run_id":records[size-1].run_id if len(records)>size else None}
    except (StorageError,domain.TrainingRunError,HistoryArchiveError) as exc:
        reads._error(exc)
