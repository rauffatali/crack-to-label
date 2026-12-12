"""Loopback, project-token-bound Model Lake operations."""

import threading
from typing import Annotated, Literal

from fastapi import APIRouter, Header, HTTPException, Request, Response
from pydantic import BaseModel, ConfigDict, Field

from core.services.checkpoint_trust import TRUST_ACK_REQUIRED_CODE, CHECKPOINT_TRUST_WARNING
from core.storage import ApplicationStorage, StorageError, paths
from core.trainer.model_lake import ModelLake, ModelLakeError, empty_snapshot
from core.trainer.model_lake_metrics import epoch_validation_scores
from core.trainer.training_run import TrainingRunError
from .trainer import _raise_storage_error, _submission_control, _submission_project, _trainer_scope
from ..services import inference_devices, model_lake_inference as inference
from ..session import get_session


router = APIRouter(prefix="/api/model-lake", tags=["model-lake"])
_transfer_slots = threading.BoundedSemaphore(2)
Digest = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
RunId = Annotated[str, Field(pattern=r"^[0-9a-f]{12}4[0-9a-f]{3}[89ab][0-9a-f]{15}$")]


class StrictBody(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Register(StrictBody):
    run_id: RunId
    role: Literal["best", "last"]
    name: str = Field(default="", max_length=120)
    description: str = Field(default="", max_length=2000)


class Revision(StrictBody):
    revision: int = Field(ge=0, le=512)


class Decision(Revision):
    reason: str = Field(min_length=1, max_length=500)


class Attach(Revision):
    run_id: RunId


class Evidence(Revision):
    evaluation_id: Digest


class Reference(Decision):
    evaluation_id: Digest
    replace: bool


class Rule(StrictBody):
    metric: str = Field(min_length=1, max_length=100)
    direction: Literal["maximize", "minimize"]
    minimum: float = Field(ge=-1, le=1, allow_inf_nan=False)
    required: bool


class Policy(Revision):
    rules: list[Rule] = Field(min_length=1, max_length=32)


class Promote(Decision):
    assessment_id: Digest


class Rollback(Decision):
    version_id: Digest | None = None


class Load(Revision):
    trust_acknowledged: bool
    device: Literal["cpu", "cuda"]


def _lake(request, scope, token):
    _submission_control(request, token, scope)
    if _trainer_scope() != scope:
        raise HTTPException(404, detail={"code": "project_not_found"})
    try:
        project = ApplicationStorage.open(root_override=paths.resolve_application_root()).open_project(scope)
    except StorageError as error:
        raise HTTPException(404, detail={"code": "project_not_found"}) from error
    return ModelLake(project)


def _call(operation, *args, **kwargs):
    try:
        return operation(*args, **kwargs)
    except (ModelLakeError, TrainingRunError, StorageError, OSError) as error:
        code = getattr(error, "code", "model_lake_storage_unavailable")
        status = 404 if code in {"run_not_found", "version_not_found"} else 409
        detail = {"code": code}
        if code == TRUST_ACK_REQUIRED_CODE:
            status = 422
            detail["message"] = CHECKPOINT_TRUST_WARNING
        raise HTTPException(status, detail=detail) from error


def _summary(item):
    source = item["source"]
    plan = source["plan"]
    compatibility = None
    try:
        inference.descriptor_for(item)
        inference._check_framework(source)
    except ModelLakeError as error:
        compatibility = error.code
    return {key: item[key] for key in ("id", "name", "status", "created_at")} | {
        "run_id": source["run_id"], "role": source["role"], "bytes": source["bytes"],
        "sha256": source["sha256"], "source_output_sha256": source.get("output_sha256"),
        "family": plan["model_identity"]["model_family"],
        "scale": plan["model_identity"]["model_scale"], "task": plan["task_identity"]["task_kind"],
        "compatibility_error": compatibility, "evaluation_count": len(item["evaluations"]),
        "epoch": source["epoch"], "recorded_validation": epoch_validation_scores(source["metrics"]),
    }


class CatalogLoad(Load):
    device: Literal["auto", "cpu", "cuda"]
    source_scope: Digest
    version_id: Digest
    sha256: Digest
    mode: Literal["session", "preview"]
    dataset_generation: int = Field(ge=0)


class CatalogUnload(StrictBody):
    source_scope: Digest
    version_id: Digest
    generation: str = Field(pattern=r"^[0-9a-f]{32}$")


def _destination(request, token, scope):
    _submission_control(request, token, scope)
    if _trainer_scope() != scope:
        raise HTTPException(409, detail={"code": "project_changed"})
    return get_session()


def _catalog_row(project, state, item, verification, labels):
    summary = _summary(item)
    source = item["source"]
    if item["status"] == "rejected":
        summary["compatibility_error"] = "version_rejected"
    elif verification == "artifact_invalid":
        summary["compatibility_error"] = verification
    elif not inference.compatible_classes(source["classes"], labels):
        summary["compatibility_error"] = "annotation_class_mapping_changed"
    evaluations = []
    for key, evidence in item["evaluations"].items():
        result = evidence["result"]
        evaluations.append({"id": key, "dataset": result["evaluation"]["dataset"],
                            "images": result["metrics"]["images"],
                            "scores": {k: v for k, v in evidence["observations"].items()
                                       if k in {"box.map50", "box.map50_95", "mask.map50", "mask.map50_95"}}})
    supported = []
    if not summary["compatibility_error"]:
        descriptor, _ = inference.descriptor_for(item)
        supported = inference_devices.supported(descriptor, registered=True)
    return {**summary, "supported_devices": supported, "source_scope": project.scope_id,
            "source_label": project.project_root.name,
            "revision": state["revision"], "classes": source["classes"], "verification": verification,
            "baseline": (state["baseline"] or {}).get("version_id") == item["id"],
            "backend": "ultralytics", "evaluations": evaluations}


@router.get("/catalog")
def catalog(request: Request, response: Response, project_scope: Digest, x_trainer_control: str = Header(default="")):
    from core.trainer.model_catalog import discover

    session = _destination(request, x_trainer_control, project_scope)
    response.headers["Cache-Control"] = "no-store"
    with session._lock:
        labels = list(session.labels)
        generation = session._dataset_load_attempt_id
    if not _transfer_slots.acquire(blocking=False):
        raise HTTPException(409, detail={"code": "model_lake_busy"})
    try:
        result = _call(discover, lambda *args: _catalog_row(*args, labels))
    finally:
        _transfer_slots.release()
    devices = [kind for kind in inference_devices.available_devices() if kind in inference_devices.REGISTERED]
    if _trainer_scope() != project_scope or not session.is_current_dataset_load_attempt(generation):
        raise HTTPException(409, detail={"code": "project_changed"})
    return {**result, "destination_scope": project_scope, "dataset_generation": generation, "devices": devices}


@router.post("/catalog/load", status_code=202)
def load_catalog(body: CatalogLoad, request: Request, project_scope: Digest, x_trainer_control: str = Header(default="")):
    session = _destination(request, x_trainer_control, project_scope)
    project = _call(lambda: ApplicationStorage.open().open_project(body.source_scope))
    binding = inference.SessionBinding(project_scope, body.dataset_generation, body.sha256)
    return _call(inference.start_load, session, ModelLake(project), version_id=body.version_id,
                 revision=body.revision, device=body.device, trust_acknowledged=body.trust_acknowledged,
                 preview=body.mode == "preview", binding=binding)


@router.post("/catalog/unload")
def unload_catalog(body: CatalogUnload, request: Request, project_scope: Digest,
                   x_trainer_control: str = Header(default="")):
    session = _destination(request, x_trainer_control, project_scope)
    _call(inference.unload, session, body.source_scope, version_id=body.version_id,
          generation=body.generation, destination=project_scope)
    return inference.runtime(session)


@router.get("")
def inventory(request: Request, response: Response, project_scope: Digest,
              x_trainer_control: str = Header(default="")):
    _submission_control(request, x_trainer_control, project_scope)
    try:
        project = _submission_project(project_scope, allow_unregistered=True)
    except StorageError as error:
        _raise_storage_error(error)
    state = empty_snapshot(project_scope) if project is None else _call(ModelLake(project).snapshot)
    response.headers["Cache-Control"] = "no-store"
    assessed = state["events"][-1].get("assessment") if state["events"] else None
    reference = state["baseline"]
    comparison = None
    if reference is not None:
        baseline = state["versions"][reference["version_id"]]
        intent = baseline["evaluations"][reference["evaluation_id"]]["result"]["evaluation"]
        comparison = {key: intent.get(key) for key in ("dataset", "selection", "settings")}
        comparison["source_run_id"] = baseline["source"]["run_id"]
        comparison["member_ids"] = baseline["evaluations"][reference["evaluation_id"]]["result"]["population"]["member_ids"]
    return {key: state[key] for key in ("scope", "revision", "active", "baseline", "policy", "capacity")} | {
        "versions": [_summary(item) for item in state["versions"].values() if item["status"] != "unregistered"],
        "assessment": assessed, "comparison": comparison, "runtime": inference.runtime(get_session()),
    }


@router.get("/versions/{version_id}")
def details(version_id: Digest, request: Request, response: Response, project_scope: Digest,
            x_trainer_control: str = Header(default="")):
    lake = _lake(request, project_scope, x_trainer_control)
    response.headers["Cache-Control"] = "no-store"
    detail = _call(lake.details, version_id)
    from core.trainer.model_lake_metrics import catalog, pixel_counts
    source = detail["source"]
    observed = {key: value for entry in detail["evaluations"].values()
                for key, value in entry["observations"].items() if value is not None}
    available_counts = set()
    for entry in detail["evaluations"].values():
        entry["contributors"] = pixel_counts(entry["result"]["pixel_metrics"])
        available_counts.update(entry["contributors"])
    detail["metric_catalog"] = catalog(source["plan"]["task_identity"]["task_kind"],
                                      source["classes"], observed, available_counts)
    return detail


@router.post("/versions", status_code=201)
def register(body: Register, request: Request, project_scope: Digest, x_trainer_control: str = Header(default="")):
    lake = _lake(request, project_scope, x_trainer_control)
    if not _transfer_slots.acquire(blocking=False):
        raise HTTPException(409, detail={"code": "model_lake_busy"})
    try:
        return _call(lake.register, body.run_id, body.role, name=body.name, description=body.description)
    finally:
        _transfer_slots.release()


@router.post("/versions/{version_id}/unregister")
def unregister(version_id: Digest, body: Revision, request: Request, project_scope: Digest,
               x_trainer_control: str = Header(default="")):
    lake = _lake(request, project_scope, x_trainer_control)
    session = get_session()

    def check_runtime():
        def matches(config):
            return ((config or {}).get("model_lake_scope") == project_scope
                    and (config or {}).get("model_version_id") == version_id)
        with session._lock:
            if (matches(session.ai_active_config) or (session.ai_loading and matches(session.ai_config))):
                raise ModelLakeError("unregister_loaded")

    if not _transfer_slots.acquire(blocking=False):
        raise HTTPException(409, detail={"code": "model_lake_busy"})
    try:
        return _call(lake.unregister, version_id, revision=body.revision, check_runtime=check_runtime)
    finally:
        _transfer_slots.release()


@router.post("/versions/{version_id}/evidence")
def attach(version_id: Digest, body: Attach, request: Request, project_scope: Digest,
           x_trainer_control: str = Header(default="")):
    lake = _lake(request, project_scope, x_trainer_control)
    if not _transfer_slots.acquire(blocking=False):
        raise HTTPException(409, detail={"code": "model_lake_busy"})
    try:
        return {"evaluation_id": _call(lake.attach, version_id, body.run_id, revision=body.revision)}
    finally:
        _transfer_slots.release()


@router.post("/versions/{version_id}/baseline")
def set_baseline(version_id: Digest, body: Reference, request: Request, project_scope: Digest,
                 x_trainer_control: str = Header(default="")):
    lake = _lake(request, project_scope, x_trainer_control)
    return _call(lake.set_baseline, version_id, body.evaluation_id, revision=body.revision,
                 replace=body.replace, reason=body.reason)


@router.post("/policy")
def set_policy(body: Policy, request: Request, project_scope: Digest, x_trainer_control: str = Header(default="")):
    lake = _lake(request, project_scope, x_trainer_control)
    return _call(lake.set_policy, [rule.model_dump() for rule in body.rules], revision=body.revision)


@router.post("/versions/{version_id}/assessment")
def assess(version_id: Digest, body: Evidence, request: Request, project_scope: Digest,
           x_trainer_control: str = Header(default="")):
    lake = _lake(request, project_scope, x_trainer_control)
    return _call(lake.assess, version_id, body.evaluation_id, revision=body.revision)


@router.post("/versions/{version_id}/promote")
def promote(version_id: Digest, body: Promote, request: Request, project_scope: Digest,
            x_trainer_control: str = Header(default="")):
    lake = _lake(request, project_scope, x_trainer_control)
    return _call(lake.promote, version_id, body.assessment_id, revision=body.revision, reason=body.reason)


@router.post("/versions/{version_id}/reject")
def reject(version_id: Digest, body: Decision, request: Request, project_scope: Digest,
           x_trainer_control: str = Header(default="")):
    lake = _lake(request, project_scope, x_trainer_control)
    rejected = _call(lake.reject, version_id, revision=body.revision, reason=body.reason)
    inference.unload(get_session(), lake.project.scope_id, version_id=version_id)
    return rejected


@router.post("/versions/{version_id}/select")
def select(version_id: Digest, body: Decision, request: Request, project_scope: Digest,
           x_trainer_control: str = Header(default="")):
    lake = _lake(request, project_scope, x_trainer_control)
    return _call(lake.select, version_id, revision=body.revision, reason=body.reason)


@router.post("/rollback")
def rollback(body: Rollback, request: Request, project_scope: Digest, x_trainer_control: str = Header(default="")):
    lake = _lake(request, project_scope, x_trainer_control)
    return _call(lake.rollback, body.version_id, revision=body.revision, reason=body.reason)


@router.post("/load", status_code=202)
def load(body: Load, request: Request, project_scope: Digest, x_trainer_control: str = Header(default="")):
    lake = _lake(request, project_scope, x_trainer_control)
    return _call(inference.start_load, get_session(), lake, version_id=None, preview=False, **body.model_dump())


@router.post("/versions/{version_id}/preview", status_code=202)
def preview(version_id: Digest, body: Load, request: Request, project_scope: Digest,
            x_trainer_control: str = Header(default="")):
    lake = _lake(request, project_scope, x_trainer_control)
    return _call(inference.start_load, get_session(), lake, version_id=version_id,
                 preview=True, **body.model_dump())


@router.post("/unload")
def unload(request: Request, project_scope: Digest, x_trainer_control: str = Header(default="")):
    lake = _lake(request, project_scope, x_trainer_control)
    _call(inference.unload, get_session(), lake.project.scope_id)
    return inference.runtime(get_session())
