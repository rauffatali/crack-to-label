"""Loopback, project-token-bound Model Lake operations."""

import asyncio
import threading
from typing import Annotated, Literal

from fastapi import APIRouter, Header, HTTPException, Request, Response
from pydantic import BaseModel, ConfigDict, Field

from core.services.checkpoint_trust import TRUST_ACK_REQUIRED_CODE, CHECKPOINT_TRUST_WARNING
from core.storage import ApplicationStorage, StorageError, paths
from core.trainer.model_lake import MAX_ARTIFACT_BYTES, ModelLake, ModelLakeError, empty_snapshot
from core.trainer.model_lake_metrics import epoch_validation_scores
from core.trainer.training_run import TrainingRunError
from .trainer import _raise_storage_error, _submission_control, _submission_project, _trainer_scope
from ..services import inference_devices, model_lake_inference as inference
from ..session import get_session


router = APIRouter(prefix="/api/model-lake", tags=["model-lake"])
_transfer_slots = threading.BoundedSemaphore(2)
_loop_scan_slot = threading.BoundedSemaphore(1)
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


class LoopStart(Revision):
    baseline_id: Digest
    scopes: list[Digest] = Field(min_length=1, max_length=12)
    target: int = Field(ge=1, le=2998)


class LoopSource(StrictBody):
    scope: Digest
    partition_id: Digest


class LoopPreparation(Revision):
    cycle_id: RunId
    sources: list[LoopSource] = Field(min_length=1, max_length=12)
    replay_count: int | None = Field(default=None, ge=0, le=2998)
    replay_seed: int = Field(default=0, ge=0, le=2**32 - 1)


class LoopEvidence(StrictBody):
    snapshot_id: Digest
    baseline_evaluation_id: Digest
    candidate_evaluation_id: Digest


class LoopDecision(Decision):
    cycle_id: RunId
    decision: Literal["adopt", "retain", "reject", "end", "rollback"]
    candidate_id: Digest | None = None
    evidence: list[LoopEvidence] | None = Field(default=None, min_length=1, max_length=8)
    acknowledged: bool = False


class Attach(Revision):
    run_id: RunId


class Evidence(Revision):
    evaluation_id: Digest


class ImportedAssessment(Evidence):
    intake_id: Digest
    intake_evaluation_id: Digest


class OperationalCriteria(StrictBody):
    min_images: int = Field(ge=1,le=95)
    min_groups: int = Field(ge=1,le=95)
    min_instances_per_class: int = Field(ge=1,le=1000000)
    min_ap_ppm: int = Field(ge=1,le=1000000)


from ..schemas import TrainerEvaluationSettings


class OperationalDeclaration(Decision):
    intake_id: Digest
    partition_id: Digest
    preparation_id: RunId
    criteria: OperationalCriteria
    settings: TrainerEvaluationSettings
    reviewed: bool
    independence_attested: bool


class OperationalAssessment(Evidence):
    campaign_id: Digest
    intake_evaluation_id: Digest


class OperationalAdoption(OperationalAssessment):
    assessment_id: Digest
    reason: str = Field(min_length=1,max_length=500)
    limitations_acknowledged: bool


class OperationalClosure(Decision):
    campaign_id: Digest


class ConvertWeights(Revision):
    model: str = Field(min_length=1,max_length=64)
    labels: list[Annotated[str,Field(min_length=1,max_length=256)]] = Field(min_length=1,max_length=1000)
    mapping_acknowledged: bool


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


def _loop_call(operation, *args, **kwargs):
    from core.trainer.dataset_composition import CompositionError
    from core.trainer.partition_planning import PartitionError

    try:
        return _call(operation, *args, **kwargs)
    except (CompositionError, PartitionError) as error:
        raise HTTPException(409, detail={"code": "human_loop_data_conflict", "message": str(error)}) from error
    except (ValueError, KeyError) as error:
        raise HTTPException(409, detail={"code": "human_loop_unverified"}) from error


@router.get("/human-loop")
def human_loop_overview(request: Request, response: Response, project_scope: Digest,
                        x_trainer_control: str = Header(default=""), scan: bool = False,
                        cycle_id: RunId | None = None):
    from ..services.human_loop import overview

    lake = _lake(request, project_scope, x_trainer_control)
    response.headers["Cache-Control"] = "no-store"
    session = get_session()
    with session._lock:
        dataset = session.dataset_path
        generation = session._dataset_load_attempt_id
        images, labels = session.images, tuple(session.labels)
    if scan and not _loop_scan_slot.acquire(blocking=False):
        raise HTTPException(409, detail={"code": "human_loop_scan_busy"})
    try:
        result = _loop_call(overview, lake, live=(images, list(labels)), scan=scan, chosen=cycle_id)
    finally:
        if scan:
            _loop_scan_slot.release()
    if (not session.is_current_dataset_load_attempt(generation) or session.dataset_path != dataset
            or session.images is not images or tuple(session.labels) != labels):
        raise HTTPException(409, detail={"code": "project_changed"})
    return result | {"runtime": inference.runtime(session)}


@router.post("/human-loop/start")
def human_loop_start(body: LoopStart, request: Request, project_scope: Digest,
                     x_trainer_control: str = Header(default="")):
    from core.trainer.human_loop import start
    from ..services.human_loop import catalog

    lake = _lake(request, project_scope, x_trainer_control)
    projects = _call(catalog, ApplicationStorage.open())
    projects[project_scope] = lake.project
    if len(set(body.scopes)) != len(body.scopes) or not set(body.scopes) <= projects.keys():
        raise HTTPException(409, detail={"code": "human_loop_dataset_unavailable"})
    return {"cycle_id": _loop_call(start, lake, revision=body.revision, baseline_id=body.baseline_id,
                                  scopes=sorted(body.scopes), target=body.target)}


@router.post("/human-loop/prepare")
def human_loop_prepare(body: LoopPreparation, request: Request, response: Response, project_scope: Digest,
                       x_trainer_control: str = Header(default="")):
    from .trainer import _partition_call, dataset_export_lock
    from ..services.human_loop import prepare

    return _partition_call(
        request, response, project_scope, x_trainer_control,
        lambda _, project: {"snapshot_id": _loop_call(
            prepare, ModelLake(project), **body.model_dump(), dataset_guard=dataset_export_lock,
        )}, freeze=True,
    )


@router.post("/human-loop/decision")
def human_loop_decision(body: LoopDecision, request: Request, response: Response, project_scope: Digest,
                        x_trainer_control: str = Header(default="")):
    from .trainer import _partition_call
    from ..services.human_loop import decide

    return _partition_call(
        request, response, project_scope, x_trainer_control,
        lambda _, project: _loop_call(decide, ModelLake(project), **body.model_dump()) or {"saved": True},
        freeze=True,
    )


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
def catalog(request: Request, response: Response, project_scope: Digest, x_trainer_control: str = Header(default=""),
            include_weights: bool = False):
    from core.trainer.model_catalog import discover

    session = _destination(request, x_trainer_control, project_scope)
    response.headers["Cache-Control"] = "no-store"
    with session._lock:
        labels = list(session.labels)
        generation = session._dataset_load_attempt_id
    if not _transfer_slots.acquire(blocking=False):
        raise HTTPException(409, detail={"code": "model_lake_busy"})
    try:
        result = _call(lambda: discover(lambda *args: _catalog_row(*args, labels), include_weights=include_weights))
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


class Transfer(Revision):
    source_scope: Digest
    source_revision: int = Field(ge=1, le=512)
    version_id: Digest
    sha256: Digest


def _intake_lake(request, scope, token):
    from . import trainer

    _submission_control(request, token, scope)
    dataset = trainer.get_session().dataset_path
    if not dataset or trainer._dataset_scope(dataset) != scope:
        raise HTTPException(409, detail={"code": "project_changed"})
    from core.trainer.paths import prepare_training_project
    project = prepare_training_project(dataset)
    if project.scope_id != scope or _trainer_scope() != scope:
        raise HTTPException(409, detail={"code": "project_changed"})
    return ModelLake(project)


def _intake_summary(row):
    from models.ultralytics.train.tensor_weights import supports_training, graph_spec, RESOURCE
    from core.trainer.model_intake import graph_binding, TENSOR_ORIGINS
    origin = row["origin"]
    graph = graph_binding(row)
    ancestry = [node["id"] for node in origin.get("chain", [])]
    upstream = origin
    while upstream["kind"] in ("tensor_transfer","converted_tensor"):
        ancestry.append(upstream["source"]["id"])
        upstream = upstream["source"]["origin"]
    if upstream is not origin:
        ancestry.extend(node["id"] for node in upstream.get("chain",[]))
    return {key: row[key] for key in ("id", "name", "bytes", "sha256")} | {
        "kind": origin["kind"], "source_scope": origin.get("source_scope"),
        "tensor_training": supports_training(row),
        "resource": graph_spec(graph["model_digest"]).resource if graph else RESOURCE if origin["kind"] in TENSOR_ORIGINS else None,
        "graph_candidate": graph is not None,
        "source_version": origin.get("source_version"),
        "ancestry": ancestry,
    }


@router.post("/weights")
async def stage_weights(request: Request, project_scope: Digest, sha256: Digest,
                        revision: Annotated[int, Field(ge=0, le=512)],
                        name: Annotated[str, Field(min_length=1, max_length=120)],
                        format: Literal["safetensors","graph","pt"] = "safetensors",
                        x_trainer_control: str = Header(default="")):
    _submission_control(request, x_trainer_control, project_scope)
    if _trainer_scope() != project_scope:
        raise HTTPException(409, detail={"code": "project_changed"})
    size = request.headers.get("content-length", "")
    if (request.headers.get("content-type") != "application/octet-stream" or not size.isascii()
            or not size.isdigit() or len(size) > 9 or not 1 <= int(size) <= MAX_ARTIFACT_BYTES):
        raise HTTPException(413, detail={"code": "artifact_capacity"})
    if not _transfer_slots.acquire(blocking=False):
        raise HTTPException(409, detail={"code": "model_lake_busy"})
    submitted = False
    try:
        async with asyncio.timeout(90):
            data = bytearray()
            async for chunk in request.stream():
                if len(data) + len(chunk) > int(size):
                    raise HTTPException(413, detail={"code": "artifact_capacity"})
                data.extend(chunk)
        if len(data) != int(size):
            raise HTTPException(422, detail={"code": "artifact_invalid"})

        def publish():
            lake = _intake_lake(request, project_scope, x_trainer_control)
            return _intake_summary(lake.stage_weights(bytes(data), sha256, name=name, revision=revision, format=format))

        # Disconnecting the client cannot stop an in-flight filesystem transaction.
        publication = asyncio.get_running_loop().run_in_executor(None, _call, publish)
        publication.add_done_callback(lambda _: _transfer_slots.release())
        submitted = True
        return await asyncio.shield(publication)
    except TimeoutError:
        raise HTTPException(408, detail={"code": "upload_timeout"}) from None
    finally:
        if not submitted:
            _transfer_slots.release()


@router.post("/weights/{intake_id}/verify")
def verify_weights(intake_id: Digest, body: Revision, request: Request, project_scope: Digest,
                   x_trainer_control: str = Header(default="")):
    lake = _lake(request, project_scope, x_trainer_control)
    if not _transfer_slots.acquire(blocking=False):
        raise HTTPException(409, detail={"code": "model_lake_busy"})
    try:
        return _intake_summary(_call(lake.verify_intake, intake_id, revision=body.revision))
    finally:
        _transfer_slots.release()


@router.post("/weights/{intake_id}/convert")
def convert_weights(intake_id: Digest, body: ConvertWeights, request: Request,
                    project_scope: Digest, x_trainer_control: str = Header(default="")):
    from ..services.training_submissions import _supported_models
    lake = _lake(request,project_scope,x_trainer_control)
    model = _supported_models().get(body.model)
    if (model is None or body.mapping_acknowledged is not True
            or any(label != label.strip() or not label for label in body.labels)
            or len(set(body.labels)) != len(body.labels)):
        raise HTTPException(422,detail={"code":"incompatible_tensor_source"})
    if not _transfer_slots.acquire(blocking=False):
        raise HTTPException(409,detail={"code":"model_lake_busy"})
    try:
        return _intake_summary(_call(lake.convert_weights,intake_id,model.model_digest,body.labels,revision=body.revision))
    finally:
        _transfer_slots.release()


@router.get("/weights/{intake_id}/evidence")
def intake_evidence(intake_id: Digest, request: Request, response: Response, project_scope: Digest,
                    x_trainer_control: str = Header(default="")):
    lake = _lake(request, project_scope, x_trainer_control)
    response.headers["Cache-Control"] = "no-store"
    if not _transfer_slots.acquire(blocking=False):
        raise HTTPException(409, detail={"code": "model_lake_busy"})
    try:
        return {"evaluations": _call(lake.intake_evidence, intake_id)}
    finally:
        _transfer_slots.release()


@router.post("/weights/{intake_id}/evidence")
def attach_intake(intake_id: Digest, body: Attach, request: Request, project_scope: Digest,
                  x_trainer_control: str = Header(default="")):
    lake = _lake(request, project_scope, x_trainer_control)
    if not _transfer_slots.acquire(blocking=False):
        raise HTTPException(409, detail={"code": "model_lake_busy"})
    try:
        return {"evaluation_id": _call(lake.attach_intake, intake_id, body.run_id, revision=body.revision)}
    finally:
        _transfer_slots.release()


@router.post("/versions/{version_id}/imported-assessment")
def imported_assessment(version_id: Digest, body: ImportedAssessment, request: Request, response: Response,
                        project_scope: Digest, x_trainer_control: str = Header(default="")):
    lake = _lake(request, project_scope, x_trainer_control)
    response.headers["Cache-Control"] = "no-store"
    if not _transfer_slots.acquire(blocking=False):
        raise HTTPException(409, detail={"code": "model_lake_busy"})
    try:
        return _call(lake.imported_assessment, body.intake_id, body.intake_evaluation_id,
                     version_id, body.evaluation_id, revision=body.revision)
    finally:
        _transfer_slots.release()


@router.get("/operational/preconditions")
def operational_preconditions(request: Request, project_scope: Digest,
                              x_trainer_control: str = Header(default="")):
    lake = _lake(request,project_scope,x_trainer_control)
    return _call(lake.operational_preconditions)


@router.post("/operational/campaigns")
def declare_operational(body: OperationalDeclaration, request: Request, project_scope: Digest,
                        x_trainer_control: str = Header(default="")):
    lake = _lake(request,project_scope,x_trainer_control)
    if not _transfer_slots.acquire(blocking=False):
        raise HTTPException(409,detail={"code":"model_lake_busy"})
    try:
        record = _call(lake.begin_operational_campaign, **body.model_dump())
        return _campaign_summary(record)
    finally:
        _transfer_slots.release()


def _campaign_summary(record, status="active", closure=None):
    return {key:record[key] for key in ("id","anchor","revision","criteria","settings","role","policy")} | {
        "status":status, "closure":closure and {key:closure[key] for key in ("revision","at","reason")},
        "partition_id":record["partition"]["partition_id"],
        "test_snapshot_id":record["partition"]["test_snapshot_id"],
        "preparation_id":record["preparation"]["intent"]["submission_id"]}


@router.post("/versions/{version_id}/operational-assessment")
def operational_assessment(version_id: Digest, body: OperationalAssessment, request: Request,
                           response: Response, project_scope: Digest, x_trainer_control: str = Header(default="")):
    lake = _lake(request,project_scope,x_trainer_control)
    response.headers["Cache-Control"] = "no-store"
    if not _transfer_slots.acquire(blocking=False):
        raise HTTPException(409,detail={"code":"model_lake_busy"})
    try:
        return _call(lake.operational_assessment,body.campaign_id,body.intake_evaluation_id,
                     version_id,body.evaluation_id,revision=body.revision)
    finally:
        _transfer_slots.release()


@router.post("/versions/{version_id}/operational-adopt")
def operational_adopt(version_id: Digest, body: OperationalAdoption, request: Request,
                      project_scope: Digest, x_trainer_control: str = Header(default="")):
    lake = _lake(request,project_scope,x_trainer_control)
    if not _transfer_slots.acquire(blocking=False):
        raise HTTPException(409,detail={"code":"model_lake_busy"})
    try:
        return _call(lake.adopt_operational,body.campaign_id,body.intake_evaluation_id,
                     version_id,body.evaluation_id,body.assessment_id,revision=body.revision,
                     reason=body.reason,limitations_acknowledged=body.limitations_acknowledged)
    finally:
        _transfer_slots.release()


@router.post("/operational/close")
def operational_close(body: OperationalClosure, request: Request, project_scope: Digest,
                      x_trainer_control: str = Header(default="")):
    lake = _lake(request,project_scope,x_trainer_control)
    if not _transfer_slots.acquire(blocking=False):
        raise HTTPException(409,detail={"code":"model_lake_busy"})
    try:
        return _call(lake.close_operational_campaign,body.campaign_id,revision=body.revision,reason=body.reason)
    finally:
        _transfer_slots.release()


@router.post("/operational/rollback")
def operational_rollback(body: Decision, request: Request, project_scope: Digest,
                         x_trainer_control: str = Header(default="")):
    lake = _lake(request,project_scope,x_trainer_control)
    if not _transfer_slots.acquire(blocking=False):
        raise HTTPException(409,detail={"code":"model_lake_busy"})
    try:
        result = _call(lake.rollback_operational,revision=body.revision,reason=body.reason)
        inference.unload(get_session(),project_scope,version_id=result["previous_version"])
        return result
    finally:
        _transfer_slots.release()


@router.post("/transfer")
def transfer_weights(body: Transfer, request: Request, project_scope: Digest, x_trainer_control: str = Header(default="")):
    if not _transfer_slots.acquire(blocking=False):
        raise HTTPException(409, detail={"code": "model_lake_busy"})
    try:
        lake = _call(_intake_lake, request, project_scope, x_trainer_control)
        source = _call(lambda: ApplicationStorage.open().open_project(body.source_scope))
        return _intake_summary(_call(lake.transfer, ModelLake(source), body.version_id, body.sha256,
                                     revision=body.revision, source_revision=body.source_revision))
    finally:
        _transfer_slots.release()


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
    if assessed is not None:
        from core.trainer.model_exposure import registered_assessment
        assessed = {**assessed, "prospective": registered_assessment(state, assessed)}
    reference = state["baseline"]
    comparison = None
    if reference is not None:
        baseline = state["versions"][reference["version_id"]]
        intent = baseline["evaluations"][reference["evaluation_id"]]["result"]["evaluation"]
        comparison = {key: intent.get(key) for key in ("dataset", "selection", "settings")}
        comparison["source_run_id"] = baseline["source"]["run_id"]
        comparison["member_ids"] = baseline["evaluations"][reference["evaluation_id"]]["result"]["population"]["member_ids"]
    from core.trainer.operational_campaign import campaigns, closure, selection, status
    return {key: state[key] for key in ("scope", "revision", "active", "baseline", "policy", "capacity")} | {
        "operational_campaigns": [_campaign_summary(record, status(state), closure(state)) for record in campaigns(state)],
        "operational_selection": selection(state),
        "versions": [_summary(item) for item in state["versions"].values() if item["status"] != "unregistered"],
        "intake": [_intake_summary(row) for row in state.get("intake", {}).values()],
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
