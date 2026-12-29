"""Application admission and background ownership for provider training."""

from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import hmac
import logging
import os
from pathlib import Path
import re
import secrets
import sys
import threading
import uuid

from core.trainer import checkpoint_identity, dataset_split_plan, geometry_policy, task_identity, adapter_identity
from core.trainer import training_capacity as capacity, training_gpu as gpu, training_run as domain
from core.trainer import training_plan_builder, preparation_diagnostics
from core.trainer.training_initialization import OFFICIAL
from core.trainer.training_cpu_policy import cpu_policy
from core.trainer import training_runtime, training_submission_store as receipts
from core.trainer.training_submission_intent import validate_new_training_workload
from core.trainer.training_workspace import broker_requires_intervention
from core.trainer.training_linux_containment import ContainmentUnavailable
from core.trainer.training_namespace_owner import probe_writable_startup
from core.trainer.training_process import availability as native_availability
from core.trainer.training_provider_worker import _framework_site
from core.trainer.training_run_service import create_provider_training_run
from core.trainer.training_run_store import TrainingRunStore
from core.trainer.training_supervisor import TrainingRunSupervisor
from core.trainer.paths import resolve_training_root, snapshot_publication_lock
from models.ultralytics.train import dataset_preparation, execution_adapter, model_support, training_config
from models.ultralytics.train.checkpoint_catalog import CATALOG_VERSION, CHECKPOINTS, MAX_CHECKPOINT_BYTES, RELEASE_URL, matches
from core.trainer.provider_dataset_publication import MAX_BYTES, RESEARCH_BYTES, RESEARCH_IMAGES

from ..schemas import TrainerEvaluationRequest, TrainerTensorEvaluationRequest, TrainerRetryRequest, TrainerStartRequest
from .custom_model_uploads import managed_weights_root, resolve_managed_checkpoint_reference

STRICT = "strict-linux-cpu-v1"
TRUSTED = "trusted-local-v1"
SMOKE_IMAGES = 62
_LOG = logging.getLogger(__name__)


class SubmissionError(ValueError):
    def __init__(self, code):
        super().__init__(code)
        self.code = code


def _checkpoint(reference, *, limit=MAX_CHECKPOINT_BYTES):
    root = managed_weights_root()
    return checkpoint_identity.read_managed_checkpoint(
        reference, resolve_reference=lambda value: resolve_managed_checkpoint_reference(value, root),
        limit=limit,
    )


def _supported_models():
    return {model_support.resolve_model_target(model).resource_name: model
            for model in model_support.enumerate_ultralytics_model_targets()}


def _host_hardware():
    """Advisory measurements only; no framework import or admission changes."""
    total = available = None
    try:
        import psutil
        memory = psutil.virtual_memory()
        total, available = int(memory.total), int(memory.available)
    except (ImportError, OSError, RuntimeError):
        pass
    return {"cpu_threads": os.cpu_count(), "total_memory_bytes": total,
            "available_memory_bytes": available}


@lru_cache(maxsize=1)
def _model_catalog():
    """Static advisory resource tables; live device admission is never cached."""
    return [{"resource": name, "identity": model.to_dict(), "checkpoint_supported": name in CHECKPOINTS,
                    "execution_evidence": "bounded_yolov8n" if name in ("yolov8n.pt", "yolov8n-seg.pt") else "strict_cpu_matrix",
                    "gpu_requirements": {workload: [gpu.model_memory_requirements(name, batch, workload == "research")
                                                     for batch in (1, 2)] for workload in ("smoke", "research")},
                    "research_gpu_requirements_by_size": {str(size): [
                        gpu.model_memory_requirements(name, batch, True, image_size=((size+31)//32)*32)
                        for batch in range(1,capacity.LOCAL_MAX_BATCH+1)] for size in (96,128,160,320,640,720,960,1080,1280)},
                    "local_cuda_estimated_mib_by_size": {str(size): [
                        gpu.local_cuda_estimate_mib(name,batch,((size+31)//32)*32)
                        for batch in range(1,capacity.LOCAL_MAX_BATCH+1)] for size in (96,128,160,320,640,720,960,1080,1280)},
                    "research_cpu_memory_mib_by_size": {str(size): [
                        gpu.training_working_memory_mib(name, batch, True, image_size=((size+31)//32)*32)
                        for batch in range(1,capacity.LOCAL_MAX_BATCH+1)] for size in (96,128,160,320,640,720,960,1080,1280)},
                    "research_cpu_requirements_by_size": {str(size): [
                        gpu.training_working_memory_mib(name, batch, True, image_size=((size+31)//32)*32) * (1<<20)
                        <= capacity.production_envelope(name).memory for batch in range(1,capacity.LOCAL_MAX_BATCH+1)]
                        for size in (96,128,160,320,640,720,960,1080,1280)}}
                   for name, model in _supported_models().items()]


def compute_labels():
    """Advisory presentation labels; never qualify a device for execution."""
    devices = [{"id": "cpu", "label": "CPU"}]
    discovered = gpu.discover_devices(include_names=True)
    for index, (uuid, total, _, name) in enumerate(discovered, start=1):
        devices.append({"id": uuid, "label": _cuda_label(total, name, index, len(discovered) > 1)})
    return devices


def _cuda_label(total, name, index, multiple=False):
    description = name.removeprefix("NVIDIA GeForce ") if name else f"GPU {index}"
    if name and multiple:
        description += f" (GPU {index})"
    vram = f"{total / 1024:.1f}".rstrip("0").rstrip(".")
    return f"CUDA · {vram} GiB VRAM · {description}"


def capabilities(reference=None):
    from models.ultralytics.train.tensor_weights import RESOURCE, adaptation_settings
    framework = _framework_site() is not None
    windows = sys.platform == "win32"
    linux = sys.platform == "linux"
    try:
        wsl = linux and "microsoft" in Path("/proc/sys/kernel/osrelease").read_text(encoding="ascii").lower()
    except OSError:
        wsl = False
    native = (linux or windows) and native_availability().native_identity_available
    strict = False
    if linux and native and framework:
        try:
            probe_writable_startup()
            strict = True
        except (ContainmentUnavailable, OSError):
            pass
    devices = [{"id": "cpu", "label": "CPU"}] if windows or linux else []
    eligible_cuda = []
    discovered = gpu.discover_devices(include_names=True) if windows or wsl else ()
    for index, (uuid, total, free, name) in enumerate(discovered, start=1):
        qualified = native and total > 0
        devices.append({"id": uuid, "label": _cuda_label(total, name, index, len(discovered) > 1),
                        "total_mib": total, "free_mib": free, "eligible": qualified})
        if qualified:
            eligible_cuda.append(uuid)
    checkpoint = None
    checkpoint_error = None
    if reference is not None:
        try:
            identity, _ = _checkpoint(reference)
            checkpoint = next((name for name in CHECKPOINTS if matches(name, identity.byte_count, identity.sha256)), None)
            if checkpoint is None:
                checkpoint_error = "untrusted_checkpoint"
        except checkpoint_identity.CheckpointIdentityError as error:
            checkpoint_error = error.code
    profiles = {STRICT: ["cpu"] if framework and strict else [],
                TRUSTED: (["cpu"] if windows else []) + eligible_cuda if framework and native else []}
    return {
        "host": "wsl" if wsl else sys.platform,
        "native_launcher_available": bool(native),
        "framework_available": framework, "profiles": profiles, "devices": devices,
        "hardware": _host_hardware(),
        "profile_reasons": {
            profile: None if ids else "framework_unavailable" if not framework else "host_profile_unavailable"
            for profile, ids in profiles.items()
        },
        "models": _model_catalog(),
        "checkpoint_model": checkpoint, "checkpoint_error": checkpoint_error,
        "checkpoint_catalog_version": CATALOG_VERSION, "checkpoint_release": RELEASE_URL,
        "research_settings_version": 3,
        "tensor_adaptation": {resource: adaptation_settings() for resource in _supported_models()} if "cpu" in profiles[TRUSTED] else {},
        "local_cuda_policy_version": 1,
        "preparation_recovery_version": 1,
        "local_research_version": 1,
        "research_image_sizes": [96, 128, 160, 320, 640, 720, 960, 1080, 1280],
        "research_pixel_epoch_limit": capacity.RESEARCH_PIXEL_EPOCHS,
        "extended_pixel_epoch_limit": capacity.EXTENDED_PIXEL_EPOCHS,
        "checkpoint_assets": [{"model": name, "bytes": asset.byte_count, "sha256": asset.sha256,
                               "asset_id": asset.asset_id} for name, asset in CHECKPOINTS.items()],
        "limits": {"smoke_epochs": 3, "smoke_batch": 2, "trusted_research_epochs": capacity.TRUSTED_RESEARCH_EPOCHS,
                   "cpu_research_batch": capacity.TRUSTED_RESEARCH_BATCH, "cuda_research_batch": gpu.MAX_BATCH,
                   "strict_research_epochs": 3, "strict_research_batch": 2,
                   "trusted_research_seconds": 600, "publication_bytes": MAX_BYTES, "max_images": SMOKE_IMAGES,
                   "research_publication_bytes": RESEARCH_BYTES, "research_max_images": RESEARCH_IMAGES,
                   "extended_research_epochs": capacity.EXTENDED_RESEARCH_EPOCHS,
                   "extended_research_images": capacity.EXTENDED_RESEARCH_IMAGES,
                   "extended_research_image_epochs": capacity.EXTENDED_RESEARCH_IMAGE_EPOCHS,
                   "extended_research_seconds": 1200,
                   "local_research_images":capacity.LOCAL_MAX_IMAGES,"local_research_epochs":capacity.LOCAL_MAX_EPOCHS,
                   "local_research_batch":capacity.LOCAL_MAX_BATCH},
    }


def _plan_and_request(project, body, *, original=None, preparation=None, recorded_publication=None, mode="start",
                      stage_progress=None, evaluation_settings=None, evaluation_snapshot_id=None):
    stage = stage_progress or (lambda *args: None)
    validate_new_training_workload(body.model_dump())
    if body.model not in CHECKPOINTS:
        raise SubmissionError("trusted_checkpoint_unavailable")
    source_plan = None
    expanded_split = None
    expanded = False
    if body.resume_source is not None:
        from core.trainer.training_continuation import capture_source

        source = body.resume_source
        expanded = getattr(source, "target_partition_id", None) is not None
        initialization, source_plan, data = capture_source(
            project, source.source_run_id, getattr(source, "source_output_sha256", None),
            recovery_sha256=getattr(source, "source_recovery_sha256", None), contents=True)
        identity = checkpoint_identity.checkpoint_content_identity(
            initialization["checkpoint_bytes"], initialization["checkpoint_sha256"])
        original_split = source_plan["split_plan"]
        requested_split = body.split.model_dump()
        if ((not expanded and body.snapshot_id != source_plan["snapshot_id"])
                or body.device != initialization["device"]
                or body.model != model_support.resolve_model_target(
                    domain._plan.training_plan_from_dict(source_plan).model_identity).resource_name
                or body.epochs + initialization["source_epoch"] > capacity.LOCAL_MAX_EPOCHS
                or ("source_target_epoch" in initialization and body.epochs + initialization["source_epoch"] != initialization["source_target_epoch"])
                or any(getattr(body, key) != source_plan["training_config"][key] for key in ("batch_size", "training_seed"))
                or body.model_dump().get("research_settings") != source_plan.get("research_settings")
                or (not expanded and (any(sorted(requested_split[key]) != original_split[key] for key in ("train_member_ids", "validation_member_ids"))
                    or original_split["split_policy"] != {key: requested_split[key] for key in ("kind", "policy_version")}))):
            raise SubmissionError("provider_preflight_failed")
    elif body.tensor_parent is not None:
        from core.trainer.model_lake import ModelLake
        from models.ultralytics.train.tensor_weights import DETECT_LAYOUT

        if sys.platform != "win32":
            raise SubmissionError("host_profile_unavailable")
        response = dataset_split_plan.create_dataset_split_plan(body.snapshot_id, body.split.model_dump(),
            root=resolve_training_root(project=project))
        expanded_split = dataset_split_plan.dataset_split_plan_from_dict(response["split_plan"])
        selection = body.tensor_parent
        initialization, data = ModelLake(project).tensor_initialization(selection.version_id, selection.sha256,
            model=_supported_models()[body.model], classes=expanded_split.class_map_digest, operation="evaluate" if evaluation_settings is not None else "adapt")
        if initialization["schema_version"] == 1 and initialization["layout"] != DETECT_LAYOUT:
            raise SubmissionError("incompatible_tensor_source")
        identity = checkpoint_identity.checkpoint_content_identity(len(data), selection.sha256)
    elif body.registered_parent is None:
        identity, data = _checkpoint(body.checkpoint_reference, limit=CHECKPOINTS[body.model].byte_count)
        if not matches(body.model, identity.byte_count, identity.sha256):
            raise SubmissionError("untrusted_checkpoint")
        initialization = {"schema_version": 1, "kind": OFFICIAL}
    else:
        from core.trainer.model_lake import ModelLake

        selection = body.registered_parent
        initialization, data = ModelLake(project).registered_initialization(
            selection.version_id, selection.role, contents=True)
        identity = checkpoint_identity.checkpoint_content_identity(
            initialization["checkpoint_bytes"], initialization["checkpoint_sha256"])
    stage("configuration")
    host = capabilities()
    if body.device not in host["profiles"].get(body.profile, ()):
        raise SubmissionError("host_profile_unavailable")
    recipe = capacity.SMOKE_RECIPE
    max_epochs, max_batch = 3, 2
    local=body.workload=="local_research"
    if local:
        recipe=capacity.LOCAL_RESEARCH_RECIPE
        max_epochs,max_batch=capacity.LOCAL_MAX_EPOCHS,capacity.LOCAL_MAX_BATCH
    elif body.workload == "extended_research":
        recipe = capacity.EXTENDED_RESEARCH_RECIPE
        max_epochs, max_batch = capacity.EXTENDED_RESEARCH_EPOCHS, capacity.TRUSTED_RESEARCH_BATCH
    elif body.workload == "research":
        recipe = capacity.RESEARCH_RECIPE
        if body.profile == TRUSTED:
            recipe = capacity.TRUSTED_RESEARCH_RECIPE
            max_epochs = capacity.TRUSTED_RESEARCH_EPOCHS
            max_batch = capacity.TRUSTED_RESEARCH_BATCH if body.device == "cpu" else gpu.MAX_BATCH
    if body.epochs > max_epochs or body.batch_size > max_batch:
        domain._fail("provider_quota_exceeded")
    if body.device != "cpu":
        from core.trainer.training_research_settings import effective_image_size
        size = effective_image_size(body.research_settings.model_dump()) if body.research_settings is not None and body.research_settings.schema_version == 2 else 160
        new_cuda=local and body.research_settings is not None and body.research_settings.schema_version==3
        total, free = gpu.local_cuda_minimums() if new_cuda else gpu.model_memory_requirements(
            body.model, body.batch_size, body.workload in ("research","local_research"), image_size=size)
        device = next(item for item in host["devices"] if item["id"] == body.device)
        if device["total_mib"] < total or device["free_mib"] < free:
            raise preparation_diagnostics.with_failure(SubmissionError("gpu_workload_ineligible"), "gpu_memory",
                required_total_mib=total, required_free_mib=free,
                total_mib=device["total_mib"], free_mib=device["free_mib"])

    root = resolve_training_root(project=project)
    if expanded:
        from core.trainer.training_continuation import describe_expansion
        response = dataset_split_plan.create_dataset_split_plan(body.snapshot_id, body.split.model_dump(), root=root)
        expanded_split = dataset_split_plan.dataset_split_plan_from_dict(response["split_plan"])
        initialization["dataset_expansion"] = describe_expansion(project, source_plan,
            {"snapshot_id": body.snapshot_id, "split_plan": expanded_split.to_dict()},
            source_partition_id=source.source_partition_id, target_partition_id=source.target_partition_id)
    if original is not None:
        from core.trainer.training_plan import training_plan_from_dict

        plan = training_plan_from_dict(original["plan"])
        original_initialization = original["plan"].get("initialization")
        if (identity != plan.checkpoint_identity
                or original_initialization != initialization
                and (original_initialization is not None or body.registered_parent is not None or body.tensor_parent is not None or body.resume_source is not None)):
            raise SubmissionError("retry_initialization_changed")
        plan = training_plan_builder.revalidate_training_plan(plan, root=root)
        from core.trainer.partition_store import assert_plan_allowed
        assert_plan_allowed(project,plan)
        if recipe == capacity.EXTENDED_RESEARCH_RECIPE:
            capacity.validate_extended_plan(plan, profile=body.profile, accelerated=body.device != "cpu")
        publication_id = original["submission"]["publication_id"]
        policy = original.get("submission_admission", {}).get("cpu_policy")
        return _execution_request(project, body, plan, publication_id, data, recipe, policy=policy)
    split = expanded_split
    if split is None:
        response = dataset_split_plan.create_dataset_split_plan(body.snapshot_id, body.split.model_dump(), root=root)
        split = dataset_split_plan.dataset_split_plan_from_dict(response["split_plan"])
    split_wire = split.to_dict()
    research = body.workload != "smoke"
    if (recipe not in (capacity.EXTENDED_RESEARCH_RECIPE,capacity.LOCAL_RESEARCH_RECIPE)
            and len(split_wire["train_member_ids"]) + len(split_wire["validation_member_ids"])
            > (RESEARCH_IMAGES if research else SMOKE_IMAGES)):
        domain._fail("provider_quota_exceeded")
    model = _supported_models()[body.model]
    segment = model.architecture_head == "instance_segment"
    adapter = adapter_identity.create_training_adapter_identity(
        "ultralytics-yolo-segmentation" if segment else "ultralytics-yolo-detection")
    plan = training_plan_builder.create_training_plan(
        root=root, snapshot_id=body.snapshot_id, split_plan=split, checkpoint_identity=identity,
        exclude_held_out=True, partition_project=project,
        initialization=initialization,
        research_settings=body.research_settings.model_dump() if body.research_settings is not None else None,
        model_identity=model, adapter_identity=adapter,
        task_identity=task_identity.create_training_task_identity(
            "instance_segmentation" if segment else "object_detection"),
        geometry_policy=geometry_policy.create_training_geometry_policy(
            policy_kind="instance_polygons_only" if segment else "detection_boxes_and_polygon_envelopes"),
        training_config=training_config.create_ultralytics_yolo_training_config(
            adapter, epochs=body.epochs, batch_size=body.batch_size, training_seed=body.training_seed),
    )
    if recipe == capacity.EXTENDED_RESEARCH_RECIPE:
        capacity.validate_extended_plan(plan, profile=body.profile, accelerated=body.device != "cpu")
    stage("resources")
    if local:
        from core.trainer.materialized_snapshot import load_materialized_snapshot
        from core.trainer.training_research_settings import effective_image_size
        sealed=load_materialized_snapshot(root,body.snapshot_id)
        size=effective_image_size(body.research_settings.model_dump()) if body.research_settings is not None else 160
        capacity.local_resource_preflight(root,data_bytes=sum(item.byte_size for item in sealed.manifest.files),
            model=body.model,batch=body.batch_size,image_size=size,accelerated=body.device!="cpu",retain_resume=True)
    if source_plan is not None and not expanded:
        # R24.2 uses the exact verified publication, not an implicitly rebuilt
        # dataset or a successor with a different manifest.
        publication_id = initialization["publication_id"]
        if recorded_publication is not None and recorded_publication != publication_id:
            domain._fail("provider_preflight_failed")
        stage("reuse")
        request_plan, request = _execution_request(project, body, plan, publication_id, data, recipe, policy=None)
        if preparation is not None:
            total = len(request.inputs) - 1
            preparation(publication_id, 0, total)
            preparation(publication_id, total, total, ready=True)
        return request_plan, None if mode == "resume" else request
    prepare = dataset_preparation.prepare_segmentation_dataset if segment else dataset_preparation.prepare_detection_dataset
    publication_id = prepare(plan, destination=project.provider_dataset_destination(),
                             reuse=True, research="local" if local else research, include_assets=False, progress=preparation,
                             resume=preparation is not None, recorded_id=recorded_publication,
                             submission_id=body.submission_id if preparation is not None else None,
                             stage_progress=stage_progress).publication_id
    if mode == "resume":
        return plan, None
    stage("request")
    if evaluation_settings is not None:
        return plan, execution_adapter.create_tensor_evaluation_request(
            plan, project=project, publication_id=publication_id, settings=evaluation_settings,
            snapshot_id=evaluation_snapshot_id)
    return _execution_request(project, body, plan, publication_id, data, recipe,
                              policy=cpu_policy() if body.profile == STRICT else None)


def _execution_request(project, body, plan, publication_id, data, recipe, *, policy):
    options = {"project": project, "publication_id": publication_id,
               "checkpoint": data, "recipe_profile": recipe, "scientific_results": True}
    if body.profile == STRICT:
        return plan, execution_adapter.create_strict_cpu_request(plan, **options, cpu_policy=policy)
    return plan, execution_adapter.create_trusted_local_request(
        plan, **options, device_uuid=None if body.device == "cpu" else body.device)


@dataclass
class _Submission:
    body: object
    store: TrainingRunStore
    mode: str = "start"

    @property
    def key(self):
        return self.body.project_scope, self.body.submission_id


def _open(project, *, writable=False, create=False):
    try:
        store = TrainingRunStore.open(project=project, writable=writable, inspect_pending=True)
    except domain.TrainingRunError as error:
        if error.code == "run_store_not_found":
            if create:
                return TrainingRunStore.initialize(project=project)
            raise SubmissionError("submission_not_found") from error
        raise
    if writable:
        from core.trainer.training_run_paths import _regular

        wal = _regular(store._root / "runs.sqlite3-wal", required=False)
        if wal is not None and wal.st_size:
            return TrainingRunStore.initialize(project=project)
    return store


def _failure(error):
    code = getattr(error, "code", None)
    if type(code) is str and re.fullmatch(r"[a-z0-9_]{1,80}", code):
        return code
    return "trainer_submission_failed"


def _retry_source(store, body):
    from core.trainer.training_history_archive import assert_retained

    assert_retained(store, run_id=body.source_run_id)
    source = store.get(body.source_run_id).to_dict()
    if source["revision"] != body.expected_revision:
        raise SubmissionError("retry_stale_revision")
    if (source["execution_kind"] != domain.PROVIDER_KIND or "evaluation" in source
            or source["state"] not in {"FAILED", "CANCELLED"} or "submission" not in source):
        raise SubmissionError("retry_ineligible")
    launch = source["launch"]
    if launch is not None:
        if launch["process_exit"] is None or launch["worker_identity"] is None:
            raise SubmissionError("retry_ownership_unverified")
        try:
            with training_runtime._prepare_lease(store, create=False) as prepared, prepared.acquire(timeout=0):
                training_runtime._verify_runtime(store, source["run_id"], nonce=launch["nonce"])
                if broker_requires_intervention(store, store.get(source["run_id"]), allow_empty=True):
                    raise SubmissionError("retry_output_requires_intervention")
        except domain.TrainingRunError as error:
            raise SubmissionError("retry_ownership_unverified") from error
    current = source
    visited = set()
    while current["run_id"] not in visited:
        visited.add(current["run_id"])
        original, linked = receipts.get(store, current["submission"]["submission_id"])
        if original is None or linked is None or linked.run_id != current["run_id"]:
            raise SubmissionError("retry_ineligible")
        if original["kind"] == "training":
            return TrainerStartRequest.model_validate(original["intent"]), source
        if original["kind"] != "retry":
            break
        current = store.get(original["retry_of"]).to_dict()
    raise SubmissionError("retry_ineligible")


@contextmanager
def _campaign_registry(project):
    """Hold the verified registry while admission is decided."""
    from core.storage import StorageError
    from core.trainer.model_lake import ModelLake

    lake = ModelLake(project)
    try:
        with lake._locked() as directory:
            yield lake._read(directory)
    except OSError as error:
        _LOG.exception("Model registry could not be opened for Trainer admission")
        raise StorageError("storage_unavailable") from error


def _ready_tensor_source(store, body):
    from core.trainer.training_history_archive import assert_retained
    preparation = body.preparation
    assert_retained(store, submission_id=preparation.submission_id)
    source, prior = receipts.get(store, preparation.submission_id)
    if (source is None or prior is not None or source["kind"] != "training" or source["phase"] != "preparing"
            or (source.get("preparation") or {}).get("phase") != "ready"
            or source["intent"] != preparation.model_dump(mode="json")):
        raise SubmissionError("submission_conflict")


def _project(record, run, *, active=False, wire=None):
    external = record["kind"] == "evaluation" and "preparation" in record["intent"]
    contract = {"training": TrainerStartRequest, "evaluation": TrainerTensorEvaluationRequest if external else TrainerEvaluationRequest,
                "retry": TrainerRetryRequest}[record["kind"]]
    try:
        intent = contract.model_validate(record["intent"]).model_dump(mode="json")
    except ValueError as error:
        raise SubmissionError("submission_corrupt") from error
    if intent != record["intent"]:
        raise SubmissionError("submission_corrupt")
    phase, error, updated = record["phase"], record["error"], record["updated_at"]
    status = phase
    run_revision = None
    if run is not None:
        wire = run.to_dict() if wire is None else wire
        run_revision = wire["revision"]
        updated = max(updated, wire["updated_at"])
        error = (wire["error"] or {}).get("code")
        status = {"SUCCEEDED": "finished", "FAILED": "failed", "CANCELLED": "cancelled",
                  "INTERRUPTED": "requires_intervention"}.get(
                      wire["state"], "requires_intervention" if not active and wire["state"] != "CREATED"
                      else "cancel_requested" if wire["state"] == "CANCEL_REQUESTED"
                      else "running" if active else "run_associated")
        if wire["state"] == "INTERRUPTED":
            from core.trainer.training_interruption import eligible
            if eligible(wire):
                status = "interrupted"
        if status == "requires_intervention" and error is None:
            error = "ownership_unverified"
    elif phase in {"accepted", "preparing"}:
        preparation = record.get("preparation")
        status = ("preparing" if active else "preparation_ready" if preparation and preparation["phase"] == "ready"
                  else "preparation_unverified")
    return {key: record[key] for key in ("schema_version", "submission_id", "scope_id", "kind", "created_at",
                                         "phase", "revision", "run_id", "retry_of")} | {
        "status": status, "error": error, "updated_at": updated, "run_revision": run_revision,
        "model_version_id": intent.get("model_version_id"), "preparation": record.get("preparation"),
        **({"preparation_activity": record["preparation_activity"]} if "preparation_activity" in record else {}),
        **({"preparation_failure": record["preparation_failure"]} if "preparation_failure" in record else {}),
        **({"preparation_retry_of": record["preparation_retry_of"]} if record["schema_version"] == 3 else {}),
        **{key: intent[key] for key in ("experiment_name", "experiment_description", "prepare_only") if key in intent},
        **({"evaluation_intake_id": intent["preparation"]["tensor_parent"]["version_id"],
            "evaluation_dataset": intent["dataset"]} if external else
           {"evaluation_source_run_id": intent["source_run_id"], "evaluation_dataset": intent["dataset"],
            "evaluation_checkpoint_role": intent["checkpoint_role"]} if record["kind"] == "evaluation" else {})}


class TrainingSubmissions:
    """Coordinate local jobs while durable receipts identify operations across processes."""

    def __init__(self):
        self._key = secrets.token_bytes(32)
        self._lock = threading.Lock()
        self._thread = None
        self._supervisor = None
        self._active = None
        self._closed = False
        self._uncertain = False

    def token(self, scope):
        return hmac.new(self._key, scope.encode("ascii"), hashlib.sha256).hexdigest()

    def validate_token(self, scope, token):
        return len(token) == 64 and token.isascii() and hmac.compare_digest(self.token(scope), token)

    def _active_key(self):
        return None if self._active is None else self._active.key

    def evaluation_activity(self, scope, source_run_id=None):
        """Advisory owner state only; no storage or compute discovery."""
        with self._lock:
            body = None if self._active is None else self._active.body
            if isinstance(body, TrainerTensorEvaluationRequest) and body.project_scope == scope and source_run_id is None:
                return {"submission_id": body.submission_id, "intake_id": body.preparation.tensor_parent.version_id,
                        "dataset": body.dataset}
            if (isinstance(body, TrainerEvaluationRequest) and body.project_scope == scope
                    and (source_run_id is None or body.source_run_id == source_run_id)):
                return {"submission_id": body.submission_id, "source_run_id": body.source_run_id,
                        "checkpoint_role": body.checkpoint_role, "dataset": body.dataset}
            return None

    def evaluation_pending(self, scope, source_run_id=None):
        return self.evaluation_activity(scope, source_run_id) is not None

    def _schedule(self, project, job, *, admission_lease):
        self._active = job
        worker_lease = admission_lease.pop_all()
        try:
            self._thread = threading.Thread(target=self._execute, args=(project, job),
                                            kwargs={"admission_lease": worker_lease},
                                            name="ctl-training-owner", daemon=True)
            self._thread.start()
        except BaseException as error:
            self._active = self._thread = None
            # Let admission finish any receipt recovery before releasing the lease.
            admission_lease.enter_context(worker_lease)
            if isinstance(error, RuntimeError):
                domain._fail("executor_unavailable")
            raise

    def _schedule_accepted(self, project, job, record, admission_lease):
        try:
            self._schedule(project, job, admission_lease=admission_lease)
        except Exception:
            receipts.transition(job.store, job.body.submission_id, record["revision"], "failed",
                                error="executor_unavailable")
            raise

    def submit(self, project, body):
        intent = body.model_dump(mode="json")
        kind = ("evaluation" if isinstance(body, (TrainerEvaluationRequest, TrainerTensorEvaluationRequest)) else
                "retry" if isinstance(body, TrainerRetryRequest) else "training")
        retry_of = body.source_run_id if kind == "retry" else None
        with self._lock:
            store = _open(project, writable=True, create=True)
            from core.trainer.training_history_archive import assert_retained

            assert_retained(store, submission_id=body.submission_id)
            existing, run = receipts.get(store, body.submission_id)
            active_key = self._active_key()
            if existing is not None:
                if existing["intent"] != intent or existing["kind"] != kind:
                    raise SubmissionError("submission_conflict")
                return _project(existing, run, active=active_key == (project.scope_id, body.submission_id))
            if self._closed or self._uncertain:
                domain._fail("executor_unavailable")
            if active_key is not None:
                raise SubmissionError("trainer_busy")
            if kind == "retry":
                try:
                    _retry_source(store, body)
                except SubmissionError:
                    previous, previous_run = receipts.get(store, body.submission_id)
                    if previous is None:
                        raise
                    if previous["intent"] != intent or previous["kind"] != kind:
                        raise SubmissionError("submission_conflict")
                    return _project(previous, previous_run)
            with ExitStack() as admission_lease:
                admission_lease.enter_context(receipts.lease(store))
                if isinstance(body, TrainerTensorEvaluationRequest):
                    _ready_tensor_source(store, body)
                    from core.trainer import operational_campaign as campaign
                    from core.trainer.storage_resources import _run_state
                    with _campaign_registry(project) as state:
                        for reservation in campaign.campaigns(state) if campaign.closure(state) is None else ():
                            if reservation["preparation"]["intent"]["submission_id"]==body.preparation.submission_id:
                                runs,history=_run_state(project,store)
                                if (campaign.preconditions(state,runs,history)["phase"]!="evaluate_original"
                                        or intent["dataset"]!="independent_test"
                                        or intent.get("snapshot_id")!=reservation["partition"]["test_snapshot_id"]
                                        or intent["settings"]!=reservation["settings"]):
                                    raise SubmissionError("campaign_population_mismatch")
                elif isinstance(body, TrainerEvaluationRequest):
                    from core.trainer import operational_campaign as campaign
                    from core.trainer.storage_resources import _run_state
                    with _campaign_registry(project) as state:
                        reservations = campaign.campaigns(state)
                        # An extra or mismatched evaluation would irreversibly
                        # consume campaign history. Only adoption or an explicit
                        # closure ends that restriction; failed work does not.
                        if reservations and campaign.status(state) == "active":
                            reservation = reservations[0]
                            runs, history = _run_state(project, store)
                            preparation_id = reservation["preparation"]["intent"]["submission_id"]
                            source = next((r for r in history if r["submission_id"] == preparation_id), {})
                            child = state["versions"].get(body.model_version_id)
                            if (campaign.preconditions(state, runs, history)["phase"] != "evaluate_candidate"
                                    or child is None or child["status"] != "candidate"
                                    or child["source"]["run_id"] != body.source_run_id
                                    or source.get("run_id") != body.source_run_id
                                    or child["source"]["role"] != body.checkpoint_role
                                    or body.profile != TRUSTED or body.device != "cpu"
                                    or intent["dataset"] != "independent_test"
                                    or intent.get("snapshot_id") != reservation["partition"]["test_snapshot_id"]
                                    or intent["settings"] != reservation["settings"]):
                                raise SubmissionError("campaign_population_mismatch")
                source_run_id = (body.source_run_id if isinstance(body, (TrainerRetryRequest, TrainerEvaluationRequest)) else
                                 (intent.get("resume_source") or {}).get("source_run_id"))
                assert_retained(store, submission_id=body.submission_id, run_id=source_run_id)
                record, run, created = receipts.accept(store, kind=kind, intent=intent, retry_of=retry_of)
                if not created:
                    return _project(record, run)
                job = _Submission(body, store, "resume" if intent.get("prepare_only") is True else "start")
                self._schedule_accepted(project, job, record, admission_lease)
            return _project(record, None, active=True)

    def configuration(self, project, submission_id):
        from core.trainer.training_history_archive import assert_retained

        store = _open(project)
        assert_retained(store, submission_id=submission_id)
        record, run = receipts.get(store, submission_id)
        if record is None:
            raise SubmissionError("submission_not_found")
        if record["kind"] != "training" or record["intent"].get("prepare_only") is not True:
            raise SubmissionError("submission_conflict")
        # Managed reference and stable member IDs, never native paths or bytes.
        return {"project_scope": project.scope_id, "submission_id": submission_id,
                "intent": record["intent"]}

    def retry_preparation(self, project, submission_id, *, expected_revision):
        with self._lock:
            store = _open(project, writable=True)
            from core.trainer.training_history_archive import assert_retained

            assert_retained(store, submission_id=submission_id)
            source, run = receipts.get(store, submission_id)
            if source is None:
                raise SubmissionError("submission_not_found")
            if (run is not None or not receipts.is_preparation_retry_source(source)
                    or source["revision"] != expected_revision):
                raise SubmissionError("submission_conflict")
            existing, linked = receipts.preparation_successor(store, submission_id)
            if existing is not None:
                assert_retained(store, submission_id=existing["submission_id"])
                return _project(existing, linked, active=self._active_key() ==
                                (project.scope_id, existing["submission_id"]))
            if self._closed or self._uncertain:
                domain._fail("executor_unavailable")
            if self._active is not None:
                raise SubmissionError("trainer_busy")
            with ExitStack() as admission_lease:
                admission_lease.enter_context(receipts.lease(store))
                # Recheck after acquiring the cross-process ownership lease.
                assert_retained(store, submission_id=submission_id)
                existing, linked = receipts.preparation_successor(store, submission_id)
                if existing is not None:
                    assert_retained(store, submission_id=existing["submission_id"])
                    return _project(existing, linked)
                intent = {**source["intent"], "submission_id": uuid.uuid4().hex}
                body = TrainerStartRequest.model_validate(intent)
                if body.model_dump(mode="json") != intent:
                    raise SubmissionError("submission_corrupt")
                record, _, _ = receipts.accept(store, kind="training", intent=intent,
                    preparation_retry_of=submission_id, preparation_retry_revision=expected_revision)
                self._schedule_accepted(project, _Submission(body, store, "resume"), record, admission_lease)
            return _project(record, None, active=True)

    def continue_preparation(self, project, submission_id, *, expected_revision, launch=False):
        with self._lock:
            if self._closed or self._uncertain:
                domain._fail("executor_unavailable")
            if self._active is not None:
                raise SubmissionError("trainer_busy")
            store = _open(project, writable=True)
            with ExitStack() as admission_lease:
                admission_lease.enter_context(receipts.lease(store))
                record, run = receipts.get(store, submission_id)
                if record is None:
                    raise SubmissionError("submission_not_found")
                if (record["revision"] != expected_revision or record["kind"] != "training" or run is not None
                        or record["phase"] not in {"accepted", "preparing"}):
                    raise SubmissionError("submission_conflict")
                ready = (record.get("preparation") or {}).get("phase") == "ready"
                if ready != launch:
                    raise SubmissionError("submission_conflict")
                if launch and record["intent"].get("tensor_parent"):
                    from core.trainer import operational_campaign as campaign
                    from core.trainer.storage_resources import _run_state
                    with _campaign_registry(project) as state:
                        if campaign.closure(state) is None and any(
                                r["preparation"]["intent"]["submission_id"]==submission_id for r in campaign.campaigns(state)):
                            runs,history=_run_state(project,store)
                            if campaign.preconditions(state,runs,history)["phase"]!="adapt":
                                raise SubmissionError("campaign_chronology_unverified")
                validate_new_training_workload(record["intent"])
                body = TrainerStartRequest.model_validate(record["intent"])
                self._schedule(project, _Submission(body, store, "launch" if launch else "resume"),
                               admission_lease=admission_lease)
            return _project(record, None, active=True)

    def get(self, project, submission_id, *, cancel=False):
        from core.trainer.training_history_archive import assert_retained

        store = _open(project, writable=cancel)
        assert_retained(store, submission_id=submission_id)
        record, run = receipts.get(store, submission_id)
        if record is None:
            raise SubmissionError("submission_not_found")
        if cancel:
            if run is not None:
                if run.state not in {"CREATED", "STARTING", "RUNNING", "CANCEL_REQUESTED"}:
                    raise SubmissionError("submission_conflict")
                run = TrainingRunSupervisor(store).cancel(run.run_id, expected_revision=run.revision)
            elif record["phase"] != "cancelled":
                record = receipts.transition(store, submission_id, record["revision"], "cancelled")
        with self._lock:
            return _project(record, run, active=self._active_key() == (project.scope_id, submission_id))

    def discard_preparation(self, project, submission_id, *, expected_revision, expected_updated_at, expected_status):
        """Cancel only an observed, unassociated setup with no live owner."""
        with self._lock:
            if self._uncertain or self._active_key() == (project.scope_id, submission_id):
                raise SubmissionError("submission_busy")
            store = _open(project, writable=True)
            with receipts.lease(store):
                record, run = receipts.get(store, submission_id)
                if record is None:
                    raise SubmissionError("submission_not_found")
                if (run is not None or record["kind"] != "training"
                        or record["phase"] not in {"accepted", "preparing"}
                        or record["revision"] != expected_revision
                        or record["updated_at"] != expected_updated_at
                        or _project(record, None)["status"] != expected_status):
                    raise SubmissionError("submission_conflict")
                record = receipts.transition(store, submission_id, expected_revision, "cancelled")
            return _project(record, None)

    def list(self, project, *, after=None, limit=12, history=False):
        try:
            from core.trainer.training_history_archive import snapshot, deleted_ids

            store = _open(project)
            from core.trainer.training_history_archive import HistoryArchiveError

            try:
                removed_runs, removed_receipts = deleted_ids(snapshot(project, store=store))
            except HistoryArchiveError:
                domain._fail("run_store_unavailable")
            rows, cursor = receipts.list_recent(store, after=after, limit=limit, history=history)
            rows = tuple(row for row in rows if row[0]["submission_id"] not in removed_receipts
                         and row[0]["run_id"] not in removed_runs)
        except SubmissionError as error:
            if error.code != "submission_not_found":
                raise
            rows, cursor = (), None
        return self._project_history(rows, cursor, project, history=history)

    def _project_history(self, rows, cursor, project, *, history, run_wires=None):
        with self._lock:
            key = self._active_key()
        items = []
        for record, run, *ancestry in rows:
            wire = None if run is None else (run_wires or {}).get(run)
            if run is not None and wire is None:
                wire = run.to_dict()
            item = _project(record, run, active=key == (project.scope_id, record["submission_id"]), wire=wire)
            if history:
                from .training_run_reads import project_run_wire

                root, = ancestry
                item["experiment_id"] = root["submission_id"]
                item["associated_run"] = project_run_wire(wire).model_dump(mode="json") if wire is not None else None
                if root["kind"] == "training":
                    intent = root["intent"]
                    item["model"] = intent["model"]
                    item["experiment_name"] = intent.get("experiment_name")
                    item["experiment_description"] = intent.get("experiment_description")
                    item["epochs"] = intent["epochs"]
                if record["kind"] == "evaluation" and "source_run_id" in record["intent"]:
                    intent = record["intent"]
                    item["evaluation_source_run_id"] = intent["source_run_id"]
                    item["evaluation_dataset"] = intent["dataset"]
                    item["evaluation_checkpoint_role"] = intent["checkpoint_role"]
            items.append(item)
        return {"items": items, "next_after_submission_id": cursor}

    def abandon(self, project, submission_id, *, expected_revision, expected_run_revision=None):
        store = _open(project, writable=True)
        with receipts.lease(store):
            record, run = receipts.get(store, submission_id)
            if record is None:
                raise SubmissionError("submission_not_found")
            if record["revision"] != expected_revision:
                raise SubmissionError("submission_conflict")
            if run is None:
                if expected_run_revision is not None:
                    raise SubmissionError("submission_conflict")
                if record["phase"] != "interrupted":
                    record = receipts.transition(store, submission_id, expected_revision, "interrupted",
                                                 error="preparation_abandoned")
            elif run.revision != expected_run_revision or run.state != "CREATED":
                raise SubmissionError("recovery_requires_intervention")
            else:
                run = TrainingRunSupervisor(store).cancel(run.run_id, expected_revision=run.revision)
        return _project(record, run)

    def _prepare(self, project, job, record):
        body = job.body
        if isinstance(body, TrainerTensorEvaluationRequest):
            _ready_tensor_source(job.store, body)
            return _plan_and_request(project, body.preparation, evaluation_settings=body.settings.model_dump(),
                                     evaluation_snapshot_id=body.snapshot_id)
        if isinstance(body, TrainerEvaluationRequest):
            if body.device not in capabilities()["profiles"].get(body.profile, ()):
                raise SubmissionError("host_profile_unavailable")
            return execution_adapter.create_evaluation_request(
                project=project, source_run_id=body.source_run_id, role=body.checkpoint_role,
                dataset=body.dataset, settings=body.settings.model_dump(), profile=body.profile,
                device=body.device, snapshot_id=body.snapshot_id, model_version_id=body.model_version_id,
                cpu_policy=cpu_policy() if body.profile == STRICT else None)
        if isinstance(body, TrainerRetryRequest):
            original_body, original = _retry_source(job.store, body)
            plan, request = _plan_and_request(project, original_body, original=original)
            if request.sha256 != original["executor_identity"]["request_sha256"]:
                raise SubmissionError("retry_execution_changed")
            return plan, request
        def progress(publication_id, completed, total, *, ready=False):
            if self._closed:
                current, _ = receipts.get(job.store, body.submission_id)
                if current is not None and current["phase"] == "preparing":
                    receipts.transition(job.store, body.submission_id, current["revision"], "cancelled")
                raise SubmissionError("preparation_cancelled")
            if ready or completed in (0, total) or completed % 8 == 0:
                receipts.record_preparation(job.store, body.submission_id, publication_id, completed, total, ready=ready)

        mode = "launch" if job.mode == "launch" else "prepare"
        receipts.record_activity(job.store, body.submission_id, mode=mode, stage="checkpoint", begin=True)

        from time import monotonic
        last_activity_update = 0.0

        def stage_progress(stage, completed=None, total=None):
            nonlocal last_activity_update
            now = monotonic()
            if completed is None or completed in (0, total) or now - last_activity_update >= 0.5:
                receipts.record_activity(job.store, body.submission_id, mode=mode, stage=stage,
                                         completed=completed, total=total)
                last_activity_update = now

        recorded_publication = (record.get("preparation") or {}).get("publication_id")
        plan, request = _plan_and_request(project, body, preparation=progress, recorded_publication=recorded_publication,
                                          mode=job.mode, stage_progress=stage_progress)
        if not self._closed:
            stage_progress("ready" if job.mode == "resume" else "associate")
        return plan, request

    def _execute(self, project, job, *, admission_lease):
        store, submission_id = job.store, job.body.submission_id
        admitted = False
        try:
            with admission_lease:
                record, _ = receipts.get(store, submission_id)
                if record["phase"] == "accepted":
                    receipts.transition(store, submission_id, record["revision"], "preparing")
                elif record["phase"] != "preparing" or job.mode == "start":
                    return
                admitted = True
                plan, request = self._prepare(project, job, record)
                if job.mode == "resume":
                    return
                with self._lock:
                    if self._closed:
                        current, _ = receipts.get(store, submission_id)
                        if current["phase"] == "preparing":
                            receipts.transition(store, submission_id, current["revision"], "cancelled")
                        return
                    execution = request.to_dict()
                    # Order new training admission against concurrent frozen
                    # partition publication, even from another process. Older
                    # runs remain historical and are not rewritten.
                    evaluation=execution.get("evaluation")
                    imported = evaluation and "intake_id" in evaluation
                    guard=nullcontext() if evaluation and not imported else snapshot_publication_lock(resolve_training_root(project=project))
                    with guard, ExitStack() as admission:
                        if imported:
                            _ready_tensor_source(store, job.body)
                        if not evaluation or imported:
                            from core.trainer.partition_store import assert_plan_allowed
                            from .annotation_persistence.save_coordination import dataset_export_lock
                            assert_plan_allowed(project, plan, admission=admission, dataset_guard=dataset_export_lock)
                        run = create_provider_training_run(plan, store=store, request_sha256=request.sha256,
                            evaluation=evaluation, submission_id=submission_id,
                            publication_id=execution["publication_id"], execution_request=request)
                    controller = TrainingRunSupervisor(store)
                    self._supervisor = controller
                outcome = controller.start(run.run_id, expected_revision=run.revision, request=request)
                if (outcome.to_dict()["error"] or {}).get("code") == "cancellation_requires_intervention":
                    with self._lock:
                        self._uncertain = True
        except Exception as error:
            code = _failure(error)
            if not admitted:
                _LOG.exception("Trainer worker admission failed for submission %s", submission_id)
            if code == "cancellation_requires_intervention":
                with self._lock:
                    self._uncertain = True
                _LOG.error("Trainer submission %s requires intervention", submission_id)
            try:
                current, linked = receipts.get(store, submission_id)
                if current is not None and linked is None and current["phase"] in {"accepted", "preparing"}:
                    diagnostic = preparation_diagnostics.capture(error)
                    if current["kind"] != "training" and diagnostic and diagnostic["kind"] != "independent_test":
                        diagnostic = None
                    receipts.transition(store, submission_id, current["revision"], "failed",
                                        error=code, diagnostic=diagnostic)
            except domain.TrainingRunError:
                _LOG.warning("Trainer receipt %s needs reconciliation after %s", submission_id, code)
        finally:
            with self._lock:
                self._supervisor = self._active = None

    def close(self):
        with self._lock:
            self._closed = True
            supervisor, thread = self._supervisor, self._thread
        try:
            if supervisor is not None:
                supervisor.close()
        finally:
            if thread is not None:
                thread.join(timeout=2)
        if thread is not None and thread.is_alive():
            domain._fail("cancellation_requires_intervention")
