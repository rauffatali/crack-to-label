"""Application admission and background ownership for provider training."""

from collections import OrderedDict
from dataclasses import dataclass, field
import hashlib
import hmac
import logging
from pathlib import Path
import secrets
import sys
import threading

from core.trainer import checkpoint_identity, dataset_split_plan, geometry_policy, task_identity, adapter_identity
from core.trainer import training_capacity as capacity, training_gpu as gpu, training_run as domain
from core.trainer import training_plan_builder
from core.trainer.training_linux_containment import ContainmentUnavailable
from core.trainer.training_namespace_owner import probe_writable_startup
from core.trainer.training_process import availability as native_availability
from core.trainer.training_provider_worker import _framework_site
from core.trainer.training_run_service import create_provider_training_run
from core.trainer.training_run_store import TrainingRunStore
from core.trainer.training_supervisor import TrainingRunSupervisor
from core.trainer.paths import resolve_training_root
from models.ultralytics.train import dataset_preparation, execution_adapter, model_support, training_config
from models.ultralytics.train.checkpoint_catalog import CATALOG_VERSION, CHECKPOINTS, MAX_CHECKPOINT_BYTES, RELEASE_URL, matches
from core.trainer.provider_dataset_publication import MAX_BYTES, RESEARCH_BYTES, RESEARCH_IMAGES

from ..schemas import TrainerEvaluationRequest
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
    root = managed_weights_root(Path(__file__).resolve().parents[4])
    return checkpoint_identity.read_managed_checkpoint(
        reference, resolve_reference=lambda value: resolve_managed_checkpoint_reference(value, root),
        limit=limit,
    )


def _supported_models():
    return {model_support.resolve_model_target(model).resource_name: model
            for model in model_support.enumerate_ultralytics_model_targets()}


def capabilities(reference=None):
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
    for uuid, total, free in gpu.discover_devices() if windows or wsl else ():
        qualified = native and total >= gpu.MIN_TOTAL_MIB and free >= gpu.MIN_FREE_MIB
        devices.append({"id": uuid, "label": f"CUDA · {total} MiB · {uuid}",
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
        "profile_reasons": {
            profile: None if ids else "framework_unavailable" if not framework else "host_profile_unavailable"
            for profile, ids in profiles.items()
        },
        "models": [{"resource": name, "identity": model.to_dict(), "checkpoint_supported": name in CHECKPOINTS,
                    "execution_evidence": "bounded_yolov8n" if name in ("yolov8n.pt", "yolov8n-seg.pt") else "strict_cpu_matrix",
                    "gpu_requirements": {workload: [gpu.model_memory_requirements(name, batch, workload == "research")
                                                     for batch in (1, 2)] for workload in ("smoke", "research")}}
                   for name, model in _supported_models().items()],
        "checkpoint_model": checkpoint, "checkpoint_error": checkpoint_error,
        "checkpoint_catalog_version": CATALOG_VERSION, "checkpoint_release": RELEASE_URL,
        "checkpoint_assets": [{"model": name, "bytes": asset.byte_count, "sha256": asset.sha256,
                               "asset_id": asset.asset_id} for name, asset in CHECKPOINTS.items()],
        "limits": {"smoke_epochs": 3, "smoke_batch": 2, "trusted_research_epochs": capacity.TRUSTED_RESEARCH_EPOCHS,
                   "cpu_research_batch": capacity.TRUSTED_RESEARCH_BATCH, "cuda_research_batch": gpu.MAX_BATCH,
                   "strict_research_epochs": 3, "strict_research_batch": 2,
                   "trusted_research_seconds": 600, "publication_bytes": MAX_BYTES, "max_images": SMOKE_IMAGES,
                   "research_publication_bytes": RESEARCH_BYTES, "research_max_images": RESEARCH_IMAGES},
    }


def _plan_and_request(project, body):
    if body.model not in CHECKPOINTS:
        raise SubmissionError("trusted_checkpoint_unavailable")
    identity, data = _checkpoint(body.checkpoint_reference, limit=CHECKPOINTS[body.model].byte_count)
    if not matches(body.model, identity.byte_count, identity.sha256):
        raise SubmissionError("untrusted_checkpoint")
    host = capabilities()
    if body.device not in host["profiles"].get(body.profile, ()):
        raise SubmissionError("host_profile_unavailable")
    recipe = capacity.SMOKE_RECIPE
    max_epochs, max_batch = 3, 2
    if body.workload == "research":
        recipe = capacity.RESEARCH_RECIPE
        if body.profile == TRUSTED:
            recipe = capacity.TRUSTED_RESEARCH_RECIPE
            max_epochs = capacity.TRUSTED_RESEARCH_EPOCHS
            max_batch = capacity.TRUSTED_RESEARCH_BATCH if body.device == "cpu" else gpu.MAX_BATCH
    if body.epochs > max_epochs or body.batch_size > max_batch:
        domain._fail("provider_quota_exceeded")
    if body.device != "cpu":
        total, free = gpu.model_memory_requirements(body.model, body.batch_size, body.workload == "research")
        device = next(item for item in host["devices"] if item["id"] == body.device)
        if device["total_mib"] < total or device["free_mib"] < free:
            raise SubmissionError("gpu_workload_ineligible")

    root = resolve_training_root(project=project)
    split = dataset_split_plan.create_dataset_split_plan(body.snapshot_id, body.split.model_dump(), root=root)
    split = dataset_split_plan.dataset_split_plan_from_dict(split["split_plan"])
    split_wire = split.to_dict()
    research = body.workload == "research"
    image_limit = RESEARCH_IMAGES if research else SMOKE_IMAGES
    if len(split_wire["train_member_ids"]) + len(split_wire["validation_member_ids"]) > image_limit:
        domain._fail("provider_quota_exceeded")
    model = _supported_models()[body.model]
    segment = model.architecture_head == "instance_segment"
    adapter = adapter_identity.create_training_adapter_identity(
        "ultralytics-yolo-segmentation" if segment else "ultralytics-yolo-detection")
    plan = training_plan_builder.create_training_plan(
        root=root, snapshot_id=body.snapshot_id, split_plan=split, checkpoint_identity=identity,
        model_identity=model, adapter_identity=adapter,
        task_identity=task_identity.create_training_task_identity(
            "instance_segmentation" if segment else "object_detection"),
        geometry_policy=geometry_policy.create_training_geometry_policy(
            policy_kind="instance_polygons_only" if segment else "detection_boxes_and_polygon_envelopes"),
        training_config=training_config.create_ultralytics_yolo_training_config(
            adapter, epochs=body.epochs, batch_size=body.batch_size, training_seed=body.training_seed),
    )
    prepare = dataset_preparation.prepare_segmentation_dataset if segment else dataset_preparation.prepare_detection_dataset
    publication_id = prepare(plan, destination=project.provider_dataset_destination(),
                             reuse=True, research=research).publication_id
    options = {"project": project, "publication_id": publication_id,
               "checkpoint": data, "recipe_profile": recipe, "scientific_results": True}
    if body.profile == STRICT:
        return plan, execution_adapter.create_strict_cpu_request(plan, **options)
    return plan, execution_adapter.create_trusted_local_request(
        plan, **options, device_uuid=None if body.device == "cpu" else body.device)


@dataclass
class _Submission:
    body: object
    status: str = "preparing"
    run_id: str | None = None
    error: str | None = None
    cancel: threading.Event = field(default_factory=threading.Event)

    def public(self):
        return {"submission_id": self.body.submission_id, "status": self.status,
                "run_id": self.run_id, "error": self.error}


class TrainingSubmissions:
    """Bound one active owner and retain a short in-memory submission receipt history."""

    def __init__(self):
        self._key = secrets.token_bytes(32)
        self._lock = threading.Lock()
        self._jobs = OrderedDict()
        self._thread = None
        self._supervisor = None
        self._active = None
        self._closed = False
        self._uncertain = False

    def token(self, scope):
        return hmac.new(self._key, scope.encode("ascii"), hashlib.sha256).hexdigest()

    def validate_token(self, scope, token):
        return len(token) == 64 and token.isascii() and hmac.compare_digest(self.token(scope), token)

    def submit(self, project, body):
        key = (project.scope_id, body.submission_id)
        with self._lock:
            if self._closed or self._uncertain:
                domain._fail("executor_unavailable")
            previous = self._jobs.get(key)
            if previous is not None:
                if previous.body != body:
                    raise SubmissionError("submission_conflict")
                return previous.public()
            if self._active is not None:
                raise SubmissionError("trainer_busy")
            job = _Submission(body.model_copy(deep=True))
            self._jobs[key] = self._active = job
            while len(self._jobs) > 32:
                self._jobs.popitem(last=False)
            self._thread = threading.Thread(target=self._execute, args=(project, job),
                                            name="ctl-training-owner", daemon=True)
            try:
                self._thread.start()
            except RuntimeError:
                self._jobs.pop(key)
                self._active = self._thread = None
                domain._fail("executor_unavailable")
            return job.public()

    def get(self, scope, submission_id, *, cancel=False):
        with self._lock:
            job = self._jobs.get((scope, submission_id))
            if job is None:
                raise SubmissionError("submission_not_found")
            if cancel:
                if job.status not in ("preparing", "cancel_requested") or job.run_id is not None:
                    raise SubmissionError("submission_conflict")
                job.cancel.set()
                job.status = "cancel_requested"
            return job.public()

    def _execute(self, project, job):
        status = "finished"
        code = None
        store = None
        try:
            if isinstance(job.body, TrainerEvaluationRequest):
                body = job.body
                if body.device not in capabilities()["profiles"].get(body.profile, ()):
                    raise SubmissionError("host_profile_unavailable")
                plan, request = execution_adapter.create_evaluation_request(
                    project=project, source_run_id=body.source_run_id, role=body.checkpoint_role,
                    dataset=body.dataset, settings=body.settings.model_dump(), profile=body.profile,
                    device=body.device, snapshot_id=body.snapshot_id, model_version_id=body.model_version_id)
            else:
                plan, request = _plan_and_request(project, job.body)
            with self._lock:
                if job.cancel.is_set() or self._closed:
                    status = "cancelled"
                    return
            store = TrainingRunStore.initialize(project=project)
            evaluation = request.to_dict().get("evaluation")
            if evaluation is None:
                run = create_provider_training_run(plan, store=store, request_sha256=request.sha256)
            else:
                run = create_provider_training_run(plan, store=store, request_sha256=request.sha256, evaluation=evaluation)
            controller = TrainingRunSupervisor(store)
            with self._lock:
                job.run_id = run.run_id
                self._supervisor = controller
                cancelled = job.cancel.is_set() or self._closed
                job.status = "cancel_requested" if cancelled else "running"
            if cancelled:
                controller.cancel(run.run_id, expected_revision=run.revision)
                status = "cancelled"
            else:
                outcome = controller.start(run.run_id, expected_revision=run.revision, request=request)
                if outcome.state == "CANCELLED":
                    status = "cancelled"
                elif outcome.state != "SUCCEEDED":
                    status = "failed"
                    code = (outcome.to_dict()["error"] or {}).get("code", "trainer_submission_failed")
        except Exception as error:
            status = "failed"
            code = getattr(error, "code", "trainer_submission_failed")
            if code == "cancellation_requires_intervention":
                chain = []
                cause = error
                while cause is not None and len(chain) < 8:
                    chain.append((type(cause).__name__, getattr(cause, "code", None),
                                  getattr(cause, "errno", None), getattr(cause, "winerror", None),
                                  getattr(cause, "__notes__", ())))
                    cause = cause.__cause__ or cause.__context__
                _LOG.error("Trainer run %s cleanup requires intervention: %s", job.run_id, chain)
            if code in ("run_conflict", "run_not_startable") and store is not None and job.run_id is not None:
                try:
                    if store.get(job.run_id).state == "CANCELLED":
                        status, code = "cancelled", None
                except domain.TrainingRunError:
                    pass
        finally:
            with self._lock:
                job.status, job.error = status, code
                if code == "cancellation_requires_intervention":
                    self._uncertain = True
                self._supervisor = self._active = None

    def close(self):
        with self._lock:
            self._closed = True
            job, supervisor, thread = self._active, self._supervisor, self._thread
            if job is not None:
                job.cancel.set()
        try:
            if supervisor is not None:
                supervisor.close()
        finally:
            if thread is not None:
                thread.join(timeout=2)
        if thread is not None and thread.is_alive():
            domain._fail("cancellation_requires_intervention")
