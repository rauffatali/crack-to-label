"""Application admission and background ownership for provider training."""

from dataclasses import dataclass
import hashlib
import hmac
import logging
from pathlib import Path
import re
import secrets
import sys
import threading

from core.trainer import checkpoint_identity, dataset_split_plan, geometry_policy, task_identity, adapter_identity
from core.trainer import training_capacity as capacity, training_gpu as gpu, training_run as domain
from core.trainer import training_plan_builder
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
from core.trainer.paths import resolve_training_root
from models.ultralytics.train import dataset_preparation, execution_adapter, model_support, training_config
from models.ultralytics.train.checkpoint_catalog import CATALOG_VERSION, CHECKPOINTS, MAX_CHECKPOINT_BYTES, RELEASE_URL, matches
from core.trainer.provider_dataset_publication import MAX_BYTES, RESEARCH_BYTES, RESEARCH_IMAGES

from ..schemas import TrainerEvaluationRequest, TrainerRetryRequest, TrainerStartRequest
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
                   "research_publication_bytes": RESEARCH_BYTES, "research_max_images": RESEARCH_IMAGES,
                   "extended_research_epochs": capacity.EXTENDED_RESEARCH_EPOCHS,
                   "extended_research_images": capacity.EXTENDED_RESEARCH_IMAGES,
                   "extended_research_image_epochs": capacity.EXTENDED_RESEARCH_IMAGE_EPOCHS,
                   "extended_research_seconds": 1200},
    }


def _plan_and_request(project, body, *, original=None, preparation=None, recorded_publication=None, mode="start"):
    if body.workload == "extended_research":
        validate_new_training_workload(body.model_dump())
    if body.model not in CHECKPOINTS:
        raise SubmissionError("trusted_checkpoint_unavailable")
    if body.registered_parent is None:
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
    host = capabilities()
    if body.device not in host["profiles"].get(body.profile, ()):
        raise SubmissionError("host_profile_unavailable")
    recipe = capacity.SMOKE_RECIPE
    max_epochs, max_batch = 3, 2
    if body.workload == "extended_research":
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
        total, free = gpu.model_memory_requirements(body.model, body.batch_size, body.workload == "research")
        device = next(item for item in host["devices"] if item["id"] == body.device)
        if device["total_mib"] < total or device["free_mib"] < free:
            raise SubmissionError("gpu_workload_ineligible")

    root = resolve_training_root(project=project)
    if original is not None:
        from core.trainer.training_plan import training_plan_from_dict

        plan = training_plan_from_dict(original["plan"])
        original_initialization = original["plan"].get("initialization")
        if (identity != plan.checkpoint_identity
                or original_initialization != initialization
                and (original_initialization is not None or body.registered_parent is not None)):
            raise SubmissionError("retry_initialization_changed")
        plan = training_plan_builder.revalidate_training_plan(plan, root=root)
        if recipe == capacity.EXTENDED_RESEARCH_RECIPE:
            capacity.validate_extended_plan(plan, profile=body.profile, accelerated=body.device != "cpu")
        publication_id = original["submission"]["publication_id"]
        policy = original.get("submission_admission", {}).get("cpu_policy")
        return _execution_request(project, body, plan, publication_id, data, recipe, policy=policy)
    split = dataset_split_plan.create_dataset_split_plan(body.snapshot_id, body.split.model_dump(), root=root)
    split = dataset_split_plan.dataset_split_plan_from_dict(split["split_plan"])
    split_wire = split.to_dict()
    research = body.workload != "smoke"
    if (recipe != capacity.EXTENDED_RESEARCH_RECIPE
            and len(split_wire["train_member_ids"]) + len(split_wire["validation_member_ids"])
            > (RESEARCH_IMAGES if research else SMOKE_IMAGES)):
        domain._fail("provider_quota_exceeded")
    model = _supported_models()[body.model]
    segment = model.architecture_head == "instance_segment"
    adapter = adapter_identity.create_training_adapter_identity(
        "ultralytics-yolo-segmentation" if segment else "ultralytics-yolo-detection")
    plan = training_plan_builder.create_training_plan(
        root=root, snapshot_id=body.snapshot_id, split_plan=split, checkpoint_identity=identity,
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
    prepare = dataset_preparation.prepare_segmentation_dataset if segment else dataset_preparation.prepare_detection_dataset
    publication_id = prepare(plan, destination=project.provider_dataset_destination(),
                             reuse=True, research=research, include_assets=False, progress=preparation,
                             resume=preparation is not None, recorded_id=recorded_publication,
                             submission_id=body.submission_id if preparation is not None else None).publication_id
    if mode == "resume":
        return plan, None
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


def _project(record, run, *, active=False):
    contract = {"training": TrainerStartRequest, "evaluation": TrainerEvaluationRequest,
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
        wire = run.to_dict()
        run_revision = run.revision
        updated = max(updated, wire["updated_at"])
        error = (wire["error"] or {}).get("code")
        status = {"SUCCEEDED": "finished", "FAILED": "failed", "CANCELLED": "cancelled",
                  "INTERRUPTED": "requires_intervention"}.get(
                      run.state, "requires_intervention" if not active and run.state != "CREATED"
                      else "cancel_requested" if run.state == "CANCEL_REQUESTED"
                      else "running" if active else "run_associated")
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
        **{key: intent[key] for key in ("experiment_name", "experiment_description", "prepare_only") if key in intent}}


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

    def _schedule(self, project, job):
        self._active = job
        self._thread = threading.Thread(target=self._execute, args=(project, job),
                                        name="ctl-training-owner", daemon=True)
        try:
            self._thread.start()
        except RuntimeError:
            self._active = self._thread = None
            domain._fail("executor_unavailable")

    def submit(self, project, body):
        intent = body.model_dump(mode="json")
        kind = ("evaluation" if isinstance(body, TrainerEvaluationRequest) else
                "retry" if isinstance(body, TrainerRetryRequest) else "training")
        retry_of = body.source_run_id if kind == "retry" else None
        with self._lock:
            store = _open(project, writable=True, create=True)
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
            with receipts.lease(store):
                record, run, created = receipts.accept(store, kind=kind, intent=intent, retry_of=retry_of)
            if not created:
                return _project(record, run)
            job = _Submission(body, store, "resume" if intent.get("prepare_only") is True else "start")
            try:
                self._schedule(project, job)
            except domain.TrainingRunError:
                receipts.transition(store, body.submission_id, record["revision"], "failed",
                                    error="executor_unavailable")
                raise
            return _project(record, None, active=True)

    def continue_preparation(self, project, submission_id, *, expected_revision, launch=False):
        with self._lock:
            if self._closed or self._uncertain:
                domain._fail("executor_unavailable")
            if self._active is not None:
                raise SubmissionError("trainer_busy")
            store = _open(project, writable=True)
            with receipts.lease(store):
                record, run = receipts.get(store, submission_id)
                if record is None:
                    raise SubmissionError("submission_not_found")
                if (record["revision"] != expected_revision or record["kind"] != "training" or run is not None
                        or record["phase"] not in {"accepted", "preparing"}):
                    raise SubmissionError("submission_conflict")
                ready = (record.get("preparation") or {}).get("phase") == "ready"
                if ready != launch:
                    raise SubmissionError("submission_conflict")
                validate_new_training_workload(record["intent"])
                body = TrainerStartRequest.model_validate(record["intent"])
            self._schedule(project, _Submission(body, store, "launch" if launch else "resume"))
            return _project(record, None, active=True)

    def get(self, project, submission_id, *, cancel=False):
        store = _open(project, writable=cancel)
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

    def list(self, project, *, after=None, limit=12):
        try:
            rows, cursor = receipts.list_recent(_open(project), after=after, limit=limit)
        except SubmissionError as error:
            if error.code != "submission_not_found":
                raise
            rows, cursor = (), None
        with self._lock:
            key = self._active_key()
        return {"items": [_project(record, run, active=key == (project.scope_id, record["submission_id"]))
                          for record, run in rows], "next_after_submission_id": cursor}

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

        recorded_publication = (record.get("preparation") or {}).get("publication_id")
        return _plan_and_request(project, body, preparation=progress, recorded_publication=recorded_publication,
                                 mode=job.mode)

    def _execute(self, project, job):
        store, submission_id = job.store, job.body.submission_id
        owned = False
        try:
            with receipts.lease(store):
                owned = True
                record, _ = receipts.get(store, submission_id)
                if record["phase"] == "accepted":
                    receipts.transition(store, submission_id, record["revision"], "preparing")
                elif record["phase"] != "preparing" or job.mode == "start":
                    return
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
                    run = create_provider_training_run(plan, store=store, request_sha256=request.sha256,
                        evaluation=execution.get("evaluation"), submission_id=submission_id,
                        publication_id=execution["publication_id"], execution_request=request)
                    controller = TrainingRunSupervisor(store)
                    self._supervisor = controller
                outcome = controller.start(run.run_id, expected_revision=run.revision, request=request)
                if (outcome.to_dict()["error"] or {}).get("code") == "cancellation_requires_intervention":
                    with self._lock:
                        self._uncertain = True
        except Exception as error:
            code = _failure(error)
            if not owned:
                return
            if code == "cancellation_requires_intervention":
                with self._lock:
                    self._uncertain = True
                _LOG.error("Trainer submission %s requires intervention", submission_id)
            try:
                current, linked = receipts.get(store, submission_id)
                if current is not None and linked is None and current["phase"] in {"accepted", "preparing"}:
                    receipts.transition(store, submission_id, current["revision"], "failed", error=code)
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
