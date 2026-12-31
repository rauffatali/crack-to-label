"""Load a pinned Model Lake version into the shared annotation runner."""

from contextlib import ExitStack
from dataclasses import dataclass
import hashlib
import logging
from importlib.metadata import PackageNotFoundError, version
import tempfile
import shutil
import threading
import uuid

from core.models.config import find_model_descriptor
from core.services.checkpoint_trust import TRUST_ACK_REQUIRED_CODE
from core.trainer.annotation_use import hold
from core.trainer.model_identity import training_model_identity_from_dict
from core.trainer.model_lake import ModelLakeError
from models.ultralytics.train.model_support import resolve_model_target
from . import inference_devices as devices
from .annotation_loading import LOAD_SLOT, available_memory, registered_budget


_LOG = logging.getLogger(__name__)


_NAMES = {"yolov8": "YOLOv8", "yolo11": "YOLO11", "yolo26": "YOLO26"}
_FRAMEWORK = {"ultralytics": "8.4.2", "torch": "2.8.0+cu126"}


@dataclass(frozen=True)
class SessionBinding:
    destination_scope: str
    dataset_generation: int
    sha256: str


def _category(task):
    return "Object Detection" if task == "detect" else "Instance Segmentation"


def descriptor_for(entry):
    plan = entry["source"]["plan"]
    identity = training_model_identity_from_dict(plan["model_identity"])
    target = resolve_model_target(identity)
    if identity.model_family not in _NAMES or target.task not in {"detect", "segment"}:
        raise ModelLakeError("annotation_model_unsupported")
    name = _NAMES[identity.model_family] + ("" if target.task == "detect" else " Segmentation")
    descriptor = find_model_descriptor(_category(target.task), name)
    if descriptor is None or identity.model_scale not in descriptor.available_sizes:
        raise ModelLakeError("annotation_model_unsupported")
    return descriptor, target


def _check_framework(source):
    try:
        if any(version(package) != expected or source["software"][package + "_version"] != expected
               for package, expected in _FRAMEWORK.items()):
            raise ModelLakeError("annotation_framework_unsupported")
    except (PackageNotFoundError, KeyError) as error:
        raise ModelLakeError("annotation_framework_unsupported") from error


def _frozen_checkpoint(lake, entry, destination):
    source = entry["source"]
    digest = hashlib.sha256()
    remaining = source["bytes"]
    with lake.checkpoint(entry["id"]) as stream:
        while remaining:
            block = stream.read(min(remaining, 1 << 20))
            if not block:
                raise ModelLakeError("artifact_invalid")
            destination.write(block)
            digest.update(block)
            remaining -= len(block)
        if stream.read(1) or digest.hexdigest() != source["sha256"]:
            raise ModelLakeError("artifact_invalid")
    destination.seek(0)


def _runner(lake, entry, descriptor, target, device, model_params):
    import torch

    if device == "cuda" and not torch.cuda.is_available():
        raise ModelLakeError("annotation_device_unavailable")

    host_need, device_need = registered_budget(entry["source"]["bytes"])
    host_available, device_available = available_memory(device)
    if host_available < host_need or (device_available is not None and device_available < device_need):
        raise ModelLakeError("annotation_insufficient_memory")

    if shutil.disk_usage(tempfile.gettempdir()).free < entry["source"]["bytes"] + (64 << 20):
        raise ModelLakeError("annotation_insufficient_temporary_storage")

    from core.models.registry import create_model_runner

    runner = create_model_runner(descriptor, device=device, model_params=model_params)
    try:
        if runner is None or str(runner.device) != device:
            raise ModelLakeError("annotation_device_unavailable")
        runner.strict_device = True
        if entry.get("intake"):
            if device != "cpu":
                raise ModelLakeError("annotation_device_unavailable")
            source = entry["source"]
            initialization, data = lake.tensor_initialization(entry["id"],source["sha256"],
                model=target.model_identity,classes=source["plan"]["split_plan"]["class_map_digest"],operation="evaluate")
            if initialization != source["plan"]["initialization"]:
                raise ModelLakeError("artifact_invalid")
            runner.load_intake_weights(data, initialization, target, source["classes"])
        else:
            with tempfile.TemporaryFile(mode="w+b") as checkpoint:
                _frozen_checkpoint(lake, entry, checkpoint)
                runner.load_registered_weights(checkpoint, target, entry["source"]["classes"])
        devices.move(runner, device, lambda: runner._model.to(device))
        return runner
    except BaseException:
        from ..api.ai import _dispose_runner

        _dispose_runner(runner)
        raise


def runtime(session):
    from ..api.ai import _status

    status = _status(session)
    active, requested = status.loaded_model, status.requested_model
    with session._lock:
        operational=(session.ai_active_config or {}).get("operational_settings")
    return {"version_id": active.version_id if active else None,
            "sha256": active.checkpoint_sha256 if active else None,
            "preview": active.preview if active else False, "loading": status.loading,
            "requested_version": requested.version_id if requested else None, "error": status.error_code,
            "device": active.device if active and active.version_id else None,
            "loaded_model": active, "requested_model": requested, "attempt_id": status.load_attempt_id,
            "operational_settings":operational if active else None}


def compatible_classes(classes, labels):
    return (bool(labels) and len(set(labels)) == len(labels)
            and all(label and label == label.strip() for label in labels)
            and set(classes).issubset(labels))


def _eligible(state, entry, mode):
    if entry.get("intake"):
        from core.trainer.operational_campaign import selection
        selected = selection(state)
        if mode != "active" or not selected or selected["kind"] != "intake" or selected["id"] != entry["id"]:
            raise ModelLakeError("stale_revision")
        return
    if entry["status"] == "rejected":
        raise ModelLakeError("version_rejected")
    if mode == "preview" and entry["status"] != "candidate":
        raise ModelLakeError("preview_ineligible")
    if mode == "session" and entry["status"] not in {"active", "superseded"}:
        raise ModelLakeError("session_ineligible")
    if mode == "active" and state["active"] != entry["id"]:
        raise ModelLakeError("stale_revision")


def start_load(session, lake, *, version_id, preview, revision, trust_acknowledged, device,
               binding: SessionBinding | None = None):
    from ..api.trainer import _dataset_scope

    if not trust_acknowledged:
        raise ModelLakeError(TRUST_ACK_REQUIRED_CODE)
    with session._lock:
        dataset = session.dataset_path
        epoch = session._dataset_load_attempt_id
    destination = binding.destination_scope if binding else lake.project.scope_id
    if (dataset is None or _dataset_scope(dataset) != destination
            or (binding and binding.dataset_generation != epoch)):
        raise ModelLakeError("project_changed")
    mode = "preview" if preview else ("session" if binding else "active")
    if not LOAD_SLOT.acquire(blocking=False):
        raise ModelLakeError("annotation_load_busy")
    attempt = None
    lease = ExitStack()
    try:
        with lake._change(revision) as (directory, state):
            if mode == "active":
                version_id = state["active"]
            if mode == "active" and version_id is None:
                from core.trainer.operational_campaign import selection, anchor_entry
                selected = selection(state)
                if not selected or selected["kind"] != "intake":
                    raise ModelLakeError("version_not_found")
                if device != "cpu":
                    raise ModelLakeError("annotation_device_unavailable")
                entry = anchor_entry(lake,directory,state)
                version_id = entry["id"]
            else:
                entry = lake._version(state, version_id)
            _eligible(state, entry, mode)
            from core.trainer.operational_campaign import selection
            selected=selection(state)
            operational=selected if selected and selected["id"]==entry["id"] and mode!="preview" else None
            if operational is not None and device!=operational["device"]:
                raise ModelLakeError("operational_device_mismatch")
            source = entry["source"]
            if binding and source["sha256"] != binding.sha256:
                raise ModelLakeError("artifact_invalid")
            descriptor, target = descriptor_for(entry)
            _check_framework(source)
            identity = target.model_identity
            config = {
                "category": _category(target.task), "model": descriptor.name, "size": identity.model_scale,
                "weights": "registered", "source_type": "imported_tensor" if entry.get("intake") else "registered_trainer", "backend": descriptor.backend,
                "model_lake_scope": lake.project.scope_id, "model_version_id": version_id,
                "model_lake_preview": preview, "checkpoint_sha256": source["sha256"],
                "model_family": identity.model_family, "model_task": target.task, "requested_device": device,
                "display_name": entry["name"] or f"{descriptor.name} {identity.model_scale} · {source['role']}",
                "source_label": lake.project.project_root.name, "checkpoint_role": source["role"],
                "destination_scope": destination, "dataset_generation": epoch, "selection_mode": mode,
                "registered_classes": source["classes"],
            }
            if operational is not None:
                config["operational_settings"]=operational["evaluation_settings"]
                config["operational_campaign_id"]=operational["campaign_id"]
            if binding:
                lake._verify_version(directory, entry)
            lease.enter_context(hold(lake.project, version_id))
        with session._lock:
            if session.dataset_path != dataset or session._dataset_load_attempt_id != epoch:
                raise ModelLakeError("project_changed")
            if not compatible_classes(source["classes"], session.labels):
                raise ModelLakeError("annotation_class_mapping_changed")
            ai = session.get_ai_settings()
            params = (operational["inference_parameters"].copy() if operational is not None else
                      {"conf": ai.get("confidence", 0.25), "iou": ai.get("iou_threshold", 0.45)})
            attempt = session.begin_ai_attempt(config)
        thread = threading.Thread(target=_load, args=(session, lake, entry, descriptor, target, device,
                                                       params, config, attempt, revision, dataset, lease),
                                  name="ctl-model-lake-inference", daemon=True)
        thread.start()
    except BaseException:
        if attempt:
            _load_failed(session, attempt, "annotation_load_unavailable")
        LOAD_SLOT.release()
        lease.close()
        raise
    return {"attempt_id": attempt, "version_id": version_id}


def _load(session, lake, entry, descriptor, target, device, params, config, attempt, revision, dataset, lease):
    from ..api.ai import _dispose_runner
    from ..api.trainer import _dataset_scope

    runner = None
    try:
        if not session.is_current_ai_attempt(attempt):
            return
        resolved = devices.resolve(descriptor, device, registered=True)
        runner = _runner(lake, entry, descriptor, target, resolved, params)
        if "operational_settings" in config:
            runner.bind_operational_settings(config["operational_settings"])
        devices.verify(runner, resolved, weights=True)
        config = {**config, "resolved_device": resolved}
        with lake._change(revision) as (directory, state):
            if entry.get("intake"):
                from core.trainer.operational_campaign import anchor_entry
                current = anchor_entry(lake,directory,state)
            else:
                current = lake._version(state, entry["id"])
            if current != entry:
                raise ModelLakeError("stale_revision")
            _eligible(state, current, config["selection_mode"])
            if not current.get("intake"):
                lake._verify_version(directory, current)
            if _dataset_scope(dataset) != config["destination_scope"]:
                raise ModelLakeError("project_changed")
            with session._lock:
                if session.ai_attempt_id != attempt:
                    return
                if session.dataset_path != dataset or session._dataset_load_attempt_id != config["dataset_generation"]:
                    raise ModelLakeError("project_changed")
                if not compatible_classes(entry["source"]["classes"], session.labels):
                    raise ModelLakeError("annotation_class_mapping_changed")
                runner._annotation_lease = lease.pop_all()
                previous = session.set_ai_runner(runner, config)
                session.ai_loading_message = "Registered model loaded."
                runner = None
        if previous is not None:
            lock = session.prediction_lock_for(previous)
            with lock:
                _dispose_runner(previous)
                session.discard_prediction_lock(previous, lock)
    except Exception as error:
        # Keep the actual local exception available for diagnosis without
        # exposing paths, checkpoint details or tracebacks to HTTP clients.
        _LOG.exception("Registered annotation model load failed")
        _load_failed(session, attempt, getattr(devices.load_error(error), "code", "annotation_load_failed"))
    finally:
        try:
            _dispose_runner(runner)
            lease.close()
        finally:
            LOAD_SLOT.release()


def _load_failed(session, attempt, code):
    with session._lock:
        if session.ai_attempt_id == attempt:
            session.ai_loading = False
            session.ai_loading_progress = 0.0
            session.ai_loading_message = "The registered model could not be loaded."
            session.ai_error_code = code
            session.ai_config = session.ai_active_config


def unload(session, scope, *, version_id=None, generation=None, destination=None):
    from ..api.ai import _dispose_runner

    def matches(config):
        config = config or {}
        return (config.get("model_lake_scope") == scope
                and (version_id is None or config.get("model_version_id") == version_id))

    previous = None
    with session._lock:
        active = matches(session.ai_active_config)
        pending = matches(session.ai_config)
        if generation is not None and (not active or session.ai_loading or session.ai_loaded_generation != generation
                                       or session.ai_active_config.get("destination_scope") != destination):
            raise ModelLakeError("registered_model_not_loaded")
        if not active and not pending:
            if version_id is not None:
                return
            raise ModelLakeError("registered_model_not_loaded")
        if active:
            previous = session.ai_runner
            session.ai_runner = None
            session.ai_active_config = None
            session.ai_loaded_generation = None
        if pending:
            session.ai_attempt_id = uuid.uuid4().hex
            session.ai_loading = False
            session.ai_loading_progress = 0.0
            session.ai_loading_message = ""
            session.ai_error_code = None
            session.ai_config = session.ai_active_config
            session.ai_requested_config = None
    if previous is not None:
        lock = session.prediction_lock_for(previous)
        with lock:
            _dispose_runner(previous)
            session.discard_prediction_lock(previous, lock)
