"""Load a pinned Model Lake version into the shared annotation runner."""

import hashlib
from importlib.metadata import PackageNotFoundError, version
import tempfile
import shutil
import threading
import uuid

from core.models.config import find_model_descriptor
from core.services.checkpoint_trust import TRUST_ACK_REQUIRED_CODE
from core.trainer.model_identity import training_model_identity_from_dict
from core.trainer.model_lake import ModelLakeError
from models.ultralytics.train.model_support import resolve_model_target
from .annotation_loading import LOAD_SLOT, available_memory, registered_budget


_NAMES = {"yolov8": "YOLOv8", "yolo11": "YOLO11", "yolo26": "YOLO26"}
_FRAMEWORK = {"ultralytics": "8.4.2", "torch": "2.8.0+cu126"}


def _category(task):
    return "Object Detection" if task == "detect" else "Instance Segmentation"


def descriptor_for(entry):
    plan = entry["source"]["plan"]
    identity = training_model_identity_from_dict(plan["model_identity"])
    target = resolve_model_target(identity)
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
        with tempfile.TemporaryFile(mode="w+b") as checkpoint:
            _frozen_checkpoint(lake, entry, checkpoint)
            runner.load_registered_weights(checkpoint, target, entry["source"]["classes"])
        runner._model.to(device)
        return runner
    except BaseException:
        from ..api.ai import _dispose_runner

        _dispose_runner(runner)
        raise


def runtime(session):
    from ..api.ai import _status

    status = _status(session)
    active, requested = status.loaded_model, status.requested_model
    return {"version_id": active.version_id if active else None,
            "sha256": active.checkpoint_sha256 if active else None,
            "preview": active.preview if active else False, "loading": status.loading,
            "requested_version": requested.version_id if requested else None, "error": status.error_code,
            "device": active.device if active and active.version_id else None,
            "loaded_model": active, "requested_model": requested, "attempt_id": status.load_attempt_id}


def start_load(session, lake, *, version_id, preview, revision, trust_acknowledged, device):
    if not trust_acknowledged:
        raise ModelLakeError(TRUST_ACK_REQUIRED_CODE)
    with session._lock:
        dataset = session.dataset_path
        epoch = session._dataset_load_attempt_id
    from ..api.trainer import _dataset_scope

    if dataset is None or _dataset_scope(dataset) != lake.project.scope_id:
        raise ModelLakeError("project_changed")
    with lake._change(revision) as (_, state):
        if not preview:
            version_id = state["active"]
        entry = lake._version(state, version_id)
        if preview and entry["status"] != "candidate":
            raise ModelLakeError("preview_ineligible")
    descriptor, target = descriptor_for(entry)
    _check_framework(entry["source"])
    identity = target.model_identity
    config = {"category": _category(target.task), "model": descriptor.name, "size": identity.model_scale,
              "weights": "registered", "source_type": "registered_trainer", "backend": descriptor.backend,
              "model_lake_scope": lake.project.scope_id, "model_version_id": version_id,
              "model_lake_preview": preview, "checkpoint_sha256": entry["source"]["sha256"],
              "model_family": identity.model_family, "model_task": target.task, "requested_device": device}
    if not LOAD_SLOT.acquire(blocking=False):
        raise ModelLakeError("annotation_load_busy")
    attempt = None
    try:
        with session._lock:
            if session.dataset_path != dataset or session._dataset_load_attempt_id != epoch:
                raise ModelLakeError("project_changed")
            if session.labels and not set(entry["source"]["classes"]).issubset(session.labels):
                raise ModelLakeError("annotation_class_mapping_changed")
            ai = session.get_ai_settings()
            params = {"conf": ai.get("confidence", 0.25), "iou": ai.get("iou_threshold", 0.45)}
            attempt = session.begin_ai_attempt(config)
        thread = threading.Thread(target=_load, args=(session, lake, entry, descriptor, target,
                                                       device, params, config, attempt, revision),
                                  name="ctl-model-lake-inference", daemon=True)
        thread.start()
    except BaseException:
        if attempt:
            _load_failed(session, attempt, "annotation_load_unavailable")
        LOAD_SLOT.release()
        raise
    return {"attempt_id": attempt, "version_id": version_id}


def _load(session, lake, entry, descriptor, target, device, params, config, attempt, revision):
    from ..api.ai import _dispose_runner

    runner = None
    try:
        if not session.is_current_ai_attempt(attempt):
            return
        runner = _runner(lake, entry, descriptor, target, device, params)
        with lake._change(revision) as (_, state):
            current = lake._version(state, entry["id"])
            if ((config["model_lake_preview"] and current["status"] != "candidate")
                    or (not config["model_lake_preview"] and state["active"] != entry["id"])):
                raise ModelLakeError("stale_revision")
            with session._lock:
                if session.ai_attempt_id != attempt:
                    return
                if session.labels and not set(entry["source"]["classes"]).issubset(session.labels):
                    raise ModelLakeError("annotation_class_mapping_changed")
                previous = session.set_ai_runner(runner, config)
                session.ai_loading_message = "Registered model loaded."
                runner = None
        if previous is not None:
            lock = session.prediction_lock_for(previous)
            with lock:
                _dispose_runner(previous)
                session.discard_prediction_lock(previous, lock)
    except Exception as error:
        _load_failed(session, attempt, getattr(error, "code", "annotation_load_failed"))
    finally:
        _dispose_runner(runner)
        LOAD_SLOT.release()


def _load_failed(session, attempt, code):
    with session._lock:
        if session.ai_attempt_id == attempt:
            session.ai_loading = False
            session.ai_loading_progress = 0.0
            session.ai_loading_message = "The registered model could not be loaded."
            session.ai_error_code = code
            session.ai_config = session.ai_active_config


def unload(session, scope, *, version_id=None):
    from ..api.ai import _dispose_runner

    def matches(config):
        config = config or {}
        return (config.get("model_lake_scope") == scope
                and (version_id is None or config.get("model_version_id") == version_id))

    previous = None
    with session._lock:
        active = matches(session.ai_active_config)
        pending = matches(session.ai_config)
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
